use super::*;
use cudarc::cublas::{CudaBlas, sys as bsys};

const SRC_P: &str = include_str!("../../kernels/prefill.cu");
const TQ: u32 = 8;
const KC: usize = 32;

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct GdnN {
    conv: u64,
    proj: u64,
    stride: i32,
    a_off: i32,
    b_off: i32,
    dt: u64,
    ssm_a: u64,
    state: u64,
    out: u64,
    commit: u64,
    phase: u64,
    log_k: u64,
    log_d: u64,
    log_g: u64,
    nk: i32,
    nv: i32,
    eps: f32,
    ntmax: i32,
    n: i32,
}
unsafe impl DeviceRepr for GdnN {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct KvP {
    qkv: u64,
    stride: i32,
    q_hs: i32,
    k_off: i32,
    v_off: i32,
    qn: u64,
    kn: u64,
    inv_freq: u64,
    kc: u64,
    vc: u64,
    cap: i32,
    pos: u64,
    eps: f32,
    q_out: u64,
    nh: i32,
    nkv: i32,
    v_norm: i32,
    kv_write: i32,
}
unsafe impl DeviceRepr for KvP {}

#[repr(C)]
#[derive(Clone, Copy, Default)]
struct AttnN {
    q: u64,
    qkv: u64,
    stride: i32,
    q_hs: i32,
    gate_off: i32,
    gate_elem: i32,
    kc: u64,
    vc: u64,
    cap: i32,
    window: i32,
    pos: u64,
    out: u64,
    nh: i32,
    nkv: i32,
    n: i32,
    scale: f32,
}
unsafe impl DeviceRepr for AttnN {}

/// Large-chunk prefill buffers; shares KV caches, conv rings and GDN state with the decode path.
pub(super) struct Prefill {
    _module: Arc<CudaModule>,
    f: HashMap<&'static str, CudaFunction>,
    blas: CudaBlas,
    pub np: usize,
    /// Decision (code): one scratch, same stream. A side stream to overlap dequant with GEMM was
    /// tried: cuBLAS fills every SM so nothing overlapped, and the second buffer cost VRAM.
    scratch: CudaSlice<u16>,
    tmp16: CudaSlice<u16>,
    f16acc: bool,
    xh: CudaSlice<u16>,
    xq8: CudaSlice<u8>,
    xd8: CudaSlice<f32>,
    xs8: CudaSlice<f32>,
    /// f32 GEMM inputs produced between matmuls (conv / attention / GDN outputs)
    y32: CudaSlice<f32>,
    /// Decision (code): dequant + cuBLAS fp16 is the default. The int8 MMQ kernel (opt-in INFERR_MMQ=1)
    /// avoids the fp16 scratch but reaches ~12 TOPS vs cuBLAS ~24 TFLOPS on the 3050: 267 ms vs
    /// 196 ms (deq + gemm + h2f) for a 933-token LFM3 prefill. Needs tile tuning to win.
    mmq: bool,
    x: [CudaSlice<f32>; 2],
    fbuf: CudaSlice<f32>,
    obuf: CudaSlice<f32>,
    proj: CudaSlice<f32>,
    gate_o: CudaSlice<f32>,
    up_o: CudaSlice<f32>,
    gconv: CudaSlice<f32>,
    gout: CudaSlice<f32>,
    qbuf: CudaSlice<f32>,
    inp_pl: CudaSlice<f32>,
    pl_projbuf: CudaSlice<f32>,
    pebuf: CudaSlice<f32>,
    pe2buf: CudaSlice<f32>,
    ple_raw: CudaSlice<u8>,
    gqk: CudaSlice<f32>,
    ggb: CudaSlice<f32>,
    tok: CudaSlice<i32>,
    attn_smem: u32,
}

impl CudaModel {
    fn prefill_ctx(&self) -> Result<std::cell::RefMut<'_, Prefill>> {
        if self.pf.borrow().is_none() {
            let c = &self.cfg;
            let e = c.n_embd;
            // bigger chunks amortize the per-GEMM weight dequant; size to what VRAM allows after the
            // fp16 scratch (largest weight)
            let (per_tok, wmax) = self.prefill_need();
            let kmax = c.n_ff.max(e).max(c.q_dim()).max(c.gdn_v_dim());
            let proj_w = (if c.gate_in_q {
                2 * c.q_dim() + 2 * c.kv_dim()
            } else {
                c.q_dim() + 2 * c.kv_dim() + c.n_head
            })
            .max(3 * e)
            .max(c.gdn_conv_dim() + c.gdn_v_dim() + 2 * c.gdn_vheads);
            let ple_rb = self.ple_map.as_ref().map_or(0, |m| m.2);
            let (free, _) = self.ctx.mem_get_info()?;
            let free = free.saturating_sub(2 * wmax);
            let np: usize = std::env::var("INFERR_NP")
                .ok()
                .and_then(|v| v.parse().ok())
                .unwrap_or_else(|| {
                    [512usize, 256, 128, 64]
                        .into_iter()
                        .find(|&n| n * per_tok + GEMM_RESERVE < free)
                        .unwrap_or(32)
                });
            if std::env::var_os("VERBOSE").is_some() {
                eprintln!(
                    "prefill chunk {np} tokens ({} KiB/token buffers, {} MiB free)",
                    per_tok >> 10,
                    free >> 20
                );
            }
            let (hd2, nr2) = c.attn_dims(true);
            let two = hd2 != c.head_dim;
            let src = format!(
                "{}#define HD {}\n#define NROT {}\n#define GQA {}\n{SRC_P}",
                if two {
                    format!("#define HD2 {hd2}\n#define NROT2 {nr2}\n")
                } else {
                    String::new()
                },
                c.head_dim,
                c.n_rot,
                c.n_head / c.n_head_kv.max(1)
            );
            let key = hash(&format!("{}{src}", self.arch));
            let path = cache_dir().join(format!("{key:016x}.ptx"));
            let ptx = match std::fs::read_to_string(&path) {
                Ok(s) => cudarc::nvrtc::Ptx::from_src(s),
                Err(_) => {
                    let ptx = compile_ptx_with_opts(
                        src,
                        CompileOptions {
                            arch: Some(self.arch),
                            ..Default::default()
                        },
                    )
                    .context("nvrtc prefill")?;
                    cache_store(&path, &ptx.to_src());
                    ptx
                }
            };
            let module = self.ctx.load_module(ptx)?;
            let mut f = HashMap::new();
            for n in [
                "deq_f16",
                "prep_f16",
                "silu_mul",
                "embed_n",
                "shortconv_n",
                "gdn_conv_n",
                "gdn_rec_n",
                "gdn_prep_n",
                "gdn_norm_n",
                "kv_rope_n",
                "attn_n",
                "set_int",
                "h2f_strided",
                "prep_q8",
                "mmq",
                "mmq2",
                "gelu_mul_pl",
                "ple_build_n",
            ] {
                f.insert(n, module.load_function(n)?);
            }
            if two {
                f.insert("kv_rope_n2", module.load_function("kv_rope_n2")?);
                f.insert("attn_n2", module.load_function("attn_n2")?);
            }
            let smem_of = |hd: usize| {
                ((2 * KC * (hd + 2) + TQ as usize * (c.n_head / c.n_head_kv.max(1)) * hd) * 2)
                    as u32
            };
            let attn_smem = smem_of(c.head_dim).max(smem_of(hd2));
            for k in ["attn_n", "attn_n2"] {
                if let Some(fk) = f.get(k) {
                    fk.set_attribute(
                        sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                        attn_smem as i32,
                    )?;
                }
            }
            let (wmax, rmax) = self.weight_extents();
            let st = &self.stream;
            let z = |n: usize| st.alloc_zeros::<f32>(n);
            let h = |n: usize| st.alloc_zeros::<u16>(n);
            let p = Prefill {
                blas: CudaBlas::new(st.clone())?,
                scratch: h(wmax)?,
                tmp16: h(np * rmax)?,
                // fp16 accumulation runs at 2x the fp32-accumulate rate on GeForce tensor cores (llama.cpp's default too)
                f16acc: std::env::var_os("INFERR_GEMM_F32").is_none(),
                xh: h(np * kmax)?,
                xq8: st.alloc_zeros::<u8>(np * kmax)?,
                xd8: z(np * kmax / 32)?,
                xs8: z(np * kmax / 32)?,
                y32: z(np * c.q_dim().max(c.gdn_v_dim()).max(e))?,
                mmq: std::env::var_os("INFERR_MMQ").is_some(),
                x: [z(np * e)?, z(np * e)?],
                fbuf: z(np * e)?,
                obuf: z(np * e)?,
                proj: z(np * proj_w)?,
                gate_o: z(np * c.n_ff)?,
                up_o: z(np * c.n_ff)?,
                gconv: z(np * c.gdn_conv_dim().max(1))?,
                gout: z(np * c.gdn_v_dim().max(1))?,
                qbuf: z(np * c.q_dim())?,
                inp_pl: z((np * c.n_layer * c.n_pl).max(1))?,
                pl_projbuf: z((np * c.n_layer * c.n_pl).max(1))?,
                pebuf: z((np * c.n_pl).max(1))?,
                pe2buf: z(np * e)?,
                ple_raw: st.alloc_zeros::<u8>((np * ple_rb).max(1))?,
                gqk: z((np * 2 * c.gdn_kheads * c.gdn_state).max(1))?,
                ggb: z((np * 2 * c.gdn_vheads).max(1))?,
                tok: st.alloc_zeros::<i32>(np)?,
                np,
                attn_smem,
                f,
                _module: module,
            };
            *self.pf.borrow_mut() = Some(p);
        }
        Ok(std::cell::RefMut::map(self.pf.borrow_mut(), |o| {
            o.as_mut().unwrap()
        }))
    }

    /// out[n][ldc] (f32, first `rows` columns) = x[n][K] (f16) . W^T
    /// (activation bytes per prefill token, largest weight element count) for the GEMM path.
    pub(super) fn prefill_need(&self) -> (usize, usize) {
        let c = &self.cfg;
        let e = c.n_embd;
        let kmax = c.n_ff.max(e).max(c.q_dim()).max(c.gdn_v_dim());
        let attn_w = if c.gate_in_q {
            2 * c.q_dim() + 2 * c.kv_dim()
        } else {
            c.q_dim() + 2 * c.kv_dim() + c.n_head
        };
        let proj_w = attn_w
            .max(3 * e)
            .max(c.gdn_conv_dim() + c.gdn_v_dim() + 2 * c.gdn_vheads);
        let ple_rb = self.ple_map.as_ref().map_or(0, |m| m.2);
        let (wmax, rmax) = self.weight_extents();
        let per_tok = 2 * (kmax + c.q_dim().max(c.gdn_v_dim()).max(e) + c.n_ff)
            + 4 * (4 * e + proj_w + 2 * c.n_ff + c.gdn_conv_dim() + c.gdn_v_dim() + c.q_dim())
            + 4 * (2 * c.n_layer * c.n_pl + c.n_pl + e)
            + ple_rb
            + 2 * rmax;
        (per_tok, wmax)
    }

    /// (largest weight element count, largest row count) over every matrix the GEMM path dequantizes.
    fn weight_extents(&self) -> (usize, usize) {
        let mut mats: Vec<&DMat> = vec![];
        for l in &self.layers {
            mats.extend([&l.gate, &l.up, &l.down]);
            if let Some((g, pj, _)) = &l.ple {
                mats.extend([g, pj]);
            }
            match &l.mixer {
                Mixer::Conv {
                    in_proj, out_proj, ..
                } => mats.extend([in_proj, out_proj]),
                Mixer::Attn {
                    wq, wk, wv, wg, wo, ..
                } => {
                    mats.extend([wq, wo]);
                    mats.extend([wk, wv, wg].into_iter().flatten());
                }
                Mixer::Gdn {
                    wqkv,
                    wz,
                    walpha,
                    wbeta,
                    wout,
                    ..
                } => mats.extend([wqkv, wz, walpha, wbeta, wout]),
            }
        }
        if let Some(m) = &self.pl_proj {
            mats.push(m);
        }
        let wmax = mats
            .iter()
            .map(|m| m.mat.rows as usize * m.mat.k as usize)
            .max()
            .unwrap_or(0);
        let rmax = mats.iter().map(|m| m.mat.rows as usize).max().unwrap_or(0);
        (wmax, rmax)
    }

    /// out[n][ldc] (first `rows` columns) = prepared activation (from `prep`) . W^T
    fn gemm(&self, p: &Prefill, w: &DMat, n: usize, out: u64, ldc: usize) -> Result<()> {
        self.gemm_acc(p, w, n, out, ldc, p.f16acc)
    }

    /// `f16acc`: fp16 accumulation (2x rate on GeForce) is only safe for normalized inputs.
    fn gemm_acc(
        &self,
        p: &Prefill,
        w: &DMat,
        n: usize,
        out: u64,
        ldc: usize,
        f16acc: bool,
    ) -> Result<()> {
        let (rows, k) = (w.mat.rows as usize, w.mat.k as usize);
        if p.mmq {
            let (xq, xd, xs, ni, li) = (
                self.p(&p.xq8),
                self.p(&p.xd8),
                self.p(&p.xs8),
                n as i32,
                ldc as i32,
            );
            let cfg = LaunchConfig {
                grid_dim: ((rows as u32).div_ceil(64), (n as u32).div_ceil(64), 1),
                block_dim: (128, 1, 1),
                shared_mem_bytes: 0,
            };
            let k = if std::env::var_os("INFERR_MMQ1").is_some() {
                "mmq"
            } else {
                "mmq2"
            };
            return launch!(self, &p.f[k], cfg, "mmq"; &w.mat, &xq, &xd, &xs, &ni, &out, &li);
        }
        let xh = self.p(&p.xh);
        let nb = rows * k / 256;
        let sc = self.p(&p.scratch);
        // warp per superblock
        let cfg = LaunchConfig {
            grid_dim: ((nb as u32).div_ceil(8), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        launch!(self, &p.f["deq_f16"], cfg, "deq"; &w.mat, &sc)?;
        let (a32, b32) = (1f32, 0f32);
        let (a16, b16) = (0x3C00u16, 0u16);
        let (alpha, beta, ctype, comp, cptr, ld): (
            *const std::ffi::c_void,
            *const std::ffi::c_void,
            _,
            _,
            u64,
            usize,
        ) = if f16acc {
            (
                &a16 as *const u16 as _,
                &b16 as *const u16 as _,
                bsys::cudaDataType::CUDA_R_16F,
                bsys::cublasComputeType_t::CUBLAS_COMPUTE_16F,
                self.p(&p.tmp16),
                rows,
            )
        } else {
            (
                &a32 as *const f32 as _,
                &b32 as *const f32 as _,
                bsys::cudaDataType::CUDA_R_32F,
                bsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
                out,
                ldc,
            )
        };
        unsafe {
            cudarc::cublas::result::gemm_ex(
                *p.blas.handle(),
                bsys::cublasOperation_t::CUBLAS_OP_T,
                bsys::cublasOperation_t::CUBLAS_OP_N,
                rows as i32,
                n as i32,
                k as i32,
                alpha,
                sc as *const _,
                bsys::cudaDataType::CUDA_R_16F,
                k as i32,
                xh as *const _,
                bsys::cudaDataType::CUDA_R_16F,
                k as i32,
                beta,
                cptr as *mut _,
                ctype,
                ld as i32,
                comp,
                bsys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
            )?;
        }
        if f16acc {
            self.mark("gemm")?;
            let (ri, ni, li) = (rows as i32, n as i32, ldc as i32);
            let cfg = LaunchConfig {
                grid_dim: (((rows * n) as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let t16 = self.p(&p.tmp16);
            return launch!(self, &p.f["h2f_strided"], cfg, "h2f"; &t16, &ri, &ni, &out, &li);
        }
        self.mark("gemm")
    }

    /// Builds the GEMM input (int8 + scales for mmq, fp16 for cuBLAS) from a residual/norm or plain f32 rows.
    fn prep(&self, p: &Prefill, pro: Pro, k: usize, n: usize) -> Result<()> {
        let ki = k as i32;
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        if p.mmq {
            let (xq, xd, xs) = (self.p(&p.xq8), self.p(&p.xd8), self.p(&p.xs8));
            return launch!(self, &p.f["prep_q8"], cfg, "prep"; &pro, &ki, &xq, &xd, &xs);
        }
        let xh = self.p(&p.xh);
        launch!(self, &p.f["prep_f16"], cfg, "prep"; &pro, &ki, &xh)
    }

    fn prep_plain(&self, p: &Prefill, input: u64, k: usize, n: usize) -> Result<()> {
        self.prep(
            p,
            Pro {
                mode: 0,
                input,
                ..Default::default()
            },
            k,
            n,
        )
    }

    /// One chunk of n <= np tokens at device pos; leaves KV / rings / GDN state advanced (committed).
    fn prefill_chunk(&self, p: &Prefill, n: usize) -> Result<()> {
        let c = &self.cfg;
        let e = c.n_embd;
        let eps = c.eps;
        let pos = self.ctl_p(CTL_POS);
        let proj = self.p(&p.proj);
        let mut cur = 0usize;
        {
            let (tok, x) = (self.p(&p.tok), self.p(&p.x[0]));
            let cfg = LaunchConfig {
                grid_dim: (n as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let sc = c.embed_scale;
            launch!(self, &p.f["embed_n"], cfg, "embed"; &self.emb.mat, &tok, &x, &sc)?;
        }
        let opt = |o: &Option<CudaSlice<f32>>| o.as_ref().map_or(0, |v| self.p(v));
        let ni = n as i32;
        let npl = c.n_pl;
        if let (Some(plp), Some(pln)) = (&self.pl_proj, &self.pl_norm) {
            self.prep_plain(p, self.p(&p.x[0]), e, n)?;
            self.gemm(p, plp, n, self.p(&p.pl_projbuf), c.n_layer * npl)?;
            let (pj, raw, pw, out) = (
                self.p(&p.pl_projbuf),
                self.p(&p.ple_raw),
                self.p(pln),
                self.p(&p.inp_pl),
            );
            let (nl, np_i, ee) = (c.n_layer as i32, npl as i32, eps * e as f32);
            let cfg = LaunchConfig {
                grid_dim: (c.n_layer as u32, n as u32, 1),
                block_dim: (npl as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            launch!(self, &p.f["ple_build_n"], cfg, "ple_build"; &pj, &raw, &pw, &out, &nl, &np_i, &ee)?;
        }
        // residual update still pending from the previous layer: (branch output, its post-norm, scale)
        let pending = |il: usize| -> (u64, u64, f32) {
            if il == 0 {
                return (0, 0, 0.0);
            }
            let pl = &self.layers[il - 1];
            match &pl.ple {
                Some((_, _, post)) => (self.p(&p.pe2buf), self.p(post), pl.out_scale),
                None => (self.p(&p.fbuf), opt(&pl.post_ffn_norm), 0.0),
            }
        };
        for (il, l) in self.layers.iter().enumerate() {
            let (pf, ppw, psc) = pending(il);
            let pro = Pro {
                mode: 1,
                xres: self.p(&p.x[cur]),
                f: pf,
                pw: ppw,
                nw: self.p(&l.attn_norm),
                xout: self.p(&p.x[cur ^ 1]),
                eps,
                scale: psc,
                ..Default::default()
            };
            cur ^= 1;
            self.prep(p, pro, e, n)?;
            match &l.mixer {
                Mixer::Conv {
                    in_proj,
                    out_proj,
                    w,
                    ring,
                } => {
                    self.gemm(p, in_proj, n, proj, 3 * e)?;
                    let (cw, rg, y) = (self.p(w), self.p(ring), self.p(&p.y32));
                    let (ei, li, slots) = (e as i32, c.conv_l as i32, CONV_SLOTS);
                    let cfg = LaunchConfig {
                        grid_dim: ((e as u32).div_ceil(256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    launch!(self, &p.f["shortconv_n"], cfg, "conv"; &proj, &cw, &rg, &y, &pos, &ei, &li, &slots, &ni)?;
                    self.prep_plain(p, y, e, n)?;
                    self.gemm(p, out_proj, n, self.p(&p.obuf), e)?;
                }
                Mixer::Gdn {
                    wqkv,
                    wz,
                    walpha,
                    wbeta,
                    wout,
                    conv_w,
                    ring,
                    dt,
                    ssm_a,
                    norm,
                    state,
                    log_k,
                    log_d,
                    log_g,
                } => {
                    let (cd, vd, nv) = (c.gdn_conv_dim(), c.gdn_v_dim(), c.gdn_vheads);
                    let stride = cd + vd + 2 * nv;
                    self.gemm(p, wqkv, n, proj, stride)?;
                    self.gemm(p, wz, n, proj + (cd * 4) as u64, stride)?;
                    self.gemm(p, walpha, n, proj + ((cd + vd) * 4) as u64, stride)?;
                    self.gemm(p, wbeta, n, proj + ((cd + vd + nv) * 4) as u64, stride)?;
                    let (cw, rg, gc) = (self.p(conv_w), self.p(ring), self.p(&p.gconv));
                    let (st_i, cd_i, l_i, slots) =
                        (stride as i32, cd as i32, c.gdn_conv as i32, CONV_SLOTS);
                    let cfg = LaunchConfig {
                        grid_dim: ((cd as u32).div_ceil(256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    launch!(self, &p.f["gdn_conv_n"], cfg, "gdn_conv"; &proj, &st_i, &cw, &rg, &gc, &pos, &cd_i, &l_i, &slots, &ni)?;
                    let gp = GdnN {
                        conv: gc,
                        proj,
                        stride: stride as i32,
                        a_off: (cd + vd) as i32,
                        b_off: (cd + vd + nv) as i32,
                        dt: self.p(dt),
                        ssm_a: self.p(ssm_a),
                        state: self.p(state),
                        out: self.p(&p.gout),
                        commit: self.ctl_p(CTL_COMMIT),
                        phase: self.p(&self.phase),
                        log_k: self.p(log_k),
                        log_d: self.p(log_d),
                        log_g: self.p(log_g),
                        nk: c.gdn_kheads as i32,
                        nv: nv as i32,
                        eps,
                        ntmax: NT_MAX as i32,
                        n: ni,
                    };
                    let (qk, gbp) = (self.p(&p.gqk), self.p(&p.ggb));
                    let (a_off, b_off, nk_i, nv_i) = (
                        (cd + vd) as i32,
                        (cd + vd + nv) as i32,
                        c.gdn_kheads as i32,
                        nv as i32,
                    );
                    let (dtp, sap) = (self.p(dt), self.p(ssm_a));
                    let cfg = LaunchConfig {
                        grid_dim: (n as u32, ((2 * c.gdn_kheads) as u32).div_ceil(4), 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    launch!(self, &p.f["gdn_prep_n"], cfg, "gdn_prep"; &gc, &proj, &st_i, &a_off, &b_off, &dtp, &sap, &qk, &gbp, &nk_i, &nv_i, &eps, &ni)?;
                    let cfg = LaunchConfig {
                        grid_dim: (nv as u32, (c.gdn_state / 8) as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    launch!(self, &p.f["gdn_rec_n"], cfg, "gdn_rec"; &gp, &qk, &gbp)?;
                    let (go, nw, y, z_off, nv_i) = (
                        self.p(&p.gout),
                        self.p(norm),
                        self.p(&p.y32),
                        cd as i32,
                        nv as i32,
                    );
                    let cfg = LaunchConfig {
                        grid_dim: (nv as u32, n as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    launch!(self, &p.f["gdn_norm_n"], cfg, "gdn_norm"; &go, &proj, &st_i, &z_off, &nw, &y, &nv_i, &eps)?;
                    self.prep_plain(p, y, vd, n)?;
                    self.gemm(p, wout, n, self.p(&p.obuf), e)?;
                }
                Mixer::Attn {
                    wq,
                    wk,
                    wv,
                    wg,
                    wo,
                    qn,
                    kn: knorm,
                    src,
                    swa,
                    ..
                } => {
                    let kv = self.kv_of(*src)?;
                    let (kc, vc, cap) = (&kv.kc, &kv.vc, kv.cap);
                    let (hd, _) = c.attn_dims(*swa);
                    let (qd, kvd) = (c.n_head * hd, c.n_head_kv * hd);
                    let qw = if c.gate_in_q { 2 * qd } else { qd };
                    let own = wk.is_some();
                    let stride = qw
                        + if own { 2 * kvd } else { 0 }
                        + if wg.is_some() { c.n_head } else { 0 };
                    self.gemm(p, wq, n, proj, stride)?;
                    if let (Some(wk), Some(wv)) = (wk, wv) {
                        self.gemm(p, wk, n, proj + (qw * 4) as u64, stride)?;
                        self.gemm(p, wv, n, proj + ((qw + kvd) * 4) as u64, stride)?;
                    }
                    if let Some(wg) = wg {
                        self.gemm(p, wg, n, proj + ((qw + 2 * kvd) * 4) as u64, stride)?;
                    }
                    let q_hs = if c.gate_in_q {
                        2 * hd as i32
                    } else {
                        hd as i32
                    };
                    let alt = hd != c.head_dim;
                    let kvp = KvP {
                        qkv: proj,
                        stride: stride as i32,
                        q_hs,
                        k_off: qw as i32,
                        v_off: (qw + kvd) as i32,
                        qn: self.p(qn),
                        kn: knorm.as_ref().map_or(0, |k| self.p(k)),
                        inv_freq: if *swa {
                            self.p(&self.inv_freq_swa)
                        } else {
                            self.p(&self.inv_freq_full)
                        },
                        kc: self.p(kc),
                        vc: self.p(vc),
                        cap,
                        pos,
                        eps,
                        q_out: self.p(&p.qbuf),
                        nh: c.n_head as i32,
                        nkv: c.n_head_kv as i32,
                        v_norm: c.v_norm as i32,
                        kv_write: own as i32,
                    };
                    let heads = c.n_head + if own { c.n_head_kv } else { 0 };
                    let cfg = LaunchConfig {
                        grid_dim: (n as u32, (heads as u32).div_ceil(4), 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    launch!(self, &p.f[if alt { "kv_rope_n2" } else { "kv_rope_n" }], cfg, "kv_rope"; &kvp)?;
                    let an = AttnN {
                        q: self.p(&p.qbuf),
                        qkv: proj,
                        stride: stride as i32,
                        q_hs,
                        gate_off: (qw + 2 * kvd) as i32,
                        gate_elem: if c.gate_in_q {
                            1
                        } else if wg.is_some() {
                            0
                        } else {
                            -1
                        },
                        kc: self.p(kc),
                        vc: self.p(vc),
                        cap,
                        window: if *swa { c.n_swa as i32 } else { 0 },
                        pos,
                        out: self.p(&p.y32),
                        nh: c.n_head as i32,
                        nkv: c.n_head_kv as i32,
                        n: ni,
                        scale: c.attn_scale,
                    };
                    let cfg = LaunchConfig {
                        grid_dim: (c.n_head_kv as u32, (n as u32).div_ceil(TQ), 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: p.attn_smem,
                    };
                    launch!(self, &p.f[if alt { "attn_n2" } else { "attn_n" }], cfg, "attn"; &an)?;
                    self.prep_plain(p, self.p(&p.y32), qd, n)?;
                    self.gemm(p, wo, n, self.p(&p.obuf), e)?;
                }
            }
            let (pw, nw) = match &l.ffn_norm {
                Some(fnorm) => (self.p(&l.post_attn_norm), self.p(fnorm)),
                None => (0, self.p(&l.post_attn_norm)),
            };
            let pro = Pro {
                mode: 1,
                xres: self.p(&p.x[cur]),
                f: self.p(&p.obuf),
                pw,
                nw,
                xout: self.p(&p.x[cur ^ 1]),
                eps,
                ..Default::default()
            };
            cur ^= 1;
            self.prep(p, pro, e, n)?;
            let (go, uo) = (self.p(&p.gate_o), self.p(&p.up_o));
            self.gemm(p, &l.gate, n, go, c.n_ff)?;
            self.gemm(p, &l.up, n, uo, c.n_ff)?;
            let cnt = (n * c.n_ff) as i64;
            let cfg = LaunchConfig {
                grid_dim: (((n * c.n_ff) as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let act = if c.gelu { 2i32 } else { 1i32 };
            launch!(self, &p.f["silu_mul"], cfg, "silu"; &go, &uo, &cnt, &act)?;
            self.prep_plain(p, go, c.n_ff, n)?;
            self.gemm(p, &l.down, n, self.p(&p.fbuf), e)?;
            if let Some((pg, pj, _)) = &l.ple {
                // x2 = x1 + norm(ffn) (raw, no pre-norm), pe = gelu(gate . x2) * inp_pl[il], pe2 = proj . pe
                let pro = Pro {
                    mode: 1,
                    xres: self.p(&p.x[cur]),
                    f: self.p(&p.fbuf),
                    pw: opt(&l.post_ffn_norm),
                    nw: 0,
                    xout: self.p(&p.x[cur ^ 1]),
                    eps,
                    ..Default::default()
                };
                cur ^= 1;
                self.prep(p, pro, e, n)?;
                // input is the raw residual stream (no pre-norm), too large for fp16 accumulation
                self.gemm_acc(p, pg, n, self.p(&p.pebuf), npl, false)?;
                let (pe, ip, il_i, nl, np_i) = (
                    self.p(&p.pebuf),
                    self.p(&p.inp_pl),
                    il as i32,
                    c.n_layer as i32,
                    npl as i32,
                );
                let cfg = LaunchConfig {
                    grid_dim: (((n * npl) as u32).div_ceil(256), 1, 1),
                    block_dim: (256, 1, 1),
                    shared_mem_bytes: 0,
                };
                launch!(self, &p.f["gelu_mul_pl"], cfg, "ple_gate"; &pe, &ip, &il_i, &nl, &np_i, &ni)?;
                self.prep_plain(p, pe, npl, n)?;
                self.gemm(p, pj, n, self.p(&p.pe2buf), e)?;
            }
        }
        // GDN state is committed directly; nothing pending for the next step
        let (cm, zero) = (self.ctl_p(CTL_COMMIT), 0i32);
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        launch!(self, &p.f["set_int"], cfg, "commit0"; &cm, &zero)
    }

    /// Prompt ingestion: GEMM chunks for the bulk, decode graphs for the last <= 16 tokens.
    pub fn prefill_big(&self, toks: &[u32], pos0: usize) -> Result<()> {
        let tail = toks.len().min(NT_MAX);
        let bulk = toks.len() - tail;
        if bulk > 0 {
            self.prefill_bulk(&toks[..bulk], pos0)?;
        } else if pos0 == 0 {
            self.reset_state()?;
        }
        self.prefill_small(&toks[bulk..], pos0 + bulk, NT_MAX)
    }

    /// GEMM-only ingestion of all `toks` from `pos0`. Ends with every token committed (no pending
    /// speculative log), which is the state a prompt-cache snapshot needs.
    pub fn prefill_bulk(&self, toks: &[u32], pos0: usize) -> Result<()> {
        self.ensure_ctx(pos0 + toks.len() + NT_MAX)?;
        let recurrent = self
            .layers
            .iter()
            .any(|l| matches!(l.mixer, Mixer::Gdn { .. }));
        if !recurrent && !self.gemm_viable() {
            // graph chunks leave a GDN commit pending, which only matters for recurrent models;
            // KV-only models are snapshot-ready either way
            if pos0 == 0 {
                self.reset_state()?;
            }
            return self.prefill_small(toks, pos0, NT_MAX);
        }
        if pos0 == 0 {
            self.reset_state()?;
        }
        let p = self.prefill_ctx()?;
        let mut i = 0;
        while i < toks.len() {
            let n = p.np.min(toks.len() - i);
            self.set_pos(pos0 + i)?;
            let v: Vec<i32> = toks[i..i + n].iter().map(|&t| t as i32).collect();
            unsafe {
                cudarc::driver::result::memcpy_htod_async(
                    self.p(&p.tok),
                    &v,
                    self.stream.cu_stream(),
                )?
            };
            if let Some((map, off, rb)) = &self.ple_map {
                let mut raw = vec![0u8; n * rb];
                for (j, &t) in toks[i..i + n].iter().enumerate() {
                    let src = off + t as usize * rb;
                    raw[j * rb..(j + 1) * rb].copy_from_slice(&map[src..src + rb]);
                }
                unsafe {
                    cudarc::driver::result::memcpy_htod_async(
                        self.p(&p.ple_raw),
                        &raw,
                        self.stream.cu_stream(),
                    )?
                };
            }
            self.prefill_chunk(&p, n)?;
            i += n;
        }
        Ok(())
    }
}

impl CudaModel {
    /// Feed `toks` from position `pos0` in chunks of at most nt_max, chaining predictions on device.
    /// Leaves the first generated token in `tok`/`hist[pos0 + toks.len()]`.
    pub fn prefill(&self, toks: &[u32], pos0: usize, nt_max: usize) -> Result<()> {
        self.ensure_ctx(pos0 + toks.len() + NT_MAX)?;
        if toks.len() > 2 * NT_MAX && self.gemm_viable() {
            return self.prefill_big(toks, pos0);
        }
        if pos0 == 0 {
            self.reset_state()?;
        }
        self.prefill_small(toks, pos0, nt_max)
    }

    /// GEMM prefill only wins with chunks of 64+ tokens; below that graphs are faster
    /// (Gemma 4 at 32-token chunks: 190 vs 316 tok/s).
    pub fn gemm_viable(&self) -> bool {
        if std::env::var_os("INFERR_NO_GEMM").is_some() {
            return false;
        }
        if self.pf.borrow().is_some() {
            return true;
        }
        let (per_tok, wmax) = self.prefill_need();
        let need = 2 * wmax + 64 * per_tok + GEMM_RESERVE;
        let free = self.ctx.mem_get_info().map(|m| m.0).unwrap_or(0);
        if std::env::var_os("VERBOSE").is_some() {
            eprintln!(
                "gemm prefill: {} MiB free, {} MiB needed",
                free >> 20,
                need >> 20
            );
        }
        free > need
    }

    pub(super) fn prefill_small(&self, toks: &[u32], pos0: usize, nt_max: usize) -> Result<()> {
        self.set_pos(pos0)?;
        let mut i = 0;
        while i < toks.len() {
            let mut n = nt_max.min(toks.len() - i);
            while !n.is_power_of_two() {
                n &= n - 1;
            }
            self.set_tokens(&toks[i..i + n])?;
            self.graph(StepKind {
                nt: n,
                all_logits: false,
                chain: true,
            })?
            .launch()?;
            i += n;
        }
        Ok(())
    }
}
