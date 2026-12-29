use super::*;
use cudarc::cublas::{CudaBlas, sys as bsys};

const SRC_P: &str = include_str!("../../kernels/prefill.cu");
const TQ: u32 = 8;
/// Largest prefill chunk: past ~2k tokens the dequant is amortized and buffers only cost VRAM.
const NP_MAX: usize = 2048;
/// fp16 dequant scratch cap (elements); larger weights are dequantized and multiplied in row
/// slices. High on purpose: slicing Gemma 4's 27M-element matrices into 8M pieces made its GEMMs
/// 1.5x slower (smaller M per call), so it only kicks in for bigger models.
const SCRATCH_MAX: usize = 32 << 20;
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
/// Prefill kernels and cuBLAS handle: built once per model and kept, since reloading the module
/// (a driver JIT) and creating the handle cost more than a short prefill.
pub(super) struct PrefillKern {
    _module: Arc<CudaModule>,
    f: HashMap<&'static str, CudaFunction>,
    blas: CudaBlas,
    attn_smem: u32,
}

/// Prefill activation buffers sized for `np` tokens; dropped after a prompt on a nearly full card.
pub(super) struct Prefill {
    k: Rc<PrefillKern>,
    pub np: usize,
    /// Decision (code): one scratch, same stream. A side stream to overlap dequant with GEMM was
    /// tried: cuBLAS fills every SM so nothing overlapped, and the second buffer cost VRAM.
    scratch: CudaSlice<u16>,
    tmp16: CudaSlice<u16>,
    f16acc: bool,
    xh: CudaSlice<u16>,
    /// f32 GEMM inputs produced between matmuls (conv / attention / GDN outputs)
    y32: CudaSlice<f32>,
    // Decision (code): dequant + cuBLAS fp16. An int8 MMQ kernel straight from quantized weights
    // reached ~12 TOPS vs cuBLAS ~24 TFLOPS here (267 vs 196 ms for 933 LFM3 tokens); removed, in git.
    x: [CudaSlice<f32>; 2],
    fbuf: CudaSlice<f32>,
    obuf: CudaSlice<f32>,
    proj: CudaSlice<f32>,
    /// fp16 up-projection output (the gate output goes to tmp16)
    up16: CudaSlice<u16>,
    gconv: CudaSlice<f32>,
    gout: CudaSlice<f32>,
    qbuf: CudaSlice<f32>,
    /// Gemma 4 per-layer inputs; the projection is written here and normalized in place
    inp_pl: CudaSlice<f32>,
    pebuf: CudaSlice<f32>,
    pe2buf: CudaSlice<f32>,
    ple_raw: CudaSlice<u8>,
    gqk: CudaSlice<f32>,
    ggb: CudaSlice<f32>,
    tok: CudaSlice<i32>,
}

impl Prefill {
    /// Device bytes held by the prefill buffers (excludes cuBLAS and the module).
    fn bytes(&self) -> usize {
        fn b<T>(s: &CudaSlice<T>) -> usize {
            s.len() * std::mem::size_of::<T>()
        }
        b(&self.scratch)
            + b(&self.tmp16)
            + b(&self.xh)
            + b(&self.y32)
            + b(&self.x[0])
            + b(&self.x[1])
            + b(&self.fbuf)
            + b(&self.obuf)
            + b(&self.proj)
            + b(&self.up16)
            + b(&self.gconv)
            + b(&self.gout)
            + b(&self.qbuf)
            + b(&self.inp_pl)
            + b(&self.pebuf)
            + b(&self.pe2buf)
            + b(&self.ple_raw)
            + b(&self.gqk)
            + b(&self.ggb)
            + b(&self.tok)
    }
}

impl CudaModel {
    fn prefill_kern(&self) -> Result<Rc<PrefillKern>> {
        if let Some(k) = self.pfk.borrow().as_ref() {
            return Ok(k.clone());
        }
        let c = &self.cfg;
        let (hd2, nr2) = c.attn_dims(true);
        let two = hd2 != c.head_dim;
        let defs = format!(
            "{}#define HD {}\n#define NROT {}\n#define GQA {}\n",
            if two {
                format!("#define HD2 {hd2}\n#define NROT2 {nr2}\n")
            } else {
                String::new()
            },
            c.head_dim,
            c.n_rot,
            c.n_head / c.n_head_kv.max(1)
        );
        let layouts = [
            ("Mat", std::mem::size_of::<Mat>()),
            ("Pro", std::mem::size_of::<Pro>()),
            ("GdnPN", std::mem::size_of::<GdnN>()),
            ("KvP", std::mem::size_of::<KvP>()),
            ("AttnN", std::mem::size_of::<AttnN>()),
        ];
        let module = self.compile_module(&defs, SRC_P, &layouts)?;
        let mut f = HashMap::new();
        for n in [
            "deq_f16",
            "prep_f16",
            "act_mul_h",
            "embed_n",
            "shortconv_n",
            "gdn_conv_n",
            "gdn_rec_n",
            "gdn_prep_n",
            "gdn_norm_n",
            "kv_rope_n",
            "attn_n",
            "attn_m",
            "set_int",
            "h2f_strided",
            "gelu_mul_pl",
            "ple_build_n",
        ] {
            f.insert(n, module.load_function(n)?);
        }
        if two {
            f.insert("kv_rope_n2", module.load_function("kv_rope_n2")?);
            f.insert("attn_n2", module.load_function("attn_n2")?);
            f.insert("attn_m2", module.load_function("attn_m2")?);
        }
        let smem_of = |hd: usize| {
            ((2 * KC * (hd + 2) + TQ as usize * (c.n_head / c.n_head_kv.max(1)) * hd) * 2) as u32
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
        for (k, hd) in [("attn_m", c.head_dim), ("attn_m2", hd2)] {
            if let Some(fk) = f.get(k) {
                fk.set_attribute(
                    sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                    mma_attn(hd).1 as i32,
                )?;
            }
        }
        let k = Rc::new(PrefillKern {
            _module: module,
            f,
            blas: CudaBlas::new(self.stream.clone())?,
            attn_smem,
        });
        *self.pfk.borrow_mut() = Some(k.clone());
        Ok(k)
    }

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
            let free = free.saturating_sub(2 * wmax.min(SCRATCH_MAX));
            // Each chunk re-dequantizes every weight, so use what fits (Gemma 4: 256 -> 1024-token
            // chunks took prefill 1184 -> 1496 tok/s). Stay inside measured free VRAM: Windows
            // would page an overcommit, Linux fails the allocation. Powers of two: cuBLAS ran
            // N=320 1.5x slower than N=256.
            let fit = free.saturating_sub(GEMM_RESERVE) / per_tok.max(1);
            let np: usize = crate::settings::get()
                .prefill_chunk
                .unwrap_or(if fit >= 64 {
                    prev_pow2(fit).min(NP_MAX)
                } else {
                    32
                });
            if crate::settings::get().verbose {
                eprintln!(
                    "prefill chunk {np} tokens ({} KiB/token buffers, {} MiB free)",
                    per_tok >> 10,
                    free >> 20
                );
            }
            let k = self.prefill_kern()?;
            let (wmax, rmax) = self.weight_extents();
            let st = &self.stream;
            let z = |n: usize| st.alloc_zeros::<f32>(n);
            let h = |n: usize| st.alloc_zeros::<u16>(n);
            let p = Prefill {
                k,
                scratch: h(wmax.min(SCRATCH_MAX))?,
                tmp16: h(np * rmax)?,
                // fp16 accumulation runs at 2x the fp32-accumulate rate on GeForce tensor cores (llama.cpp's default too)
                f16acc: !crate::settings::get().gemm_f32,
                xh: h(np * kmax)?,
                y32: z(np * c.q_dim().max(c.gdn_v_dim()).max(e))?,
                x: [z(np * e)?, z(np * e)?],
                fbuf: z(np * e)?,
                obuf: z(np * e)?,
                proj: z(np * proj_w)?,
                up16: h(np * c.n_ff)?,
                gconv: z(np * c.gdn_conv_dim().max(1))?,
                gout: z(np * c.gdn_v_dim().max(1))?,
                qbuf: z(np * c.q_dim())?,
                inp_pl: z((np * c.n_layer * c.n_pl).max(1))?,
                pebuf: z((np * c.n_pl).max(1))?,
                pe2buf: z(np * e)?,
                ple_raw: st.alloc_zeros::<u8>((np * ple_rb).max(1))?,
                gqk: z((np * 2 * c.gdn_kheads * c.gdn_state).max(1))?,
                ggb: z((np * 2 * c.gdn_vheads).max(1))?,
                tok: st.alloc_zeros::<i32>(np)?,
                np,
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
            + 2 * c.n_ff
            + 4 * (4 * e + proj_w + c.gdn_conv_dim() + c.gdn_v_dim() + c.q_dim())
            + 4 * (c.n_layer * c.n_pl + c.n_pl + e)
            + ple_rb
            + 2 * rmax
            + self.swa_bytes_per_slot();
        (per_tok, wmax)
    }

    /// K+V bytes one extra slot adds across all sliding-window rings (they grow with the chunk).
    fn swa_bytes_per_slot(&self) -> usize {
        self.layers
            .iter()
            .filter_map(|l| match &l.mixer {
                Mixer::Attn {
                    kv: Some(kv),
                    swa: true,
                    ..
                } => Some(kv.borrow().kvd * 4),
                _ => None,
            })
            .sum()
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

    /// Like `gemm` but writes fp16 `out[n][ldc]` directly (no fp32 conversion pass).
    fn gemm_h(&self, p: &Prefill, w: &DMat, n: usize, out16: u64, ldc: usize) -> Result<()> {
        self.gemm_into(p, w, n, out16, ldc, p.f16acc, true)
    }

    fn gemm_acc(
        &self,
        p: &Prefill,
        w: &DMat,
        n: usize,
        out: u64,
        ldc: usize,
        f16acc: bool,
    ) -> Result<()> {
        self.gemm_into(p, w, n, out, ldc, f16acc, false)
    }

    /// Dequantizes `w` to the fp16 scratch and multiplies. `f16acc`: fp16 accumulation (2x rate on
    /// GeForce), only safe for normalized inputs. `out16`: `out` is fp16, else f32.
    #[allow(clippy::too_many_arguments)]
    fn gemm_into(
        &self,
        p: &Prefill,
        w: &DMat,
        n: usize,
        out: u64,
        ldc: usize,
        f16acc: bool,
        out16: bool,
    ) -> Result<()> {
        let (rows, k) = (w.mat.rows as usize, w.mat.k as usize);
        let (xh, sc) = (self.p(&p.xh), self.p(&p.scratch));
        let (a32, b32) = (1f32, 0f32);
        let (a16, b16) = (0x3C00u16, 0u16);
        let (h16, h32) = (
            bsys::cudaDataType::CUDA_R_16F,
            bsys::cudaDataType::CUDA_R_32F,
        );
        let (c16, c32) = (
            bsys::cublasComputeType_t::CUBLAS_COMPUTE_16F,
            bsys::cublasComputeType_t::CUBLAS_COMPUTE_32F,
        );
        // C target: fp16 `out`, fp16 staging in tmp16 (converted after), or f32 `out`
        let staged = f16acc && !out16;
        let (cbase, ld, ctype, esz) = if out16 {
            (out, ldc, h16, 2)
        } else if staged {
            (self.p(&p.tmp16), rows, h16, 2)
        } else {
            (out, ldc, h32, 4)
        };
        let (alpha, beta, comp): (*const std::ffi::c_void, *const std::ffi::c_void, _) = if f16acc {
            (&a16 as *const u16 as _, &b16 as *const u16 as _, c16)
        } else {
            (&a32 as *const f32 as _, &b32 as *const f32 as _, c32)
        };
        let slice = (SCRATCH_MAX / k).clamp(1, rows);
        let mut r0 = 0;
        while r0 < rows {
            let r = slice.min(rows - r0);
            let sub = w.mat.rows_slice(r0, r);
            // warp per superblock
            let cfg = LaunchConfig {
                grid_dim: (((r * k / 256) as u32).div_ceil(8), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            launch!(self, &p.k.f["deq_f16"], cfg, "deq"; &sub, &sc)?;
            unsafe {
                cudarc::cublas::result::gemm_ex(
                    *p.k.blas.handle(),
                    bsys::cublasOperation_t::CUBLAS_OP_T,
                    bsys::cublasOperation_t::CUBLAS_OP_N,
                    r as i32,
                    n as i32,
                    k as i32,
                    alpha,
                    sc as *const _,
                    h16,
                    k as i32,
                    xh as *const _,
                    h16,
                    k as i32,
                    beta,
                    (cbase + (r0 * esz) as u64) as *mut _,
                    ctype,
                    ld as i32,
                    comp,
                    bsys::cublasGemmAlgo_t::CUBLAS_GEMM_DEFAULT,
                )?;
            }
            self.mark("gemm")?;
            r0 += r;
        }
        if staged {
            let (ri, ni, li) = (rows as i32, n as i32, ldc as i32);
            let cfg = LaunchConfig {
                grid_dim: (((rows * n) as u32).div_ceil(256), 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            let t16 = self.p(&p.tmp16);
            launch!(self, &p.k.f["h2f_strided"], cfg, "h2f"; &t16, &ri, &ni, &out, &li)?;
        }
        Ok(())
    }

    /// Builds the fp16 GEMM input from a residual/norm or plain f32 rows.
    fn prep(&self, p: &Prefill, pro: Pro, k: usize, n: usize) -> Result<()> {
        let ki = k as i32;
        let cfg = LaunchConfig {
            grid_dim: (n as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let xh = self.p(&p.xh);
        launch!(self, &p.k.f["prep_f16"], cfg, "prep"; &pro, &ki, &xh)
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
            launch!(self, &p.k.f["embed_n"], cfg, "embed"; &self.emb.mat, &tok, &x, &sc)?;
        }
        let npl = c.n_pl;
        if let (Some(plp), Some(pln)) = (&self.pl_proj, &self.pl_norm) {
            self.prep_plain(p, self.p(&p.x[0]), e, n)?;
            self.gemm(p, plp, n, self.p(&p.inp_pl), c.n_layer * npl)?;
            let (pj, raw, pw, out) = (
                self.p(&p.inp_pl),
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
            launch!(self, &p.k.f["ple_build_n"], cfg, "ple_build"; &pj, &raw, &pw, &out, &nl, &np_i, &ee)?;
        }
        // residual update still pending from the previous layer: (branch output, its post-norm, scale)
        let pending = |il: usize| -> (u64, u64, f32) {
            let Some(prev) = il.checked_sub(1).map(|i| &self.layers[i]) else {
                return (0, 0, 0.0);
            };
            let (tail, post, scale) = prev.tail();
            let f = match tail {
                Tail::Ple => self.p(&p.pe2buf),
                Tail::Ffn => self.p(&p.fbuf),
            };
            (f, post.map_or(0, |w| self.p(w)), scale)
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
                Mixer::Conv { .. } => self.chunk_conv(p, n, l, proj, pos)?,
                Mixer::Gdn { .. } => self.chunk_gdn(p, n, l, proj, pos)?,
                Mixer::Attn { .. } => self.chunk_attn(p, n, l, proj, pos)?,
            }
            cur = self.chunk_ffn(p, n, il, l, cur)?;
        }
        // GDN state is committed directly; nothing pending for the next step
        let (cm, zero) = (self.ctl_p(CTL_COMMIT), 0i32);
        let cfg = LaunchConfig {
            grid_dim: (1, 1, 1),
            block_dim: (1, 1, 1),
            shared_mem_bytes: 0,
        };
        launch!(self, &p.k.f["set_int"], cfg, "commit0"; &cm, &zero)
    }

    /// FFN over a chunk and, for Gemma 4, the per-layer embedding block. Returns the new
    /// residual buffer index.
    fn chunk_ffn(
        &self,
        p: &Prefill,
        n: usize,
        il: usize,
        l: &Layer,
        mut cur: usize,
    ) -> Result<usize> {
        let c = &self.cfg;
        let (e, eps, npl, ni) = (c.n_embd, c.eps, c.n_pl, n as i32);
        let opt = |o: &Option<CudaSlice<f32>>| o.as_ref().map_or(0, |v| self.p(v));
        let (post, pre) = l.ffn_norms();
        let (pw, nw) = (post.map_or(0, |w| self.p(w)), self.p(pre));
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
        // gate/up stay fp16 end to end: act_mul_h writes straight into the down GEMM's input
        let (go, uo, xh) = (self.p(&p.tmp16), self.p(&p.up16), self.p(&p.xh));
        self.gemm_h(p, &l.gate, n, go, c.n_ff)?;
        self.gemm_h(p, &l.up, n, uo, c.n_ff)?;
        let cnt = (n * c.n_ff) as i64;
        let cfg = LaunchConfig {
            grid_dim: (((n * c.n_ff) as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        let act = act_code(c);
        launch!(self, &p.k.f["act_mul_h"], cfg, "act"; &go, &uo, &xh, &cnt, &act)?;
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
            launch!(self, &p.k.f["gelu_mul_pl"], cfg, "ple_gate"; &pe, &ip, &il_i, &nl, &np_i, &ni)?;
            self.prep_plain(p, pe, npl, n)?;
            self.gemm(p, pj, n, self.p(&p.pe2buf), e)?;
        }
        Ok(cur)
    }

    /// Short-conv mixer over a chunk: GEMM in_proj, causal conv, GEMM out_proj.
    fn chunk_conv(&self, p: &Prefill, n: usize, l: &Layer, proj: u64, pos: u64) -> Result<()> {
        let c = &self.cfg;
        let e = self.cfg.n_embd;
        let ni = n as i32;
        let Mixer::Conv {
            in_proj,
            out_proj,
            w,
            ring,
        } = &l.mixer
        else {
            unreachable!()
        };
        self.gemm(p, in_proj, n, proj, 3 * e)?;
        let (cw, rg, y) = (self.p(w), self.p(ring), self.p(&p.y32));
        let (ei, li, slots) = (e as i32, c.conv_l as i32, CONV_SLOTS);
        let cfg = LaunchConfig {
            grid_dim: ((e as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        launch!(self, &p.k.f["shortconv_n"], cfg, "conv"; &proj, &cw, &rg, &y, &pos, &ei, &li, &slots, &ni)?;
        self.prep_plain(p, y, e, n)?;
        self.gemm(p, out_proj, n, self.p(&p.obuf), e)?;
        Ok(())
    }

    /// Gated DeltaNet mixer over a chunk; commits the recurrent state directly.
    fn chunk_gdn(&self, p: &Prefill, n: usize, l: &Layer, proj: u64, pos: u64) -> Result<()> {
        let c = &self.cfg;
        let e = self.cfg.n_embd;
        let eps = self.cfg.eps;
        let ni = n as i32;
        let Mixer::Gdn {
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
        } = &l.mixer
        else {
            unreachable!()
        };
        let (cd, vd, nv) = (c.gdn_conv_dim(), c.gdn_v_dim(), c.gdn_vheads);
        let stride = cd + vd + 2 * nv;
        self.gemm(p, wqkv, n, proj, stride)?;
        self.gemm(p, wz, n, proj + (cd * 4) as u64, stride)?;
        self.gemm(p, walpha, n, proj + ((cd + vd) * 4) as u64, stride)?;
        self.gemm(p, wbeta, n, proj + ((cd + vd + nv) * 4) as u64, stride)?;
        let (cw, rg, gc) = (self.p(conv_w), self.p(ring), self.p(&p.gconv));
        let (st_i, cd_i, l_i, slots) = (stride as i32, cd as i32, c.gdn_conv as i32, CONV_SLOTS);
        let cfg = LaunchConfig {
            grid_dim: ((cd as u32).div_ceil(256), 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: 0,
        };
        launch!(self, &p.k.f["gdn_conv_n"], cfg, "gdn_conv"; &proj, &st_i, &cw, &rg, &gc, &pos, &cd_i, &l_i, &slots, &ni)?;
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
        launch!(self, &p.k.f["gdn_prep_n"], cfg, "gdn_prep"; &gc, &proj, &st_i, &a_off, &b_off, &dtp, &sap, &qk, &gbp, &nk_i, &nv_i, &eps, &ni)?;
        let cfg = LaunchConfig {
            grid_dim: (nv as u32, (c.gdn_state / 8) as u32, 1),
            block_dim: (128, 1, 1),
            shared_mem_bytes: 0,
        };
        launch!(self, &p.k.f["gdn_rec_n"], cfg, "gdn_rec"; &gp, &qk, &gbp)?;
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
        launch!(self, &p.k.f["gdn_norm_n"], cfg, "gdn_norm"; &go, &proj, &st_i, &z_off, &nw, &y, &nv_i, &eps)?;
        self.prep_plain(p, y, vd, n)?;
        self.gemm(p, wout, n, self.p(&p.obuf), e)?;
        Ok(())
    }

    /// Attention mixer over a chunk: GEMM qkv, rope + KV write, causal attention, o_proj.
    fn chunk_attn(&self, p: &Prefill, n: usize, l: &Layer, proj: u64, pos: u64) -> Result<()> {
        let c = &self.cfg;
        let e = self.cfg.n_embd;
        let eps = self.cfg.eps;
        let ni = n as i32;
        let Mixer::Attn {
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
        } = &l.mixer
        else {
            unreachable!()
        };
        let kv = self.kv_of(*src)?;
        let (kc, vc, cap) = (&kv.kc, &kv.vc, kv.cap);
        let (hd, _) = c.attn_dims(*swa);
        let (qd, kvd) = (c.n_head * hd, c.n_head_kv * hd);
        let qw = if c.gate_in_q { 2 * qd } else { qd };
        let own = wk.is_some();
        let stride = qw + if own { 2 * kvd } else { 0 } + if wg.is_some() { c.n_head } else { 0 };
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
        launch!(self, &p.k.f[if alt { "kv_rope_n2" } else { "kv_rope_n" }], cfg, "kv_rope"; &kvp)?;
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
        let gqa = c.n_head / c.n_head_kv.max(1);
        if 64 % gqa == 0 && !crate::settings::get().attn_scalar {
            let (zsplit, smem) = mma_attn(hd);
            let cfg = LaunchConfig {
                grid_dim: (
                    c.n_head_kv as u32,
                    (n as u32).div_ceil((64 / gqa) as u32),
                    zsplit,
                ),
                block_dim: (128, 1, 1),
                shared_mem_bytes: smem,
            };
            launch!(self, &p.k.f[if alt { "attn_m2" } else { "attn_m" }], cfg, "attn"; &an)?;
        } else {
            let cfg = LaunchConfig {
                grid_dim: (c.n_head_kv as u32, (n as u32).div_ceil(TQ), 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: p.k.attn_smem,
            };
            launch!(self, &p.k.f[if alt { "attn_n2" } else { "attn_n" }], cfg, "attn"; &an)?;
        }
        self.prep_plain(p, self.p(&p.y32), qd, n)?;
        self.gemm(p, wo, n, self.p(&p.obuf), e)?;
        Ok(())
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
        let fresh = self.pf.borrow().is_none();
        let free0 = self.ctx.mem_get_info().map(|m| m.0).unwrap_or(0);
        let p = self.prefill_ctx()?;
        self.ensure_swa(p.np, pos0)?;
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
            if fresh && i == 0 && crate::settings::get().verbose {
                self.stream.synchronize()?;
                let free1 = self.ctx.mem_get_info().map(|m| m.0).unwrap_or(0);
                let bufs = p.bytes();
                eprintln!(
                    "prefill VRAM: {} MiB total = buffers {} MiB + cuBLAS/runtime {} MiB",
                    free0.saturating_sub(free1) >> 20,
                    bufs >> 20,
                    free0.saturating_sub(free1).saturating_sub(bufs) >> 20
                );
            }
            i += n;
        }
        drop(p);
        // On a nearly full card, keeping the prefill buffers during decode lets WDDM page memory
        // out; rebuilding them for the next prompt costs an allocation.
        if self.ctx.mem_get_info().map(|m| m.0).unwrap_or(0) < PF_RELEASE_BELOW {
            *self.pf.borrow_mut() = None;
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
    /// Enables or disables GEMM prefill at runtime (graphs are used when disabled).
    pub fn set_gemm(&self, on: bool) {
        self.gemm.set(on);
    }

    pub fn gemm_viable(&self) -> bool {
        if !self.gemm.get() {
            return false;
        }
        if crate::settings::get().force_gemm {
            return true;
        }
        if self.pf.borrow().is_some() {
            return true;
        }
        let (per_tok, wmax) = self.prefill_need();
        let need = 2 * wmax.min(SCRATCH_MAX) + 64 * per_tok + GEMM_RESERVE;
        let free = self.ctx.mem_get_info().map(|m| m.0).unwrap_or(0);
        if crate::settings::get().verbose {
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

/// Tensor-core prefill attention launch shape for head dim `hd`: (output-dim splits, dynamic
/// smem bytes). Mirrors MmaCfg in prefill.cu (64 query rows per block).
fn mma_attn(hd: usize) -> (u32, u32) {
    let od = hd.min(256);
    let kc = if hd > 256 { 16 } else { 32 };
    let smem = (64 * (hd + 8) + kc * (hd + 8) + kc * (od + 8)) * 2;
    ((hd / od) as u32, smem as u32)
}

fn prev_pow2(n: usize) -> usize {
    1 << (usize::BITS - 1 - n.leading_zeros())
}
