use super::*;

/// Uploads GGUF tensors to the GPU and tallies the VRAM they take.
pub(super) struct Uploader<'a> {
    pub g: &'a Gguf,
    pub stream: &'a Arc<CudaStream>,
    pub vram: usize,
}

impl Uploader<'_> {
    pub fn f32(&mut self, ti: &TensorInfo) -> Result<CudaSlice<f32>> {
        let v = vec_f32(self.g, ti);
        self.vram += v.len() * 4;
        Ok(self.stream.clone_htod(&v)?)
    }

    fn bytes(&mut self, b: &[u8]) -> Result<CudaSlice<u8>> {
        self.vram += b.len();
        Ok(self.stream.clone_htod(b)?)
    }

    pub fn mat(&mut self, ti: &TensorInfo) -> Result<DMat> {
        let (k, rows) = (ti.dims[0], ti.dims.get(1).copied().unwrap_or(1));
        let base = Mat {
            rows: rows as i32,
            k: k as i32,
            ..Default::default()
        };
        let one = |b: CudaSlice<u8>, dtype, st: &CudaStream| DMat {
            mat: Mat {
                q: ptr(&b, st),
                dtype,
                ..base
            },
            _bufs: vec![b],
        };
        Ok(match ti.dtype {
            DType::Q4K => one(self.bytes(self.g.data(ti))?, DT_Q4K, self.stream),
            DType::Q5K => one(self.bytes(self.g.data(ti))?, DT_Q5K, self.stream),
            DType::Q6K => self.q6k(self.g.data(ti), base)?,
            _ => {
                // f32 / bf16 matrices are stored as f16: half the bytes, and the matvec reads 16B vectors
                let bytes: Vec<u8> = vec_f32(self.g, ti)
                    .iter()
                    .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
                    .collect();
                one(self.bytes(&bytes)?, DT_F16, self.stream)
            }
        })
    }

    /// Q6_K split into (q, sc, d) planes, repacked in slices: whole planes built on the host
    /// doubled peak RAM for big tensors (Qwen3.5's 521 MB embedding -> ~1 GB).
    fn q6k(&mut self, data: &[u8], base: Mat) -> Result<DMat> {
        let st = self.stream;
        let n = data.len() / 210;
        let (bq, bs, bd) = (
            st.alloc_zeros::<u8>(n * 192)?,
            st.alloc_zeros::<u8>(n * 16)?,
            st.alloc_zeros::<u8>(n * 2)?,
        );
        self.vram += n * 210;
        const SLICE: usize = 300_000; // blocks per slice, ~63 MB
        let (mut q, mut sc, mut d) = (vec![], vec![], vec![]);
        for (si, part) in data.as_chunks::<210>().0.chunks(SLICE).enumerate() {
            q.clear();
            sc.clear();
            d.clear();
            for blk in part {
                q.extend_from_slice(&blk[..192]);
                sc.extend_from_slice(&blk[192..208]);
                d.extend_from_slice(&blk[208..210]);
            }
            let b0 = si * SLICE;
            // pageable source: the copy is staged before returning, so the buffers can be reused
            unsafe {
                use cudarc::driver::result::memcpy_htod_async;
                let s = st.cu_stream();
                memcpy_htod_async(ptr(&bq, st) + (b0 * 192) as u64, &q, s)?;
                memcpy_htod_async(ptr(&bs, st) + (b0 * 16) as u64, &sc, s)?;
                memcpy_htod_async(ptr(&bd, st) + (b0 * 2) as u64, &d, s)?;
            }
            trim_working_set();
        }
        let mat = Mat {
            q: ptr(&bq, st),
            sc: ptr(&bs, st),
            d: ptr(&bd, st),
            dtype: DT_Q6K,
            ..base
        };
        Ok(DMat {
            mat,
            _bufs: vec![bq, bs, bd],
        })
    }

    pub fn layer(&mut self, cfg: &Config, il: usize, max_ctx: usize) -> Result<Layer> {
        let g = self.g;
        let w = |n: &str| t(g, il, n);
        let mixer = match cfg.kinds[il] {
            LayerKind::Gdn => self.gdn(cfg, il)?,
            LayerKind::Conv => self.conv(cfg, il)?,
            LayerKind::Attn { swa } => self.attn(cfg, il, swa, max_ctx)?,
        };
        let sandwich = |u: &mut Self, n: &str| -> Result<_> {
            Ok(if cfg.sandwich {
                Some(u.f32(w(n)?)?)
            } else {
                None
            })
        };
        let layer = Layer {
            attn_norm: self.f32(w("attn_norm")?)?,
            post_attn_norm: self.f32(w("post_attention_norm")?)?,
            ffn_norm: sandwich(self, "ffn_norm")?,
            post_ffn_norm: sandwich(self, "post_ffw_norm")?,
            gate: self.mat(w("ffn_gate")?)?,
            up: self.mat(w("ffn_up")?)?,
            down: self.mat(w("ffn_down")?)?,
            mixer,
            ple: if cfg.n_pl > 0 {
                Some((
                    self.mat(w("inp_gate")?)?,
                    self.mat(w("proj")?)?,
                    self.f32(w("post_norm")?)?,
                ))
            } else {
                None
            },
            out_scale: w("layer_output_scale")
                .map(|t| vec_f32(g, t)[0])
                .unwrap_or(0.0),
        };
        trim_working_set();
        Ok(layer)
    }

    fn gdn(&mut self, cfg: &Config, il: usize) -> Result<Mixer> {
        let (g, st) = (self.g, self.stream);
        let w = |n: &str| t(g, il, n);
        let (cd, sd) = (cfg.gdn_conv_dim(), cfg.gdn_state);
        let state = cfg.gdn_vheads * sd * sd;
        self.vram += (CONV_SLOTS as usize * cd + state) * 4;
        Ok(Mixer::Gdn {
            wqkv: self.mat(w("attn_qkv")?)?,
            wz: self.mat(w("attn_gate")?)?,
            walpha: self.mat(w("ssm_alpha")?)?,
            wbeta: self.mat(w("ssm_beta")?)?,
            wout: self.mat(w("ssm_out")?)?,
            conv_w: self.f32(w("ssm_conv1d")?)?,
            ring: st.alloc_zeros::<f32>(CONV_SLOTS as usize * cd)?,
            dt: self.f32(t_raw(g, il, "ssm_dt.bias")?)?,
            ssm_a: self.f32(t_raw(g, il, "ssm_a")?)?,
            norm: self.f32(w("ssm_norm")?)?,
            state: st.alloc_zeros::<f32>(state)?,
            log_k: st.alloc_zeros::<f32>(2 * NT_MAX * cfg.gdn_kheads * sd)?,
            log_d: st.alloc_zeros::<f32>(2 * NT_MAX * cfg.gdn_vheads * sd)?,
            log_g: st.alloc_zeros::<f32>(2 * NT_MAX * cfg.gdn_vheads)?,
        })
    }

    fn conv(&mut self, cfg: &Config, il: usize) -> Result<Mixer> {
        let g = self.g;
        let w = |n: &str| t(g, il, n);
        let ring = CONV_SLOTS as usize * cfg.n_embd;
        self.vram += ring * 4;
        Ok(Mixer::Conv {
            in_proj: self.mat(w("shortconv.in_proj")?)?,
            out_proj: self.mat(w("shortconv.out_proj")?)?,
            w: self.f32(w("shortconv.conv")?)?,
            ring: self.stream.alloc_zeros::<f32>(ring)?,
        })
    }

    fn attn(&mut self, cfg: &Config, il: usize, swa: bool, max_ctx: usize) -> Result<Mixer> {
        let g = self.g;
        let w = |n: &str| t(g, il, n);
        // sliding-window layers keep a ring of window + slack slots, not the full context
        let cap = if swa {
            (cfg.n_swa + 64).min(max_ctx)
        } else {
            KV_INIT.min(max_ctx)
        };
        let (hd, _) = cfg.attn_dims(swa);
        let kvd = cfg.n_head_kv * hd;
        let src = cfg.kv_src(il);
        // layers sharing another layer's KV (Gemma 4) have no K/V projections of their own
        let own = src == il;
        let own_mat = |u: &mut Self, n: &str| -> Result<_> {
            Ok(if own { Some(u.mat(w(n)?)?) } else { None })
        };
        let wk = own_mat(self, "attn_k")?;
        let wv = own_mat(self, "attn_v")?;
        let kv = if own {
            let n = kvd * cap;
            Some(RefCell::new(Kv {
                kc: self.stream.alloc_zeros::<u16>(n)?,
                vc: self.stream.alloc_zeros::<u16>(n)?,
                cap: cap as i32,
                kvd,
            }))
        } else {
            None
        };
        Ok(Mixer::Attn {
            wq: self.mat(w("attn_q")?)?,
            wk,
            wv,
            wg: match w("attn_gate") {
                Ok(t) if !cfg.gate_in_q => Some(self.mat(t)?),
                _ => None,
            },
            wo: self.mat(w("attn_output")?)?,
            qn: self.f32(w("attn_q_norm")?)?,
            kn: if own {
                Some(self.f32(w("attn_k_norm")?)?)
            } else {
                None
            },
            kv,
            src,
            swa,
        })
    }
}

/// CUDA's default spin-waits on syncs, pinning a CPU core through decode; blocking sync costs
/// microseconds per token. Must run before the primary context is created.
pub(super) fn use_blocking_sync() {
    unsafe {
        use cudarc::driver::sys;
        let mut dev = 0;
        if sys::cuInit(0) == sys::CUresult::CUDA_SUCCESS
            && sys::cuDeviceGet(&mut dev, 0) == sys::CUresult::CUDA_SUCCESS
        {
            let _ = sys::cuDevicePrimaryCtxSetFlags_v2(
                dev,
                sys::CUctx_flags::CU_CTX_SCHED_BLOCKING_SYNC as u32,
            );
        }
    }
}

/// Drops already-uploaded weight pages from the process working set. The GGUF is memory-mapped, so
/// uploading touched every page and peak RAM reached the file size (3.3 GB for Qwen3.5); trimming
/// per layer keeps it near one layer. The pages stay in the OS file cache.
pub(super) fn trim_working_set() {
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetProcessWorkingSetSize};
        SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX);
    }
}
