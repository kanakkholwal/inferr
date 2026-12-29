use super::*;

impl CudaModel {
    pub fn load(g: &Gguf, max_ctx: usize) -> Result<Self> {
        let cfg = Config::from_gguf(g)?;
        // Decision (code): keep CUDA lazy module loading. EAGER made first launches fast but loads every
        // cuBLAS kernel into VRAM (~+200 MB); callers warm up instead (Engine::warm_up, gen).
        if !crate::settings::get().spin {
            // CUDA's default spin-waits on syncs, pinning a CPU core through decode; blocking sync
            // costs microseconds per token. Must be set before the primary context is created.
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
        let ctx = CudaContext::new(0)?;
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let nsm =
            ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;
        let (maj, min) = ctx.compute_capability()?;
        let arch: &'static str = Box::leak(format!("sm_{maj}{min}").into_boxed_str());

        let mut vram = 0usize;
        let up_mat = |ti: &TensorInfo, vram: &mut usize| -> Result<DMat> {
            let data = g.data(ti);
            let (k, rows) = (ti.dims[0], ti.dims.get(1).copied().unwrap_or(1));
            let mut up = |b: &[u8]| -> Result<CudaSlice<u8>> {
                *vram += b.len();
                Ok(stream.clone_htod(b)?)
            };
            let base = Mat {
                rows: rows as i32,
                k: k as i32,
                ..Default::default()
            };
            Ok(match ti.dtype {
                DType::Q4K | DType::Q5K => {
                    let b = up(data)?;
                    let dtype = if ti.dtype == DType::Q4K {
                        DT_Q4K
                    } else {
                        DT_Q5K
                    };
                    DMat {
                        mat: Mat {
                            q: ptr(&b, &stream),
                            dtype,
                            ..base
                        },
                        _bufs: vec![b],
                    }
                }
                DType::Q6K => {
                    // Repacked into (q, sc, d) planes in slices: building whole planes on the host
                    // doubled peak RAM for big tensors (Qwen3.5's 521 MB embedding -> ~1 GB).
                    let n = data.len() / 210;
                    let (bq, bs, bd) = (
                        stream.alloc_zeros::<u8>(n * 192)?,
                        stream.alloc_zeros::<u8>(n * 16)?,
                        stream.alloc_zeros::<u8>(n * 2)?,
                    );
                    *vram += n * 210;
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
                            memcpy_htod_async(
                                ptr(&bq, &stream) + (b0 * 192) as u64,
                                &q,
                                stream.cu_stream(),
                            )?;
                            memcpy_htod_async(
                                ptr(&bs, &stream) + (b0 * 16) as u64,
                                &sc,
                                stream.cu_stream(),
                            )?;
                            memcpy_htod_async(
                                ptr(&bd, &stream) + (b0 * 2) as u64,
                                &d,
                                stream.cu_stream(),
                            )?;
                        }
                        trim_working_set();
                    }
                    let mat = Mat {
                        q: ptr(&bq, &stream),
                        sc: ptr(&bs, &stream),
                        d: ptr(&bd, &stream),
                        dtype: DT_Q6K,
                        ..base
                    };
                    DMat {
                        mat,
                        _bufs: vec![bq, bs, bd],
                    }
                }
                _ => {
                    // f32 / bf16 matrices are stored as f16: half the bytes, and the matvec reads 16B vectors
                    let bytes: Vec<u8> = vec_f32(g, ti)
                        .iter()
                        .flat_map(|f| half::f16::from_f32(*f).to_le_bytes())
                        .collect();
                    let b = up(&bytes)?;
                    DMat {
                        mat: Mat {
                            q: ptr(&b, &stream),
                            dtype: DT_F16,
                            ..base
                        },
                        _bufs: vec![b],
                    }
                }
            })
        };
        let up_f32 = |ti: &TensorInfo, vram: &mut usize| -> Result<CudaSlice<f32>> {
            let v = vec_f32(g, ti);
            *vram += v.len() * 4;
            Ok(stream.clone_htod(&v)?)
        };
        let e = cfg.n_embd;
        let mut layers = Vec::new();
        for il in 0..cfg.n_layer {
            let w = |n: &str| t(g, il, n);
            let mixer = match cfg.kinds[il] {
                LayerKind::Gdn => {
                    let (cd, sd) = (cfg.gdn_conv_dim(), cfg.gdn_state);
                    let st = cfg.gdn_vheads * sd * sd;
                    vram += (CONV_SLOTS as usize * cd + st) * 4;
                    Mixer::Gdn {
                        wqkv: up_mat(w("attn_qkv")?, &mut vram)?,
                        wz: up_mat(w("attn_gate")?, &mut vram)?,
                        walpha: up_mat(w("ssm_alpha")?, &mut vram)?,
                        wbeta: up_mat(w("ssm_beta")?, &mut vram)?,
                        wout: up_mat(w("ssm_out")?, &mut vram)?,
                        conv_w: up_f32(w("ssm_conv1d")?, &mut vram)?,
                        ring: stream.alloc_zeros::<f32>(CONV_SLOTS as usize * cd)?,
                        dt: up_f32(t_raw(g, il, "ssm_dt.bias")?, &mut vram)?,
                        ssm_a: up_f32(t_raw(g, il, "ssm_a")?, &mut vram)?,
                        norm: up_f32(w("ssm_norm")?, &mut vram)?,
                        state: stream.alloc_zeros::<f32>(st)?,
                        log_k: stream.alloc_zeros::<f32>(2 * NT_MAX * cfg.gdn_kheads * sd)?,
                        log_d: stream.alloc_zeros::<f32>(2 * NT_MAX * cfg.gdn_vheads * sd)?,
                        log_g: stream.alloc_zeros::<f32>(2 * NT_MAX * cfg.gdn_vheads)?,
                    }
                }
                LayerKind::Conv => {
                    vram += CONV_SLOTS as usize * e * 4;
                    Mixer::Conv {
                        in_proj: up_mat(w("shortconv.in_proj")?, &mut vram)?,
                        out_proj: up_mat(w("shortconv.out_proj")?, &mut vram)?,
                        w: up_f32(w("shortconv.conv")?, &mut vram)?,
                        ring: stream.alloc_zeros::<f32>(CONV_SLOTS as usize * e)?,
                    }
                }
                LayerKind::Attn { swa } => {
                    // sliding-window layers keep a ring of window + slack slots, not the full context
                    let cap = if swa {
                        (cfg.n_swa + 64).min(max_ctx)
                    } else {
                        KV_INIT.min(max_ctx)
                    };
                    let (hd, _) = cfg.attn_dims(swa);
                    let kvd = cfg.n_head_kv * hd;
                    let n = kvd * cap;
                    let src = cfg.kv_src(il);
                    let own = src == il;
                    Mixer::Attn {
                        wq: up_mat(w("attn_q")?, &mut vram)?,
                        wk: if own {
                            Some(up_mat(w("attn_k")?, &mut vram)?)
                        } else {
                            None
                        },
                        wv: if own {
                            Some(up_mat(w("attn_v")?, &mut vram)?)
                        } else {
                            None
                        },
                        wg: match w("attn_gate") {
                            Ok(t) if !cfg.gate_in_q => Some(up_mat(t, &mut vram)?),
                            _ => None,
                        },
                        wo: up_mat(w("attn_output")?, &mut vram)?,
                        qn: up_f32(w("attn_q_norm")?, &mut vram)?,
                        kn: if own {
                            Some(up_f32(w("attn_k_norm")?, &mut vram)?)
                        } else {
                            None
                        },
                        kv: if own {
                            Some(RefCell::new(Kv {
                                kc: stream.alloc_zeros::<u16>(n)?,
                                vc: stream.alloc_zeros::<u16>(n)?,
                                cap: cap as i32,
                                kvd,
                            }))
                        } else {
                            None
                        },
                        src,
                        swa,
                    }
                }
            };
            layers.push(Layer {
                attn_norm: up_f32(w("attn_norm")?, &mut vram)?,
                post_attn_norm: up_f32(w("post_attention_norm")?, &mut vram)?,
                ffn_norm: if cfg.sandwich {
                    Some(up_f32(w("ffn_norm")?, &mut vram)?)
                } else {
                    None
                },
                post_ffn_norm: if cfg.sandwich {
                    Some(up_f32(w("post_ffw_norm")?, &mut vram)?)
                } else {
                    None
                },
                gate: up_mat(w("ffn_gate")?, &mut vram)?,
                up: up_mat(w("ffn_up")?, &mut vram)?,
                down: up_mat(w("ffn_down")?, &mut vram)?,
                mixer,
                ple: if cfg.n_pl > 0 {
                    Some((
                        up_mat(w("inp_gate")?, &mut vram)?,
                        up_mat(w("proj")?, &mut vram)?,
                        up_f32(w("post_norm")?, &mut vram)?,
                    ))
                } else {
                    None
                },
                out_scale: w("layer_output_scale")
                    .map(|t| vec_f32(g, t)[0])
                    .unwrap_or(0.0),
            });
            trim_working_set();
        }
        let emb = up_mat(g.tensor("token_embd.weight")?, &mut vram)?;
        let out_norm = up_f32(g.tensor("output_norm.weight")?, &mut vram)?;
        let head = match g.tensor("output.weight") {
            Ok(ti) => Some(up_mat(ti, &mut vram)?),
            Err(_) => None,
        };
        let hd = cfg.head_dim;
        let factors = g.tensor("rope_freqs.weight").ok().map(|t| vec_f32(g, t));
        let inv = |base: f32, nr: usize, fac: Option<&[f32]>| -> Vec<f32> {
            (0..nr / 2)
                .map(|i| base.powf(-2.0 * i as f32 / nr as f32) / fac.map_or(1.0, |f| f[i]))
                .collect()
        };
        let (_, nr_swa) = cfg.attn_dims(true);
        // Gemma 4 per-layer embedding table stays in the file mapping; rows are uploaded per step
        let npl = cfg.n_pl;
        let (pl_proj, pl_norm, ple_map) = if npl > 0 {
            let tab = g.tensor("per_layer_token_embd.weight")?;
            let map = unsafe { memmap2::Mmap::map(&std::fs::File::open(&g.path)?)? };
            let rb = tab.dtype.row_bytes(npl * cfg.n_layer);
            (
                Some(up_mat(g.tensor("per_layer_model_proj.weight")?, &mut vram)?),
                Some(up_f32(g.tensor("per_layer_proj_norm.weight")?, &mut vram)?),
                Some((map, g.data_start + tab.offset, rb)),
            )
        } else {
            (None, None, None)
        };
        let ple_rb = ple_map.as_ref().map_or(0, |m| m.2);
        let nt = NT_MAX;
        let attn_w = if cfg.gate_in_q {
            2 * cfg.q_dim() + 2 * cfg.kv_dim()
        } else {
            cfg.q_dim() + 2 * cfg.kv_dim() + cfg.n_head
        };
        let gdn_w = cfg.gdn_conv_dim() + cfg.gdn_v_dim() + 2 * cfg.gdn_vheads;
        let proj_w = attn_w.max(3 * e).max(gdn_w);
        let kmax = cfg.n_ff.max(e).max(cfg.q_dim()).max(cfg.gdn_v_dim());
        let z = |n: usize| stream.alloc_zeros::<f32>(n);
        let m = CudaModel {
            inv_freq_full: stream.clone_htod(&inv(cfg.rope_base, cfg.n_rot, factors.as_deref()))?,
            inv_freq_swa: stream.clone_htod(&inv(cfg.rope_base_swa, nr_swa, None))?,
            pl_proj,
            pl_norm,
            ple_raw: stream.alloc_zeros::<u8>((nt * ple_rb).max(1))?,
            ple_map,
            inp_pl: z((nt * cfg.n_layer * npl).max(1))?,
            pl_projbuf: z((nt * cfg.n_layer * npl).max(1))?,
            pebuf: z((nt * npl).max(1))?,
            pe2buf: z(nt * e)?,
            x: [z(nt * e)?, z(nt * e)?],
            fbuf: z(nt * e)?,
            obuf: z(nt * e)?,
            proj: z(nt * proj_w)?,
            ybuf: z(nt * cfg.q_dim().max(e).max(cfg.gdn_v_dim()))?,
            gconv: z(nt * cfg.gdn_conv_dim().max(1))?,
            gout: z(nt * cfg.gdn_v_dim().max(1))?,
            act: z(nt * cfg.n_ff)?,
            part: z(nt * cfg.n_head * NSPLIT as usize * (hd + 2))?,
            counter: stream.alloc_zeros::<i32>(nt * cfg.n_head_kv.max(1))?,
            logits: z(nt * cfg.n_vocab)?,
            ctl: stream.alloc_zeros::<i32>(CTL_LEN)?,
            ctl_host: RefCell::new(unsafe { ctx.alloc_pinned::<i32>(CTL_LEN)? }),
            hist: stream.alloc_zeros::<i32>(max_ctx + 8)?,
            phase: stream.alloc_zeros::<i32>(1)?,
            xq_g: stream.alloc_zeros::<u8>(nt.div_ceil(8) * 8 * kmax)?,
            xd_g: z(nt * kmax / 32)?,
            xs_g: z(nt * kmax / 32)?,
            desc_dev: stream.alloc_zeros::<Seg>(4 * 1024)?,
            kernels: RefCell::new(HashMap::new()),
            graphs: RefCell::new(HashMap::new()),
            layers,
            emb,
            head,
            out_norm,
            max_ctx,
            nsm,
            arch,
            vram_bytes: vram,
            prof: RefCell::new(None),
            desc_host: RefCell::new(vec![]),
            dry: Cell::new(false),
            gemm: Cell::new(!crate::settings::get().no_gemm),
            np: Cell::new(0),
            pf: RefCell::new(None),
            pfk: RefCell::new(None),
            cfg,
            ctx,
            stream,
        };
        m.stream.synchronize()?;
        trim_working_set();
        m.plan_prefill()?;
        m.kernels(1)?;
        Ok(m)
    }
}

/// Drops already-uploaded weight pages from the process working set. The GGUF is memory-mapped, so
/// uploading touched every page and peak RAM reached the file size (3.3 GB for Qwen3.5); trimming
/// per layer keeps it near one layer. The pages stay in the OS file cache.
fn trim_working_set() {
    #[cfg(windows)]
    unsafe {
        use windows_sys::Win32::System::Threading::{GetCurrentProcess, SetProcessWorkingSetSize};
        SetProcessWorkingSetSize(GetCurrentProcess(), usize::MAX, usize::MAX);
    }
}
