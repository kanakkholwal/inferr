use super::*;

impl CudaModel {
    pub fn load(g: &Gguf, max_ctx: usize) -> Result<Self> {
        let cfg = Config::from_gguf(g)?;
        anyhow::ensure!(
            cfg.conv_l.max(cfg.gdn_conv) <= 8,
            "conv kernel of {} taps; the prefill conv holds at most 8",
            cfg.conv_l.max(cfg.gdn_conv)
        );
        // Decision (code): keep CUDA lazy module loading. EAGER made first launches fast but loads every
        // cuBLAS kernel into VRAM (~+200 MB); callers warm up instead (Engine::warm_up, gen).
        if !crate::settings::get().spin {
            weights::use_blocking_sync();
        }
        let ctx = CudaContext::new(0)?;
        unsafe { ctx.disable_event_tracking() };
        let stream = ctx.new_stream()?;
        let nsm =
            ctx.attribute(CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT)? as u32;
        let (maj, min) = ctx.compute_capability()?;
        let arch: &'static str = Box::leak(format!("sm_{maj}{min}").into_boxed_str());

        let mut up = weights::Uploader {
            g,
            stream: &stream,
            vram: 0,
        };
        let layers = (0..cfg.n_layer)
            .map(|il| up.layer(&cfg, il, max_ctx))
            .collect::<Result<Vec<_>>>()?;
        let emb = up.mat(g.tensor("token_embd.weight")?)?;
        let out_norm = up.f32(g.tensor("output_norm.weight")?)?;
        let head = match g.tensor("output.weight") {
            Ok(ti) => Some(up.mat(ti)?),
            Err(_) => None,
        };
        let e = cfg.n_embd;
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
                Some(up.mat(g.tensor("per_layer_model_proj.weight")?)?),
                Some(up.f32(g.tensor("per_layer_proj_norm.weight")?)?),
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
            qtc: z(nt * cfg.q_dim())?,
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
            vram_bytes: up.vram,
            prof: RefCell::new(None),
            desc_host: RefCell::new(vec![]),
            dry: Cell::new(false),
            gemm: Cell::new(!crate::settings::get().no_gemm),
            np: Cell::new(0),
            w4: Cell::new(false),
            w4_run: Cell::new(false),
            pf: RefCell::new(None),
            pfk: RefCell::new(None),
            cfg,
            ctx,
            stream,
        };
        m.stream.synchronize()?;
        weights::trim_working_set();
        m.plan_prefill()?;
        m.kernels(1)?;
        Ok(m)
    }
}
