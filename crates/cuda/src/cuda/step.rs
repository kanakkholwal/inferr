use super::*;

impl CudaModel {
    /// KV cache owned by attention layer `il` (the source of KV-shared layers).
    pub(super) fn kv_of(&self, il: usize) -> Result<std::cell::Ref<'_, Kv>> {
        match &self.layers[il].mixer {
            Mixer::Attn { kv: Some(k), .. } => Ok(k.borrow()),
            _ => bail!("layer {il} owns no KV cache"),
        }
    }

    pub(super) fn p<T>(&self, s: &CudaSlice<T>) -> u64 {
        ptr(s, &self.stream)
    }

    pub(super) fn seg(&self, m: &DMat, out: u64, stride: usize) -> Seg {
        Seg {
            m: m.mat,
            out,
            out_stride: stride as i32,
        }
    }

    pub(super) fn mark(&self, label: &'static str) -> Result<()> {
        if let Some(v) = self.prof.borrow_mut().as_mut() {
            let ev = self
                .ctx
                .new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            ev.record(&self.stream)?;
            v.push((label, ev));
        }
        Ok(())
    }

    /// Slot of `segs` in the device descriptor table; new entries are uploaded in stream order.
    pub(super) fn desc_slot(&self, segs: &[Seg]) -> Result<usize> {
        let mut key = [Seg::default(); 4];
        key[..segs.len()].copy_from_slice(segs);
        let mut d = self.desc_host.borrow_mut();
        if let Some(i) = d.chunks(4).position(|c| c == key) {
            return Ok(i * 4);
        }
        let i = d.len();
        if i + 4 > self.desc_dev.len() {
            bail!("descriptor table full");
        }
        d.extend_from_slice(&key);
        if !self.dry.get() {
            let host = d.clone();
            drop(d);
            self.upload_desc(&host)?;
        }
        Ok(i)
    }

    pub(super) fn upload_desc(&self, host: &[Seg]) -> Result<()> {
        // pageable source: the driver stages it before returning, and we sync anyway
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                self.p(&self.desc_dev),
                host,
                self.stream.cu_stream(),
            )?
        };
        self.stream.synchronize()?;
        Ok(())
    }

    /// Launches `f` with one param struct, or records it as a megakernel op while building a program.
    pub(super) fn op<T: DeviceRepr + Copy>(
        &self,
        f: &CudaFunction,
        cfg: LaunchConfig,
        label: &'static str,
        ty: i32,
        nvb: i32,
        p: T,
    ) -> Result<()> {
        if let Some(r) = self.rec.borrow_mut().as_mut() {
            r.push(Op {
                ty,
                k: 0,
                nseg: 0,
                gateup: 0,
                segs: 0,
                nvb,
                pad: 0,
                blob: blob(&p),
            });
            return Ok(());
        }
        launch!(self, f, cfg, label; &p)
    }

    pub(super) fn matvec(
        &self,
        kn: &Kernels,
        pro: Pro,
        segs: &[Seg],
        k: usize,
        gateup: bool,
        label: &'static str,
    ) -> Result<()> {
        let rows: i32 = if gateup {
            segs[0].m.rows
        } else {
            segs.iter().map(|s| s.m.rows).sum()
        };
        let f16 = segs.iter().any(|s| s.m.dtype == DT_F16);
        if kn.nt >= mma_min() && kn.mmv.contains_key(&k) && !(f16 && kn.matvec.contains_key(&k)) {
            let (xq, xd, xs) = (self.p(&self.xq_g), self.p(&self.xd_g), self.p(&self.xs_g));
            let cfg = LaunchConfig {
                grid_dim: (kn.nt as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            launch!(self, &kn.prep[&k], cfg, "prep"; &pro, &xq, &xd, &xs)?;
            let (f, occ) = &kn.mmv[&k];
            let grid = (rows as u32 / 16).min(self.nsm * occ);
            let slot = self.desc_slot(segs)?;
            let sp = self.p(&self.desc_dev) + (slot * std::mem::size_of::<Seg>()) as u64;
            let (nseg, gu) = (
                segs.len() as i32,
                if gateup {
                    if self.cfg.gelu { 2 } else { 1 }
                } else {
                    0
                },
            );
            let cfg = LaunchConfig {
                grid_dim: (grid, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: Self::mmv_smem(kn.nt, k) as u32,
            };
            return launch!(self, f, cfg, label; &xq, &xd, &xs, &sp, &nseg, &gu);
        }
        let smem = Self::mv_smem(kn.nt, k) as u32;
        let full = f16 || pro.mul != 0 || (pro.mode == 1 && pro.nw == 0);
        let gelu = gateup && self.cfg.gelu;
        let scale = pro.scale != 0.0;
        let variant = if full || (gelu && scale) {
            Some('x')
        } else if gelu {
            Some('g')
        } else if scale {
            Some('s')
        } else {
            None
        };
        let (f, occ) = if let Some(v) = variant {
            let (f, o) = kn
                .matvecv
                .get(&(v, k))
                .with_context(|| format!("no matvec{v} for K={k}"))?;
            (f, *o)
        } else {
            (
                kn.matvec
                    .get(&k)
                    .with_context(|| format!("no matvec for K={k}"))?,
                kn.occ[&k],
            )
        };
        let grid = (rows as u32).div_ceil(8).min(self.nsm * occ);
        let slot = self.desc_slot(segs)?;
        let sp = self.p(&self.desc_dev) + (slot * std::mem::size_of::<Seg>()) as u64;
        let (nseg, gu) = (
            segs.len() as i32,
            if gateup {
                if self.cfg.gelu { 2 } else { 1 }
            } else {
                0
            },
        );
        if let Some(r) = self.rec.borrow_mut().as_mut() {
            r.push(Op {
                ty: OP_MATVEC,
                k: k as i32,
                nseg,
                gateup: gu,
                segs: sp,
                nvb: 0,
                pad: 0,
                blob: blob(&pro),
            });
            return Ok(());
        }
        let cfg = LaunchConfig {
            grid_dim: (grid, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: smem,
        };
        launch!(self, f, cfg, label; &pro, &sp, &nseg, &gu)
    }

    /// Enqueue one forward step over `kind.nt` tokens starting at device `pos`.
    pub fn enqueue_step(&self, kind: StepKind) -> Result<()> {
        let kn = self.kernels(kind.nt)?;
        let nt = kind.nt;
        let c = &self.cfg;
        let e = c.n_embd;
        let eps = c.eps;
        let mut cur = 0usize;
        {
            let (tok, x) = (self.ctl_p(CTL_TOK), self.p(&self.x[cur]));
            let cfg = LaunchConfig {
                grid_dim: (nt as u32, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: 0,
            };
            self.op(
                &kn.embed,
                cfg,
                "embed",
                OP_EMBED,
                0,
                EmbedP {
                    m: self.emb.mat,
                    tok,
                    x,
                    scale: c.embed_scale,
                },
            )?;
        }
        let npl = c.n_pl;
        if let (Some(plp), Some(pln), Some(fk)) = (&self.pl_proj, &self.pl_norm, kn.ple.as_ref()) {
            // Gemma 4 per-layer inputs: projection of the scaled embedding + the uploaded table rows
            let pro = Pro {
                mode: 0,
                input: self.p(&self.x[cur]),
                ..Default::default()
            };
            self.matvec(
                &kn,
                pro,
                &[self.seg(plp, self.p(&self.pl_projbuf), c.n_layer * npl)],
                e,
                false,
                "ple_proj",
            )?;
            let pp = PleP {
                proj: self.p(&self.pl_projbuf),
                raw: self.p(&self.ple_raw),
                pnw: self.p(pln),
                out: self.p(&self.inp_pl),
                n_layer: c.n_layer as i32,
                npl: npl as i32,
                eps_e: eps * e as f32,
            };
            let cfg = LaunchConfig {
                grid_dim: (c.n_layer as u32, nt as u32, 1),
                block_dim: (npl as u32, 1, 1),
                shared_mem_bytes: 0,
            };
            launch!(self, fk, cfg, "ple_build"; &pp)?;
        }
        let proj = self.p(&self.proj);
        let pos = self.ctl_p(CTL_POS);
        let opt = |o: &Option<CudaSlice<f32>>| o.as_ref().map_or(0, |v| self.p(v));
        // residual update still pending from the previous layer: (branch output, its post-norm, scale)
        let pending = |il: usize| -> (u64, u64, f32) {
            if il == 0 {
                return (0, 0, 0.0);
            }
            let pl = &self.layers[il - 1];
            match &pl.ple {
                Some((_, _, post)) => (self.p(&self.pe2buf), self.p(post), pl.out_scale),
                None => (self.p(&self.fbuf), opt(&pl.post_ffn_norm), 0.0),
            }
        };
        for (il, l) in self.layers.iter().enumerate() {
            let (pf, ppw, psc) = pending(il);
            let pro = Pro {
                mode: 1,
                xres: self.p(&self.x[cur]),
                f: pf,
                pw: ppw,
                nw: self.p(&l.attn_norm),
                xout: self.p(&self.x[cur ^ 1]),
                eps,
                scale: psc,
                ..Default::default()
            };
            cur ^= 1;
            match &l.mixer {
                Mixer::Conv {
                    in_proj,
                    out_proj,
                    w,
                    ring,
                } => {
                    self.matvec(
                        &kn,
                        pro,
                        &[self.seg(in_proj, proj, 3 * e)],
                        e,
                        false,
                        "in_proj",
                    )?;
                    let (cw, rg, y) = (self.p(w), self.p(ring), self.p(&self.ybuf));
                    let (ei, li, slots) = (e as i32, c.conv_l as i32, CONV_SLOTS);
                    let cfg = LaunchConfig {
                        grid_dim: ((e as u32).div_ceil(256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let cp = ConvP {
                        bcx: proj,
                        w: cw,
                        ring: rg,
                        y,
                        pos,
                        e: ei,
                        l: li,
                        slots,
                    };
                    self.op(&kn.conv, cfg, "conv", OP_CONV, 0, cp)?;
                    let pro = Pro {
                        mode: 0,
                        input: y,
                        ..Default::default()
                    };
                    self.matvec(
                        &kn,
                        pro,
                        &[self.seg(out_proj, self.p(&self.obuf), e)],
                        e,
                        false,
                        "out_proj",
                    )?;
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
                    let segs = [
                        self.seg(wqkv, proj, stride),
                        self.seg(wz, proj + (cd * 4) as u64, stride),
                        self.seg(walpha, proj + ((cd + vd) * 4) as u64, stride),
                        self.seg(wbeta, proj + ((cd + vd + nv) * 4) as u64, stride),
                    ];
                    self.matvec(&kn, pro, &segs, e, false, "gdn_proj")?;
                    let (cw, rg, gc) = (self.p(conv_w), self.p(ring), self.p(&self.gconv));
                    let (st_i, cd_i, l_i, slots) =
                        (stride as i32, cd as i32, c.gdn_conv as i32, CONV_SLOTS);
                    let cfg = LaunchConfig {
                        grid_dim: ((cd as u32).div_ceil(256), 1, 1),
                        block_dim: (256, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let gcp = GConvP {
                        proj,
                        stride: st_i,
                        w: cw,
                        ring: rg,
                        y: gc,
                        pos,
                        c: cd_i,
                        l: l_i,
                        slots,
                    };
                    self.op(&kn.gdn_conv, cfg, "gdn_conv", OP_GCONV, 0, gcp)?;
                    let gp = GdnP {
                        conv: gc,
                        proj,
                        stride: stride as i32,
                        a_off: (cd + vd) as i32,
                        b_off: (cd + vd + nv) as i32,
                        dt: self.p(dt),
                        ssm_a: self.p(ssm_a),
                        state: self.p(state),
                        out: self.p(&self.gout),
                        log_k: self.p(log_k),
                        log_d: self.p(log_d),
                        log_g: self.p(log_g),
                        commit: self.ctl_p(CTL_COMMIT),
                        phase: self.p(&self.phase),
                        nk: c.gdn_kheads as i32,
                        nv: nv as i32,
                        eps,
                        ntmax: NT_MAX as i32,
                    };
                    let cfg = LaunchConfig {
                        grid_dim: (nv as u32, (c.gdn_state / 4) as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    // megakernel blocks have 8 warps = 8 columns, so 16 virtual blocks per head
                    self.op(
                        &kn.gdn_rec,
                        cfg,
                        "gdn_rec",
                        OP_GREC,
                        (nv * c.gdn_state / 8) as i32,
                        gp,
                    )?;
                    let (go, nw, y, z_off, nv_i) = (
                        self.p(&self.gout),
                        self.p(norm),
                        self.p(&self.ybuf),
                        cd as i32,
                        nv as i32,
                    );
                    let cfg = LaunchConfig {
                        grid_dim: (nv as u32, nt as u32, 1),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: 0,
                    };
                    let gn = GNormP {
                        o: go,
                        proj,
                        stride: st_i,
                        z_off,
                        w: nw,
                        y,
                        nv: nv_i,
                        eps,
                    };
                    self.op(&kn.gdn_norm, cfg, "gdn_norm", OP_GNORM, nv as i32, gn)?;
                    let pro = Pro {
                        mode: 0,
                        input: y,
                        ..Default::default()
                    };
                    self.matvec(
                        &kn,
                        pro,
                        &[self.seg(wout, self.p(&self.obuf), e)],
                        vd,
                        false,
                        "ssm_out",
                    )?;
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
                    let skv = self.kv_of(*src)?;
                    let (kc, vc, cap) = (&skv.kc, &skv.vc, skv.cap);
                    let (hd, _) = c.attn_dims(*swa);
                    let (qd, kvd) = (c.n_head * hd, c.n_head_kv * hd);
                    let qw = if c.gate_in_q { 2 * qd } else { qd };
                    let own = wk.is_some();
                    let stride = qw
                        + if own { 2 * kvd } else { 0 }
                        + if wg.is_some() { c.n_head } else { 0 };
                    let mut segs = vec![self.seg(wq, proj, stride)];
                    if let (Some(wk), Some(wv)) = (wk, wv) {
                        segs.push(self.seg(wk, proj + (qw * 4) as u64, stride));
                        segs.push(self.seg(wv, proj + ((qw + kvd) * 4) as u64, stride));
                    }
                    if let Some(wg) = wg {
                        segs.push(self.seg(wg, proj + ((qw + 2 * kvd) * 4) as u64, stride));
                    }
                    self.matvec(&kn, pro, &segs, e, false, "qkvg")?;
                    let a = AttnP {
                        qkv: proj,
                        stride: stride as i32,
                        q_hs: if c.gate_in_q {
                            2 * hd as i32
                        } else {
                            hd as i32
                        },
                        k_off: qw as i32,
                        v_off: (qw + kvd) as i32,
                        gate_off: (qw + 2 * kvd) as i32,
                        gate_elem: if c.gate_in_q {
                            1
                        } else if wg.is_some() {
                            0
                        } else {
                            -1
                        },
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
                        window: if *swa { c.n_swa as i32 } else { 0 },
                        pos,
                        eps,
                        part: self.p(&self.part),
                        counter: self.p(&self.counter),
                        out: self.p(&self.ybuf),
                        nsplit: NSPLIT,
                        nh: c.n_head as i32,
                        nkv: c.n_head_kv as i32,
                        scale: c.attn_scale,
                        v_norm: c.v_norm as i32,
                        kv_ro: (!own) as i32,
                    };
                    let f = if hd == c.head_dim {
                        &kn.attn
                    } else {
                        kn.attn2.as_ref().context("attn2 not compiled")?
                    };
                    let cfg = LaunchConfig {
                        grid_dim: (c.n_head_kv as u32, NSPLIT as u32, nt as u32),
                        block_dim: (128, 1, 1),
                        shared_mem_bytes: Self::attn_smem(c, nt, hd) as u32,
                    };
                    self.op(f, cfg, "attn", OP_ATTN, c.n_head_kv as i32 * NSPLIT, a)?;
                    let pro = Pro {
                        mode: 0,
                        input: self.p(&self.ybuf),
                        ..Default::default()
                    };
                    self.matvec(
                        &kn,
                        pro,
                        &[self.seg(wo, self.p(&self.obuf), e)],
                        qd,
                        false,
                        "o_proj",
                    )?;
                }
            }
            let (pw, nw) = match &l.ffn_norm {
                Some(fnorm) => (self.p(&l.post_attn_norm), self.p(fnorm)),
                None => (0, self.p(&l.post_attn_norm)),
            };
            let pro = Pro {
                mode: 1,
                xres: self.p(&self.x[cur]),
                f: self.p(&self.obuf),
                pw,
                nw,
                xout: self.p(&self.x[cur ^ 1]),
                eps,
                ..Default::default()
            };
            cur ^= 1;
            let act = self.p(&self.act);
            self.matvec(
                &kn,
                pro,
                &[self.seg(&l.gate, act, c.n_ff), self.seg(&l.up, act, c.n_ff)],
                e,
                true,
                "gate_up",
            )?;
            let pro = Pro {
                mode: 0,
                input: act,
                ..Default::default()
            };
            self.matvec(
                &kn,
                pro,
                &[self.seg(&l.down, self.p(&self.fbuf), e)],
                c.n_ff,
                false,
                "down",
            )?;
            if let Some((pg, pj, _)) = &l.ple {
                // x2 = x1 + norm(ffn); pe = gelu(gate . x2) * inp_pl[il]; pe2 = proj . pe (residual next prologue)
                let pro = Pro {
                    mode: 1,
                    xres: self.p(&self.x[cur]),
                    f: self.p(&self.fbuf),
                    pw: opt(&l.post_ffn_norm),
                    nw: 0,
                    xout: self.p(&self.x[cur ^ 1]),
                    eps,
                    mul: self.p(&self.inp_pl) + (il * npl * 4) as u64,
                    mul_stride: (c.n_layer * npl) as i32,
                    ..Default::default()
                };
                cur ^= 1;
                self.matvec(
                    &kn,
                    pro,
                    &[self.seg(pg, self.p(&self.pebuf), npl)],
                    e,
                    false,
                    "ple_gate",
                )?;
                let pro = Pro {
                    mode: 0,
                    input: self.p(&self.pebuf),
                    ..Default::default()
                };
                self.matvec(
                    &kn,
                    pro,
                    &[self.seg(pj, self.p(&self.pe2buf), e)],
                    npl,
                    false,
                    "ple_out",
                )?;
            }
        }
        // head: all tokens for verification, else only the last one through the nt=1 kernels
        let last = self.layers.last().unwrap();
        let (hk, off, rows) = if kind.all_logits {
            (kn.clone(), 0, nt)
        } else {
            (self.kernels(1)?, nt - 1, 1)
        };
        let _ = last;
        let (pf, ppw, psc) = pending(self.layers.len());
        let pro = Pro {
            mode: 1,
            xres: self.p(&self.x[cur]) + (off * e * 4) as u64,
            f: pf + (off * e * 4) as u64,
            pw: ppw,
            nw: self.p(&self.out_norm),
            xout: 0,
            eps,
            scale: psc,
            ..Default::default()
        };
        let mut head = self.head.as_ref().unwrap_or(&self.emb).mat;
        head.rows = c.n_vocab as i32;
        let seg = Seg {
            m: head,
            out: self.p(&self.logits),
            out_stride: c.n_vocab as i32,
        };
        self.matvec(&hk, pro, &[seg], e, false, "head")?;
        let (lg, n, ot, tok, hist) = (
            self.p(&self.logits),
            c.n_vocab as i32,
            self.ctl_p(CTL_OUT),
            self.ctl_p(CTL_TOK),
            self.p(&self.hist),
        );
        let (rows_i, chain, adv) = (rows as i32, kind.chain as i32, nt as i32);
        let cfg = LaunchConfig {
            grid_dim: (rows as u32, 1, 1),
            block_dim: (1024, 1, 1),
            shared_mem_bytes: 0,
        };
        let (cm, ph) = (self.ctl_p(CTL_COMMIT), self.p(&self.phase));
        let ap = ArgP {
            logits: lg,
            n,
            out_tok: ot,
            tok,
            pos,
            hist,
            rows: rows_i,
            chain,
            advance: adv,
            commit: cm,
            phase: ph,
        };
        self.op(&kn.argmax, cfg, "argmax", OP_ARGMAX, 0, ap)
    }

    /// Captured graph for a step kind (built on first use).
    pub fn graph(&self, kind: StepKind) -> Result<Rc<CudaGraph>> {
        if let Some(g) = self.graphs.borrow().get(&kind) {
            return Ok(g.clone());
        }
        // dry pass registers every matvec descriptor so the graph contains no uploads
        self.dry.set(true);
        let r = self.enqueue_step(kind);
        self.dry.set(false);
        r?;
        let host = self.desc_host.borrow().clone();
        self.upload_desc(&host)?;
        let kn = self.kernels(kind.nt)?;
        let mk = kn
            .mk
            .as_ref()
            .filter(|_| std::env::var("INFERR_MK").is_ok_and(|v| v == "1"));
        let g = if let Some((f, occ)) = mk {
            // megakernel: record the step as an op list, run it with one persistent launch
            *self.rec.borrow_mut() = Some(vec![]);
            let r = self.enqueue_step(kind);
            let ops = self.rec.borrow_mut().take().unwrap_or_default();
            r?;
            let bytes: Vec<u8> = ops
                .iter()
                .flat_map(|o| {
                    unsafe {
                        std::slice::from_raw_parts(
                            o as *const Op as *const u8,
                            std::mem::size_of::<Op>(),
                        )
                    }
                    .to_vec()
                })
                .collect();
            let buf = self.stream.clone_htod(&bytes)?;
            let (opp, nops, bar) = (self.p(&buf), ops.len() as i32, self.p(&self.bar));
            self.mk_bufs.borrow_mut().push(buf);
            let smem = self
                .cfg_ks()
                .iter()
                .map(|&k| Self::mv_smem(1, k))
                .max()
                .unwrap_or(0) as u32;
            let cfg = LaunchConfig {
                grid_dim: (self.nsm * occ, 1, 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: smem,
            };
            self.stream
                .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let r = launch!(self, f, cfg, "mk"; &opp, &nops, &bar);
            let g = self.stream.end_capture(sys::CUgraphInstantiate_flags(0))?;
            r?;
            g
        } else {
            self.stream
                .begin_capture(sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL)?;
            let r = self.enqueue_step(kind);
            let g = self.stream.end_capture(sys::CUgraphInstantiate_flags(0))?;
            r?;
            g
        };
        let g = Rc::new(g.context("empty graph")?);
        g.upload()?;
        self.graphs.borrow_mut().insert(kind, g.clone());
        Ok(g)
    }
}
