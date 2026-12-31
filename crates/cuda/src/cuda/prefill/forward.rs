use super::gemm::Out;
use super::*;

impl CudaModel {
    /// One chunk of n <= np tokens at device pos; leaves KV / rings / GDN state advanced (committed).
    /// `head`: position of the last token when its logits follow. Returns (residual buffer index
    /// holding the final rows, row count: n, or 1 when KV-shared layers ran on the head token only).
    pub(in crate::cuda) fn prefill_chunk(
        &self,
        p: &Prefill,
        toks: &[u32],
        head: Option<usize>,
    ) -> Result<(usize, usize)> {
        let c = &self.cfg;
        let e = c.n_embd;
        let eps = c.eps;
        let mut pos = self.ctl_p(CTL_POS);
        let mut n = toks.len();
        let proj = self.p(&p.proj);
        let mut cur = 0usize;
        {
            let (tok, x) = (self.p(&p.tok), self.p(&p.x[0]));
            let cfg = lc((n as u32, 1, 1), 256);
            let sc = c.embed_scale;
            launch!(self, &p.k.f["embed_n"], cfg, "embed"; &self.emb.mat, &tok, &x, &sc)?;
        }
        let npl = c.n_pl;
        if let Some(plp) = &self.pl_proj {
            self.prep_plain(p, self.p(&p.x[0]), e, n)?;
            self.gemm(p, plp, n, Out::F32(self.p(&p.inp_pl)), c.n_layer * npl)?;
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
            // Decision (code): KV-shared layers (Gemma 4's last 18) write no cache, so only the head
            // token's row matters there, as in llama.cpp's gemma4 graph. Gemma 4 1012 tok: 545 -> 341 ms.
            if il == c.n_kv_layers && il > 0 {
                let Some(hp) = head else { break };
                if n > 1 {
                    self.keep_last_row(self.p(&p.x[cur]), e, n)?;
                    self.keep_last_row(pf, e, n)?;
                    if self.pl_proj.is_some() {
                        self.keep_last_row(self.p(&p.inp_pl), c.n_layer * npl, n)?;
                    }
                }
                unsafe {
                    cudarc::driver::result::memcpy_htod_async(
                        self.p(&p.pos1),
                        &[hp as i32],
                        self.stream.cu_stream(),
                    )?
                };
                (n, pos) = (1, self.p(&p.pos1));
            }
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
            if il == 0 {
                // layer 0's PLE block is the first reader: the host gathers the rows while the GPU
                // runs the embedding and layer 0's attention (it sat idle 6 ms at 1012 tokens)
                self.build_ple(p, toks)?;
            }
            cur = self.chunk_ffn(p, n, il, l, cur)?;
        }
        // GDN state is committed directly; nothing pending for the next step
        let (cm, zero) = (self.ctl_p(CTL_COMMIT), 0i32);
        let cfg = lc((1, 1, 1), 1);
        launch!(self, &p.k.f["set_int"], cfg, "commit0"; &cm, &zero)?;
        Ok((cur, n))
    }

    /// Gemma 4 per-layer inputs: uploads the tokens' table rows and normalizes the projection
    /// (already in inp_pl) with them, in place.
    fn build_ple(&self, p: &Prefill, toks: &[u32]) -> Result<()> {
        let (Some(raw), Some(pln)) = (self.gather_ple(toks), &self.pl_norm) else {
            return Ok(());
        };
        self.upload_bytes(self.p(&p.ple_raw), &raw)?;
        let c = &self.cfg;
        let (pj, raw, pw) = (self.p(&p.inp_pl), self.p(&p.ple_raw), self.p(pln));
        let (nl, np_i, ee) = (c.n_layer as i32, c.n_pl as i32, c.eps * c.n_embd as f32);
        let cfg = lc((c.n_layer as u32, toks.len() as u32, 1), c.n_pl as u32);
        launch!(self, &p.k.f["ple_build_n"], cfg, "ple_build"; &pj, &raw, &pw, &pj, &nl, &np_i, &ee)
    }

    /// Copies row n-1 of a [n][w] f32 buffer to row 0.
    fn keep_last_row(&self, buf: u64, w: usize, n: usize) -> Result<()> {
        let b = (w * 4) as u64;
        unsafe {
            cudarc::driver::result::memcpy_dtod_async(
                buf,
                buf + (n as u64 - 1) * b,
                b as usize,
                self.stream.cu_stream(),
            )?
        };
        Ok(())
    }

    /// Logits of the chunk's last token and the first generated token, from the final residual rows.
    /// Decision (code): replaces running the prompt's last NT_MAX tokens through the decode graphs,
    /// a whole weight pass for 16 tokens (Qwen3.5 ~45 ms of a 550 ms prompt).
    /// `rows`: final residual rows (the head token is the last); `n`: tokens the chunk advanced.
    pub(in crate::cuda) fn chunk_head(
        &self,
        p: &Prefill,
        rows: usize,
        n: usize,
        cur: usize,
    ) -> Result<()> {
        let c = &self.cfg;
        let off = ((rows - 1) * c.n_embd * 4) as u64;
        let (tail, post, scale) = self.layers.last().unwrap().tail();
        let f = match tail {
            Tail::Ple => self.p(&p.pe2buf),
            Tail::Ffn => self.p(&p.fbuf),
        };
        let pro = Pro {
            mode: 1,
            xres: self.p(&p.x[cur]) + off,
            f: f + off,
            pw: post.map_or(0, |w| self.p(w)),
            nw: self.p(&self.out_norm),
            eps: c.eps,
            scale,
            ..Default::default()
        };
        let kn = self.kernels(1)?;
        let mut head = self.head.as_ref().unwrap_or(&self.emb).mat;
        head.rows = c.n_vocab as i32;
        let seg = Seg {
            m: head,
            out: self.p(&self.logits),
            out_stride: c.n_vocab as i32,
        };
        self.matvec(&kn, pro, &[seg], c.n_embd, false, "head")?;
        let (out, tok, pos, hist, phase) = (
            self.ctl_p(CTL_OUT),
            self.ctl_p(CTL_TOK),
            self.ctl_p(CTL_POS),
            self.p(&self.hist),
            self.p(&self.phase),
        );
        let ap = ArgP {
            logits: self.p(&self.logits),
            n: c.n_vocab as i32,
            out_tok: out,
            tok,
            pos,
            hist,
            rows: 1,
            chain: 0,
            advance: 0,
            commit: self.ctl_p(CTL_COMMIT),
            phase,
        };
        self.op(&kn.argmax, lc((1, 1, 1), 1024), "argmax", ap)?;
        let adv = n as i32;
        launch!(self, &p.k.f["seat_tok"], lc((1, 1, 1), 1), "argmax"; &out, &tok, &pos, &hist, &phase, &adv)
    }

    /// FFN over a chunk and, for Gemma 4, the per-layer embedding block. Returns the new
    /// residual buffer index.
    pub(in crate::cuda) fn chunk_ffn(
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
        self.gemm(p, &l.gate, n, Out::F16(go), c.n_ff)?;
        self.gemm(p, &l.up, n, Out::F16(uo), c.n_ff)?;
        let cnt = (n * c.n_ff) as i64;
        let cfg = lc1(n * c.n_ff, 256);
        let act = act_code(c);
        launch!(self, &p.k.f["act_mul_h"], cfg, "act"; &go, &uo, &xh, &cnt, &act)?;
        self.gemm(p, &l.down, n, Out::F32(self.p(&p.fbuf)), e)?;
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
            self.gemm(p, pg, n, Out::F32Exact(self.p(&p.pebuf)), npl)?;
            let (pe, ip, il_i, nl, np_i) = (
                self.p(&p.pebuf),
                self.p(&p.inp_pl),
                il as i32,
                c.n_layer as i32,
                npl as i32,
            );
            let cfg = lc1(n * npl, 256);
            launch!(self, &p.k.f["gelu_mul_pl"], cfg, "ple_gate"; &pe, &ip, &il_i, &nl, &np_i, &ni)?;
            self.prep_plain(p, pe, npl, n)?;
            self.gemm(p, pj, n, Out::F32(self.p(&p.pe2buf)), e)?;
        }
        Ok(cur)
    }

    /// Short-conv mixer over a chunk: GEMM in_proj, causal conv, GEMM out_proj.
    pub(in crate::cuda) fn chunk_conv(
        &self,
        p: &Prefill,
        n: usize,
        l: &Layer,
        proj: u64,
        pos: u64,
    ) -> Result<()> {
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
        self.gemm(p, in_proj, n, Out::F32(proj), 3 * e)?;
        let (cw, rg, y) = (self.p(w), self.p(ring), self.p(&p.y32));
        let (ei, li, slots) = (e as i32, c.conv_l as i32, CONV_SLOTS);
        launch!(self, &p.k.f["shortconv_n"], conv_grid(e, n), "conv"; &proj, &cw, &rg, &y, &pos, &ei, &li, &slots, &ni)?;
        launch!(self, &p.k.f["shortconv_ring_n"], ring_grid(e, n), "conv"; &proj, &rg, &pos, &ei, &slots, &ni)?;
        self.prep_plain(p, y, e, n)?;
        self.gemm(p, out_proj, n, Out::F32(self.p(&p.obuf)), e)?;
        Ok(())
    }

    /// Gated DeltaNet mixer over a chunk; commits the recurrent state directly.
    pub(in crate::cuda) fn chunk_gdn(
        &self,
        p: &Prefill,
        n: usize,
        l: &Layer,
        proj: u64,
        pos: u64,
    ) -> Result<()> {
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
        self.gemm(p, wqkv, n, Out::F32(proj), stride)?;
        self.gemm(p, wz, n, Out::F32(proj + (cd * 4) as u64), stride)?;
        self.gemm(
            p,
            walpha,
            n,
            Out::F32(proj + ((cd + vd) * 4) as u64),
            stride,
        )?;
        self.gemm(
            p,
            wbeta,
            n,
            Out::F32(proj + ((cd + vd + nv) * 4) as u64),
            stride,
        )?;
        let (cw, rg, gc) = (self.p(conv_w), self.p(ring), self.p(&p.gconv));
        let (st_i, cd_i, l_i, slots) = (stride as i32, cd as i32, c.gdn_conv as i32, CONV_SLOTS);
        launch!(self, &p.k.f["gdn_conv_n"], conv_grid(cd, n), "gdn_conv"; &proj, &st_i, &cw, &rg, &gc, &pos, &cd_i, &l_i, &slots, &ni)?;
        launch!(self, &p.k.f["gdn_conv_ring_n"], ring_grid(cd, n), "gdn_conv"; &proj, &st_i, &rg, &pos, &cd_i, &slots, &ni)?;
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
        let cfg = lc((n as u32, ((2 * c.gdn_kheads) as u32).div_ceil(4), 1), 128);
        launch!(self, &p.k.f["gdn_prep_n"], cfg, "gdn_prep"; &gc, &proj, &st_i, &a_off, &b_off, &dtp, &sap, &qk, &gbp, &nk_i, &nv_i, &eps, &ni)?;
        // 8 state columns per warp (gdn_rec_n), 4 warps per block
        let warps = nv * c.gdn_state / 8;
        let cfg = lc(((warps as u32).div_ceil(4), 1, 1), 128);
        launch!(self, &p.k.f["gdn_rec_n"], cfg, "gdn_rec"; &gp, &qk, &gbp)?;
        let (go, nw, y, z_off, nv_i) = (
            self.p(&p.gout),
            self.p(norm),
            self.p(&p.y32),
            cd as i32,
            nv as i32,
        );
        let cfg = lc((nv as u32, n as u32, 1), 128);
        launch!(self, &p.k.f["gdn_norm_n"], cfg, "gdn_norm"; &go, &proj, &st_i, &z_off, &nw, &y, &nv_i, &eps)?;
        self.prep_plain(p, y, vd, n)?;
        self.gemm(p, wout, n, Out::F32(self.p(&p.obuf)), e)?;
        Ok(())
    }

    /// Attention mixer over a chunk: GEMM qkv, rope + KV write, causal attention, o_proj.
    pub(in crate::cuda) fn chunk_attn(
        &self,
        p: &Prefill,
        n: usize,
        l: &Layer,
        proj: u64,
        pos: u64,
    ) -> Result<()> {
        let c = &self.cfg;
        let e = self.cfg.n_embd;
        let Mixer::Attn {
            wq,
            wk,
            wv,
            wg,
            wo,
            swa,
            ..
        } = &l.mixer
        else {
            unreachable!()
        };
        let (hd, _) = c.attn_dims(*swa);
        let (qd, kvd) = (c.n_head * hd, c.n_head_kv * hd);
        let qw = if c.gate_in_q { 2 * qd } else { qd };
        let own = wk.is_some();
        let stride = qw + if own { 2 * kvd } else { 0 } + if wg.is_some() { c.n_head } else { 0 };
        self.gemm(p, wq, n, Out::F32(proj), stride)?;
        if let (Some(wk), Some(wv)) = (wk, wv) {
            self.gemm(p, wk, n, Out::F32(proj + (qw * 4) as u64), stride)?;
            self.gemm(p, wv, n, Out::F32(proj + ((qw + kvd) * 4) as u64), stride)?;
        }
        if let Some(wg) = wg {
            self.gemm(
                p,
                wg,
                n,
                Out::F32(proj + ((qw + 2 * kvd) * 4) as u64),
                stride,
            )?;
        }
        self.attn_tc(
            &p.k,
            l,
            n,
            proj,
            pos,
            self.p(&p.qbuf),
            self.p(&p.y32),
            (1, 0),
        )?;
        self.prep_plain(p, self.p(&p.y32), qd, n)?;
        self.gemm(p, wo, n, Out::F32(self.p(&p.obuf)), e)?;
        Ok(())
    }

    /// Rope + KV write and causal attention for `n` tokens whose q/k/v/gate rows are in `proj`
    /// (row layout of the qkvg projection); writes `out[n][nh * hd]`. Shared by prefill chunks and
    /// multi-token decode steps; `ksplit` > 1 splits keys across blocks, partials go to `part`.
    pub(in crate::cuda) fn attn_tc(
        &self,
        k: &PrefillKern,
        l: &Layer,
        n: usize,
        proj: u64,
        pos: u64,
        qbuf: u64,
        out: u64,
        (ksplit, part): (usize, u64),
    ) -> Result<()> {
        let c = &self.cfg;
        let eps = c.eps;
        let ni = n as i32;
        let Mixer::Attn {
            wk,
            wg,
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
            q_out: qbuf,
            nh: c.n_head as i32,
            nkv: c.n_head_kv as i32,
            v_norm: c.v_norm as i32,
            kv_write: own as i32,
        };
        let heads = c.n_head + if own { c.n_head_kv } else { 0 };
        let cfg = lc((n as u32, (heads as u32).div_ceil(4), 1), 128);
        launch!(self, &k.f[if alt { "kv_rope_n2" } else { "kv_rope_n" }], cfg, "kv_rope"; &kvp)?;
        let an = AttnN {
            q: qbuf,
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
            out: out,
            nh: c.n_head as i32,
            nkv: c.n_head_kv as i32,
            n: ni,
            scale: c.attn_scale,
            part,
            ksplit: 1,
        };
        let gqa = c.n_head / c.n_head_kv.max(1);
        if 64 % gqa == 0 && !crate::settings::get().attn_scalar {
            let an = AttnN {
                ksplit: ksplit as i32,
                ..an
            };
            let (zsplit, smem) = mma_attn(hd);
            let cfg = LaunchConfig {
                grid_dim: (
                    c.n_head_kv as u32,
                    (n as u32).div_ceil((64 / gqa) as u32),
                    zsplit * ksplit as u32,
                ),
                block_dim: (128, 1, 1),
                shared_mem_bytes: smem,
            };
            launch!(self, &k.f[if alt { "attn_m2" } else { "attn_m" }], cfg, "attn"; &an)?;
            if ksplit > 1 {
                let cfg = lc(((n * c.n_head) as u32, 1, 1), 128);
                launch!(self, &k.f[if alt { "attn_mm2" } else { "attn_mm" }], cfg, "attn"; &an)?;
            }
        } else {
            let cfg = LaunchConfig {
                grid_dim: (c.n_head_kv as u32, (n as u32).div_ceil(TQ), 1),
                block_dim: (256, 1, 1),
                shared_mem_bytes: k.attn_smem,
            };
            launch!(self, &k.f[if alt { "attn_n2" } else { "attn_n" }], cfg, "attn"; &an)?;
        }
        Ok(())
    }
}

/// Tokens per thread in the prefill conv kernels (CONV_T in prefill.cu); taps must fit CONV_LMAX (8).
const CONV_T: usize = 16;

fn conv_grid(channels: usize, n: usize) -> LaunchConfig {
    lc(
        (channels.div_ceil(128) as u32, n.div_ceil(CONV_T) as u32, 1),
        128,
    )
}

fn ring_grid(channels: usize, n: usize) -> LaunchConfig {
    let rows = n.min(CONV_SLOTS as usize);
    lc((channels.div_ceil(128) as u32, rows as u32, 1), 128)
}
