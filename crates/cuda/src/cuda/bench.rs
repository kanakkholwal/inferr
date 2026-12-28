use super::*;

impl CudaModel {
    /// Run one eager step with events between kernels; returns (label, total ms, count).
    pub fn profile_step(&self, kind: StepKind) -> Result<Vec<(&'static str, f32, usize)>> {
        self.profile(|| self.enqueue_step(kind))
    }

    /// Eagerly runs `f` with events between launches; aggregates ms per label.
    pub fn profile(
        &self,
        f: impl FnOnce() -> Result<()>,
    ) -> Result<Vec<(&'static str, f32, usize)>> {
        *self.prof.borrow_mut() = Some(vec![]);
        self.mark("start")?;
        f()?;
        self.stream.synchronize()?;
        let v = self.prof.borrow_mut().take().unwrap();
        let mut agg: Vec<(&'static str, f32, usize)> = vec![];
        for w in v.windows(2) {
            let ms = w[0].1.elapsed_ms(&w[1].1)?;
            match agg.iter_mut().find(|a| a.0 == w[1].0) {
                Some(a) => {
                    a.1 += ms;
                    a.2 += 1;
                }
                None => agg.push((w[1].0, ms, 1)),
            }
        }
        Ok(agg)
    }

    /// Times the main matvec shapes standalone; prints GB/s against weight bytes.
    pub fn mvbench(&self, nt: usize) -> Result<()> {
        let kn = self.kernels(nt)?;
        let c = &self.cfg;
        let e = c.n_embd;
        let l = &self.layers[0];
        let resn = Pro {
            mode: 1,
            xres: self.p(&self.x[0]),
            f: self.p(&self.fbuf),
            pw: self.p(&l.post_attn_norm),
            nw: self.p(&l.attn_norm),
            xout: self.p(&self.x[1]),
            eps: c.eps,
            ..Default::default()
        };
        let plain = Pro {
            mode: 0,
            input: self.p(&self.act),
            ..Default::default()
        };
        let act = self.p(&self.act);
        let mut head = self.emb.mat;
        head.rows = c.n_vocab as i32;
        let hb = DMat {
            _bufs: vec![],
            mat: head,
        }
        .bytes() as f64;
        let mut cases: Vec<(&str, Pro, Vec<Seg>, usize, bool, f64)> = vec![];
        if let Mixer::Conv { in_proj, .. } = &l.mixer {
            cases.push((
                "in_proj",
                resn,
                vec![self.seg(in_proj, self.p(&self.proj), 3 * e)],
                e,
                false,
                in_proj.bytes() as f64,
            ));
        }
        if let Mixer::Gdn { wqkv, .. } = &l.mixer {
            cases.push((
                "gdn_qkv",
                resn,
                vec![self.seg(wqkv, self.p(&self.proj), wqkv.mat.rows as usize)],
                e,
                false,
                wqkv.bytes() as f64,
            ));
        }
        cases.extend([
            (
                "gate_up",
                resn,
                vec![self.seg(&l.gate, act, c.n_ff), self.seg(&l.up, act, c.n_ff)],
                e,
                true,
                (l.gate.bytes() + l.up.bytes()) as f64,
            ),
            (
                "down_q6k",
                plain,
                vec![self.seg(&l.down, self.p(&self.fbuf), e)],
                c.n_ff,
                false,
                l.down.bytes() as f64,
            ),
            (
                "head",
                resn,
                vec![Seg {
                    m: head,
                    out: self.p(&self.logits),
                    out_stride: c.n_vocab as i32,
                }],
                e,
                false,
                hb,
            ),
        ]);
        for (name, pro, segs, k, gu, b) in cases {
            for _ in 0..3 {
                self.matvec(&kn, pro, &segs, k, gu, "mv")?;
            }
            let e0 = self
                .ctx
                .new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            let e1 = self
                .ctx
                .new_event(Some(sys::CUevent_flags::CU_EVENT_DEFAULT))?;
            let n = 50;
            e0.record(&self.stream)?;
            for _ in 0..n {
                self.matvec(&kn, pro, &segs, k, gu, "mv")?;
            }
            e1.record(&self.stream)?;
            self.stream.synchronize()?;
            let us = e0.elapsed_ms(&e1)? as f64 * 1000.0 / n as f64;
            println!(
                "nt={nt} {name:9} {:8.1} us {:6.1} GB/s ({:.1} MB)",
                us,
                b / us / 1000.0,
                b / 1e6
            );
        }
        let _ = &kn.rd;
        Ok(())
    }
}
