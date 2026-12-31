use super::*;

impl CudaModel {
    pub(super) fn ctl_p(&self, off: usize) -> u64 {
        self.p(&self.ctl) + (off * 4) as u64
    }

    /// One upload of (pos, commit, tokens) for a host-driven step.
    pub fn set_step(&self, pos: usize, commit: Option<usize>, toks: &[u32]) -> Result<()> {
        self.upload_ple(toks)?;
        let mut h = self.ctl_host.borrow_mut();
        let hs = h.as_mut_slice()?;
        hs[CTL_POS] = pos as i32;
        let n = match commit {
            Some(c) => {
                hs[CTL_COMMIT] = c as i32;
                CTL_TOK + toks.len()
            }
            None => CTL_TOK + toks.len(),
        };
        for (i, &t) in toks.iter().enumerate() {
            hs[CTL_TOK + i] = t as i32;
        }
        if commit.is_none() {
            // keep the device commit value: upload pos alone, then the tokens
            unsafe {
                cudarc::driver::result::memcpy_htod_async(
                    self.ctl_p(0),
                    &hs[..1],
                    self.stream.cu_stream(),
                )?;
                cudarc::driver::result::memcpy_htod_async(
                    self.ctl_p(CTL_TOK),
                    &hs[CTL_TOK..n],
                    self.stream.cu_stream(),
                )?;
            }
        } else {
            unsafe {
                cudarc::driver::result::memcpy_htod_async(
                    self.ctl_p(0),
                    &hs[..n],
                    self.stream.cu_stream(),
                )?
            };
        }
        Ok(())
    }

    pub fn set_pos(&self, p: usize) -> Result<()> {
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                self.ctl_p(CTL_POS),
                &[p as i32],
                self.stream.cu_stream(),
            )?
        };
        Ok(())
    }

    /// Grows full-attention KV caches to hold `need` positions; captured graphs are dropped
    /// because they embed the old buffer addresses.
    pub fn ensure_ctx(&self, need: usize) -> Result<()> {
        if need > self.max_ctx {
            bail!("context {need} exceeds max {}", self.max_ctx);
        }
        let mut grew = false;
        for l in &self.layers {
            if let Mixer::Attn {
                kv: Some(kv),
                swa: false,
                ..
            } = &l.mixer
            {
                let mut kv = kv.borrow_mut();
                if (kv.cap as usize) >= need {
                    continue;
                }
                let cap = need
                    .next_power_of_two()
                    .max(2 * kv.cap as usize)
                    .min(self.max_ctx);
                let n = kv.kvd * cap;
                let (kc, vc) = (
                    self.stream.alloc_zeros::<u16>(n)?,
                    self.stream.alloc_zeros::<u16>(n)?,
                );
                let old = kv.cap as usize * kv.kvd * 2;
                unsafe {
                    cudarc::driver::result::memcpy_dtod_async(
                        self.p(&kc),
                        self.p(&kv.kc),
                        old,
                        self.stream.cu_stream(),
                    )?;
                    cudarc::driver::result::memcpy_dtod_async(
                        self.p(&vc),
                        self.p(&kv.vc),
                        old,
                        self.stream.cu_stream(),
                    )?;
                }
                self.stream.synchronize()?;
                let kvd = kv.kvd;
                *kv = Kv {
                    kc,
                    vc,
                    cap: cap as i32,
                    kvd,
                };
                grew = true;
            }
        }
        if grew {
            self.graphs.borrow_mut().clear();
        }
        Ok(())
    }

    /// Grows sliding-window KV rings to hold `window + chunk` positions (called once at load). A GEMM prefill chunk writes
    /// all its keys before attention runs, so a smaller ring (window + 64) overwrote keys the
    /// chunk's earlier tokens still needed (wrong logits past ~300 tokens on LFM3). Live
    /// positions [pos - window, pos) are remapped, since the slot is position mod capacity.
    pub fn ensure_swa(&self, chunk: usize, pos: usize) -> Result<()> {
        let want = self.cfg.n_swa + chunk.max(64);
        let mut grew = false;
        for l in &self.layers {
            if let Mixer::Attn {
                kv: Some(kv),
                swa: true,
                ..
            } = &l.mixer
            {
                let mut kv = kv.borrow_mut();
                if kv.cap as usize >= want {
                    continue;
                }
                let (old_cap, kvd) = (kv.cap as usize, kv.kvd);
                let live = crate::ring::live(pos, self.cfg.n_swa);
                let (ok, ov) = (
                    self.stream.clone_dtoh(&kv.kc)?,
                    self.stream.clone_dtoh(&kv.vc)?,
                );
                let nk = crate::ring::remap(&ok, old_cap, want, kvd, live.clone());
                let nv = crate::ring::remap(&ov, old_cap, want, kvd, live);
                *kv = Kv {
                    kc: self.stream.clone_htod(&nk)?,
                    vc: self.stream.clone_htod(&nv)?,
                    cap: want as i32,
                    kvd,
                };
                grew = true;
            }
        }
        if grew {
            self.stream.synchronize()?;
            self.graphs.borrow_mut().clear();
        }
        Ok(())
    }

    /// Copies the sequence state for positions 0..len to host memory. Valid only when every token
    /// is committed (right after `prefill_bulk`); KV prefixes are contiguous thanks to the
    /// position-major layout, rings and GDN state are copied whole.
    pub fn snapshot(&self, tokens: &[u32]) -> Result<Snapshot> {
        let len = tokens.len();
        let mut bufs: Vec<Vec<u8>> = vec![];
        let grab = |ptr: u64, bytes: usize| -> Result<Vec<u8>> {
            let mut v = vec![0u8; bytes];
            unsafe {
                cudarc::driver::result::memcpy_dtoh_async(&mut v, ptr, self.stream.cu_stream())?
            };
            Ok(v)
        };
        for l in &self.layers {
            match &l.mixer {
                Mixer::Attn {
                    kv: Some(kv),
                    swa: true,
                    ..
                } => {
                    // only the live window, as a ring of exactly n_swa slots; restore remaps it to
                    // whatever capacity the ring has then
                    let kv = kv.borrow();
                    let row = kv.kvd * 2;
                    for src in [&kv.kc, &kv.vc] {
                        let mut ring = vec![0u8; kv.cap as usize * row];
                        unsafe {
                            cudarc::driver::result::memcpy_dtoh_async(
                                &mut ring,
                                self.p(src),
                                self.stream.cu_stream(),
                            )?
                        };
                        self.stream.synchronize()?;
                        let n_swa = self.cfg.n_swa;
                        let live = crate::ring::live(len, n_swa);
                        bufs.push(crate::ring::remap(&ring, kv.cap as usize, n_swa, row, live));
                    }
                }
                Mixer::Attn { kv: Some(kv), .. } => {
                    let kv = kv.borrow();
                    let bytes = len * kv.kvd * 2;
                    bufs.push(grab(self.p(&kv.kc), bytes)?);
                    bufs.push(grab(self.p(&kv.vc), bytes)?);
                }
                Mixer::Attn { kv: None, .. } => {}
                Mixer::Conv { ring, .. } => bufs.push(grab(self.p(ring), ring.len() * 4)?),
                Mixer::Gdn { ring, state, .. } => {
                    bufs.push(grab(self.p(ring), ring.len() * 4)?);
                    bufs.push(grab(self.p(state), state.len() * 4)?);
                }
            }
        }
        self.stream.synchronize()?;
        Ok(Snapshot {
            tokens: tokens.to_vec(),
            bufs,
        })
    }

    /// Restores a snapshot; the next step continues at position `s.tokens.len()`.
    pub fn restore(&self, s: &Snapshot) -> Result<()> {
        self.ensure_ctx(s.tokens.len() + NT_MAX)?;
        let mut it = s.bufs.iter();
        let put = |ptr: u64, v: &Vec<u8>| -> Result<()> {
            unsafe { cudarc::driver::result::memcpy_htod_async(ptr, v, self.stream.cu_stream())? };
            Ok(())
        };
        let mut next = || it.next().context("snapshot layout mismatch");
        let len = s.tokens.len();
        let n_swa = self.cfg.n_swa;
        for l in &self.layers {
            match &l.mixer {
                Mixer::Attn {
                    kv: Some(kv),
                    swa: true,
                    ..
                } => {
                    let kv = kv.borrow();
                    for dst in [&kv.kc, &kv.vc] {
                        let v = next()?;
                        let row = kv.kvd * 2;
                        let (old_cap, cap) = (v.len() / row, kv.cap as usize);
                        // the ring may have grown since the snapshot: remap slot = pos mod capacity
                        let ring = if old_cap == cap {
                            v.clone()
                        } else {
                            crate::ring::remap(v, old_cap, cap, row, crate::ring::live(len, n_swa))
                        };
                        unsafe {
                            cudarc::driver::result::memcpy_htod_async(
                                self.p(dst),
                                &ring,
                                self.stream.cu_stream(),
                            )?
                        };
                        self.stream.synchronize()?;
                    }
                }
                Mixer::Attn { kv: Some(kv), .. } => {
                    let kv = kv.borrow();
                    put(self.p(&kv.kc), next()?)?;
                    put(self.p(&kv.vc), next()?)?;
                }
                Mixer::Attn { kv: None, .. } => {}
                Mixer::Conv { ring, .. } => put(self.p(ring), next()?)?,
                Mixer::Gdn { ring, state, .. } => {
                    put(self.p(ring), next()?)?;
                    put(self.p(state), next()?)?;
                }
            }
        }
        self.set_commit(0)?;
        self.stream.synchronize()?;
        Ok(())
    }

    /// Device bytes held by weights, KV caches and recurrent state (excludes scratch).
    pub fn model_bytes(&self) -> usize {
        let mut kvb = 0;
        for l in &self.layers {
            if let Mixer::Attn { kv: Some(kv), .. } = &l.mixer {
                let kv = kv.borrow();
                kvb += kv.cap as usize * kv.kvd * 4;
            }
        }
        self.vram_bytes + kvb
    }

    /// Number of tokens of the last (verify) step to keep in recurrent GDN state.
    pub fn set_commit(&self, n: usize) -> Result<()> {
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                self.ctl_p(CTL_COMMIT),
                &[n as i32],
                self.stream.cu_stream(),
            )?
        };
        Ok(())
    }

    /// Clears recurrent state for a new sequence (KV and conv rings are position-indexed).
    pub fn reset_state(&self) -> Result<()> {
        for l in &self.layers {
            if let Mixer::Gdn { state, .. } = &l.mixer {
                unsafe {
                    cudarc::driver::result::memset_d8_async(
                        self.p(state),
                        0,
                        state.len() * 4,
                        self.stream.cu_stream(),
                    )?
                };
            }
        }
        self.set_commit(0)
    }

    /// Per-layer embedding rows of `toks` (Gemma 4) from the file mapping; None for other models.
    /// Threads past 64 tokens: on a cold page cache every row faults (1012 tokens: 59 ms on one).
    pub(super) fn gather_ple(&self, toks: &[u32]) -> Option<Vec<u8>> {
        let (map, off, rb) = self.ple_map.as_ref()?;
        let (map, off, rb) = (&map[..], *off, *rb);
        let mut hs = vec![0u8; toks.len() * rb];
        let fill = |dst: &mut [u8], ts: &[u32]| {
            for (d, &t) in dst.chunks_mut(rb).zip(ts) {
                let src = off + t as usize * rb;
                d.copy_from_slice(&map[src..src + rb]);
            }
        };
        if toks.len() < 64 {
            fill(&mut hs, toks);
        } else {
            let per = toks.len().div_ceil(8);
            std::thread::scope(|s| {
                for (dst, ts) in hs.chunks_mut(per * rb).zip(toks.chunks(per)) {
                    s.spawn(move || fill(dst, ts));
                }
            });
        }
        Some(hs)
    }

    /// Pageable upload on purpose: the driver stages it before returning, so back-to-back steps
    /// can't overwrite rows a queued copy hasn't read yet (a pinned buffer did).
    pub(super) fn upload_bytes(&self, dst: u64, src: &[u8]) -> Result<()> {
        unsafe { cudarc::driver::result::memcpy_htod_async(dst, src, self.stream.cu_stream())? };
        Ok(())
    }

    /// Uploads the per-layer embedding rows of `toks` (Gemma 4); a no-op for other models.
    pub(super) fn upload_ple(&self, toks: &[u32]) -> Result<()> {
        match self.gather_ple(toks) {
            Some(hs) => self.upload_bytes(self.p(&self.ple_raw), &hs),
            None => Ok(()),
        }
    }

    pub fn set_tokens(&self, toks: &[u32]) -> Result<()> {
        self.upload_ple(toks)?;
        let v: Vec<i32> = toks.iter().map(|&t| t as i32).collect();
        unsafe {
            cudarc::driver::result::memcpy_htod_async(
                self.ctl_p(CTL_TOK),
                &v,
                self.stream.cu_stream(),
            )?
        };
        Ok(())
    }

    /// Predictions of the last step: one per token when all_logits, else one.
    pub fn read_out(&self, n: usize) -> Result<Vec<u32>> {
        let mut h = self.ctl_host.borrow_mut();
        let hs = h.as_mut_slice()?;
        unsafe {
            cudarc::driver::result::memcpy_dtoh_async(
                &mut hs[CTL_OUT..CTL_OUT + n],
                self.ctl_p(CTL_OUT),
                self.stream.cu_stream(),
            )?
        };
        self.stream.synchronize()?;
        Ok(hs[CTL_OUT..CTL_OUT + n].iter().map(|&v| v as u32).collect())
    }

    pub fn read_hist(&self, from: usize, to: usize) -> Result<Vec<u32>> {
        let mut h = vec![0i32; to - from];
        unsafe {
            cudarc::driver::result::memcpy_dtoh_async(
                &mut h,
                self.p(&self.hist) + (from * 4) as u64,
                self.stream.cu_stream(),
            )?
        };
        self.stream.synchronize()?;
        Ok(h.into_iter().map(|v| v as u32).collect())
    }

    pub fn read_logits(&self, row: usize) -> Result<Vec<f32>> {
        let n = self.cfg.n_vocab;
        let mut h = vec![0f32; n];
        unsafe {
            cudarc::driver::result::memcpy_dtoh_async(
                &mut h,
                self.p(&self.logits) + (row * n * 4) as u64,
                self.stream.cu_stream(),
            )?
        };
        self.stream.synchronize()?;
        Ok(h)
    }
}
