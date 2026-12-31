use super::*;

impl CudaModel {
    /// Fixes the prefill plan once, at load: GEMM path on/off, chunk size, sliding-window ring size.
    /// Decision (code): decided once, not per prompt. Per-prompt sizing from free VRAM made the
    /// same prompt give different outputs (cuBLAS picks kernels by N), and regrowing rings freed
    /// buffers that captured CUDA graphs still pointed at.
    pub(in crate::cuda) fn plan_prefill(&self) -> Result<()> {
        let s = crate::settings::get();
        let (free0, _) = self.ctx.mem_get_info()?;
        // Decision (code): size for what is free now, even if the buffers must then be released and
        // reallocated per prompt. Reserving the release threshold too cut Gemma 4 below the GEMM
        // path (prefill 1400 -> 230 tok/s) and shrank Qwen3.5's chunks (393 tokens: 452 -> 1093 ms).
        let plan = |w4: bool| {
            let (per_tok, wmax) = self.prefill_need(w4);
            let free = free0.saturating_sub(2 * wmax.min(SCRATCH_MAX));
            (chunk_tokens(free, per_tok), per_tok, free)
        };
        let (mut np, mut per_tok, mut free) = plan(false);
        // Decision (code): below W4_BELOW-token chunks the per-chunk dequant (Gemma 4 ~60 ms) costs more
        // than w4.cu's slower GEMM (~1.5x cuBLAS); below 64 the old fallback was 32-token graphs
        // (Gemma 4: 366 tok/s vs w4 1228 at 128-token chunks).
        let mut w4 = s.force_w4;
        if w4 || (!s.no_w4 && np < W4_BELOW) {
            let (np_w, pt, fr) = plan(true);
            if s.force_w4 || (np_w >= 64 && np_w > np) {
                (np, per_tok, free, w4) = (np_w, pt, fr, true);
            }
        }
        self.w4.set(w4);
        if let Some(c) = s.prefill_chunk {
            np = c;
        }
        if np < 64 {
            if s.force_gemm {
                np = 64;
            } else {
                self.gemm.set(false);
            }
        }
        self.np.set(np);
        if s.verbose {
            eprintln!(
                "prefill plan: {} chunk {np} tokens ({} KiB/token, {} MiB free after scratch)",
                match (self.gemm.get(), w4) {
                    (false, _) => "graphs",
                    (true, false) => "GEMM",
                    (true, true) => "GEMM (w4)",
                },
                per_tok >> 10,
                free >> 20
            );
        }
        if self.swa_bytes_per_slot() > 0 {
            self.ensure_swa(np, 0)?;
        }
        Ok(())
    }

    /// Largest chunk the sliding-window rings can take without overwriting live keys.
    pub(in crate::cuda) fn swa_room(&self) -> usize {
        self.layers
            .iter()
            .filter_map(|l| match &l.mixer {
                Mixer::Attn {
                    kv: Some(kv),
                    swa: true,
                    ..
                } => Some((kv.borrow().cap as usize).saturating_sub(self.cfg.n_swa)),
                _ => None,
            })
            .min()
            .unwrap_or(usize::MAX)
    }

    pub(in crate::cuda) fn prefill_kern(&self) -> Result<Rc<PrefillKern>> {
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
            ("W4P", std::mem::size_of::<W4P>()),
        ];
        let module = self.compile_module(&defs, SRC_P, &layouts)?;
        let mut f = HashMap::new();
        for n in [
            "deq_f16",
            "prep_f16",
            "act_mul_h",
            "embed_n",
            "shortconv_n",
            "shortconv_ring_n",
            "gdn_conv_n",
            "gdn_conv_ring_n",
            "gdn_rec_n",
            "gdn_prep_n",
            "gdn_norm_n",
            "kv_rope_n",
            "attn_n",
            "attn_m",
            "attn_mm",
            "set_int",
            "seat_tok",
            "h2f_strided",
            "gelu_mul_pl",
            "ple_build_n",
            "w4_q4k",
            "w4_q5k",
            "w4_q6k",
            "w4_q4k_s",
            "w4_q5k_s",
            "w4_q6k_s",
        ] {
            f.insert(n, module.load_function(n)?);
        }
        if two {
            f.insert("kv_rope_n2", module.load_function("kv_rope_n2")?);
            f.insert("attn_n2", module.load_function("attn_n2")?);
            f.insert("attn_m2", module.load_function("attn_m2")?);
            f.insert("attn_mm2", module.load_function("attn_mm2")?);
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
        for (k, dt, bm) in [
            ("w4_q4k", DT_Q4K, 256),
            ("w4_q5k", DT_Q5K, 256),
            ("w4_q6k", DT_Q6K, 256),
            ("w4_q4k_s", DT_Q4K, 128),
            ("w4_q5k_s", DT_Q5K, 128),
            ("w4_q6k_s", DT_Q6K, 128),
        ] {
            f[k].set_attribute(
                sys::CUfunction_attribute::CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES,
                w4_smem(dt, bm) as i32,
            )?;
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

    /// Prefill buffers for chunks of up to `tokens` (at most the planned chunk). Sized to the prompt,
    /// not the plan: LFM3's 2048-token plan held ~280 MB for a 900-token prompt and lifted peak VRAM
    /// above llama.cpp's. Chunk boundaries still follow the plan, so outputs do not change.
    pub(in crate::cuda) fn prefill_ctx(
        &self,
        tokens: usize,
    ) -> Result<std::cell::RefMut<'_, Prefill>> {
        let plan = self.np.get().min(self.swa_room());
        let want = tokens.next_power_of_two().clamp(64, plan.max(64));
        if self.pf.borrow().as_ref().is_some_and(|p| p.np < want) {
            *self.pf.borrow_mut() = None;
        }
        if self.pf.borrow().is_none() {
            let c = &self.cfg;
            let e = c.n_embd;
            // bigger chunks amortize the per-GEMM weight dequant; size to what VRAM allows after the
            // fp16 scratch (largest weight)
            let (per_tok, wmax) = self.prefill_need(self.w4.get());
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
            // would page an overcommit, Linux fails the allocation.
            // never past what the sliding-window rings were sized for at load
            let np = want;
            if crate::settings::get().verbose {
                eprintln!(
                    "prefill chunk {np} tokens ({} KiB/token buffers, {} MiB free)",
                    per_tok >> 10,
                    free >> 20
                );
            }
            let k = self.prefill_kern()?;
            let (wmax, rmax) = self.weight_extents(self.w4.get());
            let st = &self.stream;
            let z = |n: usize| st.alloc_zeros::<f32>(n);
            let h = |n: usize| st.alloc_zeros::<u16>(n);
            let p = Prefill {
                k,
                scratch: h(wmax.min(SCRATCH_MAX).max(1))?,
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
    pub(in crate::cuda) fn prefill_need(&self, w4: bool) -> (usize, usize) {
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
        let (wmax, rmax) = self.weight_extents(w4);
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
    pub(in crate::cuda) fn swa_bytes_per_slot(&self) -> usize {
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

    /// (largest element count of a matrix that goes through the fp16 scratch, largest row count of
    /// any GEMM matrix). fp16 weights never need the scratch; K-quants skip it in w4 mode.
    pub(in crate::cuda) fn weight_extents(&self, w4: bool) -> (usize, usize) {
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
        let scratch = |d: i32| d != DT_F16 && !(w4 && matches!(d, DT_Q4K | DT_Q5K | DT_Q6K));
        let wmax = mats
            .iter()
            .filter(|m| scratch(m.mat.dtype))
            .map(|m| m.mat.rows as usize * m.mat.k as usize)
            .max()
            .unwrap_or(0);
        let rmax = mats.iter().map(|m| m.mat.rows as usize).max().unwrap_or(0);
        (wmax, rmax)
    }
}

/// Prefill chunk for `free` bytes after the scratch: the largest multiple of 64 (the attention tile)
/// whose buffers fit beside the cuBLAS reserve, capped at NP_MAX; 32 when not even 64 tokens fit.
/// Each chunk dequantizes every weight once, so rounding to a power of two cost up to 2x the chunks
/// (Qwen3.5 fit 957 tokens but got 512).
fn chunk_tokens(free: usize, per_tok: usize) -> usize {
    let fit = free.saturating_sub(GEMM_RESERVE) / per_tok.max(1);
    if fit < 64 {
        return 32;
    }
    (fit / 64 * 64).min(NP_MAX)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chunk_is_tile_multiple_and_fits() {
        let per_tok = 242 << 10;
        for free_mib in [40usize, 120, 200, 300, 400, 2000] {
            let free = free_mib << 20;
            let np = chunk_tokens(free, per_tok);
            assert!(np == 32 || np % 64 == 0, "{np}");
            if np >= 64 {
                assert!(
                    np * per_tok + GEMM_RESERVE <= free,
                    "{free_mib} MiB -> {np}"
                );
            }
        }
        assert_eq!(chunk_tokens(40 << 20, per_tok), 32);
        assert_eq!(chunk_tokens(GEMM_RESERVE + 957 * per_tok, per_tok), 896);
        assert_eq!(chunk_tokens(4 << 30, 100), NP_MAX);
    }
}
