use super::*;

/// GEMM output kind. fp16 accumulation runs at 2x rate on GeForce but is only safe for normalized
/// inputs; `F32Exact` accumulates in fp32 for the raw residual stream (Gemma 4 per-layer gate).
#[derive(Clone, Copy)]
pub(in crate::cuda) enum Out {
    F32(u64),
    F16(u64),
    F32Exact(u64),
}

impl CudaModel {
    /// `out[n][ldc]` (first `rows` columns) = prepared activation (from `prep`) . W^T. Dequantizes
    /// `w` to the fp16 scratch (in row slices past SCRATCH_MAX) and multiplies with cuBLAS.
    pub(in crate::cuda) fn gemm(
        &self,
        p: &Prefill,
        w: &DMat,
        n: usize,
        out: Out,
        ldc: usize,
    ) -> Result<()> {
        if self.w4.get() && matches!(w.mat.dtype, DT_Q4K | DT_Q5K | DT_Q6K) {
            match out {
                Out::F32(x) => return self.gemm_w4(p, w, n, x, false, ldc),
                Out::F16(x) => return self.gemm_w4(p, w, n, x, true, ldc),
                Out::F32Exact(_) => {}
            }
        }
        let (out, f16acc, out16) = match out {
            Out::F32(x) => (x, p.f16acc, false),
            Out::F16(x) => (x, p.f16acc, true),
            Out::F32Exact(x) => (x, false, false),
        };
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
        // fp16 weights (converted at upload) are multiplied in place: no scratch copy
        let f16w = w.mat.dtype == DT_F16;
        let slice = if f16w {
            rows
        } else {
            (SCRATCH_MAX / k).clamp(1, rows)
        };
        let mut r0 = 0;
        while r0 < rows {
            let r = slice.min(rows - r0);
            let sub = w.mat.rows_slice(r0, r);
            let a = if f16w {
                sub.q
            } else {
                // warp per superblock
                let cfg = lc((((r * k / 256) as u32).div_ceil(8), 1, 1), 256);
                launch!(self, &p.k.f["deq_f16"], cfg, "deq"; &sub, &sc)?;
                sc
            };
            unsafe {
                cudarc::cublas::result::gemm_ex(
                    *p.k.blas.handle(),
                    bsys::cublasOperation_t::CUBLAS_OP_T,
                    bsys::cublasOperation_t::CUBLAS_OP_N,
                    r as i32,
                    n as i32,
                    k as i32,
                    alpha,
                    a as *const _,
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
            let cfg = lc1(rows * n, 256);
            let t16 = self.p(&p.tmp16);
            launch!(self, &p.k.f["h2f_strided"], cfg, "h2f"; &t16, &ri, &ni, &out, &li)?;
        }
        Ok(())
    }

    /// K-quant GEMM that dequantizes in registers (w4.cu): skips the fp16 weight scratch pass and,
    /// for f32 outputs, the fp16 staging + conversion pass.
    fn gemm_w4(
        &self,
        p: &Prefill,
        w: &DMat,
        n: usize,
        out: u64,
        f16: bool,
        ldc: usize,
    ) -> Result<()> {
        let wp = W4P {
            m: w.mat,
            x: self.p(&p.xh),
            out,
            ldc: ldc as i32,
            f16: f16 as i32,
            n: n as i32,
        };
        let rows = w.mat.rows as usize;
        let (bm, nt, st) = w4_pick(n, rows, self.nsm as usize);
        let &(f, ..) = W4_VARIANTS
            .iter()
            .find(|v| v.1 == w.mat.dtype && (v.2, v.3, v.4) == (bm, nt, st))
            .with_context(|| format!("no w4 variant {bm},{nt},{st}"))?;
        let cfg = LaunchConfig {
            grid_dim: ((n.div_ceil(nt * 8) * rows.div_ceil(bm)) as u32, 1, 1),
            block_dim: (256, 1, 1),
            shared_mem_bytes: w4_smem(w.mat.dtype, bm, nt, st),
        };
        launch!(self, &p.k.f[f], cfg, "w4"; &wp)
    }

    /// Builds the fp16 GEMM input from a residual/norm or plain f32 rows.
    pub(in crate::cuda) fn prep(&self, p: &Prefill, pro: Pro, k: usize, n: usize) -> Result<()> {
        let ki = k as i32;
        let cfg = lc((n as u32, 1, 1), 256);
        let xh = self.p(&p.xh);
        launch!(self, &p.k.f["prep_f16"], cfg, "prep"; &pro, &ki, &xh)
    }

    pub(in crate::cuda) fn prep_plain(
        &self,
        p: &Prefill,
        input: u64,
        k: usize,
        n: usize,
    ) -> Result<()> {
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
}

/// (rows per block, 8-token n-tiles, stages) for an n-token w4 GEMM over `rows` weight rows.
fn w4_pick(n: usize, rows: usize, nsm: usize) -> (usize, usize, usize) {
    if let Some(v) = crate::settings::get().w4_variant {
        return v;
    }
    // Block time ~ (8-token groups + 4) * rows, 256-row blocks 10% cheaper per row (LFM3, 960
    // padded tokens: nt 8 188 ms, 6 204; 320: nt 8 64, 5 82), in waves of one block per SM. The
    // last tile skips its padding groups, so cost uses the mean active groups per tile.
    const CAND: [(usize, usize, usize); 6] = [
        (256, 8, 2),
        (128, 8, 3),
        (256, 6, 2),
        (128, 6, 3),
        (128, 5, 3),
        (128, 4, 2),
    ];
    let cost = |&(bm, nt, _): &(usize, usize, usize)| {
        let tn = n.div_ceil(nt * 8);
        let waves = (tn * rows.div_ceil(bm)).div_ceil(nsm);
        // x8 keeps the mean group count integral
        waves * (8 * n.div_ceil(8) / tn + 32) * if bm == 256 { 180 } else { 100 }
    };
    *CAND.iter().min_by_key(|c| cost(c)).unwrap()
}
