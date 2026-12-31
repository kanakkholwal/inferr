//! Every environment knob of the engine, read once. Dev/tuning switches only: models and
//! user-facing options come through the API, not the environment.

use std::sync::OnceLock;

#[derive(Debug, Clone)]
pub struct Settings {
    /// VERBOSE: print kernel, buffer and path choices.
    pub verbose: bool,
    /// INFERR_DEFS: extra `#define`s for the decode kernels, `;`-separated.
    pub defs: String,
    /// INFERR_MMA_MIN: tokens per step from which the int8 tensor-core path is used.
    pub mma_min: usize,
    /// INFERR_NP: prefill chunk size (default: sized to free VRAM).
    pub prefill_chunk: Option<usize>,
    /// INFERR_NO_GEMM: always prefill with graphs.
    pub no_gemm: bool,
    /// INFERR_FORCE_GEMM: GEMM prefill even when free VRAM looks too low (testing).
    pub force_gemm: bool,
    /// INFERR_ATTN_SCALAR: prefill attention on the old CUDA-core kernel instead of tensor cores.
    pub attn_scalar: bool,
    /// INFERR_GEMM_F32: fp32 GEMM accumulation everywhere (default fp16 where safe).
    pub gemm_f32: bool,
    /// INFERR_SPIN: spin-wait on GPU syncs (lowest latency, one CPU core at 100%) instead of
    /// blocking sync.
    pub spin: bool,
    /// INFERR_NO_W4: never use w4.cu (tight VRAM then falls back to graph prefill).
    pub no_w4: bool,
    /// INFERR_FORCE_W4: always use w4.cu for K-quant prefill GEMMs (testing).
    pub force_w4: bool,
    /// INFERR_W4V=bm,nt,st: one w4.cu tile shape for every GEMM (tuning; must be in W4_VARIANTS).
    pub w4_variant: Option<(usize, usize, usize)>,
    /// INFERR_CACHE_MB: prompt-cache budget in host RAM.
    pub cache_mb: usize,
}

fn flag(k: &str) -> bool {
    std::env::var_os(k).is_some()
}

fn num<T: std::str::FromStr>(k: &str) -> Option<T> {
    std::env::var(k).ok().and_then(|v| v.parse().ok())
}

pub fn get() -> &'static Settings {
    static S: OnceLock<Settings> = OnceLock::new();
    S.get_or_init(|| Settings {
        verbose: flag("VERBOSE"),
        defs: std::env::var("INFERR_DEFS")
            .unwrap_or_default()
            .replace(';', "\n"),
        mma_min: num("INFERR_MMA_MIN").unwrap_or(8),
        prefill_chunk: num("INFERR_NP"),
        no_gemm: flag("INFERR_NO_GEMM"),
        force_gemm: flag("INFERR_FORCE_GEMM"),
        attn_scalar: flag("INFERR_ATTN_SCALAR"),
        gemm_f32: flag("INFERR_GEMM_F32"),
        spin: flag("INFERR_SPIN"),
        no_w4: flag("INFERR_NO_W4"),
        force_w4: flag("INFERR_FORCE_W4"),
        w4_variant: std::env::var("INFERR_W4V").ok().and_then(|v| {
            let v: Vec<usize> = v.split(',').filter_map(|x| x.parse().ok()).collect();
            (v.len() == 3).then(|| (v[0], v[1], v[2]))
        }),
        cache_mb: num("INFERR_CACHE_MB").unwrap_or(256),
    })
}
