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
    /// INFERR_GEMM_F32: fp32 GEMM accumulation everywhere (default fp16 where safe).
    pub gemm_f32: bool,
    /// INFERR_MMQ / INFERR_MMQ1: int8 GEMM kernels instead of cuBLAS (slower; experiment).
    pub mmq: bool,
    pub mmq1: bool,
    /// INFERR_MK=1: megakernel decode (slower; experiment).
    pub megakernel: bool,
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
        gemm_f32: flag("INFERR_GEMM_F32"),
        mmq: flag("INFERR_MMQ"),
        mmq1: flag("INFERR_MMQ1"),
        megakernel: std::env::var("INFERR_MK").is_ok_and(|v| v == "1"),
        cache_mb: num("INFERR_CACHE_MB").unwrap_or(256),
    })
}
