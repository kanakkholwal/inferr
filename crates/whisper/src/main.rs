mod audio;

use audio::RATE;
use inferr_proto::Backend;
use inferr_proto::backend::{
    HealthMessage, ModelOptions, Reply, Result as RpcResult, TranscriptRequest, TranscriptResult,
    TranscriptSegment,
};
use inferr_proto::util::{self, ModelSlot};
use tonic::{Request, Response, Status};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

#[derive(Default)]
struct Whisper {
    ctx: ModelSlot<WhisperContext>,
}

/// Encoder frames for a clip shorter than whisper's 30 s window (1500 frames, 50 per second) plus
/// ~1.3 s of margin. The encoder is the cost on CPU and always ran the full window: an 8 s clip
/// paid for 30 s. INFERR_WHISPER_FULL_CTX keeps the full window (best accuracy on hard audio).
fn audio_ctx(samples: usize) -> Option<i32> {
    if std::env::var_os("INFERR_WHISPER_FULL_CTX").is_some() {
        return None;
    }
    let frames = (samples * 50).div_ceil(RATE as usize) + 64;
    (frames < 1500).then_some(frames as i32)
}

/// VRAM whisper.cpp needs beyond the weights file (context, compute buffers, KV): measured +72 MiB
/// for small and base on the 3050 (small q8_0: 253 MiB file, 324 MiB used). Plus room left for the LLM.
const GPU_EXTRA: usize = 96 << 20;
const GPU_RESERVE: usize = 256 << 20;

/// Whether the model fits on the GPU now. A CPU fallback beats paging VRAM out from under the
/// native LLM on a 4 GB card (Windows pages silently, Linux fails the allocation).
fn gpu_fits(model: &std::path::Path) -> bool {
    let Ok(meta) = std::fs::metadata(model) else {
        return false;
    };
    let need = meta.len() as usize + GPU_EXTRA + GPU_RESERVE;
    let Some(free) = gpu_free() else {
        return false;
    };
    eprintln!(
        "whisper: {} MiB VRAM free, GPU needs {} MiB",
        free >> 20,
        need >> 20
    );
    free >= need
}

/// Free VRAM on GPU 0 across all processes (CUDA builds only). NVML first: on Windows the CUDA
/// query in a fresh process ignored other processes (reported 1875 MiB free with ~290 MiB left).
fn gpu_free() -> Option<usize> {
    #[cfg(feature = "cuda")]
    {
        nvml_free().or_else(ggml_free)
    }
    #[cfg(not(feature = "cuda"))]
    None
}

#[cfg(feature = "cuda")]
fn nvml_free() -> Option<usize> {
    #[repr(C)]
    struct Mem {
        total: u64,
        free: u64,
        used: u64,
    }
    let name = if cfg!(windows) {
        "nvml.dll"
    } else {
        "libnvidia-ml.so.1"
    };
    unsafe {
        let lib = libloading::Library::new(name).ok()?;
        let init: libloading::Symbol<unsafe extern "C" fn() -> i32> =
            lib.get(b"nvmlInit_v2").ok()?;
        let dev: libloading::Symbol<unsafe extern "C" fn(u32, *mut *mut std::ffi::c_void) -> i32> =
            lib.get(b"nvmlDeviceGetHandleByIndex_v2").ok()?;
        let info: libloading::Symbol<unsafe extern "C" fn(*mut std::ffi::c_void, *mut Mem) -> i32> =
            lib.get(b"nvmlDeviceGetMemoryInfo").ok()?;
        let mut h = std::ptr::null_mut();
        let mut m = Mem {
            total: 0,
            free: 0,
            used: 0,
        };
        (init() == 0 && dev(0, &mut h) == 0 && info(h, &mut m) == 0).then_some(m.free as usize)
    }
}

#[cfg(feature = "cuda")]
fn ggml_free() -> Option<usize> {
    unsafe {
        use whisper_rs_sys as s;
        for i in 0..s::ggml_backend_dev_count() {
            let d = s::ggml_backend_dev_get(i);
            if s::ggml_backend_dev_type(d) == s::ggml_backend_dev_type_GGML_BACKEND_DEVICE_TYPE_GPU
            {
                let (mut free, mut total) = (0usize, 0usize);
                s::ggml_backend_dev_memory(d, &mut free, &mut total);
                return Some(free);
            }
        }
    }
    None
}

/// Defaults to half the logical CPUs (physical cores on SMT machines): ggml's spinning
/// worker threads lose throughput when paired on SMT siblings.
fn threads(n: u32) -> i32 {
    if n > 0 {
        return n as i32;
    }
    if let Some(t) = std::env::var("INFERR_WHISPER_THREADS")
        .ok()
        .and_then(|v| v.parse().ok())
    {
        return t;
    }
    std::thread::available_parallelism().map_or(4, |n| (n.get() as i32 / 2).max(1))
}

#[tonic::async_trait]
impl Backend for Whisper {
    async fn health(&self, _: Request<HealthMessage>) -> Result<Response<Reply>, Status> {
        Ok(util::health_ok())
    }

    async fn load_model(&self, req: Request<ModelOptions>) -> Result<Response<RpcResult>, Status> {
        let o = req.get_ref();
        let path = util::model_file(o);
        let gpu = o.cuda && gpu_fits(&path);
        eprintln!(
            "whisper: {} on {}",
            path.display(),
            if gpu { "GPU" } else { "CPU" }
        );
        let mut params = WhisperContextParameters::default();
        params.use_gpu(gpu);
        // flash attention only pays on GPU: on CPU ggml's version was slower (9 s clip: 3.7 -> 4.5 s)
        params.flash_attn(gpu);
        let res =
            tokio::task::spawn_blocking(move || WhisperContext::new_with_params(&path, params))
                .await
                .map_err(|e| Status::internal(e.to_string()))?;
        Ok(match res {
            Ok(ctx) => {
                self.ctx.set(Some(ctx));
                util::ok("loaded")
            }
            Err(e) => util::fail(e.to_string()),
        })
    }

    async fn free(&self, _: Request<HealthMessage>) -> Result<Response<RpcResult>, Status> {
        self.ctx.set(None);
        Ok(util::ok("freed"))
    }

    async fn audio_transcription(
        &self,
        req: Request<TranscriptRequest>,
    ) -> Result<Response<TranscriptResult>, Status> {
        let r = req.into_inner();
        let ctx = self.ctx.clone();
        let out = tokio::task::spawn_blocking(move || transcribe(&ctx, &r))
            .await
            .map_err(|e| Status::internal(e.to_string()))?
            .map_err(|e| Status::internal(format!("{e:#}")))?;
        Ok(Response::new(out))
    }
}

fn transcribe(
    ctx: &ModelSlot<WhisperContext>,
    r: &TranscriptRequest,
) -> anyhow::Result<TranscriptResult> {
    let t0 = std::time::Instant::now();
    let pcm = audio::load_16k_mono(&r.dst)?;
    let t_decode = t0.elapsed();
    ctx.with(|ctx| run(ctx, r, &pcm, t_decode))
}

fn run(
    ctx: &WhisperContext,
    r: &TranscriptRequest,
    pcm: &[f32],
    t_decode: std::time::Duration,
) -> anyhow::Result<TranscriptResult> {
    let mut state = ctx.create_state()?;
    let mut p = FullParams::new(SamplingStrategy::Greedy { best_of: 1 });
    let lang = if r.language.is_empty() {
        "auto"
    } else {
        r.language.as_str()
    };
    p.set_language(Some(lang));
    p.set_translate(r.translate);
    p.set_n_threads(threads(r.threads));
    if !r.prompt.is_empty() {
        p.set_initial_prompt(&r.prompt);
    }
    p.set_temperature(r.temperature);
    if let Some(ctx) = audio_ctx(pcm.len()) {
        p.set_audio_ctx(ctx);
    }
    p.set_print_progress(false);
    p.set_print_realtime(false);
    p.set_print_special(false);
    p.set_print_timestamps(false);
    let t1 = std::time::Instant::now();
    state.full(p, pcm)?;
    eprintln!(
        "whisper: {:.1}s audio, decode {:.2}s, inference {:.2}s ({} threads)",
        pcm.len() as f32 / RATE as f32,
        t_decode.as_secs_f32(),
        t1.elapsed().as_secs_f32(),
        threads(r.threads)
    );
    let mut segments = vec![];
    let mut text = String::new();
    for (i, seg) in state.as_iter().enumerate() {
        let s = seg.to_str_lossy()?.into_owned();
        text.push_str(&s);
        // whisper timestamps are centiseconds; LocalAI carries nanoseconds
        segments.push(TranscriptSegment {
            id: i as i32,
            start: seg.start_timestamp() * 10_000_000,
            end: seg.end_timestamp() * 10_000_000,
            text: s,
            ..Default::default()
        });
    }
    let language = whisper_rs::get_lang_str(state.full_lang_id_from_state())
        .unwrap_or("")
        .to_string();
    Ok(TranscriptResult {
        segments,
        text: text.trim().to_string(),
        language,
        duration: pcm.len() as f32 / RATE as f32,
        ..Default::default()
    })
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    whisper_rs::install_logging_hooks();
    eprintln!("{}", whisper_rs::print_system_info());
    util::serve("inferr-whisper", Whisper::default(), "127.0.0.1:50051").await
}

#[cfg(test)]
mod tests {
    use super::audio_ctx;

    #[test]
    fn audio_ctx_tracks_clip_length() {
        let s = super::RATE as usize;
        assert_eq!(audio_ctx(s * 8), Some(400 + 64));
        assert_eq!(audio_ctx(s * 29), None);
        assert_eq!(audio_ctx(s * 60), None);
    }
}
