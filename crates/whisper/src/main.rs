mod audio;

use inferr_proto::backend::{
    HealthMessage, ModelOptions, Reply, Result as RpcResult, TranscriptRequest, TranscriptResult,
    TranscriptSegment,
};
use inferr_proto::{Backend, BackendServer};
use std::sync::{Arc, Mutex};
use tonic::{Request, Response, Status};
use whisper_rs::{FullParams, SamplingStrategy, WhisperContext, WhisperContextParameters};

#[derive(Default)]
struct Whisper {
    ctx: Arc<Mutex<Option<WhisperContext>>>,
}

fn model_path(o: &ModelOptions) -> String {
    if !o.model_file.is_empty() {
        o.model_file.clone()
    } else {
        std::path::Path::new(&o.model_path)
            .join(&o.model)
            .to_string_lossy()
            .into_owned()
    }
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
        Ok(Response::new(Reply {
            message: b"OK".to_vec(),
            ..Default::default()
        }))
    }

    async fn load_model(&self, req: Request<ModelOptions>) -> Result<Response<RpcResult>, Status> {
        let path = model_path(req.get_ref());
        let mut params = WhisperContextParameters::default();
        params.use_gpu(cfg!(feature = "cuda"));
        let res =
            tokio::task::spawn_blocking(move || WhisperContext::new_with_params(&path, params))
                .await
                .map_err(|e| Status::internal(e.to_string()))?;
        let (success, message) = match res {
            Ok(ctx) => {
                *self.ctx.lock().unwrap() = Some(ctx);
                (true, "loaded".to_string())
            }
            Err(e) => (false, e.to_string()),
        };
        Ok(Response::new(RpcResult {
            success,
            message,
            ..Default::default()
        }))
    }

    async fn free(&self, _: Request<HealthMessage>) -> Result<Response<RpcResult>, Status> {
        *self.ctx.lock().unwrap() = None;
        Ok(Response::new(RpcResult {
            success: true,
            ..Default::default()
        }))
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
    ctx: &Mutex<Option<WhisperContext>>,
    r: &TranscriptRequest,
) -> anyhow::Result<TranscriptResult> {
    let t0 = std::time::Instant::now();
    let pcm = audio::load_16k_mono(&r.dst)?;
    let t_decode = t0.elapsed();
    let guard = ctx.lock().unwrap();
    let ctx = guard
        .as_ref()
        .ok_or_else(|| anyhow::anyhow!("no model loaded"))?;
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
    p.set_print_progress(false);
    p.set_print_realtime(false);
    p.set_print_special(false);
    p.set_print_timestamps(false);
    let t1 = std::time::Instant::now();
    state.full(p, &pcm)?;
    eprintln!(
        "whisper: {:.1}s audio, decode {:.2}s, inference {:.2}s ({} threads)",
        pcm.len() as f32 / 16_000.0,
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
        duration: pcm.len() as f32 / 16_000.0,
        ..Default::default()
    })
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    whisper_rs::install_logging_hooks();
    eprintln!("{}", whisper_rs::print_system_info());
    let addr = inferr_proto::addr_arg("127.0.0.1:50051").parse()?;
    eprintln!("inferr-whisper listening on {addr}");
    tonic::transport::Server::builder()
        .add_service(BackendServer::new(Whisper::default()))
        .serve(addr)
        .await?;
    Ok(())
}
