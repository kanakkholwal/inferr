mod llm;
mod manager;
mod registry;

use anyhow::{Context, Result};
use axum::extract::{DefaultBodyLimit, Multipart, State};
use axum::http::{StatusCode, header};
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use inferr_backends::backend::{TranscriptRequest, TtsRequest};
use inferr_cuda::engine::GenParams;
use llm::{ChatJob, Event, Llm};
use manager::Manager;
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::{Duration, SystemTime, UNIX_EPOCH};
use tokio_stream::StreamExt;
use tokio_stream::wrappers::UnboundedReceiverStream;

struct App {
    llm: Option<Llm>,
    mgr: Arc<Manager>,
}

type Shared = Arc<App>;

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn err(code: StatusCode, msg: impl std::fmt::Display) -> Response {
    (code, Json(json!({"error": {"message": msg.to_string()}}))).into_response()
}

/// Unique scratch path for audio handed to backends (they take file paths, as in LocalAI).
fn scratch(ext: &str) -> PathBuf {
    static N: AtomicU64 = AtomicU64::new(0);
    let dir = std::env::temp_dir().join("inferr");
    let _ = std::fs::create_dir_all(&dir);
    dir.join(format!(
        "{}-{}-{}.{ext}",
        std::process::id(),
        now(),
        N.fetch_add(1, Ordering::Relaxed)
    ))
}

async fn models(State(app): State<Shared>) -> Json<Value> {
    let mut data: Vec<Value> = vec![];
    if let Some(l) = &app.llm {
        data.push(
            json!({"id": l.id, "object": "model", "owned_by": "inferr", "backend": "native-cuda"}),
        );
    }
    for m in app.mgr.models() {
        data.push(
            json!({"id": m.name, "object": "model", "owned_by": "inferr", "backend": m.backend}),
        );
    }
    Json(json!({"object": "list", "data": data}))
}

/// Text of an OpenAI message `content`: a string, or the text parts of a content array.
fn content_text(c: &Value) -> String {
    match c {
        Value::String(s) => s.clone(),
        Value::Array(parts) => parts
            .iter()
            .filter_map(|p| p["text"].as_str())
            .collect::<Vec<_>>()
            .join("\n"),
        _ => String::new(),
    }
}

async fn chat(State(app): State<Shared>, Json(req): Json<Value>) -> Response {
    let Some(llm) = &app.llm else {
        return err(
            StatusCode::NOT_FOUND,
            "no chat model loaded (start with -m model.gguf)",
        );
    };
    let Some(arr) = req["messages"].as_array() else {
        return err(StatusCode::BAD_REQUEST, "messages must be an array");
    };
    let msgs: Vec<(String, String)> = arr
        .iter()
        .map(|m| {
            (
                m["role"].as_str().unwrap_or("user").to_string(),
                content_text(&m["content"]),
            )
        })
        .collect();
    let params = GenParams {
        max_tokens: req["max_tokens"]
            .as_u64()
            .or(req["max_completion_tokens"].as_u64())
            .unwrap_or(1024) as usize,
        temperature: req["temperature"].as_f64().unwrap_or(0.0) as f32,
        top_p: req["top_p"].as_f64().unwrap_or(1.0) as f32,
        top_k: req["top_k"].as_u64().unwrap_or(40) as usize,
        spec: req["speculative"].as_bool().unwrap_or(true),
        seed: req["seed"].as_u64().unwrap_or(0x9e3779b97f4a7c15),
        cache_points: vec![],
    };
    let (tx, rx) = tokio::sync::mpsc::unbounded_channel();
    let job = ChatJob {
        msgs,
        params,
        thinking: req["enable_thinking"].as_bool().unwrap_or(false),
        tx,
    };
    if let Err(e) = llm.submit(job) {
        return err(StatusCode::SERVICE_UNAVAILABLE, e);
    }
    let (id, created, model) = (format!("chatcmpl-{}", now()), now(), llm.id.clone());
    if req["stream"].as_bool().unwrap_or(false) {
        let stream = UnboundedReceiverStream::new(rx).map(move |ev| {
            let body = match ev {
                Event::Text(t) => json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                    "choices": [{"index": 0, "delta": {"content": t}, "finish_reason": null}]}),
                Event::Done(usage) => json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model,
                    "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": usage}),
                Event::Error(e) => json!({"error": {"message": e}}),
            };
            Ok::<_, std::convert::Infallible>(SseEvent::default().data(body.to_string()))
        });
        let done = tokio_stream::once(Ok(SseEvent::default().data("[DONE]")));
        return Sse::new(stream.chain(done)).into_response();
    }
    let mut rx = rx;
    let mut text = String::new();
    while let Some(ev) = rx.recv().await {
        match ev {
            Event::Text(t) => text.push_str(&t),
            Event::Error(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, e),
            Event::Done(usage) => {
                return Json(json!({"id": id, "object": "chat.completion", "created": created, "model": model,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}],
                    "usage": usage}))
                .into_response();
            }
        }
    }
    err(
        StatusCode::INTERNAL_SERVER_ERROR,
        "LLM worker dropped the request",
    )
}

/// OpenAI `POST /v1/audio/transcriptions` (multipart: file, model, language, prompt,
/// temperature, response_format = json | text | verbose_json).
async fn transcriptions(State(app): State<Shared>, mut form: Multipart) -> Response {
    let (mut audio, mut ext, mut fields) =
        (None, "wav".to_string(), std::collections::HashMap::new());
    while let Ok(Some(f)) = form.next_field().await {
        let name = f.name().unwrap_or("").to_string();
        if name == "file" {
            if let Some(e) = f
                .file_name()
                .and_then(|n| n.rsplit_once('.'))
                .map(|(_, e)| e.to_string())
            {
                ext = e;
            }
            audio = f.bytes().await.ok();
        } else if let Ok(v) = f.text().await {
            fields.insert(name, v);
        }
    }
    let Some(audio) = audio else {
        return err(StatusCode::BAD_REQUEST, "missing file");
    };
    let Some(cfg) = app
        .mgr
        .pick(fields.get("model").map(|s| s.as_str()), "transcript")
        .cloned()
    else {
        return err(StatusCode::NOT_FOUND, "no speech-to-text model configured");
    };
    let path = scratch(&ext);
    if let Err(e) = std::fs::write(&path, &audio) {
        return err(StatusCode::INTERNAL_SERVER_ERROR, e);
    }
    let res = async {
        let b = app.mgr.get(&cfg).await?;
        b.transcribe(TranscriptRequest {
            dst: path.to_string_lossy().into_owned(),
            language: fields.get("language").cloned().unwrap_or_default(),
            prompt: fields.get("prompt").cloned().unwrap_or_default(),
            temperature: fields
                .get("temperature")
                .and_then(|t| t.parse().ok())
                .unwrap_or(0.0),
            ..Default::default()
        })
        .await
    }
    .await;
    let _ = std::fs::remove_file(&path);
    let r = match res {
        Ok(r) => r,
        Err(e) => return err(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")),
    };
    match fields.get("response_format").map(|s| s.as_str()) {
        Some("text") => r.text.into_response(),
        Some("verbose_json") => {
            let segs: Vec<Value> = r
                .segments
                .iter()
                .map(|s| {
                    json!({"id": s.id, "start": s.start as f64 / 1e9,
                "end": s.end as f64 / 1e9, "text": s.text})
                })
                .collect();
            Json(json!({"task": "transcribe", "language": r.language, "duration": r.duration, "text": r.text,
                "segments": segs}))
            .into_response()
        }
        _ => Json(json!({"text": r.text})).into_response(),
    }
}

/// OpenAI `POST /v1/audio/speech` ({model, input, voice, speed}); always returns WAV.
async fn speech(State(app): State<Shared>, Json(req): Json<Value>) -> Response {
    let Some(input) = req["input"].as_str() else {
        return err(StatusCode::BAD_REQUEST, "missing input");
    };
    let Some(cfg) = app.mgr.pick(req["model"].as_str(), "tts").cloned() else {
        return err(StatusCode::NOT_FOUND, "no text-to-speech model configured");
    };
    let path = scratch("wav");
    let mut params = std::collections::HashMap::new();
    if let Some(s) = req["speed"].as_f64() {
        params.insert("speed".to_string(), s.to_string());
    }
    let res = async {
        let b = app.mgr.get(&cfg).await?;
        b.tts(TtsRequest {
            text: input.to_string(),
            voice: req["voice"].as_str().unwrap_or("").to_string(),
            dst: path.to_string_lossy().into_owned(),
            params,
            ..Default::default()
        })
        .await?;
        Ok::<_, anyhow::Error>(std::fs::read(&path)?)
    }
    .await;
    let _ = std::fs::remove_file(&path);
    match res {
        Ok(wav) => ([(header::CONTENT_TYPE, "audio/wav")], wav).into_response(),
        Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")),
    }
}

fn default_models_dir() -> PathBuf {
    let base = std::env::var_os("LOCALAPPDATA")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("."));
    base.join("inferr").join("models")
}

const USAGE: &str =
    "usage: serve [-m chat.gguf] [--models DIR] [--port 8090] [-c ctx] [--idle-secs 300]";

#[tokio::main]
async fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut model, mut port, mut ctx) = (None::<String>, 8090u16, 8192usize);
    let (mut dir, mut idle) = (default_models_dir(), 300u64);
    while let Some(a) = args.next() {
        match a.as_str() {
            "-m" => model = Some(args.next().context("-m")?),
            "--models" => dir = args.next().context("--models")?.into(),
            "--port" => port = args.next().context("--port")?.parse()?,
            "-c" => ctx = args.next().context("-c")?.parse()?,
            "--idle-secs" => idle = args.next().context("--idle-secs")?.parse()?,
            _ => anyhow::bail!(USAGE),
        }
    }
    let cfgs = registry::load_dir(&dir)?;
    for c in &cfgs {
        eprintln!(
            "model {} -> backend {} ({})",
            c.name,
            c.backend,
            c.model_file(&dir).display()
        );
    }
    let mgr = Manager::new(cfgs, dir, Duration::from_secs(idle));
    let llm = match model {
        Some(path) => {
            let l = tokio::task::spawn_blocking(move || Llm::start(&path, ctx)).await??;
            eprintln!("chat model {} loaded (native CUDA, ctx {ctx})", l.id);
            Some(l)
        }
        None => None,
    };
    tokio::spawn(mgr.clone().reap());
    let app = Arc::new(App {
        llm,
        mgr: mgr.clone(),
    });
    let router = Router::new()
        .route("/v1/models", get(models))
        .route("/v1/chat/completions", post(chat))
        .route("/v1/audio/transcriptions", post(transcriptions))
        .route("/v1/audio/speech", post(speech))
        .layer(DefaultBodyLimit::max(200 << 20))
        .with_state(app);
    let listener = tokio::net::TcpListener::bind(("127.0.0.1", port)).await?;
    eprintln!("inferr serving on http://127.0.0.1:{port}/v1");
    axum::serve(listener, router)
        .with_graceful_shutdown(async {
            let _ = tokio::signal::ctrl_c().await;
        })
        .await?;
    mgr.shutdown_all().await;
    Ok(())
}
