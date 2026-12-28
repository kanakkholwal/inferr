mod api_audio;
mod api_chat;
mod chat;
mod llm;
mod manager;
mod registry;

use anyhow::{Context, Result};
use axum::extract::DefaultBodyLimit;
use axum::http::StatusCode;
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use axum::{Json, Router};
use chat::{ChatBackend, RemoteChat};
use llm::Llm;
use manager::Manager;
use serde_json::json;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, SystemTime, UNIX_EPOCH};

pub struct App {
    /// Chat-capable models: the native CUDA engine (if loaded) first, then backend models.
    pub chats: Vec<Arc<dyn ChatBackend>>,
    pub mgr: Arc<Manager>,
}

pub type Shared = Arc<App>;

pub fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

pub fn err(code: StatusCode, msg: impl std::fmt::Display) -> Response {
    (code, Json(json!({"error": {"message": msg.to_string()}}))).into_response()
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
    let mut chats: Vec<Arc<dyn ChatBackend>> = vec![];
    if let Some(path) = model {
        let l = tokio::task::spawn_blocking(move || Llm::start(&path, ctx)).await??;
        eprintln!("chat model {} loaded (native CUDA, ctx {ctx})", l.id);
        chats.push(Arc::new(l));
    }
    for cfg in mgr.models().iter().filter(|m| m.serves("chat")) {
        chats.push(Arc::new(RemoteChat::new(cfg.clone(), mgr.clone())));
    }
    tokio::spawn(mgr.clone().reap());
    let app = Arc::new(App {
        chats,
        mgr: mgr.clone(),
    });
    let router = Router::new()
        .route("/v1/models", get(api_chat::models))
        .route("/v1/chat/completions", post(api_chat::chat))
        .route("/v1/audio/transcriptions", post(api_audio::transcriptions))
        .route("/v1/audio/speech", post(api_audio::speech))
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
