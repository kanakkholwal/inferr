//! LocalAI-protocol chat backend that runs llama.cpp's `llama-server` and forwards requests to its
//! OpenAI endpoint. Covers every architecture llama.cpp supports, any GPU it supports (Vulkan,
//! Metal, CPU builds) and image input through a multimodal projector (`mmproj`).

use inferr_proto::backend::{
    ChatDelta, HealthMessage, ModelOptions, PredictOptions, Reply, Result as RpcResult,
};
use inferr_proto::{Backend, util};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader};
use std::path::{Path, PathBuf};
use std::process::{Child, Command};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};
use tokio::sync::mpsc;
use tokio_stream::wrappers::ReceiverStream;
use tonic::{Request, Response, Status};

/// What tonic's default stubs expect from server-streaming RPCs.
type ReplyStream =
    std::pin::Pin<Box<dyn tokio_stream::Stream<Item = Result<Reply, Status>> + Send>>;

struct Server {
    child: Child,
    url: String,
}

impl Drop for Server {
    fn drop(&mut self) {
        let _ = self.child.kill();
    }
}

#[derive(Default)]
struct LlamaCpp {
    srv: Arc<Mutex<Option<Server>>>,
}

/// `server:<path>` option, INFERR_LLAMA_SERVER, `llama-server` beside this exe, else PATH.
fn server_exe(o: &ModelOptions) -> PathBuf {
    if let Some(p) = o.options.iter().find_map(|s| s.strip_prefix("server:")) {
        return p.into();
    }
    if let Some(p) = std::env::var_os("INFERR_LLAMA_SERVER") {
        return p.into();
    }
    let name = format!("llama-server{}", std::env::consts::EXE_SUFFIX);
    let beside = std::env::current_exe()
        .ok()
        .and_then(|e| e.parent().map(|d| d.join(&name)));
    beside.filter(|p| p.exists()).unwrap_or_else(|| name.into())
}

fn start(o: &ModelOptions) -> anyhow::Result<Server> {
    let model = util::model_file(o);
    let port = std::net::TcpListener::bind("127.0.0.1:0")?
        .local_addr()?
        .port();
    let mut cmd = Command::new(server_exe(o));
    cmd.arg("-m").arg(&model).args([
        "--host",
        "127.0.0.1",
        "--port",
        &port.to_string(),
        "--jinja",
    ]);
    cmd.args([
        "-ngl",
        &(if o.ngpu_layers != 0 {
            o.ngpu_layers
        } else {
            99
        })
        .to_string(),
    ]);
    if o.context_size > 0 {
        cmd.args(["-c", &o.context_size.to_string()]);
    }
    if !o.mm_proj.is_empty() {
        let p = Path::new(&o.mm_proj);
        let p = if p.is_absolute() {
            p.to_path_buf()
        } else {
            model.parent().unwrap_or(Path::new(".")).join(p)
        };
        cmd.arg("--mmproj").arg(p);
    }
    // `arg:<flag>` options pass straight through (e.g. arg:--flash-attn)
    cmd.args(o.options.iter().filter_map(|s| s.strip_prefix("arg:")));
    let child = cmd.spawn()?;
    let srv = Server {
        child,
        url: format!("http://127.0.0.1:{port}"),
    };
    let deadline = Instant::now() + Duration::from_secs(180);
    loop {
        if ureq::get(&format!("{}/health", srv.url)).call().is_ok() {
            return Ok(srv);
        }
        if Instant::now() > deadline {
            anyhow::bail!("llama-server did not become healthy");
        }
        std::thread::sleep(Duration::from_millis(200));
    }
}

/// OpenAI chat body from LocalAI PredictOptions; images go onto the last user message.
fn chat_body(p: &PredictOptions, stream: bool) -> Value {
    let mut messages: Vec<Value> = p
        .messages
        .iter()
        .map(|m| json!({"role": m.role, "content": m.content}))
        .collect();
    if messages.is_empty() {
        messages.push(json!({"role": "user", "content": p.prompt}));
    }
    if !p.images.is_empty() {
        if let Some(last) = messages.iter_mut().rev().find(|m| m["role"] == "user") {
            let mut parts = vec![json!({"type": "text", "text": last["content"]})];
            for img in &p.images {
                let url = if img.starts_with("data:") {
                    img.clone()
                } else {
                    format!("data:image/png;base64,{img}")
                };
                parts.push(json!({"type": "image_url", "image_url": {"url": url}}));
            }
            last["content"] = Value::Array(parts);
        }
    }
    let mut b = json!({"messages": messages, "stream": stream, "temperature": p.temperature, "top_p": p.top_p});
    if p.tokens > 0 {
        b["max_tokens"] = json!(p.tokens);
    }
    if p.top_k > 0 {
        b["top_k"] = json!(p.top_k);
    }
    if p.seed != 0 {
        b["seed"] = json!(p.seed);
    }
    if stream {
        b["stream_options"] = json!({"include_usage": true});
    }
    // LocalAI passes per-request template switches in Metadata; off unless asked, like the native path
    let thinking = p
        .metadata
        .get("enable_thinking")
        .is_some_and(|v| v == "true");
    b["chat_template_kwargs"] = json!({"enable_thinking": thinking});
    b
}

fn delta_reply(content: &str, reasoning: &str) -> Reply {
    Reply {
        message: content.as_bytes().to_vec(),
        chat_deltas: vec![ChatDelta {
            content: content.to_string(),
            reasoning_content: reasoning.to_string(),
            ..Default::default()
        }],
        ..Default::default()
    }
}

/// Streams one completion, calling `emit` per delta and once with final token counts.
fn stream_chat(url: &str, body: &Value, mut emit: impl FnMut(Reply) -> bool) -> anyhow::Result<()> {
    let resp = ureq::post(&format!("{url}/v1/chat/completions"))
        .header("Content-Type", "application/json")
        .send(body.to_string())?;
    let reader = BufReader::new(resp.into_body().into_reader());
    for line in reader.lines() {
        let line = line?;
        let Some(data) = line.strip_prefix("data: ") else {
            continue;
        };
        if data == "[DONE]" {
            break;
        }
        let v: Value = serde_json::from_str(data)?;
        let d = &v["choices"][0]["delta"];
        let (t, r) = (
            d["content"].as_str().unwrap_or(""),
            d["reasoning_content"].as_str().unwrap_or(""),
        );
        if (!t.is_empty() || !r.is_empty()) && !emit(delta_reply(t, r)) {
            return Ok(());
        }
        if let Some(u) = v.get("usage").filter(|u| u.is_object()) {
            let usage = Reply {
                tokens: u["completion_tokens"].as_i64().unwrap_or(0) as i32,
                prompt_tokens: u["prompt_tokens"].as_i64().unwrap_or(0) as i32,
                ..Default::default()
            };
            emit(usage);
        }
    }
    Ok(())
}

impl LlamaCpp {
    fn url(&self) -> Result<String, Status> {
        let g = self.srv.lock().unwrap_or_else(|e| e.into_inner());
        g.as_ref()
            .map(|s| s.url.clone())
            .ok_or_else(|| Status::failed_precondition("no model loaded"))
    }
}

#[tonic::async_trait]
impl Backend for LlamaCpp {
    async fn health(&self, _: Request<HealthMessage>) -> Result<Response<Reply>, Status> {
        Ok(util::health_ok())
    }

    async fn load_model(&self, req: Request<ModelOptions>) -> Result<Response<RpcResult>, Status> {
        let o = req.into_inner();
        let started = tokio::task::spawn_blocking(move || start(&o))
            .await
            .map_err(|e| Status::internal(e.to_string()))?;
        Ok(match started {
            Ok(s) => {
                *self.srv.lock().unwrap_or_else(|e| e.into_inner()) = Some(s);
                util::ok("loaded")
            }
            Err(e) => util::fail(format!("{e:#}")),
        })
    }

    async fn free(&self, _: Request<HealthMessage>) -> Result<Response<RpcResult>, Status> {
        *self.srv.lock().unwrap_or_else(|e| e.into_inner()) = None;
        Ok(util::ok("freed"))
    }

    async fn predict(&self, req: Request<PredictOptions>) -> Result<Response<Reply>, Status> {
        let (url, body) = (self.url()?, chat_body(req.get_ref(), true));
        let out = tokio::task::spawn_blocking(move || {
            let (mut text, mut last) = (String::new(), Reply::default());
            stream_chat(&url, &body, |r| {
                text.push_str(&String::from_utf8_lossy(&r.message));
                if r.tokens > 0 {
                    last = r;
                }
                true
            })
            .map(|_| Reply {
                message: text.into_bytes(),
                ..last
            })
        })
        .await
        .map_err(|e| Status::internal(e.to_string()))?
        .map_err(|e| Status::internal(format!("{e:#}")))?;
        Ok(Response::new(out))
    }

    async fn predict_stream(
        &self,
        req: Request<PredictOptions>,
    ) -> Result<Response<ReplyStream>, Status> {
        let (url, body) = (self.url()?, chat_body(req.get_ref(), true));
        let (tx, rx) = mpsc::channel(64);
        tokio::task::spawn_blocking(move || {
            let res = stream_chat(&url, &body, |r| tx.blocking_send(Ok(r)).is_ok());
            if let Err(e) = res {
                let _ = tx.blocking_send(Err(Status::internal(format!("{e:#}"))));
            }
        });
        Ok(Response::new(Box::pin(ReceiverStream::new(rx))))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    util::serve("inferr-llamacpp", LlamaCpp::default(), "127.0.0.1:50053").await
}
