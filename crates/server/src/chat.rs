use crate::manager::Manager;
use crate::registry::ModelCfg;
use anyhow::Result;
use inferr_backends::backend::{Message, PredictOptions};
use serde_json::{Value, json};
use std::sync::Arc;
use tokio::sync::mpsc::{UnboundedReceiver, UnboundedSender, unbounded_channel};

pub enum Event {
    Text(String),
    /// Final usage block (OpenAI `usage` shape, plus `inferr` stats when known).
    Done(Value),
    Error(String),
}

/// Sampling and length settings, backend-neutral (the native engine maps them to GenParams).
#[derive(Clone, Debug)]
pub struct ChatParams {
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,
    pub top_k: usize,
    pub seed: u64,
    pub speculative: bool,
    pub thinking: bool,
}

pub struct ChatRequest {
    /// (role, text) pairs in order.
    pub messages: Vec<(String, String)>,
    /// images of the conversation (data URIs), attached to the last user turn
    pub images: Vec<String>,
    pub params: ChatParams,
}

/// Anything that can answer a chat: the in-process CUDA engine or a backend process.
/// Generation streams back as `Event`s; dropping the receiver cancels it.
pub trait ChatBackend: Send + Sync {
    fn id(&self) -> &str;
    fn kind(&self) -> &str;
    /// Accepts image input.
    fn vision(&self) -> bool {
        false
    }
    fn start(&self, req: ChatRequest) -> Result<UnboundedReceiver<Event>>;
}

/// Chat served by a LocalAI-protocol backend through `PredictStream`, with the backend's own
/// chat template (`UseTokenizerTemplate`).
pub struct RemoteChat {
    cfg: ModelCfg,
    mgr: Arc<Manager>,
}

impl RemoteChat {
    pub fn new(cfg: ModelCfg, mgr: Arc<Manager>) -> Self {
        Self { cfg, mgr }
    }
}

impl ChatBackend for RemoteChat {
    fn id(&self) -> &str {
        &self.cfg.name
    }

    fn kind(&self) -> &str {
        &self.cfg.backend
    }

    fn vision(&self) -> bool {
        self.cfg.serves("vision")
    }

    fn start(&self, req: ChatRequest) -> Result<UnboundedReceiver<Event>> {
        let (tx, rx) = unbounded_channel();
        let (cfg, mgr) = (self.cfg.clone(), self.mgr.clone());
        tokio::spawn(async move {
            if let Err(e) = remote_stream(&cfg, &mgr, req, &tx).await {
                let _ = tx.send(Event::Error(format!("{e:#}")));
            }
        });
        Ok(rx)
    }
}

async fn remote_stream(
    cfg: &ModelCfg,
    mgr: &Manager,
    req: ChatRequest,
    tx: &UnboundedSender<Event>,
) -> Result<()> {
    let backend = mgr.get(cfg).await?;
    let p = &req.params;
    let opts = PredictOptions {
        messages: req
            .messages
            .iter()
            .map(|(role, content)| Message {
                role: role.clone(),
                content: content.clone(),
                ..Default::default()
            })
            .collect(),
        images: req.images.clone(),
        metadata: [("enable_thinking".to_string(), p.thinking.to_string())].into(),
        use_tokenizer_template: true,
        tokens: p.max_tokens as i32,
        temperature: p.temperature,
        top_p: p.top_p,
        top_k: p.top_k as i32,
        seed: p.seed as i32,
        ..Default::default()
    };
    let mut stream = backend.predict_stream(opts).await?;
    let (mut prompt_tokens, mut gen_tokens) = (0, 0);
    let mut in_think = false;
    while let Some(reply) = stream.message().await? {
        let text = if reply.chat_deltas.is_empty() {
            String::from_utf8_lossy(&reply.message).into_owned()
        } else {
            // reasoning arrives in its own field; keep it inline in <think> tags like the native path
            let mut t = String::new();
            for d in &reply.chat_deltas {
                if !d.reasoning_content.is_empty() {
                    if !in_think {
                        t.push_str("<think>");
                        in_think = true;
                    }
                    t.push_str(&d.reasoning_content);
                }
                if !d.content.is_empty() {
                    if in_think {
                        t.push_str("</think>");
                        in_think = false;
                    }
                    t.push_str(&d.content);
                }
            }
            t
        };
        prompt_tokens = prompt_tokens.max(reply.prompt_tokens);
        gen_tokens = gen_tokens.max(reply.tokens);
        if !text.is_empty() && tx.send(Event::Text(text)).is_err() {
            return Ok(());
        }
    }
    let _ = tx.send(Event::Done(
        json!({"prompt_tokens": prompt_tokens, "completion_tokens": gen_tokens,
        "total_tokens": prompt_tokens + gen_tokens}),
    ));
    Ok(())
}
