use anyhow::Result;
use inferr_cuda::cuda::CudaModel;
use inferr_cuda::engine::{Engine, GenParams};
use inferr_cuda::{gguf::Gguf, tokenizer::Tokenizer};
use serde_json::{Value, json};
use tokio::sync::mpsc::UnboundedSender;

pub enum Event {
    Text(String),
    Done(Value),
    Error(String),
}

pub struct ChatJob {
    pub msgs: Vec<(String, String)>,
    pub params: GenParams,
    pub thinking: bool,
    pub tx: UnboundedSender<Event>,
}

/// The native CUDA model on its own thread: CUDA graphs and the engine's caches are not
/// `Send`, and one GPU stream serves requests one at a time anyway.
pub struct Llm {
    pub id: String,
    jobs: std::sync::mpsc::Sender<ChatJob>,
}

impl Llm {
    pub fn start(path: &str, ctx: usize) -> Result<Self> {
        let id = std::path::Path::new(path)
            .file_stem()
            .and_then(|s| s.to_str())
            .unwrap_or("model")
            .to_string();
        let (jobs, rx) = std::sync::mpsc::channel::<ChatJob>();
        let (ready_tx, ready_rx) = std::sync::mpsc::channel::<Result<()>>();
        let path = path.to_string();
        std::thread::spawn(move || {
            let init = || -> Result<(Engine, Tokenizer)> {
                let g = Gguf::open(path.as_ref())?;
                let tok = Tokenizer::from_gguf(&g)?;
                let mut e = Engine::new(CudaModel::load(&g, ctx)?, &tok)?;
                e.warm_up()?;
                Ok((e, tok))
            };
            match init() {
                Ok((mut e, tok)) => {
                    let _ = ready_tx.send(Ok(()));
                    for job in rx {
                        if let Err(err) = run(&mut e, &tok, &job) {
                            let _ = job.tx.send(Event::Error(format!("{err:#}")));
                        }
                    }
                }
                Err(err) => {
                    let _ = ready_tx.send(Err(err));
                }
            }
        });
        ready_rx.recv()??;
        Ok(Self { id, jobs })
    }

    pub fn submit(&self, job: ChatJob) -> Result<()> {
        self.jobs
            .send(job)
            .map_err(|_| anyhow::anyhow!("LLM worker stopped"))
    }
}

fn run(e: &mut Engine, tok: &Tokenizer, job: &ChatJob) -> Result<()> {
    let ids = tok.encode(&e.chat_prompt(&job.msgs, job.thinking));
    let mut p = job.params.clone();
    // the system message is shared across conversations: give it its own cache snapshot
    if job.msgs.len() > 1 && job.msgs[0].0 == "system" {
        p.cache_points
            .push(tok.encode(&e.chat_head(&job.msgs[..1], job.thinking)).len());
    }
    let mut pending: Vec<u8> = vec![];
    let st = e.generate(&ids, &p, |t| {
        pending.extend(tok.decode_bytes(t));
        // emit only complete UTF-8 so multi-byte characters are never split across chunks
        let valid = match std::str::from_utf8(&pending) {
            Ok(v) => v.len(),
            Err(err) => err.valid_up_to(),
        };
        if valid == 0 {
            return true;
        }
        let piece = String::from_utf8_lossy(&pending[..valid]).into_owned();
        pending.drain(..valid);
        job.tx.send(Event::Text(piece)).is_ok()
    })?;
    let fresh = (st.prompt_tokens - st.reused_tokens) as f64;
    eprintln!(
        "chat: prompt {} (reused {}) gen {} | prefill {:.0} tok/s decode {:.1} tok/s",
        st.prompt_tokens,
        st.reused_tokens,
        st.gen_tokens,
        fresh / st.prefill_s.max(1e-9),
        st.gen_tokens as f64 / st.decode_s.max(1e-9)
    );
    let _ = job.tx.send(Event::Done(json!({
        "prompt_tokens": st.prompt_tokens, "completion_tokens": st.gen_tokens,
        "total_tokens": st.prompt_tokens + st.gen_tokens,
        "inferr": {"reused_prompt_tokens": st.reused_tokens, "cached_prompt_tokens": st.cached_tokens,
            "prefill_tok_s": fresh / st.prefill_s.max(1e-9),
            "decode_tok_s": st.gen_tokens as f64 / st.decode_s.max(1e-9), "steps": st.steps}
    })));
    Ok(())
}
