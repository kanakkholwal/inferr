use anyhow::{Context, Result};
use inferr_cuda::cuda::CudaModel;
use inferr_cuda::engine::{Engine, GenParams};
use inferr_cuda::{gguf::Gguf, tokenizer::Tokenizer};
use serde_json::{Value, json};
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::time::{SystemTime, UNIX_EPOCH};

fn read_request(s: &mut TcpStream) -> Result<(String, String, Vec<u8>)> {
    let mut r = BufReader::new(s.try_clone()?);
    let mut line = String::new();
    r.read_line(&mut line)?;
    let mut parts = line.split_whitespace();
    let method = parts.next().unwrap_or("").to_string();
    let path = parts.next().unwrap_or("").to_string();
    let mut len = 0usize;
    loop {
        let mut h = String::new();
        r.read_line(&mut h)?;
        let h = h.trim_end();
        if h.is_empty() {
            break;
        }
        if let Some((k, v)) = h.split_once(':') {
            if k.eq_ignore_ascii_case("content-length") {
                len = v.trim().parse().unwrap_or(0);
            }
        }
    }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    Ok((method, path, body))
}

fn respond(s: &mut TcpStream, code: u16, body: &Value) -> Result<()> {
    let b = body.to_string();
    write!(
        s,
        "HTTP/1.1 {code} OK\r\nContent-Type: application/json\r\nAccess-Control-Allow-Origin: *\r\nContent-Length: {}\r\nConnection: close\r\n\r\n{b}",
        b.len()
    )?;
    Ok(())
}

fn now() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|d| d.as_secs())
        .unwrap_or(0)
}

fn handle(e: &mut Engine, tok: &Tokenizer, model_id: &str, s: &mut TcpStream) -> Result<()> {
    let (method, path, body) = read_request(s)?;
    match (method.as_str(), path.as_str()) {
        ("OPTIONS", _) => {
            write!(
                s,
                "HTTP/1.1 204 No Content\r\nAccess-Control-Allow-Origin: *\r\nAccess-Control-Allow-Headers: *\r\nAccess-Control-Allow-Methods: GET, POST, OPTIONS\r\nContent-Length: 0\r\n\r\n"
            )?;
        }
        ("GET", "/v1/models") => {
            respond(
                s,
                200,
                &json!({"object": "list", "data": [{"id": model_id, "object": "model", "owned_by": "inferr"}]}),
            )?;
        }
        ("POST", "/v1/chat/completions") => {
            let req: Value = serde_json::from_slice(&body).context("bad json")?;
            let msgs: Vec<(String, String)> = req["messages"]
                .as_array()
                .context("messages")?
                .iter()
                .map(|m| {
                    (
                        m["role"].as_str().unwrap_or("user").to_string(),
                        m["content"].as_str().unwrap_or("").to_string(),
                    )
                })
                .collect();
            let p = GenParams {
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
            let thinking = req["enable_thinking"].as_bool().unwrap_or(false);
            let stream = req["stream"].as_bool().unwrap_or(false);
            let ids = tok.encode(&e.chat_prompt(&msgs, thinking));
            let mut p = p;
            // the system message is shared across conversations: give it its own cache snapshot
            if msgs.len() > 1 && msgs[0].0 == "system" {
                p.cache_points
                    .push(tok.encode(&e.chat_head(&msgs[..1], thinking)).len());
            }
            let id = format!("chatcmpl-{}", now());
            let created = now();
            if stream {
                write!(
                    s,
                    "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nAccess-Control-Allow-Origin: *\r\nConnection: close\r\n\r\n"
                )?;
            }
            let mut text = String::new();
            let mut pending: Vec<u8> = vec![];
            let mut sock = s.try_clone()?;
            let mut alive = true;
            let st = {
                e.generate(&ids, &p, |t| {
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
                    text.push_str(&piece);
                    if stream {
                        let chunk = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model_id,
                            "choices": [{"index": 0, "delta": {"content": piece}, "finish_reason": null}]});
                        alive = write!(sock, "data: {chunk}\n\n").is_ok() && sock.flush().is_ok();
                    }
                    alive
                })?
            };
            let usage = json!({"prompt_tokens": st.prompt_tokens, "completion_tokens": st.gen_tokens, "total_tokens": st.prompt_tokens + st.gen_tokens,
                "inferr": {"reused_prompt_tokens": st.reused_tokens, "cached_prompt_tokens": st.cached_tokens, "prefill_tok_s": (st.prompt_tokens - st.reused_tokens) as f64 / st.prefill_s.max(1e-9),
                    "decode_tok_s": st.gen_tokens as f64 / st.decode_s.max(1e-9), "steps": st.steps}});
            eprintln!(
                "req: prompt {} (reused {}) gen {} | prefill {:.0} tok/s decode {:.1} tok/s",
                st.prompt_tokens,
                st.reused_tokens,
                st.gen_tokens,
                (st.prompt_tokens - st.reused_tokens) as f64 / st.prefill_s.max(1e-9),
                st.gen_tokens as f64 / st.decode_s.max(1e-9)
            );
            if stream {
                if alive {
                    let fin = json!({"id": id, "object": "chat.completion.chunk", "created": created, "model": model_id,
                        "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}], "usage": usage});
                    let _ = write!(s, "data: {fin}\n\ndata: [DONE]\n\n");
                }
            } else {
                respond(
                    s,
                    200,
                    &json!({"id": id, "object": "chat.completion", "created": created, "model": model_id,
                    "choices": [{"index": 0, "message": {"role": "assistant", "content": text}, "finish_reason": "stop"}], "usage": usage}),
                )?;
            }
        }
        _ => respond(
            s,
            404,
            &json!({"error": {"message": format!("no route {method} {path}")}}),
        )?,
    }
    Ok(())
}

/// OpenAI-compatible server (GET /v1/models, POST /v1/chat/completions, SSE streaming).
/// One model; requests are served one at a time on one GPU stream.
fn main() -> Result<()> {
    let mut args = std::env::args().skip(1);
    let (mut model, mut port, mut ctx) = (String::new(), 8090u16, 8192usize);
    while let Some(a) = args.next() {
        match a.as_str() {
            "-m" => model = args.next().context("-m")?,
            "--port" => port = args.next().context("--port")?.parse()?,
            "-c" => ctx = args.next().context("-c")?.parse()?,
            _ => anyhow::bail!("usage: serve -m model.gguf [--port 8090] [-c ctx]"),
        }
    }
    let g = Gguf::open(model.as_ref())?;
    let tok = Tokenizer::from_gguf(&g)?;
    let m = CudaModel::load(&g, ctx)?;
    let model_id = std::path::Path::new(&model)
        .file_stem()
        .and_then(|s| s.to_str())
        .unwrap_or("model")
        .to_string();
    let mut e = Engine::new(m, &tok)?;
    e.warm_up()?;
    let l = TcpListener::bind(("127.0.0.1", port))?;
    eprintln!("inferr serving {model_id} on http://127.0.0.1:{port}/v1 (ctx {ctx})");
    for s in l.incoming() {
        let mut s = match s {
            Ok(s) => s,
            Err(_) => continue,
        };
        if let Err(err) = handle(&mut e, &tok, &model_id, &mut s) {
            let _ = respond(&mut s, 500, &json!({"error": {"message": err.to_string()}}));
        }
    }
    Ok(())
}
