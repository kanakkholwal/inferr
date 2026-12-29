use crate::chat::{ChatBackend, ChatParams, ChatRequest, Event};
use crate::{Shared, err, now};
use axum::Json;
use axum::extract::State;
use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, Sse};
use axum::response::{IntoResponse, Response};
use serde_json::{Value, json};
use std::sync::Arc;
use tokio_stream::StreamExt;
use tokio_stream::wrappers::UnboundedReceiverStream;

pub async fn models(State(app): State<Shared>) -> Json<Value> {
    let mut data: Vec<Value> = app
        .chats
        .iter()
        .map(
            |c| json!({"id": c.id(), "object": "model", "owned_by": "inferr", "backend": c.kind()}),
        )
        .collect();
    for m in app.mgr.models().iter().filter(|m| !m.serves("chat")) {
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

/// Image URLs (data URIs or links) of every `image_url` content part, in order.
fn images(msgs: &[Value]) -> Vec<String> {
    msgs.iter()
        .filter_map(|m| m["content"].as_array())
        .flatten()
        .filter_map(|p| p["image_url"]["url"].as_str().or(p["image_url"].as_str()))
        .map(str::to_string)
        .collect()
}

fn params(req: &Value) -> ChatParams {
    ChatParams {
        max_tokens: req["max_tokens"]
            .as_u64()
            .or(req["max_completion_tokens"].as_u64())
            .unwrap_or(1024) as usize,
        temperature: req["temperature"].as_f64().unwrap_or(0.0) as f32,
        top_p: req["top_p"].as_f64().unwrap_or(1.0) as f32,
        top_k: req["top_k"].as_u64().unwrap_or(40) as usize,
        seed: req["seed"].as_u64().unwrap_or(0x9e3779b97f4a7c15),
        speculative: req["speculative"].as_bool().unwrap_or(true),
        thinking: req["enable_thinking"].as_bool().unwrap_or(false),
    }
}

/// `model` if it names a chat backend, else the first one (native first when loaded). Requests
/// with images only go to backends with vision.
fn pick<'a>(
    chats: &'a [Arc<dyn ChatBackend>],
    model: Option<&str>,
    vision: bool,
) -> Option<&'a dyn ChatBackend> {
    let ok = |c: &&Arc<dyn ChatBackend>| !vision || c.vision();
    let by_id = model.and_then(|m| chats.iter().filter(ok).find(|c| c.id() == m));
    by_id.or_else(|| chats.iter().find(ok)).map(|c| c.as_ref())
}

pub async fn chat(State(app): State<Shared>, Json(req): Json<Value>) -> Response {
    let imgs = req["messages"]
        .as_array()
        .map(|a| images(a))
        .unwrap_or_default();
    let Some(backend) = pick(&app.chats, req["model"].as_str(), !imgs.is_empty()) else {
        if !imgs.is_empty() {
            return err(
                StatusCode::BAD_REQUEST,
                "no loaded model accepts images (add a model with mmproj)",
            );
        }
        return err(
            StatusCode::NOT_FOUND,
            "no chat model (start with -m model.gguf or add a chat model YAML)",
        );
    };
    let Some(arr) = req["messages"].as_array() else {
        return err(StatusCode::BAD_REQUEST, "messages must be an array");
    };
    let messages = arr
        .iter()
        .map(|m| {
            (
                m["role"].as_str().unwrap_or("user").to_string(),
                content_text(&m["content"]),
            )
        })
        .collect();
    let rx = match backend.start(ChatRequest {
        messages,
        images: imgs,
        params: params(&req),
    }) {
        Ok(rx) => rx,
        Err(e) => return err(StatusCode::SERVICE_UNAVAILABLE, e),
    };
    let (id, created, model) = (
        format!("chatcmpl-{}", now()),
        now(),
        backend.id().to_string(),
    );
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
        "chat backend dropped the request",
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use tokio::sync::mpsc::UnboundedReceiver;

    struct Fake(&'static str, bool);

    impl ChatBackend for Fake {
        fn id(&self) -> &str {
            self.0
        }
        fn kind(&self) -> &str {
            "fake"
        }
        fn vision(&self) -> bool {
            self.1
        }
        fn start(&self, _: ChatRequest) -> anyhow::Result<UnboundedReceiver<Event>> {
            anyhow::bail!("unused")
        }
    }

    fn chats() -> Vec<Arc<dyn ChatBackend>> {
        vec![Arc::new(Fake("native", false)), Arc::new(Fake("vl", true))]
    }

    #[test]
    fn pick_by_id_then_first_with_vision_filter() {
        let c = chats();
        assert_eq!(pick(&c, Some("vl"), false).unwrap().id(), "vl");
        assert_eq!(pick(&c, Some("missing"), false).unwrap().id(), "native");
        assert_eq!(pick(&c, None, true).unwrap().id(), "vl");
        // a named text-only model cannot take images: fall back to one that can
        assert_eq!(pick(&c, Some("native"), true).unwrap().id(), "vl");
        assert!(pick(&c[..1], None, true).is_none());
        assert!(pick(&[], None, false).is_none());
    }

    #[test]
    fn images_and_text_from_content_parts() {
        let msgs = [
            json!({"role": "user", "content": "plain"}),
            json!({"role": "user", "content": [
                {"type": "text", "text": "a"},
                {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}},
                {"type": "text", "text": "b"},
                {"type": "image_url", "image_url": "http://x/y.png"}
            ]}),
        ];
        assert_eq!(
            images(&msgs),
            ["data:image/png;base64,AA", "http://x/y.png"]
        );
        assert_eq!(
            content_text(&msgs[1]["content"]),
            "a
b"
        );
        assert_eq!(content_text(&msgs[0]["content"]), "plain");
        assert_eq!(content_text(&Value::Null), "");
    }

    #[test]
    fn params_defaults_and_aliases() {
        let p = params(&json!({}));
        assert_eq!(
            (p.max_tokens, p.top_k, p.speculative, p.thinking),
            (1024, 40, true, false)
        );
        let p = params(&json!({"max_completion_tokens": 7, "enable_thinking": true}));
        assert_eq!((p.max_tokens, p.thinking), (7, true));
    }
}
