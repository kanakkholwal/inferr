use crate::{Shared, err, now};
use axum::Json;
use axum::extract::{Multipart, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use inferr_backends::backend::{TranscriptRequest, TtsRequest};
use serde_json::{Value, json};
use std::path::PathBuf;
use std::sync::atomic::{AtomicU64, Ordering};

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

/// OpenAI `POST /v1/audio/transcriptions` (multipart: file, model, language, prompt,
/// temperature, response_format = json | text | verbose_json).
pub async fn transcriptions(State(app): State<Shared>, mut form: Multipart) -> Response {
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
pub async fn speech(State(app): State<Shared>, Json(req): Json<Value>) -> Response {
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
