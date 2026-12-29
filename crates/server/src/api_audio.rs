use crate::{Shared, err, now};
use axum::Json;
use axum::extract::{Multipart, State};
use axum::http::{StatusCode, header};
use axum::response::{IntoResponse, Response};
use inferr_backends::backend::{TranscriptRequest, TranscriptResult, TtsRequest};
use inferr_backends::util;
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
        Some("verbose_json") => Json(verbose_json(&r)).into_response(),
        _ => Json(json!({"text": r.text})).into_response(),
    }
}

/// OpenAI `verbose_json`: segment times in seconds (LocalAI carries nanoseconds).
fn verbose_json(r: &TranscriptResult) -> Value {
    let segs: Vec<Value> = r
        .segments
        .iter()
        .map(|s| json!({"id": s.id, "start": s.start as f64 / 1e9, "end": s.end as f64 / 1e9, "text": s.text}))
        .collect();
    json!({"task": "transcribe", "language": r.language, "duration": r.duration, "text": r.text, "segments": segs})
}

#[derive(Debug, PartialEq)]
enum SpeechOut {
    Wav,
    WavStream,
    Pcm,
}

fn speech_out(req: &Value) -> SpeechOut {
    match (req["response_format"].as_str(), req["stream"].as_bool()) {
        (Some("pcm"), _) => SpeechOut::Pcm,
        (_, Some(true)) => SpeechOut::WavStream,
        _ => SpeechOut::Wav,
    }
}

/// OpenAI `POST /v1/audio/speech` ({model, input, voice, speed}): WAV, streamed WAV (`stream: true`)
/// or raw PCM (`response_format: pcm`, streamed).
pub async fn speech(State(app): State<Shared>, Json(req): Json<Value>) -> Response {
    let Some(input) = req["input"].as_str() else {
        return err(StatusCode::BAD_REQUEST, "missing input");
    };
    let Some(cfg) = app.mgr.pick(req["model"].as_str(), "tts").cloned() else {
        return err(StatusCode::NOT_FOUND, "no text-to-speech model configured");
    };
    let mut params = std::collections::HashMap::new();
    if let Some(s) = req["speed"].as_f64() {
        params.insert("speed".to_string(), s.to_string());
    }
    let out = speech_out(&req);
    if out != SpeechOut::Wav {
        let treq = TtsRequest {
            text: input.to_string(),
            voice: req["voice"].as_str().unwrap_or("").to_string(),
            params,
            ..Default::default()
        };
        return match stream_speech(&app, &cfg, treq, out == SpeechOut::WavStream).await {
            Ok(r) => r,
            Err(e) => err(StatusCode::INTERNAL_SERVER_ERROR, format!("{e:#}")),
        };
    }
    let path = scratch("wav");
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

/// Streams speech sentence by sentence: raw 16-bit PCM at the backend's rate (OpenAI `pcm`, 24 kHz
/// for Kokoro), or WAV with unknown-length sizes (0xFFFFFFFF), which players accept for streams.
async fn stream_speech(
    app: &Shared,
    cfg: &crate::registry::ModelCfg,
    treq: TtsRequest,
    wav: bool,
) -> anyhow::Result<Response> {
    let b = app.mgr.get(cfg).await?;
    let mut chunks = b.tts_stream(treq).await?;
    // the rate must be known before the WAV header; backends that skip the announcement get
    // LocalAI's default and their first reply is audio
    let first = chunks.message().await?.unwrap_or_default();
    let rate = util::sample_rate_of(&first);
    let (tx, rx) = tokio::sync::mpsc::channel::<Result<Vec<u8>, std::io::Error>>(8);
    tokio::spawn(async move {
        if wav {
            let header = util::wav_header(rate.unwrap_or(util::DEFAULT_TTS_RATE), None);
            let _ = tx.send(Ok(header)).await;
        }
        if rate.is_none() && tx.send(Ok(first.audio)).await.is_err() {
            return;
        }
        loop {
            match chunks.message().await {
                Ok(Some(r)) => {
                    if tx.send(Ok(r.audio)).await.is_err() {
                        break;
                    }
                }
                Ok(None) => break,
                Err(e) => {
                    let _ = tx.send(Err(std::io::Error::other(e.to_string()))).await;
                    break;
                }
            }
        }
    });
    let body = axum::body::Body::from_stream(tokio_stream::wrappers::ReceiverStream::new(rx));
    let ctype = if wav { "audio/wav" } else { "audio/pcm" };
    Ok(([(header::CONTENT_TYPE, ctype)], body).into_response())
}

#[cfg(test)]
mod tests {
    use super::*;
    use inferr_backends::backend::TranscriptSegment;

    #[test]
    fn speech_output_modes() {
        assert_eq!(speech_out(&json!({})), SpeechOut::Wav);
        assert_eq!(speech_out(&json!({"stream": true})), SpeechOut::WavStream);
        assert_eq!(
            speech_out(&json!({"response_format": "pcm"})),
            SpeechOut::Pcm
        );
        assert_eq!(
            speech_out(&json!({"response_format": "wav", "stream": false})),
            SpeechOut::Wav
        );
    }

    #[test]
    fn verbose_json_times_in_seconds() {
        let r = TranscriptResult {
            text: "hi".into(),
            segments: vec![TranscriptSegment {
                id: 0,
                start: 1_500_000_000,
                end: 2_000_000_000,
                text: "hi".into(),
                ..Default::default()
            }],
            ..Default::default()
        };
        let v = verbose_json(&r);
        assert_eq!(v["segments"][0]["start"], 1.5);
        assert_eq!(v["segments"][0]["end"], 2.0);
    }
}
