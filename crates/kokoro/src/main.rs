use inferr_proto::backend::{HealthMessage, ModelOptions, Reply, Result as RpcResult, TtsRequest};
use inferr_proto::{Backend, util};
use loqui_g2p::OovFallback;
use loqui_kokoro::{Blend, Device, Kokoro, KokoroModel, SAMPLE_RATE, post};
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};
use tonic::{Request, Response, Status};

#[derive(Default)]
struct KokoroBackend {
    tts: Arc<Mutex<Option<Kokoro>>>,
}

/// `voices_dir:<path>` in ModelOptions.Options overrides the default `<model dir>/voices`.
fn voices_dir(o: &ModelOptions, model: &Path) -> PathBuf {
    o.options
        .iter()
        .find_map(|s| s.strip_prefix("voices_dir:").map(PathBuf::from))
        .unwrap_or_else(|| model.parent().unwrap_or(Path::new(".")).join("voices"))
}

/// Splits text after sentence punctuation followed by whitespace (so "3.5" stays whole), letting
/// streamed speech start after the first sentence.
fn sentences(text: &str) -> Vec<String> {
    let mut out = vec![];
    let mut cur = String::new();
    let mut it = text.chars().peekable();
    while let Some(ch) = it.next() {
        cur.push(ch);
        let ends = matches!(ch, '.' | '!' | '?' | ';' | '\n')
            && it.peek().is_none_or(|n| n.is_whitespace());
        if ends && cur.trim().len() > 1 {
            out.push(std::mem::take(&mut cur));
        }
    }
    out.push(cur);
    out.into_iter()
        .map(|s| s.trim().to_string())
        .filter(|s| !s.is_empty())
        .collect()
}

fn pcm16(samples: &[f32]) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes())
        .collect()
}

/// What tonic's default stubs expect from server-streaming RPCs.
type ReplyStream =
    std::pin::Pin<Box<dyn tokio_stream::Stream<Item = Result<Reply, Status>> + Send>>;

fn voice_and_speed(r: &TtsRequest) -> anyhow::Result<(Blend, f32)> {
    let voice = if r.voice.is_empty() {
        "af_heart"
    } else {
        r.voice.as_str()
    };
    let speed = r
        .params
        .get("speed")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1.0);
    Ok((voice.parse()?, speed))
}

fn wav16(samples: &[f32]) -> Vec<u8> {
    let data_len = (samples.len() * 2) as u32;
    let mut out = Vec::with_capacity(44 + data_len as usize);
    out.extend(b"RIFF");
    out.extend((36 + data_len).to_le_bytes());
    out.extend(b"WAVEfmt ");
    out.extend(16u32.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(1u16.to_le_bytes());
    out.extend(SAMPLE_RATE.to_le_bytes());
    out.extend((SAMPLE_RATE * 2).to_le_bytes());
    out.extend(2u16.to_le_bytes());
    out.extend(16u16.to_le_bytes());
    out.extend(b"data");
    out.extend(data_len.to_le_bytes());
    for s in samples {
        out.extend(((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes());
    }
    out
}

#[tonic::async_trait]
impl Backend for KokoroBackend {
    async fn health(&self, _: Request<HealthMessage>) -> Result<Response<Reply>, Status> {
        Ok(util::health_ok())
    }

    async fn load_model(&self, req: Request<ModelOptions>) -> Result<Response<RpcResult>, Status> {
        let o = req.into_inner();
        let model = util::model_file(&o);
        let voices = voices_dir(&o, &model);
        let device = if o.cuda && cfg!(feature = "cuda") {
            Device::Cuda(0)
        } else {
            Device::Cpu
        };
        let threads = (o.threads > 0).then_some(o.threads as usize);
        let loaded =
            tokio::task::spawn_blocking(move || KokoroModel::load(&model, device, threads))
                .await
                .map_err(|e| Status::internal(e.to_string()))?;
        match loaded {
            Ok(m) => {
                *self.tts.lock().unwrap() = Some(Kokoro::new(m, voices, OovFallback::Neural));
                Ok(util::ok("loaded"))
            }
            Err(e) => Ok(util::fail(e.to_string())),
        }
    }

    async fn free(&self, _: Request<HealthMessage>) -> Result<Response<RpcResult>, Status> {
        *self.tts.lock().unwrap() = None;
        Ok(util::ok("freed"))
    }

    async fn tts(&self, req: Request<TtsRequest>) -> Result<Response<RpcResult>, Status> {
        let r = req.into_inner();
        let tts = self.tts.clone();
        let res = tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
            let (blend, speed) = voice_and_speed(&r)?;
            let guard = tts.lock().unwrap();
            let k = guard
                .as_ref()
                .ok_or_else(|| anyhow::anyhow!("no model loaded"))?;
            let raw = k.speak_raw(&r.text, &blend, speed)?;
            let audio =
                post::normalize_peak(post::trim_silence(&raw, post::TRIM_THRESHOLD), post::PEAK);
            std::fs::write(&r.dst, wav16(&audio))?;
            Ok(())
        })
        .await
        .map_err(|e| Status::internal(e.to_string()))?;
        Ok(match res {
            Ok(()) => util::ok("spoken"),
            Err(e) => util::fail(format!("{e:#}")),
        })
    }

    /// Speech as 24 kHz mono 16-bit PCM chunks, one per sentence, in `Reply.audio`.
    async fn tts_stream(&self, req: Request<TtsRequest>) -> Result<Response<ReplyStream>, Status> {
        let r = req.into_inner();
        let tts = self.tts.clone();
        let (tx, rx) = tokio::sync::mpsc::channel(8);
        tokio::task::spawn_blocking(move || {
            let res = (|| -> anyhow::Result<()> {
                let (blend, speed) = voice_and_speed(&r)?;
                let guard = tts.lock().unwrap_or_else(|e| e.into_inner());
                let k = guard
                    .as_ref()
                    .ok_or_else(|| anyhow::anyhow!("no model loaded"))?;
                for s in sentences(&r.text) {
                    let raw = k.speak_raw(&s, &blend, speed)?;
                    let audio = post::trim_silence(&raw, post::TRIM_THRESHOLD);
                    let reply = Reply {
                        audio: pcm16(&audio),
                        ..Default::default()
                    };
                    if tx.blocking_send(Ok(reply)).is_err() {
                        break;
                    }
                }
                Ok(())
            })();
            if let Err(e) = res {
                let _ = tx.blocking_send(Err(Status::internal(format!("{e:#}"))));
            }
        });
        Ok(Response::new(Box::pin(
            tokio_stream::wrappers::ReceiverStream::new(rx),
        )))
    }
}

#[tokio::main]
async fn main() -> Result<(), Box<dyn std::error::Error>> {
    util::serve("inferr-kokoro", KokoroBackend::default(), "127.0.0.1:50052").await
}

#[cfg(test)]
mod tests {
    use super::sentences;

    #[test]
    fn splits_after_sentence_punctuation() {
        assert_eq!(
            sentences("Hi there. How are you? Fine"),
            ["Hi there.", "How are you?", "Fine"]
        );
        assert_eq!(
            sentences("Pi is 3.14, roughly. Yes."),
            ["Pi is 3.14, roughly.", "Yes."]
        );
        assert_eq!(sentences("  "), Vec::<String>::new());
    }
}
