use inferr_proto::backend::{HealthMessage, ModelOptions, Reply, Result as RpcResult, TtsRequest};
use inferr_proto::{Backend, BackendServer};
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

fn fail(message: String) -> Response<RpcResult> {
    Response::new(RpcResult {
        success: false,
        message,
        ..Default::default()
    })
}

#[tonic::async_trait]
impl Backend for KokoroBackend {
    async fn health(&self, _: Request<HealthMessage>) -> Result<Response<Reply>, Status> {
        Ok(Response::new(Reply {
            message: b"OK".to_vec(),
            ..Default::default()
        }))
    }

    async fn load_model(&self, req: Request<ModelOptions>) -> Result<Response<RpcResult>, Status> {
        let o = req.into_inner();
        let model = if o.model_file.is_empty() {
            Path::new(&o.model_path).join(&o.model)
        } else {
            PathBuf::from(&o.model_file)
        };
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
                Ok(Response::new(RpcResult {
                    success: true,
                    message: "loaded".into(),
                    ..Default::default()
                }))
            }
            Err(e) => Ok(fail(e.to_string())),
        }
    }

    async fn free(&self, _: Request<HealthMessage>) -> Result<Response<RpcResult>, Status> {
        *self.tts.lock().unwrap() = None;
        Ok(Response::new(RpcResult {
            success: true,
            ..Default::default()
        }))
    }

    async fn tts(&self, req: Request<TtsRequest>) -> Result<Response<RpcResult>, Status> {
        let r = req.into_inner();
        let tts = self.tts.clone();
        let res = tokio::task::spawn_blocking(move || -> anyhow::Result<()> {
            let voice = if r.voice.is_empty() {
                "af_heart"
            } else {
                r.voice.as_str()
            };
            let blend: Blend = voice.parse()?;
            let speed = r
                .params
                .get("speed")
                .and_then(|s| s.parse().ok())
                .unwrap_or(1.0);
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
            Ok(()) => Response::new(RpcResult {
                success: true,
                ..Default::default()
            }),
            Err(e) => fail(format!("{e:#}")),
        })
    }
}

#[tokio::main]
async fn main() -> anyhow::Result<()> {
    let addr = inferr_proto::addr_arg("127.0.0.1:50052").parse()?;
    eprintln!("inferr-kokoro listening on {addr}");
    tonic::transport::Server::builder()
        .add_service(BackendServer::new(KokoroBackend::default()))
        .serve(addr)
        .await?;
    Ok(())
}
