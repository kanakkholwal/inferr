use crate::backend::{ModelOptions, Reply, Result as RpcResult};
use crate::{Backend, BackendServer};
use std::path::{Path, PathBuf};
use tonic::Response;

/// The `Health` answer LocalAI expects.
pub fn health_ok() -> Response<Reply> {
    Response::new(Reply {
        message: b"OK".to_vec(),
        ..Default::default()
    })
}

pub fn ok(message: impl Into<String>) -> Response<RpcResult> {
    Response::new(RpcResult {
        success: true,
        message: message.into(),
        ..Default::default()
    })
}

pub fn fail(message: impl Into<String>) -> Response<RpcResult> {
    Response::new(RpcResult {
        success: false,
        message: message.into(),
        ..Default::default()
    })
}

/// `ModelFile` if set, else `ModelPath/Model` (LocalAI sends both forms).
pub fn model_file(o: &ModelOptions) -> PathBuf {
    if o.model_file.is_empty() {
        Path::new(&o.model_path).join(&o.model)
    } else {
        PathBuf::from(&o.model_file)
    }
}

/// Listen address from `--addr=host:port` / `--addr host:port`, the flag LocalAI passes to
/// every backend it starts.
pub fn addr_arg(default: &str) -> String {
    let args: Vec<String> = std::env::args().collect();
    for (i, a) in args.iter().enumerate() {
        if let Some(v) = a.strip_prefix("--addr=") {
            return v.to_string();
        }
        if (a == "--addr" || a == "-addr")
            && let Some(v) = args.get(i + 1)
        {
            return v.clone();
        }
    }
    default.to_string()
}

/// Serves `backend` on the address from `--addr` until the process is killed.
pub async fn serve<B: Backend>(
    name: &str,
    backend: B,
    default_addr: &str,
) -> Result<(), Box<dyn std::error::Error>> {
    let addr = addr_arg(default_addr).parse()?;
    eprintln!("{name} listening on {addr}");
    tonic::transport::Server::builder()
        .add_service(BackendServer::new(backend))
        .serve(addr)
        .await?;
    Ok(())
}

/// What tonic's default stubs expect from server-streaming RPCs.
pub type ReplyStream = tonic::codegen::BoxStream<Reply>;

/// Asks the OS for a free loopback port. Racy in theory, fine for local child processes.
pub fn free_port() -> std::io::Result<u16> {
    Ok(std::net::TcpListener::bind("127.0.0.1:0")?
        .local_addr()?
        .port())
}

/// Sample rate LocalAI assumes when a TTSStream does not announce one.
pub const DEFAULT_TTS_RATE: u32 = 16_000;

/// LocalAI's TTSStream convention: the first reply announces the rate as `{"sample_rate":N}`.
pub fn sample_rate_reply(rate: u32) -> Reply {
    Reply {
        message: format!("{{\"sample_rate\":{rate}}}").into_bytes(),
        ..Default::default()
    }
}

/// The rate announced by a [`sample_rate_reply`], if `r` is one.
pub fn sample_rate_of(r: &Reply) -> Option<u32> {
    let s = std::str::from_utf8(&r.message).ok()?;
    let v = s
        .trim()
        .strip_prefix("{\"sample_rate\":")?
        .strip_suffix('}')?;
    v.trim().parse().ok()
}

/// 44-byte mono 16-bit PCM WAV header; `data_len: None` writes 0xFFFFFFFF sizes for streams.
pub fn wav_header(rate: u32, data_len: Option<u32>) -> Vec<u8> {
    let riff = data_len.map_or(u32::MAX, |n| 36 + n);
    let mut h = Vec::with_capacity(44);
    h.extend(b"RIFF");
    h.extend(riff.to_le_bytes());
    h.extend(b"WAVEfmt ");
    h.extend(16u32.to_le_bytes());
    h.extend(1u16.to_le_bytes()); // PCM
    h.extend(1u16.to_le_bytes()); // mono
    h.extend(rate.to_le_bytes());
    h.extend((rate * 2).to_le_bytes());
    h.extend(2u16.to_le_bytes());
    h.extend(16u16.to_le_bytes());
    h.extend(b"data");
    h.extend(data_len.unwrap_or(u32::MAX).to_le_bytes());
    h
}

/// f32 samples in [-1, 1] as little-endian 16-bit PCM.
pub fn pcm16(samples: &[f32]) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|s| ((s.clamp(-1.0, 1.0) * 32767.0).round() as i16).to_le_bytes())
        .collect()
}

/// The loaded model of a backend, shared with blocking tasks. A panicked request does not poison
/// it: the next request still sees the model.
pub struct ModelSlot<T>(std::sync::Arc<std::sync::Mutex<Option<T>>>);

impl<T> Default for ModelSlot<T> {
    fn default() -> Self {
        Self(Default::default())
    }
}

impl<T> Clone for ModelSlot<T> {
    fn clone(&self) -> Self {
        Self(self.0.clone())
    }
}

impl<T> ModelSlot<T> {
    fn lock(&self) -> std::sync::MutexGuard<'_, Option<T>> {
        self.0.lock().unwrap_or_else(|e| e.into_inner())
    }

    pub fn set(&self, model: Option<T>) -> Option<T> {
        std::mem::replace(&mut *self.lock(), model)
    }

    /// Runs `f` on the model, holding the lock for the call.
    pub fn with<R, E: Into<anyhow::Error>>(
        &self,
        f: impl FnOnce(&T) -> Result<R, E>,
    ) -> anyhow::Result<R> {
        let g = self.lock();
        let model = g
            .as_ref()
            .ok_or_else(|| anyhow::anyhow!("no model loaded"))?;
        f(model).map_err(Into::into)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sample_rate_round_trips() {
        assert_eq!(sample_rate_of(&sample_rate_reply(24_000)), Some(24_000));
        assert_eq!(sample_rate_of(&Reply::default()), None);
    }

    #[test]
    fn wav_header_sizes() {
        let h = wav_header(24_000, Some(100));
        assert_eq!(h.len(), 44);
        assert_eq!(&h[4..8], &136u32.to_le_bytes());
        assert_eq!(&h[40..44], &100u32.to_le_bytes());
        assert_eq!(&wav_header(8_000, None)[40..44], &u32::MAX.to_le_bytes());
    }

    #[test]
    fn model_slot_survives_a_panic() {
        let s = ModelSlot::default();
        s.set(Some(1));
        let s2 = s.clone();
        let _ = std::thread::spawn(move || s2.with(|_| -> anyhow::Result<()> { panic!("boom") }))
            .join();
        assert_eq!(s.with(|v| anyhow::Ok(*v)).unwrap(), 1);
    }
}
