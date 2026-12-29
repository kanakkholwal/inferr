use anyhow::{Context, Result, bail};
use inferr_proto::BackendClient;
use inferr_proto::backend::{
    HealthMessage, ModelOptions, PredictOptions, Reply, TranscriptRequest, TranscriptResult,
    TtsRequest,
};
use std::path::Path;
use std::time::{Duration, Instant};
use tokio::process::{Child, Command};
use tonic::transport::Channel;

pub use inferr_proto::backend;

#[cfg(windows)]
mod job;

/// A running backend process speaking the LocalAI gRPC protocol on a loopback port.
pub struct BackendProcess {
    pub name: String,
    pub addr: String,
    child: tokio::sync::Mutex<Child>,
    client: BackendClient<Channel>,
}

/// Asks the OS for a free loopback port. Racy in theory, fine for a local supervisor.
fn free_port() -> Result<u16> {
    Ok(std::net::TcpListener::bind("127.0.0.1:0")?
        .local_addr()?
        .port())
}

impl BackendProcess {
    /// Starts `exe --addr=127.0.0.1:<port> [args]` (the LocalAI convention) and waits until
    /// Health answers. On Windows the child joins a kill-on-close job object.
    pub async fn spawn(name: &str, exe: &Path, args: &[String], timeout: Duration) -> Result<Self> {
        let port = free_port()?;
        let addr = format!("127.0.0.1:{port}");
        let mut child = Command::new(exe)
            .arg(format!("--addr={addr}"))
            .args(args)
            .kill_on_drop(true)
            .spawn()
            .with_context(|| format!("starting backend {name} ({})", exe.display()))?;
        #[cfg(windows)]
        if let Some(h) = child.raw_handle() {
            job::adopt(h as _);
        }
        let deadline = Instant::now() + timeout;
        loop {
            if let Some(st) = child.try_wait()? {
                bail!("backend {name} exited during startup ({st})");
            }
            if let Ok(mut client) = BackendClient::connect(format!("http://{addr}")).await
                && client.health(HealthMessage {}).await.is_ok()
            {
                let child = tokio::sync::Mutex::new(child);
                return Ok(Self {
                    name: name.into(),
                    addr,
                    child,
                    client,
                });
            }
            if Instant::now() > deadline {
                let _ = child.kill().await;
                bail!("backend {name} did not answer Health within {timeout:?}");
            }
            tokio::time::sleep(Duration::from_millis(100)).await;
        }
    }

    pub async fn load(&self, opts: ModelOptions) -> Result<()> {
        let r = self.client.clone().load_model(opts).await?.into_inner();
        if !r.success {
            bail!("backend {} failed to load model: {}", self.name, r.message);
        }
        Ok(())
    }

    pub async fn predict_stream(&self, req: PredictOptions) -> Result<tonic::Streaming<Reply>> {
        Ok(self.client.clone().predict_stream(req).await?.into_inner())
    }

    pub async fn transcribe(&self, req: TranscriptRequest) -> Result<TranscriptResult> {
        Ok(self
            .client
            .clone()
            .audio_transcription(req)
            .await?
            .into_inner())
    }

    /// Speech as a stream of PCM chunks (`Reply.audio`), as LocalAI's TTSStream.
    pub async fn tts_stream(&self, req: TtsRequest) -> Result<tonic::Streaming<Reply>> {
        Ok(self.client.clone().tts_stream(req).await?.into_inner())
    }

    /// Writes the synthesized speech to `req.dst` (a wav path), as LocalAI backends do.
    pub async fn tts(&self, req: TtsRequest) -> Result<()> {
        let r = self.client.clone().tts(req).await?.into_inner();
        if !r.success {
            bail!("backend {} TTS failed: {}", self.name, r.message);
        }
        Ok(())
    }

    /// Asks the backend to release its model, then stops the process.
    pub async fn shutdown(&self) -> Result<()> {
        let _ = self.client.clone().free(HealthMessage {}).await;
        self.child.lock().await.kill().await?;
        Ok(())
    }

    /// False once the process has exited (crashed or killed).
    pub async fn alive(&self) -> bool {
        matches!(self.child.lock().await.try_wait(), Ok(None))
    }
}
