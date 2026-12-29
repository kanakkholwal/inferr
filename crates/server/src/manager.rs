use crate::registry::ModelCfg;
use anyhow::{Result, bail};
use inferr_backends::BackendProcess;
use inferr_backends::backend::ModelOptions;
use std::collections::HashMap;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};
use tokio::sync::Mutex;

/// Time for a backend process to answer Health; model loading is timed separately by LoadModel.
const START_TIMEOUT: Duration = Duration::from_secs(60);

struct Slot {
    proc: Arc<BackendProcess>,
    last_used: Instant,
    vram_mb: u64,
}

/// Starts backends on first use, unloads idle ones, and evicts least-recently-used GPU
/// backends when a new one would not fit in free VRAM. Decision (architecture): the native
/// LLM is never evicted here; it is the reason the server exists on a 4 GB card.
pub struct Manager {
    models: Vec<ModelCfg>,
    dir: PathBuf,
    slots: Mutex<HashMap<String, Slot>>,
    idle: Duration,
}

/// Free VRAM in MiB from nvidia-smi; None without an NVIDIA driver (no VRAM accounting then).
fn free_vram_mb() -> Option<u64> {
    let out = std::process::Command::new("nvidia-smi")
        .args(["--query-gpu=memory.free", "--format=csv,noheader,nounits"])
        .output()
        .ok()?;
    String::from_utf8_lossy(&out.stdout)
        .lines()
        .next()?
        .trim()
        .parse()
        .ok()
}

impl Manager {
    pub fn new(models: Vec<ModelCfg>, dir: PathBuf, idle: Duration) -> Arc<Self> {
        Arc::new(Self {
            models,
            dir,
            slots: Mutex::new(HashMap::new()),
            idle,
        })
    }

    pub fn models(&self) -> &[ModelCfg] {
        &self.models
    }

    /// `name` if configured, else the first model serving `usecase` (OpenAI clients send
    /// fixed ids like `whisper-1` / `tts-1`).
    pub fn pick(&self, name: Option<&str>, usecase: &str) -> Option<&ModelCfg> {
        name.and_then(|n| {
            self.models
                .iter()
                .find(|m| m.name == n && m.serves(usecase))
        })
        .or_else(|| self.models.iter().find(|m| m.serves(usecase)))
    }

    pub async fn get(&self, cfg: &ModelCfg) -> Result<Arc<BackendProcess>> {
        let mut slots = self.slots.lock().await;
        if let Some(s) = slots.get_mut(&cfg.name) {
            if s.proc.alive().await {
                s.last_used = Instant::now();
                return Ok(s.proc.clone());
            }
            eprintln!("backend {} died; restarting", cfg.name);
            slots.remove(&cfg.name);
        }
        if cfg.vram_mb > 0 {
            Self::make_room(&mut slots, cfg.vram_mb).await?;
        }
        let exe = cfg.executable();
        if !exe.exists() {
            bail!("backend executable {} not found", exe.display());
        }
        let t0 = Instant::now();
        let proc = BackendProcess::spawn(&cfg.name, &exe, &[], START_TIMEOUT).await?;
        let file = cfg.model_file(&self.dir);
        proc.load(ModelOptions {
            model: cfg.parameters.model.clone(),
            model_file: file.to_string_lossy().into_owned(),
            model_path: self.dir.to_string_lossy().into_owned(),
            options: cfg.options.clone(),
            cuda: cfg.cuda,
            threads: cfg.threads,
            mm_proj: cfg.mmproj.clone(),
            context_size: cfg.context_size,
            ngpu_layers: cfg.gpu_layers,
            ..Default::default()
        })
        .await?;
        eprintln!(
            "backend {} ready in {:.1}s ({})",
            cfg.name,
            t0.elapsed().as_secs_f32(),
            proc.addr
        );
        let proc = Arc::new(proc);
        slots.insert(
            cfg.name.clone(),
            Slot {
                proc: proc.clone(),
                last_used: Instant::now(),
                vram_mb: cfg.vram_mb,
            },
        );
        Ok(proc)
    }

    async fn make_room(slots: &mut HashMap<String, Slot>, need: u64) -> Result<()> {
        while let Some(free) = free_vram_mb() {
            if free >= need {
                return Ok(());
            }
            let victim = slots
                .iter()
                .filter(|(_, s)| s.vram_mb > 0)
                .min_by_key(|(_, s)| s.last_used)
                .map(|(k, _)| k.clone());
            // Decision (architecture): start anyway. Backends choose their device from free VRAM
            // (whisper falls back to CPU); refusing turned a slower request into a failed one.
            let Some(v) = victim else {
                eprintln!("needs {need} MiB VRAM, {free} MiB free, nothing left to evict");
                return Ok(());
            };
            eprintln!("evicting backend {v} to free VRAM");
            let s = slots.remove(&v).unwrap();
            s.proc.shutdown().await?;
            tokio::time::sleep(Duration::from_millis(300)).await;
        }
        Ok(())
    }

    /// Unloads backends unused for longer than the idle timeout; runs forever.
    pub async fn reap(self: Arc<Self>) {
        loop {
            tokio::time::sleep(Duration::from_secs(15)).await;
            let mut slots = self.slots.lock().await;
            let idle: Vec<String> = slots
                .iter()
                .filter(|(_, s)| s.last_used.elapsed() > self.idle)
                .map(|(k, _)| k.clone())
                .collect();
            for k in idle {
                eprintln!("unloading idle backend {k}");
                if let Some(s) = slots.remove(&k) {
                    let _ = s.proc.shutdown().await;
                }
            }
        }
    }

    pub async fn shutdown_all(&self) {
        for (_, s) in self.slots.lock().await.drain() {
            let _ = s.proc.shutdown().await;
        }
    }
}
