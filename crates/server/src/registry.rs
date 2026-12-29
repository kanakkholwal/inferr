use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::{Path, PathBuf};

/// One model config file (`<models dir>/*.yaml`), a subset of LocalAI's model YAML plus
/// `vram_mb`, so the same files describe models for both servers.
#[derive(Debug, Clone, Deserialize)]
pub struct ModelCfg {
    pub name: String,
    /// `whisper` resolves to `inferr-whisper[.exe]` beside the server; a path is used as is.
    pub backend: String,
    #[serde(default)]
    pub parameters: Params,
    #[serde(default)]
    pub options: Vec<String>,
    /// LocalAI usecase flags: `chat`, `transcript`, `tts`.
    #[serde(default)]
    pub known_usecases: Vec<String>,
    /// VRAM the backend holds while loaded (0 = runs on the CPU).
    #[serde(default)]
    pub vram_mb: u64,
    #[serde(default)]
    pub cuda: bool,
    #[serde(default)]
    pub threads: i32,
    /// multimodal projector (llama.cpp backends); relative to the model file's folder
    #[serde(default)]
    pub mmproj: String,
    #[serde(default)]
    pub context_size: i32,
    #[serde(default)]
    pub gpu_layers: i32,
}

#[derive(Debug, Clone, Default, Deserialize)]
pub struct Params {
    #[serde(default)]
    pub model: String,
}

impl ModelCfg {
    pub fn serves(&self, usecase: &str) -> bool {
        if usecase == "vision" && !self.mmproj.is_empty() {
            return true;
        }
        self.known_usecases
            .iter()
            .any(|u| u.eq_ignore_ascii_case(usecase))
            || match usecase {
                "transcript" => self.backend == "whisper",
                "tts" => self.backend == "kokoro",
                "chat" => self.backend == "llamacpp",
                _ => false,
            }
    }

    /// Model file path; relative paths are under the models directory.
    pub fn model_file(&self, dir: &Path) -> PathBuf {
        let p = PathBuf::from(&self.parameters.model);
        if p.is_absolute() { p } else { dir.join(p) }
    }

    /// `inferr-<backend>` beside this exe; with `cuda: true`, `inferr-<backend>-cuda` when built
    /// (GPU builds are separate binaries: they need the CUDA toolkit and runtime).
    pub fn executable(&self) -> PathBuf {
        let exe = std::env::current_exe().unwrap_or_default();
        self.executable_in(exe.parent().unwrap_or(Path::new(".")))
    }

    fn executable_in(&self, dir: &Path) -> PathBuf {
        let p = PathBuf::from(&self.backend);
        if p.components().count() > 1 || p.extension().is_some() {
            return p;
        }
        let name = |suffix: &str| {
            dir.join(format!(
                "inferr-{}{suffix}{}",
                self.backend,
                std::env::consts::EXE_SUFFIX
            ))
        };
        let gpu = name("-cuda");
        if self.cuda && gpu.exists() {
            gpu
        } else {
            name("")
        }
    }
}

pub fn load_dir(dir: &Path) -> Result<Vec<ModelCfg>> {
    let mut out = vec![];
    let Ok(rd) = std::fs::read_dir(dir) else {
        return Ok(out);
    };
    for e in rd.flatten() {
        let p = e.path();
        if matches!(p.extension().and_then(|x| x.to_str()), Some("yaml" | "yml")) {
            let text = std::fs::read_to_string(&p)?;
            let cfg: ModelCfg = serde_yaml_ng::from_str(&text)
                .with_context(|| format!("parsing {}", p.display()))?;
            out.push(cfg);
        }
    }
    out.sort_by(|a, b| a.name.cmp(&b.name));
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const YAML: &str = "name: whisper-1\nbackend: whisper\nparameters:\n  model: whisper/ggml-small.bin\nknown_usecases: [transcript]\n";

    #[test]
    fn parses_localai_style_config() {
        let c: ModelCfg = serde_yaml_ng::from_str(YAML).unwrap();
        assert_eq!((c.name.as_str(), c.vram_mb), ("whisper-1", 0));
        assert!(c.serves("transcript") && !c.serves("chat"));
        assert_eq!(
            c.model_file(Path::new("/m")),
            Path::new("/m").join("whisper/ggml-small.bin")
        );
        assert!(c.executable().to_string_lossy().contains("inferr-whisper"));
    }

    #[test]
    fn backend_name_implies_usecase_and_paths_pass_through() {
        let c: ModelCfg = serde_yaml_ng::from_str("name: t\nbackend: kokoro\n").unwrap();
        assert!(c.serves("tts"));
        let p: ModelCfg = serde_yaml_ng::from_str("name: x\nbackend: C:/b/run.exe\n").unwrap();
        assert_eq!(p.executable(), PathBuf::from("C:/b/run.exe"));
    }

    #[test]
    fn cuda_prefers_gpu_binary_when_present() {
        let dir = std::env::temp_dir().join(format!("inferr-reg-{}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        let mut c: ModelCfg = serde_yaml_ng::from_str(
            "name: w
backend: whisper
parameters: {model: m.bin}",
        )
        .unwrap();
        let exe = |n: &str| dir.join(format!("{n}{}", std::env::consts::EXE_SUFFIX));
        assert_eq!(c.executable_in(&dir), exe("inferr-whisper"));
        c.cuda = true;
        assert_eq!(c.executable_in(&dir), exe("inferr-whisper"));
        std::fs::write(exe("inferr-whisper-cuda"), b"").unwrap();
        assert_eq!(c.executable_in(&dir), exe("inferr-whisper-cuda"));
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
