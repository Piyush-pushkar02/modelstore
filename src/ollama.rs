//! The only way modelstore touches Ollama: `ollama create <name> -f <Modelfile>`, behind a trait
//! so tests (and the demo) never run the real binary. Ollama's blob and manifest formats are
//! never written by hand.
use std::path::{Path, PathBuf};
use std::process::Command;

pub trait OllamaCli {
    /// `ollama create <name> -f <modelfile>`.
    fn create(&self, name: &str, modelfile: &Path) -> Result<(), String>;
    /// Ollama's models directory (contains `blobs/` and `manifests/`).
    fn models_dir(&self) -> PathBuf;
}

pub struct RealOllama {
    pub models: PathBuf,
}

impl RealOllama {
    pub fn from_env() -> RealOllama {
        let models = std::env::var_os("OLLAMA_MODELS")
            .filter(|v| !v.is_empty())
            .map(PathBuf::from)
            .unwrap_or_else(|| crate::sources::home().join(".ollama/models"));
        RealOllama { models }
    }
}

impl OllamaCli for RealOllama {
    fn create(&self, name: &str, modelfile: &Path) -> Result<(), String> {
        let st = Command::new("ollama").arg("create").arg(name).arg("-f").arg(modelfile).status().map_err(|e| format!("could not run `ollama`: {e}"))?;
        if st.success() {
            Ok(())
        } else {
            Err(format!("`ollama create` failed ({st})"))
        }
    }
    fn models_dir(&self) -> PathBuf {
        self.models.clone()
    }
}
