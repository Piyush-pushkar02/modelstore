//! Optional, thin app plugins. They never find files themselves: they ANNOTATE physical
//! files the generic core already found (name, tag, owning app, references, app statuses).
//! Adding another app (Jan, GPT4All, ComfyUI, Docker...) is one file implementing `Source`.
pub mod huggingface;
pub mod llamacpp;
pub mod lmstudio;
pub mod ollama;

use crate::inventory::Inventory;
use serde::Serialize;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

pub trait Source {
    #[allow(dead_code)]
    fn name(&self) -> &'static str;
    fn annotate(&self, inv: &mut Inventory);
}

#[derive(Debug, Clone, Serialize, PartialEq, Eq, Hash)]
pub struct Reference {
    pub app: String,
    pub model: String,
    pub tag: String,
    /// Path as the app sees it (may be a symlink).
    pub path: PathBuf,
}

impl Reference {
    pub fn label(&self) -> String {
        format!("{}:{}", self.app, self.tag)
    }
}

/// An incomplete download (flagged directly by the plugin: it may fail format sniffing).
#[derive(Debug, Clone, Serialize)]
pub struct Partial {
    pub app: String,
    pub model: String,
    pub path: PathBuf,
    pub incomplete_files: Vec<PathBuf>,
    /// Allocated bytes (sparse files count only what is on disk).
    pub bytes: u64,
    pub apparent_bytes: u64,
    pub missing_shards: Vec<String>,
    pub expected_bytes: Option<u64>,
    pub mtime_ns: Option<i64>,
    /// Snapshot dirs whose weights are missing: useless once the incomplete blobs are gone.
    pub useless_snapshots: Vec<PathBuf>,
}

pub struct Stat {
    pub size: u64,
    pub allocated: u64,
    pub mtime_ns: i64,
}

/// stat() following symlinks; None if missing or not a regular file.
pub fn stat(p: &Path) -> Option<Stat> {
    let m = std::fs::metadata(p).ok()?;
    if !m.is_file() {
        return None;
    }
    Some(Stat { size: m.len(), allocated: m.blocks() * 512, mtime_ns: m.mtime() * 1_000_000_000 + m.mtime_nsec() })
}

pub fn is_partial_name(name: &str) -> bool {
    name.ends_with(".incomplete") || name.ends_with(".part") || name.ends_with(".downloadInProgress")
}

pub fn partial_for_file(app: &str, model: String, p: PathBuf) -> Option<Partial> {
    let s = stat(&p)?;
    Some(Partial {
        app: app.into(),
        model,
        path: p.clone(),
        incomplete_files: vec![p],
        bytes: s.allocated,
        apparent_bytes: s.size,
        missing_shards: vec![],
        expected_bytes: None,
        mtime_ns: Some(s.mtime_ns),
        useless_snapshots: vec![],
    })
}

/// Shared by flat-directory apps: every file under `root` that the core found gets a ref.
pub fn annotate_tree(inv: &mut Inventory, root: &Path, app: &str, model_of: impl Fn(&Path) -> String) {
    for e in WalkDir::new(root).follow_links(false).into_iter().filter_map(Result::ok) {
        if !(e.file_type().is_file() || e.file_type().is_symlink()) {
            continue;
        }
        let name = e.file_name().to_string_lossy().into_owned();
        if is_partial_name(&name) {
            if let Some(p) = partial_for_file(app, name, e.path().to_path_buf()) {
                inv.partials.push(p);
            }
            continue;
        }
        if let Some(idx) = inv.lookup(e.path()) {
            let rel = e.path().strip_prefix(root).unwrap_or(e.path());
            inv.add_ref(
                idx,
                Reference { app: app.into(), model: model_of(rel), tag: name, path: e.path().to_path_buf() },
            );
        }
    }
}

pub fn home() -> PathBuf {
    dirs::home_dir().unwrap_or_else(|| PathBuf::from("/"))
}

/// Plugins for the default app locations (roots that do not exist are a no-op).
pub fn default_sources() -> Vec<Box<dyn Source>> {
    let h = home();
    let ollama = std::env::var_os("OLLAMA_MODELS").map(PathBuf::from).unwrap_or_else(|| h.join(".ollama/models"));
    let hf = std::env::var_os("HF_HUB_CACHE")
        .map(PathBuf::from)
        .or_else(|| std::env::var_os("HF_HOME").map(|p| PathBuf::from(p).join("hub")))
        .unwrap_or_else(|| h.join(".cache/huggingface/hub"));
    vec![
        Box::new(ollama::Ollama { root: ollama }),
        Box::new(huggingface::HuggingFace { root: hf }),
        Box::new(lmstudio::LmStudio { roots: vec![h.join(".lmstudio/models"), h.join(".cache/lm-studio/models")] }),
        Box::new(llamacpp::LlamaCpp { roots: vec![h.join("Library/Caches/llama.cpp"), h.join(".cache/llama.cpp")] }),
    ]
}
