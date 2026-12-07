//! Optional, thin app plugins. They never find files themselves: they ANNOTATE physical
//! files the generic core already found (name, tag, owning app, references, app statuses).
//! Adding another app (Jan, GPT4All, ComfyUI, Docker...) is one file implementing `Source`.
pub mod huggingface;
pub mod llamacpp;
pub mod lmstudio;
pub mod ollama;
pub mod store;

use crate::inventory::Inventory;
use serde::Serialize;
use crate::plat;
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
    let st = plat::stat_of(&m, p, true).ok()?;
    Some(Stat { size: m.len(), allocated: plat::allocated(&m, p), mtime_ns: st.mtime_ns })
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

/// Where each app keeps its models. Environment variables win over the defaults, on every OS.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AppRoots {
    pub ollama: PathBuf,
    pub hf: PathBuf,
    pub lmstudio: Vec<PathBuf>,
    pub llamacpp: Vec<PathBuf>,
}

/// `lookup` reads one environment variable (empty counts as unset); `home` is the user's home
/// (`%USERPROFILE%` on Windows).
///
/// | App | Location |
/// |---|---|
/// | Ollama | `$OLLAMA_MODELS`, else `<home>/.ollama/models` |
/// | Hugging Face | `$HF_HUB_CACHE`, else `$HUGGINGFACE_HUB_CACHE`, else `$HF_HOME/hub`, else `$XDG_CACHE_HOME/huggingface/hub`, else `<home>/.cache/huggingface/hub` |
/// | LM Studio | `<home>/.lmstudio/models` and the older `<home>/.cache/lm-studio/models` |
/// | llama.cpp | `$LLAMA_CACHE`, `<home>/Library/Caches/llama.cpp`, `<home>/.cache/llama.cpp`, and `%LOCALAPPDATA%\llama.cpp` |
pub fn app_roots_from(lookup: &dyn Fn(&str) -> Option<PathBuf>, home: &Path) -> AppRoots {
    let ollama = lookup("OLLAMA_MODELS").unwrap_or_else(|| home.join(".ollama/models"));
    let hf = lookup("HF_HUB_CACHE")
        .or_else(|| lookup("HUGGINGFACE_HUB_CACHE"))
        .or_else(|| lookup("HF_HOME").map(|p| p.join("hub")))
        .or_else(|| lookup("XDG_CACHE_HOME").map(|p| p.join("huggingface/hub")))
        .unwrap_or_else(|| home.join(".cache/huggingface/hub"));
    let mut llamacpp: Vec<PathBuf> = lookup("LLAMA_CACHE").into_iter().collect();
    llamacpp.extend([home.join("Library/Caches/llama.cpp"), home.join(".cache/llama.cpp")]);
    llamacpp.extend(lookup("LOCALAPPDATA").map(|p| p.join("llama.cpp")));
    AppRoots { ollama, hf, lmstudio: vec![home.join(".lmstudio/models"), home.join(".cache/lm-studio/models")], llamacpp }
}

pub fn app_roots() -> AppRoots {
    app_roots_from(&|k| std::env::var_os(k).filter(|v| !v.is_empty()).map(PathBuf::from), &home())
}

/// Plugins for the default app locations and the store in use (roots that do not exist are a no-op).
pub fn default_sources(store_root: &Path) -> Vec<Box<dyn Source>> {
    let r = app_roots();
    vec![
        Box::new(ollama::Ollama { root: r.ollama }),
        Box::new(huggingface::HuggingFace { root: r.hf }),
        Box::new(lmstudio::LmStudio { roots: r.lmstudio }),
        Box::new(llamacpp::LlamaCpp { roots: r.llamacpp }),
        Box::new(store::StoreSource { root: store_root.to_path_buf() }),
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::collections::HashMap;

    fn roots(env: &[(&str, &str)], home: &str) -> AppRoots {
        let m: HashMap<String, PathBuf> = env.iter().map(|(k, v)| (k.to_string(), PathBuf::from(v))).collect();
        app_roots_from(&|k| m.get(k).cloned(), Path::new(home))
    }

    #[test]
    fn defaults_are_under_the_home_directory() {
        let r = roots(&[], "/u");
        assert_eq!(r.ollama, PathBuf::from("/u/.ollama/models"));
        assert_eq!(r.hf, PathBuf::from("/u/.cache/huggingface/hub"));
        assert_eq!(r.lmstudio, vec![PathBuf::from("/u/.lmstudio/models"), PathBuf::from("/u/.cache/lm-studio/models")]);
        assert!(r.llamacpp.contains(&PathBuf::from("/u/.cache/llama.cpp")));
    }

    #[test]
    fn environment_variables_win_in_the_documented_order() {
        assert_eq!(roots(&[("OLLAMA_MODELS", "/m")], "/u").ollama, PathBuf::from("/m"));
        assert_eq!(roots(&[("HF_HOME", "/hf")], "/u").hf, PathBuf::from("/hf/hub"));
        assert_eq!(roots(&[("XDG_CACHE_HOME", "/x")], "/u").hf, PathBuf::from("/x/huggingface/hub"));
        assert_eq!(roots(&[("HF_HOME", "/hf"), ("XDG_CACHE_HOME", "/x")], "/u").hf, PathBuf::from("/hf/hub"));
        assert_eq!(roots(&[("HF_HOME", "/hf"), ("HF_HUB_CACHE", "/c")], "/u").hf, PathBuf::from("/c"));
        assert_eq!(roots(&[("HUGGINGFACE_HUB_CACHE", "/old")], "/u").hf, PathBuf::from("/old"));
        let l = roots(&[("LLAMA_CACHE", "/lc"), ("LOCALAPPDATA", "/la")], "/u").llamacpp;
        assert_eq!(l.first(), Some(&PathBuf::from("/lc")));
        assert!(l.contains(&PathBuf::from("/la/llama.cpp")));
    }
}
