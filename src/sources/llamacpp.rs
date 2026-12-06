use super::*;

/// llama.cpp download cache: flat directory of GGUF files (e.g. `org_repo_file.gguf`).
pub struct LlamaCpp {
    pub roots: Vec<PathBuf>,
}

impl Source for LlamaCpp {
    fn name(&self) -> &'static str {
        "llama.cpp"
    }
    fn annotate(&self, inv: &mut Inventory) {
        for r in self.roots.iter().filter(|r| r.is_dir()) {
            annotate_tree(inv, r, "llama.cpp", |rel| {
                rel.file_stem().map(|s| s.to_string_lossy().into_owned()).unwrap_or_default()
            });
        }
    }
}
