use super::*;

/// LM Studio layout: <root>/<publisher>/<repo>/<file>.gguf  (model = "<publisher>/<repo>").
pub struct LmStudio {
    pub roots: Vec<PathBuf>,
}

impl Source for LmStudio {
    fn name(&self) -> &'static str {
        "lmstudio"
    }
    fn annotate(&self, inv: &mut Inventory) {
        for r in self.roots.iter().filter(|r| r.is_dir()) {
            annotate_tree(inv, r, "lmstudio", |rel| {
                rel.parent().map(|p| p.to_string_lossy().into_owned()).unwrap_or_default()
            });
        }
    }
}
