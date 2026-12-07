use super::*;
use crate::store::registry::Registry;

/// App label for objects of the modelstore store.
pub const APP: &str = "modelstore";

/// The modelstore store itself: `<store>/objects/blake3/<2 hex>/<64 hex>`. Labels each object
/// the core found with its source name from `registry.json` (else the GGUF header name, else
/// the hash), so a store object is never reported as `unknown`.
pub struct StoreSource {
    pub root: PathBuf,
}

impl Source for StoreSource {
    fn name(&self) -> &'static str {
        APP
    }

    fn annotate(&self, inv: &mut Inventory) {
        let objects = self.root.join("objects");
        if !objects.is_dir() {
            return;
        }
        // An unreadable registry only costs the nicer names.
        let reg = Registry::load(&self.root.join("registry.json")).unwrap_or_default();
        for idx in 0..inv.files.len() {
            let f = &inv.files[idx];
            if f.is_dir || !f.canonical.starts_with(&objects) {
                continue;
            }
            let hash = f.canonical.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
            let named = reg.objects.get(&hash).and_then(|o| o.source_name.clone().or_else(|| o.header.name.clone()));
            let model = named.or_else(|| f.info.name.clone()).unwrap_or_else(|| hash.chars().take(12).collect());
            let r = Reference { app: APP.into(), model, tag: hash.chars().take(12).collect(), path: f.canonical.clone() };
            inv.add_ref(idx, r);
        }
    }
}
