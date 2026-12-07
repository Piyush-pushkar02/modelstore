//! `registry.json`: object hash -> metadata and refs. Written atomically (temp file + fsync +
//! rename, then fsync of the directory), so a crash leaves the old registry intact.
use anyhow::{bail, Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, Serialize, Deserialize, PartialEq)]
pub struct Header {
    pub arch: Option<String>,
    pub name: Option<String>,
    pub quant: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct ObjRef {
    pub path: PathBuf,
    pub app: String,
    pub label: String,
    pub linked_at: String,
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Object {
    pub size: u64,
    pub format: String,
    #[serde(default)]
    pub header: Header,
    /// Computed lazily (Ollama blob names, Hugging Face LFS verification).
    #[serde(default)]
    pub sha256: Option<String>,
    #[serde(default)]
    pub refs: Vec<ObjRef>,
    /// Where the object came from: `<org>/<repo>/<file>` for a pull, the original file or
    /// model name for an import. Absent in registries written by older versions.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub source_name: Option<String>,
}

impl Object {
    /// Where the object came from: the source name, else the first ref's label (which is the
    /// same text for objects pulled before `source_name` existed).
    pub fn display_name_without_header(&self) -> Option<String> {
        self.source_name.clone().or_else(|| self.refs.first().map(|r| r.label.clone()))
    }

    /// The name to show: where it came from, else the GGUF header name.
    pub fn display_name(&self) -> Option<String> {
        self.display_name_without_header().or_else(|| self.header.name.clone())
    }
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct Registry {
    pub version: u32,
    pub objects: BTreeMap<String, Object>,
}

impl Default for Registry {
    fn default() -> Self {
        Registry { version: 1, objects: BTreeMap::new() }
    }
}

impl Registry {
    /// A missing file is an empty registry. A leftover `registry.json.tmp` (crash during a save)
    /// is ignored: only `registry.json` is ever read. A corrupt `registry.json` is an error,
    /// never silently replaced by an empty one.
    pub fn load(path: &Path) -> Result<Registry> {
        match fs::read(path) {
            Ok(b) => serde_json::from_slice(&b)
                .with_context(|| format!("{} is not valid; refusing to continue (fix or restore it, it is never overwritten blindly)", path.display())),
            Err(e) if e.kind() == std::io::ErrorKind::NotFound => Ok(Registry::default()),
            Err(e) => bail!("cannot read {}: {e}", path.display()),
        }
    }

    pub fn save(&self, path: &Path) -> Result<()> {
        self.save_impl(path, false)
    }

    /// `stop_before_rename` simulates a crash after the temp file is complete but before the
    /// rename (tests only).
    fn save_impl(&self, path: &Path, stop_before_rename: bool) -> Result<()> {
        let dir = path.parent().unwrap_or(Path::new("."));
        fs::create_dir_all(dir)?;
        let tmp = path.with_extension("json.tmp");
        let mut f = fs::File::create(&tmp).with_context(|| format!("create {}", tmp.display()))?;
        f.write_all(&serde_json::to_vec_pretty(self)?)?;
        f.sync_all()?;
        drop(f);
        if stop_before_rename {
            return Ok(());
        }
        crate::plat::replace_file(&tmp, path)?;
        crate::ops::fsync_dir(dir)?;
        Ok(())
    }

    #[cfg(all(test, unix))]
    pub fn save_crashing_before_rename(&self, path: &Path) {
        self.save_impl(path, true).unwrap();
    }

    pub fn add_ref(&mut self, hash: &str, r: ObjRef) {
        if let Some(o) = self.objects.get_mut(hash) {
            if !o.refs.iter().any(|x| x.path == r.path) {
                o.refs.push(r);
            }
        }
    }

    /// Resolve a hash prefix (>= 4 hex chars) or a model name to exactly one object.
    pub fn resolve(&self, query: &str) -> Result<String> {
        let q = query.trim().to_ascii_lowercase();
        if q.len() >= 4 && q.chars().all(|c| c.is_ascii_hexdigit()) {
            let hits: Vec<&String> = self.objects.keys().filter(|h| h.starts_with(&q)).collect();
            match hits.len() {
                1 => return Ok(hits[0].clone()),
                n if n > 1 => bail!("hash prefix '{query}' matches {n} objects; give more characters"),
                _ => {}
            }
        }
        let mut hits: Vec<(&String, &Object)> = self
            .objects
            .iter()
            .filter(|(_, o)| {
                let names = o.header.name.iter().cloned().chain(o.source_name.iter().cloned()).chain(o.refs.iter().flat_map(|r| {
                    [r.label.clone(), r.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default()]
                }));
                names.map(|n| n.to_ascii_lowercase()).any(|n| n == q || n.contains(&q))
            })
            .collect();
        hits.sort_by(|a, b| a.0.cmp(b.0));
        match hits.len() {
            0 => bail!("no stored object matches '{query}' (see `modelstore store ls`)"),
            1 => Ok(hits[0].0.clone()),
            _ => {
                let list: Vec<String> = hits.iter().map(|(h, o)| format!("  {}  {}", &h[..12], o.display_name().unwrap_or_default())).collect();
                bail!("'{query}' matches {} objects, pick one by hash prefix:\n{}", hits.len(), list.join("\n"))
            }
        }
    }
}
