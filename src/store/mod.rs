//! Phase 3: a shared content-addressed store. Objects live at
//! `<store>/objects/blake3/<2 hex>/<64 hex>` (read-only, 0444) and every app path that uses one
//! is a copy-on-write clone of it. `registry.json` records which paths reference which object.
//!
//! Clones cannot cross filesystems, so a store serves exactly one volume: use `--store` for a
//! second drive. Every file replacement goes through the Phase 2 journaled transaction.
pub mod cmds;
pub mod import;
pub mod link;
pub mod pull;
pub mod registry;
#[cfg(test)]
mod tests;

use crate::dedup::FileRef;
use crate::journal::{iso, now_ms};
use crate::ops::Ops;
use registry::{Header, Registry};
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

pub struct Store {
    pub root: PathBuf,
}

impl Store {
    pub fn new(root: PathBuf) -> Store {
        let root = if root.is_absolute() { root } else { std::env::current_dir().map(|c| c.join(&root)).unwrap_or(root) };
        Store { root }
    }

    /// `--store` flag, else `$MODELSTORE_HOME`, else `~/.modelstore`.
    pub fn resolve(flag: Option<PathBuf>) -> Store {
        let root = flag
            .or_else(|| std::env::var_os("MODELSTORE_HOME").filter(|v| !v.is_empty()).map(PathBuf::from))
            .unwrap_or_else(|| crate::sources::home().join(".modelstore"));
        Store::new(root)
    }

    pub fn objects_dir(&self) -> PathBuf {
        self.root.join("objects/blake3")
    }
    pub fn object_path(&self, hash: &str) -> PathBuf {
        self.objects_dir().join(&hash[..2.min(hash.len())]).join(hash)
    }
    pub fn tmp_dir(&self) -> PathBuf {
        self.root.join("tmp")
    }
    pub fn registry_path(&self) -> PathBuf {
        self.root.join("registry.json")
    }
    pub fn load(&self) -> anyhow::Result<Registry> {
        Registry::load(&self.registry_path())
    }
    pub fn save(&self, reg: &Registry) -> anyhow::Result<()> {
        reg.save(&self.registry_path())
    }
    pub fn ensure_dirs(&self) -> std::io::Result<()> {
        fs::create_dir_all(self.objects_dir())?;
        fs::create_dir_all(self.tmp_dir())
    }
    /// Device of the store volume (through the `Ops` seam so tests can fake another device).
    pub fn device(&self, ops: &dyn Ops) -> u64 {
        let real = fs::metadata(nearest_existing(&self.root)).map(|m| m.dev()).unwrap_or(0);
        ops.device_id(&self.root, real)
    }
    pub fn contains(&self, p: &Path) -> bool {
        p.starts_with(&self.root)
    }
    /// All 64-hex object files on disk (registered or not).
    pub fn disk_objects(&self) -> Vec<(String, PathBuf)> {
        let mut out = Vec::new();
        let Ok(rd) = fs::read_dir(self.objects_dir()) else { return out };
        for d in rd.filter_map(Result::ok) {
            let Ok(rd2) = fs::read_dir(d.path()) else { continue };
            for f in rd2.filter_map(Result::ok) {
                let n = f.file_name().to_string_lossy().into_owned();
                if n.len() == 64 && n.chars().all(|c| c.is_ascii_hexdigit()) && f.path().is_file() {
                    out.push((n, f.path()));
                }
            }
        }
        out.sort();
        out
    }
}

/// The deepest ancestor of `p` that exists (so a dry run can stat a store that is not created yet).
pub fn nearest_existing(p: &Path) -> PathBuf {
    let mut c = p.to_path_buf();
    while !c.exists() {
        match c.parent() {
            Some(x) => c = x.to_path_buf(),
            None => break,
        }
    }
    c
}

pub fn fileref_of(p: &Path) -> std::io::Result<FileRef> {
    let m = fs::symlink_metadata(p)?;
    Ok(FileRef { path: p.to_path_buf(), dev: m.dev(), ino: m.ino(), size: m.len(), mtime_ns: m.mtime() * 1_000_000_000 + m.mtime_nsec() })
}

pub fn now_iso() -> String {
    iso(now_ms())
}

/// Format and header summary of a file. `name_hint` supplies the extension for extension-based
/// sniffing (the object path itself has none).
pub fn describe(path: &Path, name_hint: &Path) -> (String, Header) {
    let size = fs::metadata(path).map(|m| m.len()).unwrap_or(0);
    let fmt = fs::File::open(path)
        .ok()
        .and_then(|mut f| crate::sniff::sniff(&mut f, size, name_hint).ok().flatten())
        .map(|s| s.format.to_string())
        .unwrap_or_else(|| "other".into());
    let info = crate::formats::inspect(path, &fmt, &[]);
    (fmt, Header { arch: info.architecture, name: info.name, quant: info.quant })
}

pub fn sha256_file(p: &Path) -> std::io::Result<String> {
    use sha2::{Digest, Sha256};
    use std::io::Read;
    let mut f = fs::File::open(p)?;
    let mut h = Sha256::new();
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = f.read(&mut buf)?;
        if n == 0 {
            break;
        }
        h.update(&buf[..n]);
    }
    Ok(h.finalize().iter().map(|b| format!("{b:02x}")).collect())
}

pub fn short_hash(h: &str) -> &str {
    &h[..12.min(h.len())]
}

/// Is `r` a live reference to the object `hash` stored at `obj`?
#[derive(Debug, Clone, PartialEq)]
pub enum RefState {
    Live,
    Missing,
    Changed,
}

pub fn ref_state(hash: &str, obj: &Path, r: &registry::ObjRef) -> RefState {
    if r.path == obj {
        // a store-owned ref (pulled object): live while the object exists
        return if obj.exists() { RefState::Live } else { RefState::Missing };
    }
    if fs::metadata(&r.path).map(|m| m.is_file()).unwrap_or(false) {
        match crate::hashing::hash_file(&r.path) {
            Ok(h) if h == hash => RefState::Live,
            _ => RefState::Changed,
        }
    } else {
        RefState::Missing
    }
}
