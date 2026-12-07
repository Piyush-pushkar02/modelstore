use super::*;
use crate::plat;
use serde_json::Value;
use std::collections::HashSet;

/// `root` is the hub cache dir containing `models--<org>--<name>` folders.
pub struct HuggingFace {
    pub root: PathBuf,
}

impl Source for HuggingFace {
    fn name(&self) -> &'static str {
        "huggingface"
    }

    fn annotate(&self, inv: &mut Inventory) {
        let Ok(rd) = std::fs::read_dir(&self.root) else { return };
        let mut dirs: Vec<_> = rd.filter_map(Result::ok).collect();
        dirs.sort_by_key(|e| e.file_name());
        for e in dirs {
            let fname = e.file_name().to_string_lossy().into_owned();
            let Some(rest) = fname.strip_prefix("models--") else { continue };
            scan_repo(&e.path(), &rest.replacen("--", "/", 1), inv);
        }
    }
}

fn scan_repo(dir: &Path, model: &str, inv: &mut Inventory) {
    let blobs = dir.join("blobs");
    let mut snaps: Vec<PathBuf> = std::fs::read_dir(dir.join("snapshots"))
        .map(|rd| rd.filter_map(Result::ok).map(|e| e.path()).filter(|p| p.is_dir()).collect())
        .unwrap_or_default();
    snaps.sort();
    let multi = snaps.len() > 1;

    let mut referenced: HashSet<(u64, u64)> = HashSet::new();
    // Regular-file snapshot entries, by size. Without symlinks (Windows without Developer Mode)
    // `huggingface_hub` stores full COPIES of the blobs in `snapshots/`: such a copy is a
    // duplicate of its blob (a good dedup target), not a reason to call the blob an orphan.
    let mut copies: std::collections::BTreeMap<u64, String> = std::collections::BTreeMap::new();
    let mut missing: Vec<String> = Vec::new();
    let mut useless: Vec<PathBuf> = Vec::new();
    let mut expected: Option<u64> = None;

    for snap in &snaps {
        let rev = snap.file_name().map(|s| s.to_string_lossy().chars().take(8).collect::<String>()).unwrap_or_default();
        for en in WalkDir::new(snap).follow_links(false).into_iter().filter_map(Result::ok) {
            if !(en.file_type().is_file() || en.file_type().is_symlink()) {
                continue;
            }
            let p = en.path();
            let Ok(md) = plat::stat(p) else {
                inv.warnings.push(format!("dangling snapshot entry {}", p.display()));
                continue;
            };
            referenced.insert(md.identity());
            let rel = p.strip_prefix(snap).unwrap_or(p).to_string_lossy().into_owned();
            let tag = if multi { format!("{rev}/{rel}") } else { rel };
            if en.file_type().is_file() && md.size > 0 {
                copies.entry(md.size).or_insert_with(|| tag.clone());
            }
            if let Some(idx) = inv.lookup(p) {
                inv.add_ref(idx, Reference { app: "hf".into(), model: model.to_string(), tag, path: p.to_path_buf() });
            }
        }
        // Sharded safetensors: every file named in the index must exist in the snapshot.
        if let Ok(bytes) = std::fs::read(snap.join("model.safetensors.index.json")) {
            if let Ok(v) = serde_json::from_slice::<Value>(&bytes) {
                if let Some(t) = v.pointer("/metadata/total_size").and_then(|t| t.as_u64()) {
                    expected = Some(expected.map_or(t, |e| e.max(t)));
                }
                let shards: std::collections::BTreeSet<&str> = v
                    .get("weight_map")
                    .and_then(|w| w.as_object())
                    .map(|m| m.values().filter_map(|x| x.as_str()).collect())
                    .unwrap_or_default();
                for s in shards {
                    if !snap.join(s).exists() {
                        if !useless.contains(snap) {
                            useless.push(snap.clone());
                        }
                        missing.push(if multi { format!("{rev}/{s}") } else { s.to_string() });
                    }
                }
            }
        }
    }

    // Blobs: `.incomplete` downloads are flagged directly; unreferenced blobs are orphans.
    let mut incomplete = Vec::new();
    if let Ok(rd) = std::fs::read_dir(&blobs) {
        let mut ents: Vec<_> = rd.filter_map(Result::ok).collect();
        ents.sort_by_key(|e| e.file_name());
        for b in ents {
            let p = b.path();
            if b.file_name().to_string_lossy().ends_with(".incomplete") {
                incomplete.push(p);
            } else if let Ok(md) = plat::stat(&p) {
                if !referenced.contains(&md.identity()) {
                    if let Some(idx) = inv.lookup(&p) {
                        match copies.get(&md.size) {
                            // a snapshot copy of this blob exists: name the blob after it
                            Some(tag) => inv.add_ref(idx, Reference { app: "hf".into(), model: model.to_string(), tag: tag.clone(), path: p.clone() }),
                            None => inv.flag(idx, "hf", "orphan"),
                        }
                    }
                }
            }
        }
    }
    if !incomplete.is_empty() || !missing.is_empty() {
        let (mut bytes, mut apparent, mut mtime) = (0u64, 0u64, None::<i64>);
        for p in &incomplete {
            if let Some(s) = stat(p) {
                bytes += s.allocated;
                apparent += s.size;
                mtime = Some(mtime.map_or(s.mtime_ns, |m| m.max(s.mtime_ns)));
            }
        }
        inv.partials.push(Partial {
            app: "hf".into(),
            model: model.to_string(),
            path: dir.to_path_buf(),
            incomplete_files: incomplete,
            bytes,
            apparent_bytes: apparent,
            missing_shards: missing,
            expected_bytes: expected,
            mtime_ns: mtime,
            useless_snapshots: useless,
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::walker::{walk, WalkConfig};
    use std::fs;
    #[cfg(unix)]
    use std::os::unix::fs::symlink;

    fn gguf_like() -> Vec<u8> {
        let mut v = b"GGUF\x03\0\0\0".to_vec();
        v.extend([9u8; 40]);
        v
    }

    #[cfg(unix)]
    #[test]
    fn snapshot_symlinks_resolve_and_incomplete_detected() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path().join("hub");
        let repo = root.join("models--org--name");
        let snap = repo.join("snapshots/rev1");
        fs::create_dir_all(&snap).unwrap();
        fs::create_dir_all(repo.join("blobs")).unwrap();
        fs::write(repo.join("blobs/hash1"), gguf_like()).unwrap();
        fs::write(repo.join("blobs/hash2.incomplete"), b"half").unwrap();
        let mut lonely = gguf_like();
        lonely.push(1);
        fs::write(repo.join("blobs/lonely"), lonely).unwrap();
        symlink("../../blobs/hash1", snap.join("model-00001-of-00002.safetensors")).unwrap();
        fs::write(
            snap.join("model.safetensors.index.json"),
            r#"{"metadata":{"total_size":100},"weight_map":{"a":"model-00001-of-00002.safetensors","b":"model-00002-of-00002.safetensors"}}"#,
        )
        .unwrap();

        let w = walk(&WalkConfig { roots: vec![root.clone()], min_size: 20, prune: vec![], keep_unknown: false });
        let mut inv = Inventory::from_walk(w);
        HuggingFace { root }.annotate(&mut inv);
        let f1 = inv.files.iter().find(|f| f.canonical.ends_with("blobs/hash1")).unwrap();
        assert_eq!(f1.refs.len(), 1);
        assert_eq!((f1.refs[0].app.as_str(), f1.refs[0].model.as_str()), ("hf", "org/name"));
        assert_eq!(f1.paths.len(), 2, "blob path and snapshot symlink collapse onto one physical file");
        assert!(inv.files.iter().find(|f| f.canonical.ends_with("lonely")).unwrap().flags.contains("orphan"));
        assert_eq!(inv.partials.len(), 1);
        let p = &inv.partials[0];
        assert_eq!(p.incomplete_files.len(), 1);
        assert_eq!(p.missing_shards, vec!["model-00002-of-00002.safetensors".to_string()]);
        assert_eq!(p.expected_bytes, Some(100));
    }

    /// Windows without Developer Mode: the snapshot holds full copies instead of symlinks.
    #[test]
    fn snapshot_copies_are_duplicates_of_their_blobs_not_orphans() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path().join("hub");
        let repo = root.join("models--org--name");
        let snap = repo.join("snapshots/rev1");
        fs::create_dir_all(&snap).unwrap();
        fs::create_dir_all(repo.join("blobs")).unwrap();
        fs::write(repo.join("blobs/hash1"), gguf_like()).unwrap();
        fs::write(snap.join("model.gguf"), gguf_like()).unwrap(); // a full copy, not a link
        let mut lonely = gguf_like();
        lonely.push(1);
        fs::write(repo.join("blobs/lonely"), lonely).unwrap(); // no copy of this one anywhere

        let w = walk(&WalkConfig { roots: vec![root.clone()], min_size: 20, prune: vec![], keep_unknown: false });
        let mut inv = Inventory::from_walk(w);
        HuggingFace { root }.annotate(&mut inv);
        inv.finish(false, &mut crate::hashing::HashCache::load(None));
        let by = |n: &str| inv.files.iter().find(|f| f.canonical.ends_with(n)).unwrap();
        let (blob, copy) = (by("blobs/hash1"), by("snapshots/rev1/model.gguf"));
        assert!(!blob.flags.contains("orphan"), "a blob with a snapshot copy is not an orphan");
        assert!(by("lonely").flags.contains("orphan"));
        assert_eq!(blob.refs.len(), 1);
        assert_eq!((blob.refs[0].model.as_str(), blob.refs[0].tag.as_str()), ("org/name", "model.gguf"));
        assert_eq!(copy.refs.len(), 1);
        // the two are an exact-duplicate group, so dedup can replace the copy
        assert_eq!(inv.dup_groups.len(), 1);
        assert_eq!(inv.dup_groups[0].files.len(), 2);
        // and the keeper is the blob, never the copy
        let members: Vec<&crate::inventory::PhysFile> = inv.dup_groups[0].files.iter().map(|&i| &inv.files[i]).collect();
        let (k, why) = crate::dedup::pick_keeper(&members);
        assert!(members[k].canonical.ends_with("blobs/hash1"), "{why}");
        assert_eq!(why, "content-addressed store (Hugging Face blob)");
    }
}
