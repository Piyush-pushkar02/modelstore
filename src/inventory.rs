//! Physical files found by the generic core, annotated by optional source plugins,
//! then size-bucketed and hashed to find exact duplicates.
use crate::formats::ModelInfo;
use crate::hashing::{hash_many_with, FileKey, HashCache, HashStats};
use crate::progress::Progress;
use crate::share::{self, ShareInfo};
use crate::sources::{Partial, Reference};
use crate::walker::{WalkStats, Walked};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet, HashMap, HashSet};
use crate::plat;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct PhysFile {
    /// Fully resolved path (symlinks followed).
    pub canonical: PathBuf,
    /// Every path the walk reached this physical file through (symlinks, hard links).
    pub paths: Vec<PathBuf>,
    pub dev: u64,
    pub ino: u64,
    pub size: u64,
    pub mtime_ns: i64,
    pub is_dir: bool,
    pub format: String,
    pub confidence: String,
    pub info: ModelInfo,
    /// Added by source plugins.
    pub refs: Vec<Reference>,
    pub app_hint: Option<String>,
    /// Extra statuses set by plugins (e.g. "orphan").
    pub flags: BTreeSet<String>,
    pub hash: Option<String>,
    /// Clone / reflink facts, filled in only for files that are in a duplicate group.
    pub share: Option<ShareInfo>,
}

#[derive(Debug, Clone, Serialize)]
pub struct DupGroup {
    pub hash: String,
    pub size: u64,
    /// Indices into `Inventory::files`.
    pub files: Vec<usize>,
}

#[derive(Debug)]
pub struct Inventory {
    pub files: Vec<PhysFile>,
    index: HashMap<(u64, u64), usize>,
    pub partials: Vec<Partial>,
    pub dup_groups: Vec<DupGroup>,
    pub hash_stats: HashStats,
    pub walk: WalkStats,
    pub unknown_large: Vec<(PathBuf, u64)>,
    pub warnings: Vec<String>,
}

impl Inventory {
    pub fn from_walk(w: Walked) -> Self {
        let mut files = w.files;
        files.sort_by(|a, b| b.size.cmp(&a.size).then(a.canonical.cmp(&b.canonical)));
        let index = files.iter().enumerate().map(|(i, f)| ((f.dev, f.ino), i)).collect();
        Inventory {
            files,
            index,
            partials: vec![],
            dup_groups: vec![],
            hash_stats: HashStats::default(),
            walk: w.stats,
            unknown_large: w.unknown_large,
            warnings: vec![],
        }
    }

    /// Which core-found physical file does `p` (following symlinks) refer to?
    pub fn lookup(&self, p: &Path) -> Option<usize> {
        let st = plat::stat(p).ok()?;
        self.index.get(&st.identity()).copied()
    }

    pub fn add_ref(&mut self, idx: usize, r: Reference) {
        let f = &mut self.files[idx];
        if !f.refs.contains(&r) {
            f.refs.push(r);
            f.refs.sort_by(|a, b| (&a.app, &a.model, &a.tag, &a.path).cmp(&(&b.app, &b.model, &b.tag, &b.path)));
        }
    }

    pub fn flag(&mut self, idx: usize, app: &str, status: &str) {
        let f = &mut self.files[idx];
        f.flags.insert(status.to_string());
        f.app_hint.get_or_insert_with(|| app.to_string());
    }

    /// Size-bucket, hash colliding sizes (or all), group exact duplicates.
    #[cfg(test)]
    pub fn finish(&mut self, hash_all: bool, cache: &mut HashCache) {
        self.finish_with(hash_all, cache, &Progress::off())
    }

    /// `finish` with live progress for the hash phase.
    pub fn finish_with(&mut self, hash_all: bool, cache: &mut HashCache, progress: &Progress) {
        // An incomplete download is reported as partial-download, not as a model file.
        let mut incomplete: HashSet<(u64, u64)> = HashSet::new();
        for p in &self.partials {
            for f in &p.incomplete_files {
                if let Ok(m) = plat::stat(f) {
                    incomplete.insert(m.identity());
                }
            }
        }
        if !incomplete.is_empty() {
            self.files.retain(|f| !incomplete.contains(&(f.dev, f.ino)));
            self.index = self.files.iter().enumerate().map(|(i, f)| ((f.dev, f.ino), i)).collect();
        }

        let mut by_size: BTreeMap<u64, Vec<usize>> = BTreeMap::new();
        for (i, f) in self.files.iter().enumerate().filter(|(_, f)| !f.is_dir) {
            by_size.entry(f.size).or_default().push(i);
        }
        let mut to_hash: Vec<usize> = if hash_all {
            by_size.values().flatten().copied().collect()
        } else {
            by_size.values().filter(|v| v.len() > 1).flatten().copied().collect()
        };
        to_hash.sort_unstable();
        let jobs: Vec<(PathBuf, FileKey)> = to_hash
            .iter()
            .map(|&i| {
                let f = &self.files[i];
                (f.canonical.clone(), FileKey { dev: f.dev, ino: f.ino, size: f.size, mtime_ns: f.mtime_ns })
            })
            .collect();
        let candidates = by_size.values().map(Vec::len).sum::<usize>();
        let (hashes, stats, hw) = hash_many_with(&jobs, cache, progress);
        if progress.is_live() && !jobs.is_empty() {
            progress.hash_end(stats.hashed_files, stats.hashed_bytes, stats.cache_hits, candidates - jobs.len());
        }
        self.hash_stats = stats;
        self.warnings.extend(hw);
        for (&i, h) in to_hash.iter().zip(hashes) {
            self.files[i].hash = h;
        }
        let mut by_hash: BTreeMap<(u64, String), Vec<usize>> = BTreeMap::new();
        for (i, f) in self.files.iter().enumerate() {
            if let Some(h) = &f.hash {
                by_hash.entry((f.size, h.clone())).or_default().push(i);
            }
        }
        self.dup_groups = by_hash
            .into_iter()
            .filter(|(_, v)| v.len() > 1)
            .map(|((size, hash), files)| DupGroup { hash, size, files })
            .collect();
        // One cheap probe per file that is in a duplicate group: is it already a clone?
        let members: Vec<usize> = self.dup_groups.iter().flat_map(|g| g.files.iter().copied()).collect();
        for i in members {
            if !self.files[i].is_dir {
                self.files[i].share = Some(share::probe(&self.files[i].canonical));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::walker::{walk, WalkConfig};
    use std::fs;

    fn run(root: &Path, hash_all: bool, cache: &mut HashCache) -> Inventory {
        let w = walk(&WalkConfig { roots: vec![root.to_path_buf()], min_size: 0, prune: vec![], keep_unknown: false });
        let mut inv = Inventory::from_walk(w);
        inv.finish(hash_all, cache);
        inv
    }

    fn gguf_with(tag: u8) -> Vec<u8> {
        let mut v = b"GGUF\x03\0\0\0".to_vec();
        v.extend([tag; 40]);
        v
    }

    #[test]
    #[cfg(unix)]
    fn symlink_and_hardlink_collapse_to_one_physical_file() {
        let d = tempfile::tempdir().unwrap();
        let real = d.path().join("real.gguf");
        fs::write(&real, gguf_with(1)).unwrap();
        std::os::unix::fs::symlink(&real, d.path().join("sym")).unwrap();
        fs::hard_link(&real, d.path().join("hard")).unwrap();
        let inv = run(d.path(), false, &mut HashCache::load(None));
        assert_eq!(inv.files.len(), 1);
        assert_eq!(inv.files[0].paths.len(), 3);
        assert!(inv.dup_groups.is_empty());
        assert_eq!(inv.hash_stats.hashed_files, 0);
    }

    #[test]
    fn extensionless_gguf_copy_elsewhere_is_found_as_exact_duplicate() {
        let d = tempfile::tempdir().unwrap();
        fs::create_dir_all(d.path().join("Downloads")).unwrap();
        fs::create_dir_all(d.path().join("app/blobs")).unwrap();
        fs::write(d.path().join("Downloads/model"), gguf_with(7)).unwrap();
        fs::write(d.path().join("app/blobs/sha256-abc"), gguf_with(7)).unwrap();
        fs::write(d.path().join("app/blobs/other"), gguf_with(8)).unwrap(); // same size, different bytes
        let inv = run(d.path(), false, &mut HashCache::load(None));
        assert_eq!(inv.files.len(), 3);
        assert_eq!(inv.dup_groups.len(), 1);
        assert_eq!(inv.dup_groups[0].files.len(), 2);
        assert_eq!(inv.hash_stats.hashed_files, 3);
    }

    #[test]
    fn unique_sizes_are_not_hashed() {
        let d = tempfile::tempdir().unwrap();
        fs::write(d.path().join("a"), gguf_with(1)).unwrap();
        let mut longer = gguf_with(2);
        longer.push(0);
        fs::write(d.path().join("b"), longer).unwrap();
        let inv = run(d.path(), false, &mut HashCache::load(None));
        assert_eq!(inv.files.len(), 2);
        assert_eq!(inv.hash_stats.hashed_files, 0);
        assert!(inv.files.iter().all(|f| f.hash.is_none()));
        let inv = run(d.path(), true, &mut HashCache::load(None));
        assert_eq!(inv.hash_stats.hashed_files, 2);
    }

    #[test]
    fn second_scan_hits_hash_cache() {
        let d = tempfile::tempdir().unwrap();
        let tree = d.path().join("t");
        fs::create_dir_all(&tree).unwrap();
        fs::write(tree.join("a"), gguf_with(3)).unwrap();
        fs::write(tree.join("b"), gguf_with(3)).unwrap();
        let cp = d.path().join("cache.json");
        let mut c1 = HashCache::load(Some(cp.clone()));
        let i1 = run(&tree, false, &mut c1);
        c1.save().unwrap();
        assert_eq!((i1.hash_stats.hashed_files, i1.hash_stats.cache_hits), (2, 0));
        let mut c2 = HashCache::load(Some(cp));
        let i2 = run(&tree, false, &mut c2);
        assert_eq!((i2.hash_stats.hashed_files, i2.hash_stats.cache_hits), (0, 2));
        assert_eq!(i2.dup_groups.len(), 1);
    }
}
