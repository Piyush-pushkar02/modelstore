//! Generic core: walk roots, stat-qualify by size, sniff by content. Knows nothing about apps.
use crate::formats;
use crate::inventory::PhysFile;
use crate::plat;
use crate::progress::Progress;
use crate::sniff;
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{BTreeSet, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use walkdir::WalkDir;

/// Directory patterns skipped by default. A pattern without `/` matches a directory name;
/// with `/` it matches the trailing path components. `*` is a wildcard within a component.
pub const DEFAULT_PRUNE: &[&str] = &[
    ".git",
    "node_modules",
    "target",
    ".Trash",
    "Library/Caches/com.apple.*",
    "Library/Containers",
    "Library/Group Containers",
    "*.photoslibrary",
    // cloud placeholders: opening these can trigger a download
    "Library/Mobile Documents",
    "Library/CloudStorage",
];

/// The built-in prune list plus the OS's own noise (Windows: system directories, temp, recycle bin).
pub fn default_prune() -> Vec<String> {
    DEFAULT_PRUNE.iter().map(|s| s.to_string()).chain(plat::system_prune_patterns()).collect()
}

pub struct WalkConfig {
    pub roots: Vec<PathBuf>,
    pub min_size: u64,
    pub prune: Vec<String>,
    pub keep_unknown: bool,
}

#[derive(Debug, Default, Clone, Serialize)]
pub struct WalkStats {
    pub entries: u64,
    pub pruned_dirs: u64,
    pub candidates: u64,
    pub opened: u64,
    pub identified: u64,
    pub unknown_large: u64,
    pub errors: u64,
    pub seconds: f64,
}

pub struct Walked {
    pub files: Vec<PhysFile>,
    pub unknown_large: Vec<(PathBuf, u64)>,
    pub stats: WalkStats,
}

fn glob(pat: &str, s: &str) -> bool {
    let parts: Vec<&str> = pat.split('*').collect();
    if parts.len() == 1 {
        return pat == s;
    }
    let mut rest = s;
    for (i, part) in parts.iter().enumerate() {
        if i == 0 {
            match rest.strip_prefix(part) {
                Some(r) => rest = r,
                None => return false,
            }
        } else if i == parts.len() - 1 {
            return rest.ends_with(part);
        } else {
            match rest.find(part) {
                Some(p) => rest = &rest[p + part.len()..],
                None => return false,
            }
        }
    }
    true
}

fn norm(s: &str, windows: bool) -> String {
    if windows {
        s.to_lowercase()
    } else {
        s.to_string()
    }
}

/// `C:\...` or `C:/...`: a Windows drive-absolute path.
fn drive_absolute(p: &str) -> bool {
    let b = p.as_bytes();
    b.len() >= 3 && b[0].is_ascii_alphabetic() && b[1] == b':' && (b[2] == b'\\' || b[2] == b'/')
}

pub fn is_pruned(path: &Path, patterns: &[String]) -> bool {
    is_pruned_with(path, patterns, cfg!(windows))
}

/// `windows`: compare without regard to case, accept backslashes in patterns, and let a
/// drive-absolute pattern (the Windows system directories) name exactly that directory.
fn is_pruned_with(path: &Path, patterns: &[String], windows: bool) -> bool {
    let comps: Vec<String> = if windows {
        path.to_string_lossy().split(['\\', '/']).filter(|c| !c.is_empty()).map(|c| norm(c, true)).collect()
    } else {
        path.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect()
    };
    patterns.iter().any(|pat| {
        if windows && drive_absolute(pat) {
            let trim = |s: String| s.trim_end_matches(['\\', '/']).replace('/', "\\");
            return trim(norm(&path.to_string_lossy(), true)) == trim(norm(pat, true));
        }
        let pat = norm(&if windows { pat.replace('\\', "/") } else { pat.clone() }, windows);
        let pc: Vec<&str> = pat.split('/').filter(|c| !c.is_empty()).collect();
        !pc.is_empty()
            && comps.len() >= pc.len()
            && pc.iter().zip(&comps[comps.len() - pc.len()..]).all(|(p, c)| glob(p, c))
    })
}

/// A cloud placeholder (macOS dataless file, OneDrive recall-on-access file): reading it
/// would download it.
pub(crate) fn dataless(md: &fs::Metadata) -> bool {
    plat::dataless(md)
}

fn blank(canonical: PathBuf, st: &plat::Stat, size: u64, path: PathBuf) -> PhysFile {
    PhysFile {
        canonical,
        paths: vec![path],
        dev: st.dev,
        ino: st.ino,
        size,
        mtime_ns: st.mtime_ns,
        is_dir: false,
        format: String::new(),
        confidence: String::new(),
        info: Default::default(),
        refs: vec![],
        app_hint: None,
        flags: BTreeSet::new(),
        hash: None,
        share: None,
    }
}

/// Canonicalized roots with any root nested inside another one dropped.
fn effective_roots(cfg: &WalkConfig) -> Vec<PathBuf> {
    let canon_roots: Vec<PathBuf> = cfg.roots.iter().filter_map(|r| plat::canonicalize(r).ok()).collect();
    canon_roots
        .iter()
        .enumerate()
        .filter(|(i, r)| !canon_roots.iter().enumerate().any(|(j, o)| j != *i && r.starts_with(o) && (*r != o || j < *i)))
        .map(|(_, r)| r.clone())
        .collect()
}

/// What the parallel directory reader attaches to an entry.
#[derive(Debug, Default)]
enum Item {
    #[default]
    None,
    /// A regular file (or a symlink to one) that passed the size and dataless filters.
    File(fs::Metadata),
    /// A `.mlpackage` / `.mlmodelc` directory of at least `min_size` bytes in total.
    Coreml(u64, fs::Metadata),
    /// `metadata()` failed on a regular file.
    Error,
}

/// Header parsing (best effort, header bytes only) and deterministic ordering.
fn finish_walk(mut files: Vec<PhysFile>, mut unknown_large: Vec<(PathBuf, u64)>, mut stats: WalkStats, start: Instant) -> Walked {
    files.par_iter_mut().for_each(|f| {
        f.paths.sort();
        f.paths.dedup();
        if !f.is_dir {
            f.info = formats::inspect(&f.canonical, &f.format, &f.paths);
        }
    });
    unknown_large.sort();
    stats.seconds = start.elapsed().as_secs_f64();
    Walked { files, unknown_large, stats }
}

/// Parallel walker. Directory reads, prune checks and the per-file `stat` run on a thread pool
/// (`jwalk`); the stat-qualified candidates are then sorted by path and sniffed/indexed on one thread,
/// so the result does not depend on thread timing. Same semantics as `walk_sequential`: prune list,
/// symlinked directories never followed, dataless files skipped, `--min-size` filtered before any file
/// is opened, same counters.
#[cfg(test)]
pub fn walk(cfg: &WalkConfig) -> Walked {
    walk_with(cfg, &Progress::off())
}

/// `walk` reporting live counts to `progress`.
pub fn walk_with(cfg: &WalkConfig, progress: &Progress) -> Walked {
    let start = Instant::now();
    progress.walk_start();
    let mut stats = WalkStats::default();
    let pruned = Arc::new(AtomicU64::new(0));
    let threads = std::thread::available_parallelism().map(|n| n.get()).unwrap_or(4) * 2;
    let mut cands: Vec<(PathBuf, fs::Metadata, bool)> = Vec::new(); // (path, metadata, is_coreml)
    let mut coreml_size: HashMap<PathBuf, u64> = HashMap::new();

    for root in effective_roots(cfg) {
        let prune = cfg.prune.clone();
        let min = cfg.min_size;
        let pruned_c = Arc::clone(&pruned);
        let wd = jwalk::WalkDirGeneric::<((), Item)>::new(&root)
            .skip_hidden(false)
            .follow_links(false)
            .parallelism(jwalk::Parallelism::RayonNewPool(threads))
            .process_read_dir(move |_depth, _path, _state, children| {
                for child in children.iter_mut() {
                    let Ok(e) = child else { continue };
                    let ft = e.file_type();
                    if ft.is_dir() {
                        let path = e.path();
                        if is_pruned(&path, &prune) {
                            pruned_c.fetch_add(1, Ordering::Relaxed);
                            e.read_children_path = None;
                            continue;
                        }
                        let name = e.file_name().to_string_lossy();
                        if name.ends_with(".mlpackage") || name.ends_with(".mlmodelc") {
                            e.read_children_path = None;
                            let total: u64 = WalkDir::new(&path)
                                .follow_links(false)
                                .into_iter()
                                .filter_map(Result::ok)
                                .filter(|x| x.file_type().is_file())
                                .filter_map(|x| x.metadata().ok())
                                .map(|m| m.len())
                                .sum();
                            if total >= min {
                                if let Ok(md) = e.metadata() {
                                    e.client_state = Item::Coreml(total, md);
                                }
                            }
                        }
                        continue;
                    }
                    // Symlinked files resolve to their target; symlinked directories are ignored.
                    let md = if ft.is_symlink() {
                        match fs::metadata(e.path()) {
                            Ok(m) => m,
                            Err(_) => continue,
                        }
                    } else if ft.is_file() {
                        match e.metadata() {
                            Ok(m) => m,
                            Err(_) => {
                                e.client_state = Item::Error;
                                continue;
                            }
                        }
                    } else {
                        continue;
                    };
                    if !md.is_file() || md.len() < min || dataless(&md) {
                        continue;
                    }
                    e.client_state = Item::File(md);
                }
            });
        for next in wd {
            let mut e = match next {
                Ok(e) => e,
                Err(_) => {
                    stats.errors += 1;
                    continue;
                }
            };
            stats.entries += 1;
            let is_dir = e.file_type().is_dir();
            progress.walk_entry(is_dir);
            if is_dir && e.depth <= 1 {
                progress.walk_root(&e.path());
            }
            if e.read_children_error.is_some() {
                stats.errors += 1;
            }
            match std::mem::take(&mut e.client_state) {
                Item::None => {}
                Item::Error => stats.errors += 1,
                Item::File(md) => {
                    progress.walk_candidate(md.len());
                    cands.push((e.path(), md, false));
                }
                Item::Coreml(total, md) => {
                    let p = e.path();
                    progress.walk_candidate(total);
                    coreml_size.insert(p.clone(), total);
                    cands.push((p, md, true));
                }
            }
        }
    }
    stats.pruned_dirs = pruned.load(Ordering::Relaxed);
    cands.sort_by(|a, b| a.0.cmp(&b.0));
    progress.walk_end();
    progress.sniff_start(cands.len() as u64);

    let mut files: Vec<PhysFile> = Vec::new();
    let mut index: HashMap<(u64, u64), usize> = HashMap::new();
    let mut unknown_keys: HashSet<(u64, u64)> = HashSet::new();
    let mut unknown_large = Vec::new();
    for (path, md, is_coreml) in cands {
        progress.sniff_inc();
        stats.candidates += 1;
        let Ok(st) = plat::stat_of(&md, &path, true) else {
            stats.errors += 1;
            continue;
        };
        let key = st.identity();
        if is_coreml {
            let mut pf = blank(path.clone(), &st, coreml_size[&path], path);
            pf.is_dir = true;
            pf.format = "coreml".into();
            pf.confidence = "medium".into();
            if !index.contains_key(&key) {
                index.insert(key, files.len());
                stats.identified += 1;
                files.push(pf);
            }
            continue;
        }
        if let Some(&i) = index.get(&key) {
            if !files[i].paths.contains(&path) {
                files[i].paths.push(path);
            }
            continue;
        }
        if unknown_keys.contains(&key) {
            continue;
        }
        stats.opened += 1;
        match fs::File::open(&path).and_then(|mut f| sniff::sniff(&mut f, md.len(), &path)) {
            Ok(Some(sn)) => {
                let canon = plat::canonicalize(&path).unwrap_or_else(|_| path.clone());
                let mut pf = blank(canon, &st, md.len(), path);
                pf.format = sn.format.into();
                pf.confidence = sn.confidence.into();
                index.insert(key, files.len());
                stats.identified += 1;
                files.push(pf);
            }
            Ok(None) => {
                unknown_keys.insert(key);
                stats.unknown_large += 1;
                if cfg.keep_unknown {
                    unknown_large.push((path, md.len()));
                }
            }
            Err(_) => stats.errors += 1,
        }
    }
    let w = finish_walk(files, unknown_large, stats, start);
    progress.sniff_end(w.files.len() as u64, w.files.iter().map(|f| f.size).sum());
    w
}

/// The original single-threaded walker. Kept as the test oracle for `walk` and reachable through the
/// hidden `--sequential-walk` flag for timing comparisons.
#[cfg(test)]
pub fn walk_sequential(cfg: &WalkConfig) -> Walked {
    walk_sequential_with(cfg, &Progress::off())
}

/// `walk_sequential` with live counts; the walk and sniff are interleaved, so one phase covers both.
pub fn walk_sequential_with(cfg: &WalkConfig, progress: &Progress) -> Walked {
    let start = Instant::now();
    progress.walk_start();
    let mut stats = WalkStats::default();
    let mut files: Vec<PhysFile> = Vec::new();
    let mut index: HashMap<(u64, u64), usize> = HashMap::new();
    let mut unknown_keys: HashSet<(u64, u64)> = HashSet::new();
    let mut unknown_large = Vec::new();

    let roots = effective_roots(cfg);
    for root in &roots {
        let mut it = WalkDir::new(root).follow_links(false).into_iter();
        while let Some(next) = it.next() {
            let e = match next {
                Ok(e) => e,
                Err(_) => {
                    stats.errors += 1;
                    continue;
                }
            };
            stats.entries += 1;
            let ft = e.file_type();
            progress.walk_entry(ft.is_dir());
            if ft.is_dir() && e.depth() <= 1 {
                progress.walk_root(e.path());
            }
            let name = e.file_name().to_string_lossy();
            if ft.is_dir() {
                if e.depth() > 0 && is_pruned(e.path(), &cfg.prune) {
                    stats.pruned_dirs += 1;
                    it.skip_current_dir();
                    continue;
                }
                if name.ends_with(".mlpackage") || name.ends_with(".mlmodelc") {
                    it.skip_current_dir();
                    let total: u64 = WalkDir::new(e.path())
                        .follow_links(false)
                        .into_iter()
                        .filter_map(Result::ok)
                        .filter(|x| x.file_type().is_file())
                        .filter_map(|x| x.metadata().ok())
                        .map(|m| m.len())
                        .sum();
                    if total >= cfg.min_size {
                        if let Some(st) = e.metadata().ok().and_then(|md| plat::stat_of(&md, e.path(), true).ok()) {
                            progress.walk_candidate(total);
                            stats.candidates += 1;
                            let mut pf = blank(e.path().to_path_buf(), &st, total, e.path().to_path_buf());
                            pf.is_dir = true;
                            pf.format = "coreml".into();
                            pf.confidence = "medium".into();
                            if !index.contains_key(&(pf.dev, pf.ino)) {
                                index.insert((pf.dev, pf.ino), files.len());
                                stats.identified += 1;
                                files.push(pf);
                            }
                        }
                    }
                }
                continue;
            }
            // Files: symlinked files resolve to their target; symlinked directories are ignored.
            let md = if ft.is_symlink() {
                match fs::metadata(e.path()) {
                    Ok(m) => m,
                    Err(_) => continue,
                }
            } else if ft.is_file() {
                match e.metadata() {
                    Ok(m) => m,
                    Err(_) => {
                        stats.errors += 1;
                        continue;
                    }
                }
            } else {
                continue;
            };
            if !md.is_file() || md.len() < cfg.min_size || dataless(&md) {
                continue;
            }
            progress.walk_candidate(md.len());
            stats.candidates += 1;
            let Ok(st) = plat::stat_of(&md, e.path(), true) else {
                stats.errors += 1;
                continue;
            };
            let key = st.identity();
            if let Some(&i) = index.get(&key) {
                let p = e.path().to_path_buf();
                if !files[i].paths.contains(&p) {
                    files[i].paths.push(p);
                }
                continue;
            }
            if unknown_keys.contains(&key) {
                continue;
            }
            stats.opened += 1;
            let sniffed = fs::File::open(e.path()).and_then(|mut f| sniff::sniff(&mut f, md.len(), e.path()));
            match sniffed {
                Ok(Some(sn)) => {
                    let canon = plat::canonicalize(e.path()).unwrap_or_else(|_| e.path().to_path_buf());
                    let mut pf = blank(canon, &st, md.len(), e.path().to_path_buf());
                    pf.format = sn.format.into();
                    pf.confidence = sn.confidence.into();
                    index.insert(key, files.len());
                    stats.identified += 1;
                    files.push(pf);
                }
                Ok(None) => {
                    unknown_keys.insert(key);
                    stats.unknown_large += 1;
                    if cfg.keep_unknown {
                        unknown_large.push((e.path().to_path_buf(), md.len()));
                    }
                }
                Err(_) => stats.errors += 1,
            }
        }
    }
    // Header parsing (best effort, header bytes only).
    for f in &mut files {
        f.paths.sort();
        f.paths.dedup();
        if !f.is_dir {
            f.info = formats::inspect(&f.canonical, &f.format, &f.paths);
        }
    }
    unknown_large.sort();
    stats.seconds = start.elapsed().as_secs_f64();
    progress.walk_end();
    progress.sniff_end(files.len() as u64, files.iter().map(|f| f.size).sum());
    Walked { files, unknown_large, stats }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cfg(root: &Path, min: u64) -> WalkConfig {
        WalkConfig { roots: vec![root.to_path_buf()], min_size: min, prune: DEFAULT_PRUNE.iter().map(|s| s.to_string()).collect(), keep_unknown: true }
    }
    fn gguf() -> Vec<u8> {
        let mut v = b"GGUF\x03\0\0\0".to_vec();
        v.extend([0u8; 40]);
        v
    }

    #[test]
    fn windows_pruning_is_case_insensitive_and_system_dirs_are_exact() {
        let pats: Vec<String> = ["node_modules", "AppData/Local/Temp", "$Recycle.Bin", r"C:\Windows", r"C:\Program Files"].map(String::from).to_vec();
        let w = |p: &str| is_pruned_with(Path::new(p), &pats, true);
        assert!(w(r"C:\Users\me\AppData\Local\Temp"));
        assert!(w(r"C:\Users\me\appdata\local\temp"));
        assert!(w(r"D:\$RECYCLE.BIN"));
        assert!(w(r"C:\Users\me\proj\Node_Modules"));
        assert!(w(r"c:\windows"), "the system directory itself");
        assert!(w(r"C:\Windows\"), "a trailing separator does not matter");
        // a user directory merely named Windows, or a path below an unrelated root, is not pruned
        assert!(!w(r"C:\Users\me\Windows"));
        assert!(!w(r"D:\Windows"));
        assert!(!w(r"C:\Users\me\AppData\Local\Programs"));
        // on Unix the same patterns stay case-sensitive
        assert!(!is_pruned_with(Path::new("/h/appdata/local/temp"), &pats, false));
        assert!(is_pruned_with(Path::new("/h/AppData/Local/Temp"), &pats, false));
    }

    #[test]
    fn prune_patterns() {
        let p: Vec<String> = DEFAULT_PRUNE.iter().map(|s| s.to_string()).collect();
        assert!(is_pruned(Path::new("/h/proj/node_modules"), &p));
        assert!(is_pruned(Path::new("/h/Library/Caches/com.apple.Safari"), &p));
        assert!(is_pruned(Path::new("/h/Pictures/Photos Library.photoslibrary"), &p));
        assert!(!is_pruned(Path::new("/h/Library/Caches/llama.cpp"), &p));
        assert!(!is_pruned(Path::new("/h/Containers"), &p));
    }

    #[test]
    fn finds_extensionless_gguf_anywhere_and_skips_pruned_dirs() {
        let d = tempfile::tempdir().unwrap();
        let a = d.path().join("some/deep/dir");
        let b = d.path().join("other");
        let nm = d.path().join("proj/node_modules/pkg");
        for x in [&a, &b, &nm] {
            fs::create_dir_all(x).unwrap();
        }
        fs::write(a.join("blob"), gguf()).unwrap();
        fs::write(b.join("copy-without-ext"), gguf()).unwrap();
        fs::write(nm.join("hidden.gguf"), gguf()).unwrap();
        fs::write(b.join("note.txt"), vec![b'x'; 100]).unwrap();
        let w = walk(&cfg(d.path(), 0));
        assert_eq!(w.files.len(), 2);
        assert!(w.files.iter().all(|f| f.format == "gguf"));
        assert!(w.files.iter().all(|f| !f.paths[0].to_string_lossy().contains("node_modules")));
        assert_eq!(w.stats.pruned_dirs, 1);
        assert_eq!(w.unknown_large.len(), 1); // note.txt
    }

    #[test]
    fn files_under_min_size_are_never_opened() {
        let d = tempfile::tempdir().unwrap();
        fs::write(d.path().join("tiny.gguf"), gguf()).unwrap();
        fs::write(d.path().join("tiny2"), gguf()).unwrap();
        let w = walk(&cfg(d.path(), 1000));
        assert_eq!(w.stats.opened, 0);
        assert!(w.files.is_empty());
        let w2 = walk(&cfg(d.path(), 10));
        assert_eq!(w2.stats.opened, 2);
    }

    #[test]
    #[cfg(unix)]
    fn pickle_is_detected_not_loaded_and_symlink_dirs_not_followed() {
        let d = tempfile::tempdir().unwrap();
        // a pickle whose payload would be dangerous if loaded; we only look at 2 bytes
        let mut pk = b"\x80\x04cos\nsystem\n(S'touch /tmp/modelstore-pwned'\ntR.".to_vec();
        pk.extend([0u8; 20]);
        fs::write(d.path().join("model.pkl"), &pk).unwrap();
        let real = d.path().join("real");
        fs::create_dir_all(&real).unwrap();
        fs::write(real.join("w"), gguf()).unwrap();
        std::os::unix::fs::symlink(&real, d.path().join("linkdir")).unwrap();
        std::os::unix::fs::symlink(real.join("w"), d.path().join("linkfile")).unwrap();
        let w = walk(&cfg(d.path(), 0));
        assert!(w.files.iter().any(|f| f.format == "pytorch-pickle"));
        let g = w.files.iter().find(|f| f.format == "gguf").unwrap();
        assert_eq!(g.paths.len(), 2, "real file + symlinked file, but not via the symlinked dir");
        assert!(!std::path::Path::new("/tmp/modelstore-pwned").exists());
    }

    #[test]
    fn coreml_directory_is_one_model() {
        let d = tempfile::tempdir().unwrap();
        let m = d.path().join("x.mlpackage/Data");
        fs::create_dir_all(&m).unwrap();
        fs::write(m.join("a.bin"), vec![0u8; 700]).unwrap();
        fs::write(m.join("b.bin"), vec![0u8; 500]).unwrap();
        let w = walk(&cfg(d.path(), 1000));
        assert_eq!(w.files.len(), 1);
        assert_eq!((w.files[0].format.as_str(), w.files[0].size, w.files[0].is_dir), ("coreml", 1200, true));
    }
}

#[cfg(test)]
mod parallel_tests {
    use super::*;

    fn gguf() -> Vec<u8> {
        let mut v = b"GGUF\x03\0\0\0".to_vec();
        v.extend([0u8; 40]);
        v
    }

    fn cfg(root: &Path, min: u64) -> WalkConfig {
        WalkConfig { roots: vec![root.to_path_buf()], min_size: min, prune: DEFAULT_PRUNE.iter().map(|s| s.to_string()).collect(), keep_unknown: true }
    }

    type Row = (Vec<PathBuf>, String, String, u64, bool, u64, u64);
    fn rows(w: &Walked) -> Vec<Row> {
        let mut v: Vec<Row> = w.files.iter().map(|f| (f.paths.clone(), f.format.clone(), f.confidence.clone(), f.size, f.is_dir, f.dev, f.ino)).collect();
        v.sort();
        v
    }
    fn counters(s: &WalkStats) -> [u64; 7] {
        [s.entries, s.pruned_dirs, s.candidates, s.opened, s.identified, s.unknown_large, s.errors]
    }

    /// Prunes (default and nested), symlinked dir/file/broken link, hard link, hidden dir, a Core ML
    /// directory, files below and above the size filter, unknown large files, empty dirs.
    fn fixture(root: &Path) {
        let mk = |p: &str| fs::create_dir_all(root.join(p)).unwrap();
        for d in ["a/b/c", "node_modules/pkg", ".git/objects", "Library/Caches/com.apple.Foo", "Library/Caches/keepme", "Library/Containers/x", "pics.photoslibrary/m", ".hidden/deep", "empty/dir", "m.mlpackage/Data", "target/debug"] {
            mk(d);
        }
        let w = |p: &str, data: &[u8]| fs::write(root.join(p), data).unwrap();
        w("a/b/c/model", &gguf());
        w("a/b/other.bin", &[gguf(), vec![1u8; 500]].concat());
        w("node_modules/pkg/hid.gguf", &gguf());
        w(".git/objects/blob", &gguf());
        w("Library/Caches/com.apple.Foo/x", &gguf());
        w("Library/Caches/keepme/ok", &gguf());
        w("Library/Containers/x/y", &gguf());
        w("pics.photoslibrary/m/z", &gguf());
        w(".hidden/deep/h.gguf", &[gguf(), vec![2u8; 300]].concat());
        w("target/debug/t", &gguf());
        w("small.gguf", b"GGUF\x03\0\0\0");
        w("note.txt", &vec![b'x'; 2000]);
        w("m.mlpackage/Data/a.bin", &vec![0u8; 700]);
        w("m.mlpackage/Data/b.bin", &vec![0u8; 500]);
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(root.join("a/b"), root.join("linkdir")).unwrap();
            std::os::unix::fs::symlink(root.join("a/b/c/model"), root.join("linkfile")).unwrap();
            std::os::unix::fs::symlink(root.join("nonexistent"), root.join("broken")).unwrap();
        }
        fs::hard_link(root.join("a/b/other.bin"), root.join("empty/hard")).unwrap();
        for i in 0..40 {
            mk(&format!("many/d{i}"));
            w(&format!("many/d{i}/f{i}"), &[gguf(), vec![i as u8; i * 7]].concat());
        }
    }

    #[test]
    fn parallel_walker_matches_the_sequential_oracle() {
        let d = tempfile::tempdir().unwrap();
        fixture(d.path());
        for min in [0u64, 60, 1000] {
            let old = walk_sequential(&cfg(d.path(), min));
            let new = walk(&cfg(d.path(), min));
            assert_eq!(rows(&old), rows(&new), "file set differs at min_size {min}");
            assert_eq!(counters(&old.stats), counters(&new.stats), "stats differ at min_size {min}");
            let (mut u1, mut u2) = (old.unknown_large.clone(), new.unknown_large.clone());
            u1.sort();
            u2.sort();
            assert_eq!(u1, u2);
            if min == 0 {
                assert!(old.files.len() >= 45, "fixture should find files, got {}", old.files.len());
                assert!(old.stats.pruned_dirs >= 6);
                // not found through the symlinked dir, and pruned content never appears
                assert!(new.files.iter().all(|f| f.paths.iter().all(|p| !p.to_string_lossy().contains("node_modules") && !p.starts_with(d.path().join("linkdir")))));
            }
        }
    }

    #[test]
    fn parallel_walker_is_deterministic() {
        let d = tempfile::tempdir().unwrap();
        fixture(d.path());
        let first = walk(&cfg(d.path(), 0));
        for _ in 0..5 {
            let again = walk(&cfg(d.path(), 0));
            let order = |w: &Walked| w.files.iter().map(|f| (f.canonical.clone(), f.paths.clone())).collect::<Vec<_>>();
            assert_eq!(order(&first), order(&again));
            assert_eq!(counters(&first.stats), counters(&again.stats));
        }
    }

    #[test]
    fn min_size_files_are_not_opened_by_the_parallel_walker() {
        let d = tempfile::tempdir().unwrap();
        fixture(d.path());
        let w = walk(&cfg(d.path(), 1_000_000));
        assert_eq!(w.stats.opened, 0);
        assert!(w.files.is_empty());
    }
}

#[cfg(test)]
mod progress_tests {
    use super::*;

    #[test]
    fn live_progress_does_not_change_the_walk_result() {
        let d = tempfile::tempdir().unwrap();
        std::fs::create_dir_all(d.path().join("x/y")).unwrap();
        let mut g = b"GGUF\x03\0\0\0".to_vec();
        g.extend([1u8; 40]);
        std::fs::write(d.path().join("x/y/m"), &g).unwrap();
        std::fs::write(d.path().join("x/other"), b"not a model").unwrap();
        let cfg = WalkConfig { roots: vec![d.path().to_path_buf()], min_size: 0, prune: vec![], keep_unknown: true };
        let off = walk(&cfg);
        let live = walk_with(&cfg, &Progress::live(false));
        let seq = walk_sequential_with(&cfg, &Progress::live(false));
        for w in [&live, &seq] {
            assert_eq!(w.files.len(), off.files.len());
            assert_eq!(w.files[0].canonical, off.files[0].canonical);
            assert_eq!(w.stats.entries, off.stats.entries);
            assert_eq!(w.stats.candidates, off.stats.candidates);
        }
    }
}
