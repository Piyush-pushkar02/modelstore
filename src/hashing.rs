//! BLAKE3 hashing with a persistent cache keyed by (dev, inode, size, mtime_ns).
use crate::progress::Progress;
use rayon::prelude::*;
use serde::Serialize;
use std::collections::HashMap;
use std::path::{Path, PathBuf};
use std::time::Instant;

#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub struct FileKey {
    pub dev: u64,
    pub ino: u64,
    pub size: u64,
    pub mtime_ns: i64,
}

impl FileKey {
    fn cache_key(&self) -> String {
        format!("{}:{}:{}:{}", self.dev, self.ino, self.size, self.mtime_ns)
    }
}

pub struct HashCache {
    path: Option<PathBuf>,
    map: HashMap<String, String>,
    dirty: bool,
}

impl HashCache {
    pub fn default_path() -> Option<PathBuf> {
        dirs::home_dir().map(|h| h.join(".cache/modelstore/hashes.json"))
    }

    /// `None` path = in-memory only. A missing or corrupt file yields an empty cache.
    pub fn load(path: Option<PathBuf>) -> Self {
        let map = path
            .as_ref()
            .and_then(|p| std::fs::read(p).ok())
            .and_then(|b| serde_json::from_slice::<HashMap<String, String>>(&b).ok())
            .unwrap_or_default();
        Self { path, map, dirty: false }
    }

    pub fn save(&mut self) -> std::io::Result<()> {
        let (Some(p), true) = (&self.path, self.dirty) else { return Ok(()) };
        if let Some(dir) = p.parent() {
            std::fs::create_dir_all(dir)?;
        }
        let tmp = p.with_extension("json.tmp");
        std::fs::write(&tmp, serde_json::to_vec(&self.map)?)?;
        std::fs::rename(&tmp, p)?;
        self.dirty = false;
        Ok(())
    }
}

#[derive(Debug, Default, Clone, Serialize)]
pub struct HashStats {
    pub hashed_files: usize,
    pub hashed_bytes: u64,
    pub cache_hits: usize,
    pub seconds: f64,
}

pub fn hash_file(path: &Path) -> std::io::Result<String> {
    let mut h = blake3::Hasher::new();
    h.update_mmap_rayon(path)?;
    Ok(h.finalize().to_hex().to_string())
}

/// Bytes fed to BLAKE3 between progress callbacks.
const PROGRESS_CHUNK: usize = 64 << 20;

/// Same digest as `hash_file`, but feeds the mapped file in chunks and reports each chunk's size, so a
/// progress bar moves while one huge file is read. (Safety-critical re-hash paths keep using `hash_file`.)
fn hash_file_chunked(path: &Path, chunk: usize, on_bytes: &dyn Fn(u64)) -> std::io::Result<String> {
    let f = std::fs::File::open(path)?;
    let len = f.metadata()?.len();
    let mut h = blake3::Hasher::new();
    if len > 0 {
        // SAFETY: same contract as blake3's own `update_mmap`: the file must not be truncated while mapped.
        let m = unsafe { memmap2::Mmap::map(&f)? };
        for c in m.chunks(chunk) {
            h.update_rayon(c);
            on_bytes(c.len() as u64);
        }
    }
    Ok(h.finalize().to_hex().to_string())
}

/// Hash the given files (cache first, misses in parallel). Result aligns with `jobs`.
pub fn hash_many(
    jobs: &[(PathBuf, FileKey)],
    cache: &mut HashCache,
) -> (Vec<Option<String>>, HashStats, Vec<String>) {
    hash_many_with(jobs, cache, &Progress::off())
}

/// `hash_many` reporting bytes read and cache hits to `progress`.
pub fn hash_many_with(
    jobs: &[(PathBuf, FileKey)],
    cache: &mut HashCache,
    progress: &Progress,
) -> (Vec<Option<String>>, HashStats, Vec<String>) {
    let start = Instant::now();
    let mut out: Vec<Option<String>> = vec![None; jobs.len()];
    let mut stats = HashStats::default();
    let mut misses = Vec::new();
    for (i, (_, key)) in jobs.iter().enumerate() {
        match cache.map.get(&key.cache_key()) {
            Some(h) => {
                out[i] = Some(h.clone());
                stats.cache_hits += 1;
            }
            None => misses.push(i),
        }
    }
    let live = progress.is_live() && !jobs.is_empty();
    if live {
        progress.hash_start(jobs.len() as u64, misses.iter().map(|&i| jobs[i].1.size).sum(), stats.cache_hits as u64);
    }
    let results: Vec<(usize, std::io::Result<String>)> = misses
        .par_iter()
        .map(|&i| {
            let r = if live {
                let r = hash_file_chunked(&jobs[i].0, PROGRESS_CHUNK, &|n| progress.hash_inc(n));
                progress.hash_file_done();
                r
            } else {
                hash_file(&jobs[i].0)
            };
            (i, r)
        })
        .collect();
    let mut warnings = Vec::new();
    for (i, r) in results {
        match r {
            Ok(h) => {
                cache.map.insert(jobs[i].1.cache_key(), h.clone());
                cache.dirty = true;
                stats.hashed_files += 1;
                stats.hashed_bytes += jobs[i].1.size;
                out[i] = Some(h);
            }
            Err(e) => warnings.push(format!("hash failed for {}: {e}", jobs[i].0.display())),
        }
    }
    stats.seconds = start.elapsed().as_secs_f64();
    (out, stats, warnings)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn key(n: u64) -> FileKey {
        FileKey { dev: 1, ino: n, size: 5, mtime_ns: 7 }
    }

    #[test]
    fn second_run_hits_cache() {
        let d = tempfile::tempdir().unwrap();
        let f = d.path().join("a.bin");
        std::fs::write(&f, b"hello").unwrap();
        let cache_path = d.path().join("c/hashes.json");
        let jobs = vec![(f, key(1))];

        let mut c = HashCache::load(Some(cache_path.clone()));
        let (h1, s1, _) = hash_many(&jobs, &mut c);
        c.save().unwrap();
        assert_eq!((s1.hashed_files, s1.cache_hits), (1, 0));

        let mut c2 = HashCache::load(Some(cache_path));
        let (h2, s2, _) = hash_many(&jobs, &mut c2);
        assert_eq!((s2.hashed_files, s2.cache_hits), (0, 1));
        assert_eq!(h1, h2);
        assert_eq!(h1[0].as_deref(), Some(blake3::hash(b"hello").to_hex().as_str()));
    }

    #[test]
    fn chunked_hash_equals_plain_hash_and_reports_every_byte() {
        let d = tempfile::tempdir().unwrap();
        let f = d.path().join("big.bin");
        let data: Vec<u8> = (0..300_000u32).map(|i| (i % 251) as u8).collect();
        std::fs::write(&f, &data).unwrap();
        let seen = std::sync::atomic::AtomicU64::new(0);
        let h = hash_file_chunked(&f, 4096, &|n| {
            seen.fetch_add(n, std::sync::atomic::Ordering::Relaxed);
        })
        .unwrap();
        assert_eq!(h, hash_file(&f).unwrap());
        assert_eq!(seen.load(std::sync::atomic::Ordering::Relaxed), data.len() as u64);
        let e = d.path().join("empty");
        std::fs::write(&e, b"").unwrap();
        assert_eq!(hash_file_chunked(&e, 4096, &|_| {}).unwrap(), blake3::hash(b"").to_hex().to_string());
    }
}
