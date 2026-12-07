//! Phase 4: read-only similarity analysis. Measures how much a chunk store or a tensor store would
//! save over whole-file dedup. Nothing here modifies a model file; the only writes are the chunk and
//! tensor caches under `~/.cache/modelstore/`.
pub mod chunks;
pub mod tensors;
#[cfg(test)]
mod tests;

use crate::hashing::{hash_many, FileKey, HashCache};
use crate::inventory::Inventory;
use crate::report::{gib, short};
use anyhow::{bail, Context, Result};
use chunks::{Chunk, ChunkParams};
use rayon::prelude::*;
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use crate::plat;
use std::path::{Path, PathBuf};
use std::time::Instant;
use tensors::TensorRec;

/// A model file to analyze: identity plus its whole-file BLAKE3.
#[derive(Debug, Clone, Serialize)]
pub struct AFile {
    pub label: String,
    pub path: PathBuf,
    pub size: u64,
    pub format: String,
    pub hash: String,
}

pub struct AnalyzeCfg {
    pub params: ChunkParams,
    pub chunk_dir: Option<PathBuf>,
    pub tensor_dir: Option<PathBuf>,
}

impl AnalyzeCfg {
    pub fn with_default_cache(params: ChunkParams) -> Self {
        let base = dirs::home_dir().map(|h| h.join(".cache/modelstore"));
        AnalyzeCfg { params, chunk_dir: base.as_ref().map(|b| b.join("chunks")), tensor_dir: base.map(|b| b.join("tensors")) }
    }
}

/// Parse sizes like `256KiB`, `1MiB`, `4m`, `65536` as binary units.
pub fn parse_bin_size(s: &str) -> Result<u32, String> {
    let t = s.trim().to_ascii_lowercase();
    let t = t.trim_end_matches('b').trim_end_matches('i');
    let (num, mult) = match t.chars().last() {
        Some('k') => (&t[..t.len() - 1], 1u64 << 10),
        Some('m') => (&t[..t.len() - 1], 1 << 20),
        Some('g') => (&t[..t.len() - 1], 1 << 30),
        _ => (t, 1),
    };
    num.trim().parse::<u64>().ok().and_then(|n| n.checked_mul(mult)).and_then(|n| u32::try_from(n).ok()).ok_or_else(|| format!("bad size '{s}'"))
}

// ---------------------------------------------------------------- per-file analysis

struct FileData {
    chunks: Vec<Chunk>,
    chunk_hit: bool,
    tensors: Option<Vec<TensorRec>>,
    tensor_hit: bool,
    warning: Option<String>,
}

fn analyze_file(f: &AFile, cfg: &AnalyzeCfg) -> FileData {
    let cached_chunks = cfg.chunk_dir.as_ref().and_then(|d| chunks::load(d, &f.hash, f.size, &cfg.params));
    let want_tensors = tensors::has_table(&f.format);
    let cached_tensors = if want_tensors { cfg.tensor_dir.as_ref().and_then(|d| tensors::load(d, &f.hash, f.size)) } else { None };
    let mut d = FileData {
        chunk_hit: cached_chunks.is_some(),
        chunks: cached_chunks.unwrap_or_default(),
        tensor_hit: cached_tensors.is_some(),
        tensors: cached_tensors,
        warning: None,
    };
    let need_chunks = !d.chunk_hit;
    let need_tensors = want_tensors && !d.tensor_hit;
    if !need_chunks && !need_tensors {
        return d;
    }
    if f.size == 0 {
        d.chunk_hit = false;
        return d;
    }
    let file = match std::fs::File::open(&f.path) {
        Ok(x) => x,
        Err(e) => {
            d.warning = Some(format!("{}: {e}", f.path.display()));
            return d;
        }
    };
    // SAFETY: read-only map of a model file; like the BLAKE3 mmap path, it assumes the file is not
    // truncated while we read it.
    let map = match unsafe { memmap2::Mmap::map(&file) } {
        Ok(m) => m,
        Err(e) => {
            d.warning = Some(format!("{}: mmap failed: {e}", f.path.display()));
            return d;
        }
    };
    #[cfg(unix)]
    let _ = map.advise(memmap2::Advice::Sequential);
    let data: &[u8] = &map;
    if data.len() as u64 != f.size {
        d.warning = Some(format!("{}: size changed since scan, skipped", f.path.display()));
        return d;
    }
    if need_chunks {
        d.chunks = chunks::chunk_slice(data, &cfg.params);
        if let Some(dir) = &cfg.chunk_dir {
            if let Err(e) = chunks::store(dir, &f.hash, &cfg.params, &d.chunks) {
                d.warning = Some(format!("chunk cache write failed: {e}"));
            }
        }
    }
    if need_tensors {
        match tensors::table(&f.format, data) {
            Ok(mut t) => {
                tensors::hash_all(data, &mut t);
                if let Some(dir) = &cfg.tensor_dir {
                    if let Err(e) = tensors::store(dir, &f.hash, &t) {
                        d.warning = Some(format!("tensor cache write failed: {e}"));
                    }
                }
                d.tensors = Some(t);
            }
            Err(e) => d.warning = Some(format!("{}: tensor table: {e}", f.path.display())),
        }
    }
    d
}

// ---------------------------------------------------------------- report types

#[derive(Debug, Serialize)]
pub struct FileRow {
    pub label: String,
    pub path: PathBuf,
    pub size: u64,
    pub format: String,
    pub hash: String,
    pub chunks: usize,
    pub tensors: Option<usize>,
    pub tensor_bytes: Option<u64>,
}

#[derive(Debug, Serialize)]
pub struct ChunkPair {
    pub shared_chunks: usize,
    pub shared_bytes_a: u64,
    pub shared_bytes_b: u64,
    pub pct_a: f64,
    pub pct_b: f64,
}

#[derive(Debug, Serialize)]
pub struct TensorPair {
    pub identical_count: usize,
    pub identical_bytes_a: u64,
    pub identical_bytes_b: u64,
    pub pct_a: f64,
    pub pct_b: f64,
    /// Tensors of A with the same name, shape and dtype in B but different bytes.
    pub same_key_different_bytes_count: usize,
    pub same_key_different_bytes_a: u64,
}

#[derive(Debug, Serialize)]
pub struct PairReport {
    pub a: usize,
    pub b: usize,
    pub whole_file_identical: bool,
    pub chunks: ChunkPair,
    /// None unless both files have a tensor table (safetensors or GGUF).
    pub tensors: Option<TensorPair>,
}

impl PairReport {
    fn shared_bytes(&self) -> u64 {
        let c = self.chunks.shared_bytes_a.max(self.chunks.shared_bytes_b);
        let t = self.tensors.as_ref().map(|t| t.identical_bytes_a.max(t.identical_bytes_b)).unwrap_or(0);
        c.max(t)
    }
}

#[derive(Debug, Serialize)]
pub struct Summary {
    pub files: usize,
    pub total_bytes: u64,
    pub after_whole_file: u64,
    pub after_chunks: u64,
    pub after_tensors: u64,
    pub saving_whole_file: u64,
    pub saving_chunks: u64,
    pub saving_tensors: u64,
    pub verdict: String,
}

#[derive(Debug, Serialize)]
pub struct Stats {
    pub chunk_cache_hits: usize,
    pub chunk_cache_misses: usize,
    pub tensor_cache_hits: usize,
    pub tensor_cache_misses: usize,
    pub analyze_seconds: f64,
    pub pairs_compared: usize,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub chunk_params: ChunkParams,
    pub files: Vec<FileRow>,
    pub pairs: Vec<PairReport>,
    pub summary: Summary,
    pub stats: Stats,
    pub warnings: Vec<String>,
}

// ---------------------------------------------------------------- pair maths

struct Prepared<'a> {
    f: &'a AFile,
    d: &'a FileData,
    chunk_set: HashSet<[u8; 32]>,
    tensor_set: HashSet<&'a str>,
    tensor_keys: HashMap<(&'a str, &'a [u64], &'a str), &'a str>,
}

fn pct(part: u64, whole: u64) -> f64 {
    if whole == 0 {
        0.0
    } else {
        part as f64 * 100.0 / whole as f64
    }
}

fn compute_pair(i: usize, j: usize, p: &[Prepared]) -> PairReport {
    let (a, b) = (&p[i], &p[j]);
    let side = |x: &Prepared, y: &Prepared| -> (usize, u64) {
        x.d.chunks.iter().filter(|c| y.chunk_set.contains(&c.hash)).fold((0, 0), |(n, s), c| (n + 1, s + c.len as u64))
    };
    let (n_a, bytes_a) = side(a, b);
    let (_, bytes_b) = side(b, a);
    let chunk = ChunkPair { shared_chunks: n_a, shared_bytes_a: bytes_a, shared_bytes_b: bytes_b, pct_a: pct(bytes_a, a.f.size), pct_b: pct(bytes_b, b.f.size) };
    let tensors = match (&a.d.tensors, &b.d.tensors) {
        (Some(ta), Some(tb)) => {
            let ident = |t: &[TensorRec], other: &Prepared| -> (usize, u64) {
                t.iter().filter(|r| r.len > 0 && other.tensor_set.contains(r.hash.as_str())).fold((0, 0), |(n, s), r| (n + 1, s + r.len))
            };
            let (cnt, ba) = ident(ta, b);
            let (_, bb) = ident(tb, a);
            let (mut dn, mut db) = (0, 0u64);
            for r in ta.iter().filter(|r| r.len > 0 && !b.tensor_set.contains(r.hash.as_str())) {
                if b.tensor_keys.contains_key(&(r.name.as_str(), r.dims.as_slice(), r.dtype.as_str())) {
                    dn += 1;
                    db += r.len;
                }
            }
            Some(TensorPair {
                identical_count: cnt,
                identical_bytes_a: ba,
                identical_bytes_b: bb,
                pct_a: pct(ba, a.f.size),
                pct_b: pct(bb, b.f.size),
                same_key_different_bytes_count: dn,
                same_key_different_bytes_a: db,
            })
        }
        _ => None,
    };
    PairReport { a: i, b: j, whole_file_identical: a.f.size == b.f.size && a.f.hash == b.f.hash, chunks: chunk, tensors }
}

/// Comparable groups: every pair when there are fewer than 20 files, else pairs within a format.
pub fn default_pairs(files: &[AFile]) -> Vec<(usize, usize)> {
    let mut out = Vec::new();
    if files.len() < 20 {
        for i in 0..files.len() {
            for j in i + 1..files.len() {
                out.push((i, j));
            }
        }
    } else {
        let mut groups: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
        for (i, f) in files.iter().enumerate() {
            groups.entry(f.format.as_str()).or_default().push(i);
        }
        for g in groups.values() {
            for (x, &i) in g.iter().enumerate() {
                for &j in &g[x + 1..] {
                    out.push((i, j));
                }
            }
        }
    }
    out
}

fn summarize(files: &[AFile], data: &[FileData]) -> Summary {
    let total: u64 = files.iter().map(|f| f.size).sum();
    let mut seen_files: HashSet<&str> = HashSet::new();
    let mut after_whole = 0u64;
    let mut seen_chunks: HashSet<[u8; 32]> = HashSet::new();
    let mut after_chunks = 0u64;
    let mut seen_tensors: HashSet<&str> = HashSet::new();
    let mut after_tensors = 0u64;
    for (f, d) in files.iter().zip(data) {
        let first = seen_files.insert(f.hash.as_str());
        if first {
            after_whole += f.size;
        }
        // chunks: a file whose chunk list is missing (read error) is counted whole
        if d.chunks.is_empty() && f.size > 0 {
            if first {
                after_chunks += f.size;
            }
        } else {
            for c in &d.chunks {
                if seen_chunks.insert(c.hash) {
                    after_chunks += c.len as u64;
                }
            }
        }
        // tensors: whole-file duplicates add nothing; table files add their non-tensor bytes
        // (headers, padding, tail) and each distinct tensor once; other files count whole.
        if first {
            match &d.tensors {
                Some(t) => {
                    after_tensors += f.size.saturating_sub(t.iter().map(|r| r.len).sum());
                    for r in t {
                        if seen_tensors.insert(r.hash.as_str()) {
                            after_tensors += r.len;
                        }
                    }
                }
                None => after_tensors += f.size,
            }
        } else if let Some(t) = &d.tensors {
            for r in t {
                seen_tensors.insert(r.hash.as_str());
            }
        }
    }
    let sv = |after: u64| total.saturating_sub(after);
    let (sw, sc, st) = (sv(after_whole), sv(after_chunks), sv(after_tensors));
    let verdict = if sc > sw {
        format!("chunk store would save {} more than whole-file dedup ({} vs {})", gib(sc - sw), gib(sc), gib(sw))
    } else if sw > sc {
        format!("chunk store would save {} LESS than whole-file dedup ({} vs {}); no gain from chunking", gib(sw - sc), gib(sc), gib(sw))
    } else {
        format!("chunk store would save the same as whole-file dedup ({})", gib(sw))
    };
    Summary {
        files: files.len(),
        total_bytes: total,
        after_whole_file: after_whole,
        after_chunks,
        after_tensors,
        saving_whole_file: sw,
        saving_chunks: sc,
        saving_tensors: st,
        verdict,
    }
}

/// Analyze `files`; `pairs` = None means the default comparable groups.
pub fn run(files: Vec<AFile>, pairs: Option<Vec<(usize, usize)>>, cfg: &AnalyzeCfg) -> Result<Report> {
    cfg.params.validate()?;
    let start = Instant::now();
    let data: Vec<FileData> = files.par_iter().map(|f| analyze_file(f, cfg)).collect();
    let prepared: Vec<Prepared> = files
        .iter()
        .zip(&data)
        .map(|(f, d)| Prepared {
            f,
            d,
            chunk_set: d.chunks.iter().map(|c| c.hash).collect(),
            tensor_set: d.tensors.iter().flatten().filter(|r| r.len > 0).map(|r| r.hash.as_str()).collect(),
            tensor_keys: d.tensors.iter().flatten().map(|r| ((r.name.as_str(), r.dims.as_slice(), r.dtype.as_str()), r.hash.as_str())).collect(),
        })
        .collect();
    let idx = pairs.unwrap_or_else(|| default_pairs(&files));
    let mut pr: Vec<PairReport> = idx.par_iter().map(|&(i, j)| compute_pair(i, j, &prepared)).collect();
    pr.sort_by(|x, y| y.shared_bytes().cmp(&x.shared_bytes()).then((x.a, x.b).cmp(&(y.a, y.b))));
    let summary = summarize(&files, &data);
    let mut warnings: Vec<String> = data.iter().filter_map(|d| d.warning.clone()).collect();
    warnings.sort();
    let rows = files
        .iter()
        .zip(&data)
        .map(|(f, d)| FileRow {
            label: f.label.clone(),
            path: f.path.clone(),
            size: f.size,
            format: f.format.clone(),
            hash: f.hash.clone(),
            chunks: d.chunks.len(),
            tensors: d.tensors.as_ref().map(|t| t.len()),
            tensor_bytes: d.tensors.as_ref().map(|t| t.iter().map(|r| r.len).sum()),
        })
        .collect();
    let stats = Stats {
        chunk_cache_hits: data.iter().filter(|d| d.chunk_hit).count(),
        chunk_cache_misses: data.iter().filter(|d| !d.chunk_hit).count(),
        tensor_cache_hits: data.iter().filter(|d| d.tensor_hit).count(),
        tensor_cache_misses: files.iter().zip(&data).filter(|(f, d)| tensors::has_table(&f.format) && !d.tensor_hit).count(),
        analyze_seconds: start.elapsed().as_secs_f64(),
        pairs_compared: idx.len(),
    };
    Ok(Report { chunk_params: cfg.params, files: rows, pairs: pr, summary, stats, warnings })
}

// ---------------------------------------------------------------- inputs

fn label_for(path: &Path, refs: &[crate::sources::Reference]) -> String {
    match refs.first() {
        Some(r) => format!("{} {}:{}", r.app, r.model, r.tag),
        None => short(&path.to_string_lossy()),
    }
}

/// Every non-directory model file the scanner found (already hashed by `Inventory::finish`).
pub fn files_from_inventory(inv: &Inventory) -> Vec<AFile> {
    let mut v: Vec<AFile> = inv
        .files
        .iter()
        .filter(|f| !f.is_dir)
        .filter_map(|f| {
            f.hash.as_ref().map(|h| AFile { label: label_for(&f.canonical, &f.refs), path: f.canonical.clone(), size: f.size, format: f.format.clone(), hash: h.clone() })
        })
        .collect();
    v.sort_by(|a, b| a.path.cmp(&b.path));
    v
}

/// Build files from explicit paths (the `--pairs` mode): stat, sniff the format, hash (cached).
pub fn files_from_paths(paths: &[PathBuf], cache: &mut HashCache) -> Result<Vec<AFile>> {
    let mut jobs = Vec::new();
    let mut meta = Vec::new();
    for p in paths {
        let canon = plat::canonicalize(p).with_context(|| format!("cannot open {}", p.display()))?;
        let md = std::fs::metadata(&canon)?;
        if !md.is_file() {
            bail!("{} is not a regular file", p.display());
        }
        let mut f = std::fs::File::open(&canon)?;
        let format = crate::sniff::sniff(&mut f, md.len(), &canon)?.map(|s| s.format.to_string()).unwrap_or_else(|| "unknown".into());
        let st = plat::stat_of(&md, &canon, true)?;
        jobs.push((canon.clone(), FileKey { dev: st.dev, ino: st.ino, size: md.len(), mtime_ns: st.mtime_ns }));
        meta.push((canon, md.len(), format));
    }
    let (hashes, _, warns) = hash_many(&jobs, cache);
    if let Some(w) = warns.first() {
        bail!("{w}");
    }
    Ok(meta
        .into_iter()
        .zip(hashes)
        .map(|((path, size, format), h)| AFile { label: short(&path.to_string_lossy()), path, size, format, hash: h.unwrap_or_default() })
        .collect())
}

// ---------------------------------------------------------------- rendering

fn pair_name(r: &Report, i: usize) -> String {
    let f = &r.files[i];
    if f.label == short(&f.path.to_string_lossy()) {
        f.label.clone()
    } else {
        format!("{} ({})", f.label, short(&f.path.to_string_lossy()))
    }
}

pub fn render_human(r: &Report, max_pairs: usize) -> String {
    use std::fmt::Write;
    let mut o = String::new();
    let p = &r.chunk_params;
    let _ = writeln!(o, "Similarity analysis (read-only). FastCDC chunks min/avg/max = {} / {} / {}.", gib(p.min as u64), gib(p.avg as u64), gib(p.max as u64));
    let _ = writeln!(o, "\nFiles ({}):", r.files.len());
    for (i, f) in r.files.iter().enumerate() {
        let t = match (f.tensors, f.tensor_bytes) {
            (Some(n), Some(b)) => format!(", {n} tensors ({})", gib(b)),
            _ => String::new(),
        };
        let _ = writeln!(o, "  [{i}] {:>10}  {:<12} {} chunks{t}  {}", gib(f.size), f.format, f.chunks, pair_name(r, i));
    }
    let sharing: Vec<&PairReport> = r
        .pairs
        .iter()
        .filter(|x| x.whole_file_identical || x.chunks.shared_bytes_a > 0 || x.tensors.as_ref().is_some_and(|t| t.identical_count > 0))
        .collect();
    let _ = writeln!(o, "\nPairs: {} compared, {} share data{}.", r.stats.pairs_compared, sharing.len(), if sharing.len() > max_pairs { format!(" (showing the top {max_pairs} by shared bytes; --json has all)") } else { String::new() });
    for x in sharing.iter().take(max_pairs) {
        let _ = writeln!(o, "\n  [{}] {}\n  [{}] {}", x.a, pair_name(r, x.a), x.b, pair_name(r, x.b));
        let _ = writeln!(o, "    whole-file : {}", if x.whole_file_identical { "IDENTICAL (BLAKE3 equal)" } else { "different" });
        let c = &x.chunks;
        let _ = writeln!(o, "    chunks     : {} shared ({} chunks) = {:.1}% of [{}], {:.1}% of [{}]", gib(c.shared_bytes_a), c.shared_chunks, c.pct_a, x.a, c.pct_b, x.b);
        match &x.tensors {
            Some(t) => {
                let _ = writeln!(
                    o,
                    "    tensors    : {} identical ({}) = {:.1}% of [{}], {:.1}% of [{}]; {} same name/shape/dtype but different bytes ({} of [{}])",
                    t.identical_count, gib(t.identical_bytes_a), t.pct_a, x.a, t.pct_b, x.b, t.same_key_different_bytes_count, gib(t.same_key_different_bytes_a), x.a
                );
            }
            None => {
                let _ = writeln!(o, "    tensors    : n/a (needs safetensors or GGUF on both sides)");
            }
        }
    }
    let s = &r.summary;
    let _ = writeln!(o, "\nSummary ({} files, {}):", s.files, gib(s.total_bytes));
    let _ = writeln!(o, "  after whole-file dedup : {:>10}  saves {}", gib(s.after_whole_file), gib(s.saving_whole_file));
    let _ = writeln!(o, "  after chunk dedup      : {:>10}  saves {}", gib(s.after_chunks), gib(s.saving_chunks));
    let _ = writeln!(o, "  after tensor dedup     : {:>10}  saves {}", gib(s.after_tensors), gib(s.saving_tensors));
    let _ = writeln!(
        o,
        "  cache: chunks {} hit / {} miss, tensors {} hit / {} miss; analysis took {:.1}s",
        r.stats.chunk_cache_hits, r.stats.chunk_cache_misses, r.stats.tensor_cache_hits, r.stats.tensor_cache_misses, r.stats.analyze_seconds
    );
    for w in &r.warnings {
        let _ = writeln!(o, "  warning: {w}");
    }
    let _ = writeln!(o, "\nVerdict: {}.", s.verdict);
    o
}
