//! Content-defined chunking (FastCDC, v2020) of whole files, with a per-file chunk-list cache.
//! The cache lives in `<cache>/chunks/<whole-file blake3>.bin`; the whole-file hash is the key, so a
//! changed file (new hash) never reads a stale list. The parameters are stored in the header and a
//! mismatch is a miss.
use anyhow::{bail, Result};
use fastcdc::v2020::{FastCDC, AVERAGE_MAX, AVERAGE_MIN, MAXIMUM_MAX, MAXIMUM_MIN, MINIMUM_MAX, MINIMUM_MIN};
use rayon::prelude::*;
use serde::Serialize;
use std::io::{self, Write};
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct ChunkParams {
    pub min: u32,
    pub avg: u32,
    pub max: u32,
}

impl Default for ChunkParams {
    fn default() -> Self {
        ChunkParams { min: 256 << 10, avg: 1 << 20, max: 4 << 20 }
    }
}

impl ChunkParams {
    pub fn validate(&self) -> Result<()> {
        if !(MINIMUM_MIN..=MINIMUM_MAX).contains(&self.min) {
            bail!("chunk min must be {MINIMUM_MIN}..={MINIMUM_MAX} bytes (got {})", self.min);
        }
        if !(AVERAGE_MIN..=AVERAGE_MAX).contains(&self.avg) {
            bail!("chunk avg must be {AVERAGE_MIN}..={AVERAGE_MAX} bytes (got {})", self.avg);
        }
        if !(MAXIMUM_MIN..=MAXIMUM_MAX).contains(&self.max) {
            bail!("chunk max must be {MAXIMUM_MIN}..={MAXIMUM_MAX} bytes (got {})", self.max);
        }
        if !(self.min <= self.avg && self.avg <= self.max) {
            bail!("need chunk min <= avg <= max");
        }
        Ok(())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Chunk {
    pub hash: [u8; 32],
    pub offset: u64,
    pub len: u32,
}

/// Cut `data` with FastCDC and BLAKE3 every chunk (hashing runs in parallel).
pub fn chunk_slice(data: &[u8], p: &ChunkParams) -> Vec<Chunk> {
    let cuts: Vec<(usize, usize)> = FastCDC::new(data, p.min, p.avg, p.max).map(|c| (c.offset, c.length)).collect();
    cuts.par_iter()
        .map(|&(o, l)| Chunk { hash: *blake3::hash(&data[o..o + l]).as_bytes(), offset: o as u64, len: l as u32 })
        .collect()
}

const MAGIC: &[u8; 8] = b"MSCHUNK1";
const REC: usize = 32 + 8 + 4;

fn cache_file(dir: &Path, file_hash: &str) -> Option<PathBuf> {
    (!file_hash.is_empty() && file_hash.bytes().all(|b| b.is_ascii_hexdigit())).then(|| dir.join(format!("{file_hash}.bin")))
}

pub fn load(dir: &Path, file_hash: &str, size: u64, p: &ChunkParams) -> Option<Vec<Chunk>> {
    let b = std::fs::read(cache_file(dir, file_hash)?).ok()?;
    if b.len() < 28 || &b[..8] != MAGIC {
        return None;
    }
    let u32at = |i: usize| u32::from_le_bytes(b[i..i + 4].try_into().unwrap());
    if (u32at(8), u32at(12), u32at(16)) != (p.min, p.avg, p.max) {
        return None;
    }
    let n = u64::from_le_bytes(b[20..28].try_into().unwrap()) as usize;
    if b.len() != 28 + n.checked_mul(REC)? {
        return None;
    }
    let mut out = Vec::with_capacity(n);
    let mut covered = 0u64;
    for i in 0..n {
        let r = &b[28 + i * REC..28 + (i + 1) * REC];
        let c = Chunk {
            hash: r[..32].try_into().unwrap(),
            offset: u64::from_le_bytes(r[32..40].try_into().unwrap()),
            len: u32::from_le_bytes(r[40..44].try_into().unwrap()),
        };
        if c.offset != covered {
            return None;
        }
        covered += c.len as u64;
        out.push(c);
    }
    (covered == size).then_some(out)
}

pub fn store(dir: &Path, file_hash: &str, p: &ChunkParams, chunks: &[Chunk]) -> io::Result<()> {
    let Some(path) = cache_file(dir, file_hash) else { return Ok(()) };
    std::fs::create_dir_all(dir)?;
    let mut b = Vec::with_capacity(28 + chunks.len() * REC);
    b.extend(MAGIC);
    for v in [p.min, p.avg, p.max] {
        b.extend(v.to_le_bytes());
    }
    b.extend((chunks.len() as u64).to_le_bytes());
    for c in chunks {
        b.extend(c.hash);
        b.extend(c.offset.to_le_bytes());
        b.extend(c.len.to_le_bytes());
    }
    let tmp = path.with_extension("bin.tmp");
    let mut f = std::fs::File::create(&tmp)?;
    f.write_all(&b)?;
    drop(f);
    std::fs::rename(tmp, path)
}
