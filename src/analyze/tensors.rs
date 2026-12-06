//! Tensor tables of safetensors and GGUF files: byte ranges only (no dtype size tables), hashed
//! per tensor so tensors can be matched across files by content, regardless of name.
use crate::formats::gguf;
use anyhow::{bail, Result};
use rayon::prelude::*;
use serde::{Deserialize, Serialize};
use std::io::Cursor;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub struct TensorRec {
    pub name: String,
    pub dtype: String,
    pub dims: Vec<u64>,
    /// Absolute byte offset in the file.
    pub offset: u64,
    /// Byte length. For GGUF this is the distance to the next tensor, so it can include padding.
    pub len: u64,
    /// BLAKE3 of the tensor bytes, hex. Empty until hashed.
    pub hash: String,
}

pub fn has_table(format: &str) -> bool {
    matches!(format, "safetensors" | "gguf")
}

/// Parse the tensor table of `data` (the whole file). Hashes are left empty.
pub fn table(format: &str, data: &[u8]) -> Result<Vec<TensorRec>> {
    let mut v = match format {
        "safetensors" => safetensors_table(data)?,
        "gguf" => gguf_table(data)?,
        f => bail!("no tensor table for format {f}"),
    };
    v.sort_by(|a, b| (a.offset, &a.name).cmp(&(b.offset, &b.name)));
    Ok(v)
}

fn safetensors_table(data: &[u8]) -> Result<Vec<TensorRec>> {
    if data.len() < 8 {
        bail!("short safetensors file");
    }
    let hl = u64::from_le_bytes(data[..8].try_into().unwrap());
    let start = 8u64.checked_add(hl).filter(|s| *s <= data.len() as u64);
    let Some(start) = start else { bail!("safetensors header exceeds file") };
    let entries = crate::formats::safetensors::tensor_entries(&data[8..start as usize])?;
    let body = data.len() as u64 - start;
    let mut out = Vec::new();
    for e in entries {
        if e.begin > e.end || e.end > body {
            bail!("tensor {} has data_offsets outside the file", e.name);
        }
        out.push(TensorRec { name: e.name, dtype: e.dtype, dims: e.shape, offset: start + e.begin, len: e.end - e.begin, hash: String::new() });
    }
    Ok(out)
}

fn gguf_table(data: &[u8]) -> Result<Vec<TensorRec>> {
    let t = gguf::tensor_table(&mut Cursor::new(data))?;
    let end = data.len() as u64;
    let mut offs: Vec<u64> = t.tensors.iter().map(|x| x.offset).collect();
    offs.sort_unstable();
    offs.dedup();
    let mut out = Vec::new();
    for x in &t.tensors {
        let abs = t.data_start.saturating_add(x.offset);
        if abs > end {
            bail!("tensor {} starts past the end of the file", x.name);
        }
        // next distinct offset, else EOF
        let next = match offs.binary_search(&x.offset) {
            Ok(i) => offs.get(i + 1).map(|o| t.data_start.saturating_add(*o)).unwrap_or(end),
            Err(_) => end,
        };
        out.push(TensorRec {
            name: x.name.clone(),
            dtype: format!("ggml#{}", x.ggml_type),
            dims: x.dims.clone(),
            offset: abs,
            len: next.min(end) - abs,
            hash: String::new(),
        });
    }
    Ok(out)
}

/// Fill in the BLAKE3 of each tensor (parallel across tensors; big ones also split internally).
pub fn hash_all(data: &[u8], recs: &mut [TensorRec]) {
    recs.par_iter_mut().for_each(|r| {
        let s = &data[r.offset as usize..(r.offset + r.len) as usize];
        r.hash = if s.len() >= 4 << 20 {
            let mut h = blake3::Hasher::new();
            h.update_rayon(s);
            h.finalize().to_hex().to_string()
        } else {
            blake3::hash(s).to_hex().to_string()
        };
    });
}

fn cache_file(dir: &Path, file_hash: &str) -> Option<PathBuf> {
    (!file_hash.is_empty() && file_hash.bytes().all(|b| b.is_ascii_hexdigit())).then(|| dir.join(format!("{file_hash}.json")))
}

pub fn load(dir: &Path, file_hash: &str, size: u64) -> Option<Vec<TensorRec>> {
    let v: Vec<TensorRec> = serde_json::from_slice(&std::fs::read(cache_file(dir, file_hash)?).ok()?).ok()?;
    v.iter().all(|r| r.offset.saturating_add(r.len) <= size && !r.hash.is_empty()).then_some(v)
}

pub fn store(dir: &Path, file_hash: &str, recs: &[TensorRec]) -> std::io::Result<()> {
    let Some(path) = cache_file(dir, file_hash) else { return Ok(()) };
    std::fs::create_dir_all(dir)?;
    let tmp = path.with_extension("json.tmp");
    std::fs::write(&tmp, serde_json::to_vec(recs)?)?;
    std::fs::rename(tmp, path)
}
