//! safetensors header: 8-byte LE length, then a JSON object. Plus HF sibling config.json.
use anyhow::{bail, Result};
use serde_json::Value;
use std::collections::BTreeMap;
use std::io::Read;
use std::path::Path;

#[derive(Debug, Default)]
pub struct SafetensorsHeader {
    pub tensor_count: u64,
    pub params: u64,
    pub dtype_counts: BTreeMap<String, u64>,
    pub dtype_params: BTreeMap<String, u64>,
    pub metadata: BTreeMap<String, String>,
}

impl SafetensorsHeader {
    pub fn dominant_dtype(&self) -> Option<String> {
        self.dtype_params.iter().max_by_key(|(_, p)| **p).map(|(d, _)| d.clone())
    }
}

pub fn parse<R: Read>(r: &mut R) -> Result<SafetensorsHeader> {
    let mut lenb = [0u8; 8];
    r.read_exact(&mut lenb)?;
    let len = u64::from_le_bytes(lenb);
    if len == 0 || len > 64 << 20 {
        bail!("implausible safetensors header length {len}");
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    let v: Value = serde_json::from_slice(&buf)?;
    let obj = v.as_object().ok_or_else(|| anyhow::anyhow!("header is not an object"))?;
    let mut h = SafetensorsHeader::default();
    for (k, t) in obj {
        if k == "__metadata__" {
            if let Some(m) = t.as_object() {
                for (mk, mv) in m {
                    if let Some(s) = mv.as_str() {
                        h.metadata.insert(mk.clone(), s.to_string());
                    }
                }
            }
            continue;
        }
        let dtype = t.get("dtype").and_then(|d| d.as_str()).unwrap_or("?").to_string();
        let params: u64 = t
            .get("shape")
            .and_then(|s| s.as_array())
            .map(|a| a.iter().map(|d| d.as_u64().unwrap_or(0)).fold(1u64, |x, y| x.saturating_mul(y)))
            .unwrap_or(0);
        h.tensor_count += 1;
        h.params = h.params.saturating_add(params);
        *h.dtype_counts.entry(dtype.clone()).or_default() += 1;
        *h.dtype_params.entry(dtype).or_default() += params;
    }
    Ok(h)
}


/// One entry of the safetensors header with its exact byte range (relative to the end of the header).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StEntry {
    pub name: String,
    pub dtype: String,
    pub shape: Vec<u64>,
    pub begin: u64,
    pub end: u64,
}

/// Parse the JSON header bytes (without the 8-byte length prefix) into per-tensor `data_offsets`.
pub fn tensor_entries(json: &[u8]) -> Result<Vec<StEntry>> {
    let v: Value = serde_json::from_slice(json)?;
    let obj = v.as_object().ok_or_else(|| anyhow::anyhow!("header is not an object"))?;
    let mut out = Vec::new();
    for (k, t) in obj {
        if k == "__metadata__" {
            continue;
        }
        let off = t.get("data_offsets").and_then(|o| o.as_array());
        let (Some(b), Some(e)) = (off.and_then(|o| o.first()).and_then(|x| x.as_u64()), off.and_then(|o| o.get(1)).and_then(|x| x.as_u64()))
        else {
            bail!("tensor {k} has no data_offsets");
        };
        out.push(StEntry {
            name: k.clone(),
            dtype: t.get("dtype").and_then(|d| d.as_str()).unwrap_or("?").to_string(),
            shape: t.get("shape").and_then(|s| s.as_array()).map(|a| a.iter().map(|d| d.as_u64().unwrap_or(0)).collect()).unwrap_or_default(),
            begin: b,
            end: e,
        });
    }
    Ok(out)
}

#[derive(Debug, Default)]
pub struct HfConfig {
    pub model_type: Option<String>,
    pub bits: Option<u64>,
    pub group_size: Option<u64>,
}

pub fn read_hf_config(dir: &Path) -> Option<HfConfig> {
    let bytes = std::fs::read(dir.join("config.json")).ok()?;
    let v: Value = serde_json::from_slice(&bytes).ok()?;
    let q = v.get("quantization").or_else(|| v.get("quantization_config"));
    Some(HfConfig {
        model_type: v.get("model_type").and_then(|x| x.as_str()).map(String::from),
        bits: q.and_then(|q| q.get("bits")).and_then(|b| b.as_u64()),
        group_size: q.and_then(|q| q.get("group_size")).and_then(|b| b.as_u64()),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Cursor;

    #[test]
    fn parses_safetensors_header() {
        let json = r#"{"__metadata__":{"format":"mlx"},
          "w":{"dtype":"U32","shape":[4,8],"data_offsets":[0,128]},
          "s":{"dtype":"BF16","shape":[4,2],"data_offsets":[128,144]}}"#;
        let mut b = (json.len() as u64).to_le_bytes().to_vec();
        b.extend(json.as_bytes());
        b.extend([0u8; 16]); // body, never read
        let h = parse(&mut Cursor::new(b)).unwrap();
        assert_eq!(h.tensor_count, 2);
        assert_eq!(h.params, 32 + 8);
        assert_eq!(h.dtype_counts["U32"], 1);
        assert_eq!(h.dominant_dtype().as_deref(), Some("U32"));
        assert_eq!(h.metadata["format"], "mlx");
    }

    #[test]
    fn reads_hf_config_quantization() {
        let d = tempfile::tempdir().unwrap();
        std::fs::write(
            d.path().join("config.json"),
            r#"{"model_type":"qwen3","quantization":{"group_size":64,"bits":4}}"#,
        )
        .unwrap();
        let c = read_hf_config(d.path()).unwrap();
        assert_eq!(c.model_type.as_deref(), Some("qwen3"));
        assert_eq!((c.bits, c.group_size), (Some(4), Some(64)));
    }
}
