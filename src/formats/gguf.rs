//! GGUF header parser (v2/v3). Reads magic, counts, KV metadata and tensor infos only.
//! Arrays (tokenizer vocab, merges, ...) are skipped without allocating.
use anyhow::{bail, Result};
use std::io::{self, Read, Seek, SeekFrom};

#[derive(Debug, Clone, Default, PartialEq)]
pub struct GgufHeader {
    pub version: u32,
    pub tensor_count: u64,
    pub kv_count: u64,
    pub architecture: Option<String>,
    pub name: Option<String>,
    pub file_type: Option<u32>,
    pub parameter_count: Option<u64>,
    pub context_length: Option<u64>,
    /// Sum of tensor element counts, from tensor infos.
    pub tensor_params: Option<u64>,
}

enum Val {
    Uint(u64),
    Int(i64),
    Str(String),
    Skipped,
}

/// llama.cpp `llama_ftype` names.
pub fn file_type_name(ft: u32) -> String {
    let n = match ft {
        0 => "F32",
        1 => "F16",
        2 => "Q4_0",
        3 => "Q4_1",
        7 => "Q8_0",
        8 => "Q5_0",
        9 => "Q5_1",
        10 => "Q2_K",
        11 => "Q3_K_S",
        12 => "Q3_K_M",
        13 => "Q3_K_L",
        14 => "Q4_K_S",
        15 => "Q4_K_M",
        16 => "Q5_K_S",
        17 => "Q5_K_M",
        18 => "Q6_K",
        19 => "IQ2_XXS",
        20 => "IQ2_XS",
        21 => "Q2_K_S",
        22 => "IQ3_XS",
        23 => "IQ3_XXS",
        24 => "IQ1_S",
        25 => "IQ4_NL",
        26 => "IQ3_S",
        27 => "IQ3_M",
        28 => "IQ2_S",
        29 => "IQ2_M",
        30 => "IQ4_XS",
        31 => "IQ1_M",
        32 => "BF16",
        _ => return format!("ftype#{ft}"),
    };
    n.to_string()
}

fn rd<R: Read, const N: usize>(r: &mut R) -> io::Result<[u8; N]> {
    let mut b = [0u8; N];
    r.read_exact(&mut b)?;
    Ok(b)
}
fn read_u32<R: Read>(r: &mut R) -> io::Result<u32> {
    Ok(u32::from_le_bytes(rd::<_, 4>(r)?))
}
fn read_u64<R: Read>(r: &mut R) -> io::Result<u64> {
    Ok(u64::from_le_bytes(rd::<_, 8>(r)?))
}

/// Skip `n` bytes. Small skips read through the buffer; big ones seek.
fn skip<R: Read + Seek>(r: &mut R, n: u64) -> io::Result<()> {
    if n == 0 {
        return Ok(());
    }
    if n <= 8192 {
        let mut b = [0u8; 8192];
        r.read_exact(&mut b[..n as usize])
    } else {
        let off = i64::try_from(n).map_err(|_| io::Error::new(io::ErrorKind::InvalidData, "skip too large"))?;
        r.seek(SeekFrom::Current(off)).map(|_| ())
    }
}

fn read_string<R: Read>(r: &mut R) -> Result<String> {
    let len = read_u64(r)?;
    if len > (1 << 20) {
        bail!("string too long ({len})");
    }
    let mut buf = vec![0u8; len as usize];
    r.read_exact(&mut buf)?;
    Ok(String::from_utf8_lossy(&buf).into_owned())
}

fn fixed_size(ty: u32) -> Option<u64> {
    match ty {
        0 | 1 | 7 => Some(1),
        2 | 3 => Some(2),
        4..=6 => Some(4),
        10..=12 => Some(8),
        _ => None,
    }
}

fn skip_array<R: Read + Seek>(r: &mut R) -> Result<()> {
    let elem = read_u32(r)?;
    let len = read_u64(r)?;
    if let Some(sz) = fixed_size(elem) {
        let total = len.checked_mul(sz).ok_or_else(|| anyhow::anyhow!("array too large"))?;
        skip(r, total)?;
    } else if elem == 8 {
        for _ in 0..len {
            let l = read_u64(r)?;
            skip(r, l)?;
        }
    } else if elem == 9 {
        for _ in 0..len {
            skip_array(r)?;
        }
    } else {
        bail!("unknown array element type {elem}");
    }
    Ok(())
}

fn read_value<R: Read + Seek>(r: &mut R, ty: u32) -> Result<Val> {
    Ok(match ty {
        0 => Val::Uint(rd::<_, 1>(r)?[0] as u64),
        1 => Val::Int(rd::<_, 1>(r)?[0] as i8 as i64),
        2 => Val::Uint(u16::from_le_bytes(rd::<_, 2>(r)?) as u64),
        3 => Val::Int(i16::from_le_bytes(rd::<_, 2>(r)?) as i64),
        4 => Val::Uint(read_u32(r)? as u64),
        5 => Val::Int(i32::from_le_bytes(rd::<_, 4>(r)?) as i64),
        6 => {
            skip(r, 4)?;
            Val::Skipped
        }
        7 => Val::Uint((rd::<_, 1>(r)?[0] != 0) as u64),
        8 => Val::Str(read_string(r)?),
        9 => {
            skip_array(r)?;
            Val::Skipped
        }
        10 => Val::Uint(read_u64(r)?),
        11 => Val::Int(i64::from_le_bytes(rd::<_, 8>(r)?)),
        12 => {
            skip(r, 8)?;
            Val::Skipped
        }
        t => bail!("unknown GGUF value type {t}"),
    })
}

fn as_u64(v: &Val) -> Option<u64> {
    match v {
        Val::Uint(u) => Some(*u),
        Val::Int(i) if *i >= 0 => Some(*i as u64),
        _ => None,
    }
}

pub fn parse<R: Read + Seek>(r: &mut R) -> Result<GgufHeader> {
    let magic: [u8; 4] = rd(r)?;
    if &magic != b"GGUF" {
        bail!("not a GGUF file");
    }
    let version = read_u32(r)?;
    if !(2..=3).contains(&version) {
        bail!("unsupported GGUF version {version}");
    }
    let tensor_count = read_u64(r)?;
    let kv_count = read_u64(r)?;
    if kv_count > 1_000_000 {
        bail!("implausible kv_count {kv_count}");
    }
    let mut h = GgufHeader { version, tensor_count, kv_count, ..Default::default() };
    let mut ctx_candidates: Vec<(String, u64)> = Vec::new();
    for _ in 0..kv_count {
        let key = read_string(r)?;
        let ty = read_u32(r)?;
        let val = read_value(r, ty)?;
        match key.as_str() {
            "general.architecture" => {
                if let Val::Str(s) = val {
                    h.architecture = Some(s)
                }
            }
            "general.name" => {
                if let Val::Str(s) = val {
                    h.name = Some(s)
                }
            }
            "general.file_type" => h.file_type = as_u64(&val).map(|v| v as u32),
            "general.parameter_count" => h.parameter_count = as_u64(&val),
            k if k.ends_with(".context_length") => {
                if let Some(v) = as_u64(&val) {
                    ctx_candidates.push((key.clone(), v));
                }
            }
            _ => {}
        }
    }
    if let Some(arch) = &h.architecture {
        let want = format!("{arch}.context_length");
        h.context_length = ctx_candidates.iter().find(|(k, _)| *k == want).map(|(_, v)| *v);
    }
    // Tensor infos (best effort): name, n_dims, dims[], type, offset.
    if tensor_count <= 200_000 {
        let mut total: u64 = 0;
        let ok = (|| -> Result<()> {
            for _ in 0..tensor_count {
                let _name = read_string(r)?;
                let nd = read_u32(r)?;
                if nd > 8 {
                    bail!("bad n_dims");
                }
                let mut p: u64 = 1;
                for _ in 0..nd {
                    p = p.saturating_mul(read_u64(r)?);
                }
                total = total.saturating_add(p);
                let _ty = read_u32(r)?;
                let _off = read_u64(r)?;
            }
            Ok(())
        })();
        if ok.is_ok() {
            h.tensor_params = Some(total);
        }
    }
    Ok(h)
}

#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    pub name: String,
    pub dims: Vec<u64>,
    pub ggml_type: u32,
    /// Relative to the start of the data section.
    pub offset: u64,
}

#[derive(Debug, Clone)]
pub struct GgufTensorTable {
    /// Absolute offset of the data section: end of the tensor infos rounded up to `alignment`.
    pub data_start: u64,
    pub tensors: Vec<GgufTensorInfo>,
}

/// Read the full tensor table (names, dims, types, offsets) and locate the data section.
pub fn tensor_table<R: Read + Seek>(r: &mut R) -> Result<GgufTensorTable> {
    let magic: [u8; 4] = rd(r)?;
    if &magic != b"GGUF" {
        bail!("not a GGUF file");
    }
    let version = read_u32(r)?;
    if !(2..=3).contains(&version) {
        bail!("unsupported GGUF version {version}");
    }
    let tensor_count = read_u64(r)?;
    let kv_count = read_u64(r)?;
    if kv_count > 1_000_000 || tensor_count > 10_000_000 {
        bail!("implausible counts");
    }
    let mut alignment = 32u64;
    for _ in 0..kv_count {
        let key = read_string(r)?;
        let ty = read_u32(r)?;
        let val = read_value(r, ty)?;
        if key == "general.alignment" {
            if let Some(a) = as_u64(&val).filter(|a| *a > 0) {
                alignment = a;
            }
        }
    }
    let mut tensors = Vec::with_capacity(tensor_count.min(100_000) as usize);
    for _ in 0..tensor_count {
        let name = read_string(r)?;
        let nd = read_u32(r)?;
        if nd > 8 {
            bail!("bad n_dims");
        }
        let mut dims = Vec::with_capacity(nd as usize);
        for _ in 0..nd {
            dims.push(read_u64(r)?);
        }
        let ggml_type = read_u32(r)?;
        let offset = read_u64(r)?;
        tensors.push(GgufTensorInfo { name, dims, ggml_type, offset });
    }
    let pos = r.stream_position()?;
    let data_start = pos.div_ceil(alignment) * alignment;
    Ok(GgufTensorTable { data_start, tensors })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::io::Cursor;

    pub fn s(buf: &mut Vec<u8>, v: &str) {
        buf.extend((v.len() as u64).to_le_bytes());
        buf.extend(v.as_bytes());
    }

    /// Hand-built GGUF v3 buffer: 5 KVs (including two arrays that must be skipped) and 2 tensors.
    pub fn sample() -> Vec<u8> {
        let mut b = Vec::new();
        b.extend(b"GGUF");
        b.extend(3u32.to_le_bytes());
        b.extend(2u64.to_le_bytes()); // tensors
        b.extend(7u64.to_le_bytes()); // kvs
        // general.architecture = "llama"
        s(&mut b, "general.architecture");
        b.extend(8u32.to_le_bytes());
        s(&mut b, "llama");
        // tokenizer array of strings (skipped)
        s(&mut b, "tokenizer.ggml.tokens");
        b.extend(9u32.to_le_bytes());
        b.extend(8u32.to_le_bytes());
        b.extend(3u64.to_le_bytes());
        for t in ["<s>", "hello", "world"] {
            s(&mut b, t);
        }
        // general.name
        s(&mut b, "general.name");
        b.extend(8u32.to_le_bytes());
        s(&mut b, "Tiny Test");
        // float array (skipped, fixed size)
        s(&mut b, "tokenizer.ggml.scores");
        b.extend(9u32.to_le_bytes());
        b.extend(6u32.to_le_bytes());
        b.extend(2u64.to_le_bytes());
        b.extend(1.0f32.to_le_bytes());
        b.extend(2.0f32.to_le_bytes());
        // general.file_type = 15 (u32)
        s(&mut b, "general.file_type");
        b.extend(4u32.to_le_bytes());
        b.extend(15u32.to_le_bytes());
        // llama.context_length = 4096 (u32)
        s(&mut b, "llama.context_length");
        b.extend(4u32.to_le_bytes());
        b.extend(4096u32.to_le_bytes());
        // a float scalar after everything else
        s(&mut b, "llama.rope.freq_base");
        b.extend(6u32.to_le_bytes());
        b.extend(10000.0f32.to_le_bytes());
        // tensor infos
        for (name, dims) in [("a", vec![4u64, 8]), ("b", vec![10u64])] {
            s(&mut b, name);
            b.extend((dims.len() as u32).to_le_bytes());
            for d in &dims {
                b.extend(d.to_le_bytes());
            }
            b.extend(0u32.to_le_bytes());
            b.extend(0u64.to_le_bytes());
        }
        b
    }

    #[test]
    fn parses_header_and_skips_arrays() {
        let h = parse(&mut Cursor::new(sample())).unwrap();
        assert_eq!(h.version, 3);
        assert_eq!(h.tensor_count, 2);
        assert_eq!(h.architecture.as_deref(), Some("llama"));
        assert_eq!(h.name.as_deref(), Some("Tiny Test"));
        assert_eq!(h.file_type, Some(15));
        assert_eq!(file_type_name(15), "Q4_K_M");
        assert_eq!(h.context_length, Some(4096));
        assert_eq!(h.tensor_params, Some(4 * 8 + 10));
    }

    #[test]
    fn rejects_non_gguf() {
        assert!(parse(&mut Cursor::new(b"NOPEXXXXXXXXXXXXXXXX".to_vec())).is_err());
    }
}
