//! Identify weight files by CONTENT (magic bytes), ignoring the extension.
//! Never unpickles or otherwise interprets payloads: only the first bytes and, for zip
//! checkpoints, the zip central directory's entry names are read.
use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Sniffed {
    pub format: &'static str,
    pub confidence: &'static str,
}

const HIGH: &str = "high";
const MEDIUM: &str = "medium";
const LOW: &str = "low";

enum Early {
    Done(Sniffed),
    NeedZip,
    No,
}

fn s(format: &'static str, confidence: &'static str) -> Early {
    Early::Done(Sniffed { format, confidence })
}

fn sniff_bytes(b: &[u8], size: u64, ext: Option<&str>) -> Early {
    if b.starts_with(b"GGUF") {
        return s("gguf", HIGH);
    }
    if b.len() >= 4 {
        match u32::from_le_bytes([b[0], b[1], b[2], b[3]]) {
            0x6767_6d6c | 0x6767_6d66 | 0x6767_6a74 => return s("ggml-legacy", HIGH),
            _ => {}
        }
    }
    if b.len() >= 9 {
        let n = u64::from_le_bytes(b[..8].try_into().unwrap());
        if n > 0 && n < 100 << 20 && n + 8 <= size && b[8] == b'{' {
            return s("safetensors", HIGH);
        }
    }
    if b.starts_with(b"\x93NUMPY") {
        return s("numpy", HIGH);
    }
    if b.len() >= 8 && &b[4..8] == b"TFL3" {
        return s("tflite", HIGH);
    }
    if b.starts_with(b"PK\x03\x04") {
        return Early::NeedZip;
    }
    if b.len() >= 2 && b[0] == 0x80 && (2..=5).contains(&b[1]) {
        return s("pytorch-pickle", MEDIUM);
    }
    if ext == Some("onnx") && b.len() >= 2 {
        // protobuf sanity: first tag is field 1..=20 with wire type varint or length-delimited
        let (field, wire) = (b[0] >> 3, b[0] & 7);
        if (1..=20).contains(&field) && (wire == 0 || wire == 2) && (b[0] != 0x08 || (1..=12).contains(&b[1])) {
            return s("onnx", LOW);
        }
    }
    Early::No
}

fn u16le(b: &[u8], o: usize) -> usize {
    u16::from_le_bytes([b[o], b[o + 1]]) as usize
}
fn u32le(b: &[u8], o: usize) -> u64 {
    u32::from_le_bytes(b[o..o + 4].try_into().unwrap()) as u64
}
fn u64le(b: &[u8], o: usize) -> u64 {
    u64::from_le_bytes(b[o..o + 8].try_into().unwrap())
}

/// Does the zip central directory contain an entry named `*data.pkl`? (PyTorch checkpoint.)
fn zip_has_data_pkl<R: Read + Seek>(f: &mut R, size: u64) -> io::Result<bool> {
    let tail_len = size.min(70_000);
    f.seek(SeekFrom::Start(size - tail_len))?;
    let mut tail = vec![0u8; tail_len as usize];
    f.read_exact(&mut tail)?;
    let Some(p) = tail.windows(4).rposition(|w| w == b"PK\x05\x06") else { return Ok(false) };
    if tail.len() < p + 22 {
        return Ok(false);
    }
    let (mut cd_size, mut cd_off) = (u32le(&tail, p + 12), u32le(&tail, p + 16));
    if (cd_off == 0xFFFF_FFFF || cd_size == 0xFFFF_FFFF) && p >= 20 && &tail[p - 20..p - 16] == b"PK\x06\x07" {
        let z = u64le(&tail, p - 20 + 8);
        if z + 56 > size {
            return Ok(false);
        }
        f.seek(SeekFrom::Start(z))?;
        let mut r = [0u8; 56];
        f.read_exact(&mut r)?;
        if &r[..4] != b"PK\x06\x06" {
            return Ok(false);
        }
        cd_size = u64le(&r, 40);
        cd_off = u64le(&r, 48);
    }
    if cd_size == 0 || cd_size > 8 << 20 || cd_off.saturating_add(cd_size) > size {
        return Ok(false);
    }
    f.seek(SeekFrom::Start(cd_off))?;
    let mut cd = vec![0u8; cd_size as usize];
    f.read_exact(&mut cd)?;
    let mut o = 0;
    while o + 46 <= cd.len() && &cd[o..o + 4] == b"PK\x01\x02" {
        let (n, x, c) = (u16le(&cd, o + 28), u16le(&cd, o + 30), u16le(&cd, o + 32));
        if o + 46 + n > cd.len() {
            break;
        }
        if cd[o + 46..o + 46 + n].ends_with(b"data.pkl") {
            return Ok(true);
        }
        o += 46 + n + x + c;
    }
    Ok(false)
}

/// Sniff an already-open regular file of known `size`.
pub fn sniff(f: &mut File, size: u64, path: &Path) -> io::Result<Option<Sniffed>> {
    let mut buf = [0u8; 16];
    let mut n = 0;
    while n < buf.len() {
        match f.read(&mut buf[n..])? {
            0 => break,
            k => n += k,
        }
    }
    let ext = path.extension().and_then(|e| e.to_str()).map(|e| e.to_ascii_lowercase());
    Ok(match sniff_bytes(&buf[..n], size, ext.as_deref()) {
        Early::Done(x) => Some(x),
        Early::NeedZip => zip_has_data_pkl(f, size)?.then_some(Sniffed { format: "pytorch-zip", confidence: HIGH }),
        Early::No => None,
    })
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    fn sniff_buf(bytes: &[u8], name: &str) -> Option<Sniffed> {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join(name);
        std::fs::write(&p, bytes).unwrap();
        let mut f = File::open(&p).unwrap();
        sniff(&mut f, bytes.len() as u64, &p).unwrap()
    }

    fn fmt(bytes: &[u8], name: &str) -> Option<&'static str> {
        sniff_buf(bytes, name).map(|s| s.format)
    }

    /// Minimal zip: local header stub, one central directory entry, EOCD.
    pub fn tiny_torch_zip(entry: &str) -> Vec<u8> {
        let mut z = b"PK\x03\x04".to_vec();
        z.extend([0u8; 26]);
        z.extend(entry.as_bytes());
        let cd_off = z.len() as u32;
        let mut cd = b"PK\x01\x02".to_vec();
        cd.extend([0u8; 24]);
        cd.extend((entry.len() as u16).to_le_bytes());
        cd.extend([0u8; 16]);
        cd.extend(entry.as_bytes());
        z.extend(&cd);
        z.extend(b"PK\x05\x06");
        z.extend([0u8; 4]);
        z.extend(1u16.to_le_bytes());
        z.extend(1u16.to_le_bytes());
        z.extend((cd.len() as u32).to_le_bytes());
        z.extend(cd_off.to_le_bytes());
        z.extend([0u8; 2]);
        z
    }

    #[test]
    fn sniffs_each_format_without_extension() {
        assert_eq!(fmt(b"GGUF\x03\0\0\0rest-of-header", "blob"), Some("gguf"));
        for magic in [&b"lmgg"[..], b"fmgg", b"tjgg"] {
            let mut v = magic.to_vec();
            v.extend([0u8; 12]);
            assert_eq!(fmt(&v, "blob"), Some("ggml-legacy"));
        }
        let hdr = br#"{"a":{"dtype":"F32","shape":[1],"data_offsets":[0,4]}}"#;
        let mut st = (hdr.len() as u64).to_le_bytes().to_vec();
        st.extend(hdr);
        st.extend([0u8; 4]);
        assert_eq!(fmt(&st, "blob"), Some("safetensors"));
        assert_eq!(fmt(b"\x93NUMPY\x01\x00v\x00{'descr'", "blob"), Some("numpy"));
        assert_eq!(fmt(b"\x1c\0\0\0TFL3\0\0\0\0\0\0\0\0", "blob"), Some("tflite"));
        assert_eq!(fmt(&tiny_torch_zip("archive/data.pkl"), "blob"), Some("pytorch-zip"));
        assert_eq!(fmt(&tiny_torch_zip("docs/readme.txt"), "blob"), None); // plain zip is not a checkpoint
        assert_eq!(fmt(b"\x80\x02}q\x00.garbagegarbage", "blob"), Some("pytorch-pickle"));
        assert_eq!(fmt(b"\x80\x09nope", "blob"), None);
        assert_eq!(fmt(b"just some text that is not a model", "blob"), None);
    }

    #[test]
    fn onnx_needs_extension_and_is_low_confidence() {
        let onnx = [0x08u8, 0x07, 0x12, 0x04, b't', b'e', b's', b't'];
        assert_eq!(sniff_buf(&onnx, "m.onnx").unwrap().confidence, "low");
        assert_eq!(fmt(&onnx, "m.dat"), None);
        assert_eq!(fmt(b"\xffgarbage-bytes", "m.onnx"), None);
    }

    #[test]
    fn safetensors_header_length_must_fit_in_file() {
        let mut v = (1u64 << 40).to_le_bytes().to_vec();
        v.extend(b"{xxxx");
        assert_eq!(fmt(&v, "blob"), None);
    }
}
