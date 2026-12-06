use super::*;
use chunks::{chunk_slice, ChunkParams};
use std::fs;

/// Deterministic pseudo-random bytes (xorshift64*).
fn rnd(seed: u64, n: usize) -> Vec<u8> {
    let mut x = seed.wrapping_mul(0x9E37_79B9_7F4A_7C15) | 1;
    let mut v = Vec::with_capacity(n + 8);
    while v.len() < n {
        x ^= x >> 12;
        x ^= x << 25;
        x ^= x >> 27;
        v.extend(x.wrapping_mul(0x2545_F491_4F6C_DD1D).to_le_bytes());
    }
    v.truncate(n);
    v
}

fn small() -> ChunkParams {
    ChunkParams { min: 8 << 10, avg: 32 << 10, max: 128 << 10 }
}

fn afile(dir: &Path, name: &str, bytes: &[u8]) -> AFile {
    let path = dir.join(name);
    fs::write(&path, bytes).unwrap();
    let mut format = "unknown";
    if bytes.starts_with(b"GGUF") {
        format = "gguf";
    } else if bytes.len() > 9 && bytes[8] == b'{' {
        format = "safetensors";
    }
    AFile { label: name.into(), path, size: bytes.len() as u64, format: format.into(), hash: blake3::hash(bytes).to_hex().to_string() }
}

fn nocache(p: ChunkParams) -> AnalyzeCfg {
    AnalyzeCfg { params: p, chunk_dir: None, tensor_dir: None }
}

fn put_str(b: &mut Vec<u8>, s: &str) {
    b.extend((s.len() as u64).to_le_bytes());
    b.extend(s.as_bytes());
}

/// GGUF v3 with `general.alignment` = 32. Each tensor's data is padded to 32 bytes.
fn gguf(tensors: &[(&str, Vec<u64>, Vec<u8>)]) -> Vec<u8> {
    let mut b = b"GGUF".to_vec();
    b.extend(3u32.to_le_bytes());
    b.extend((tensors.len() as u64).to_le_bytes());
    b.extend(2u64.to_le_bytes());
    put_str(&mut b, "general.architecture");
    b.extend(8u32.to_le_bytes());
    put_str(&mut b, "llama");
    put_str(&mut b, "general.alignment");
    b.extend(4u32.to_le_bytes());
    b.extend(32u32.to_le_bytes());
    let mut off = 0u64;
    for (name, dims, data) in tensors {
        put_str(&mut b, name);
        b.extend((dims.len() as u32).to_le_bytes());
        for d in dims {
            b.extend(d.to_le_bytes());
        }
        b.extend(0u32.to_le_bytes());
        b.extend(off.to_le_bytes());
        off += (data.len() as u64).div_ceil(32) * 32;
    }
    while b.len() % 32 != 0 {
        b.push(0);
    }
    for (_, _, data) in tensors {
        b.extend(data);
        while b.len() % 32 != 0 {
            b.push(0);
        }
    }
    b
}

fn safetensors(tensors: &[(&str, &str, Vec<u64>, Vec<u8>)]) -> Vec<u8> {
    let mut hdr = serde_json::Map::new();
    let mut body: Vec<u8> = Vec::new();
    for (name, dtype, shape, data) in tensors {
        let begin = body.len();
        body.extend(data);
        hdr.insert(name.to_string(), serde_json::json!({"dtype": dtype, "shape": shape, "data_offsets": [begin, body.len()]}));
    }
    hdr.insert("__metadata__".into(), serde_json::json!({"format": "pt"}));
    let j = serde_json::to_vec(&hdr).unwrap();
    let mut out = (j.len() as u64).to_le_bytes().to_vec();
    out.extend(j);
    out.extend(body);
    out
}

#[test]
fn cdc_survives_a_1kb_insertion_but_fixed_chunks_do_not() {
    let region = rnd(1, 3_000_000);
    let mut a = rnd(2, 200_000);
    a.extend(&region);
    a.extend(rnd(3, 200_000));
    let mut b = rnd(4, 200_000 + 1024); // 1 KB more in front of the shared region
    b.extend(&region);
    b.extend(rnd(5, 200_000));

    let d = tempfile::tempdir().unwrap();
    let files = vec![afile(d.path(), "a.bin", &a), afile(d.path(), "b.bin", &b)];
    let rep = run(files, None, &nocache(small())).unwrap();
    let c = &rep.pairs[0].chunks;
    assert!(!rep.pairs[0].whole_file_identical);
    assert!(c.shared_bytes_a >= 2_600_000, "FastCDC should resync after the insert, shared {}", c.shared_bytes_a);
    assert!(c.shared_bytes_a <= region.len() as u64 + small().max as u64 * 2);

    // Contrast: a fixed 32 KiB chunker sees almost nothing because every boundary moved.
    let fixed = |d: &[u8]| -> HashSet<[u8; 32]> { d.chunks(32 << 10).map(|c| *blake3::hash(c).as_bytes()).collect() };
    let (fa, fb) = (fixed(&a), fixed(&b));
    let fixed_shared: usize = a.chunks(32 << 10).filter(|c| fb.contains(blake3::hash(c).as_bytes())).map(|c| c.len()).sum();
    let _ = fa;
    assert!(fixed_shared < 100_000, "fixed chunking shared {fixed_shared}");
    assert!(c.shared_bytes_a as usize > fixed_shared * 20);
}

#[test]
fn chunks_cover_the_file_and_params_are_validated() {
    let data = rnd(7, 1_000_000);
    let ch = chunk_slice(&data, &small());
    assert_eq!(ch.iter().map(|c| c.len as usize).sum::<usize>(), data.len());
    assert!(ch.windows(2).all(|w| w[0].offset + w[0].len as u64 == w[1].offset));
    assert!(ch.iter().all(|c| c.len <= small().max));
    assert!(ChunkParams::default().validate().is_ok());
    assert!(ChunkParams { min: 10, avg: 20, max: 30 }.validate().is_err());
    assert!(ChunkParams { min: 1 << 20, avg: 1 << 19, max: 1 << 22 }.validate().is_err());
    assert_eq!(parse_bin_size("256KiB"), Ok(262_144));
    assert_eq!(parse_bin_size("4MiB"), Ok(4 << 20));
    assert_eq!(parse_bin_size("65536"), Ok(65_536));
}

#[test]
fn gguf_tensor_shared_at_different_offsets_and_names_is_matched_by_hash() {
    let shared = rnd(11, 128);
    let a = gguf(&[
        ("blk.0.attn_q.weight", vec![8, 4], rnd(10, 256)),
        ("blk.1.ffn_up.weight", vec![16], shared.clone()),
        ("output_norm.weight", vec![4], rnd(12, 32)),
    ]);
    let b = gguf(&[
        ("model.other", vec![24], rnd(13, 96)),
        ("model.layers.1.mlp.up_proj.weight", vec![16], shared.clone()),
        ("output_norm.weight", vec![4], rnd(14, 32)), // same name/shape/dtype, different bytes
    ]);
    // table: exact lengths from offsets, data section aligned
    let t = tensors::table("gguf", &a).unwrap();
    assert_eq!(t.iter().map(|r| r.len).collect::<Vec<_>>(), vec![256, 128, 32]);
    assert_eq!(t[0].offset % 32, 0);
    assert_eq!(t[1].offset - t[0].offset, 256);
    let tb = tensors::table("gguf", &b).unwrap();
    assert_eq!(tb[1].offset - tb[0].offset, 96);

    let d = tempfile::tempdir().unwrap();
    let files = vec![afile(d.path(), "a.gguf", &a), afile(d.path(), "b.gguf", &b)];
    assert_eq!(files[0].format, "gguf");
    let rep = run(files, None, &nocache(small())).unwrap();
    let t = rep.pairs[0].tensors.as_ref().expect("both have tensor tables");
    assert_eq!((t.identical_count, t.identical_bytes_a, t.identical_bytes_b), (1, 128, 128));
    assert_eq!((t.same_key_different_bytes_count, t.same_key_different_bytes_a), (1, 32));
    assert!((t.pct_a - 128.0 * 100.0 / a.len() as f64).abs() < 1e-9);
}

#[test]
fn gguf_tensor_length_includes_alignment_padding() {
    let g = gguf(&[("x", vec![25], rnd(20, 100)), ("y", vec![8], rnd(21, 32))]);
    let t = tensors::table("gguf", &g).unwrap();
    assert_eq!(t[0].len, 128); // 100 data bytes + 28 padding: distance to the next tensor
    assert_eq!(t[1].len, 32); // last tensor runs to EOF
}

#[test]
fn safetensors_data_offsets_parse_and_tensors_match() {
    let (x, y, z) = (rnd(30, 64), rnd(31, 32), rnd(32, 64));
    let a = safetensors(&[("w1", "F32", vec![4, 4], x.clone()), ("w2", "F32", vec![8], y.clone())]);
    let b = safetensors(&[("w2", "F32", vec![8], y.clone()), ("w1", "F32", vec![4, 4], z)]);
    let c = safetensors(&[("renamed.thing", "F16", vec![2, 4, 4], y.clone())]);

    let hl = u64::from_le_bytes(a[..8].try_into().unwrap());
    let entries = crate::formats::safetensors::tensor_entries(&a[8..8 + hl as usize]).unwrap();
    let w1 = entries.iter().find(|e| e.name == "w1").unwrap();
    let w2 = entries.iter().find(|e| e.name == "w2").unwrap();
    assert_eq!((w1.begin, w1.end, w1.shape.clone(), w1.dtype.as_str()), (0, 64, vec![4, 4], "F32"));
    assert_eq!((w2.begin, w2.end), (64, 96));
    let t = tensors::table("safetensors", &a).unwrap();
    assert_eq!(t[0].offset, 8 + hl);
    assert_eq!(&a[t[1].offset as usize..(t[1].offset + t[1].len) as usize], &y[..]);

    let d = tempfile::tempdir().unwrap();
    let files = vec![afile(d.path(), "a.safetensors", &a), afile(d.path(), "b.safetensors", &b), afile(d.path(), "c.safetensors", &c)];
    let rep = run(files, Some(vec![(0, 1), (0, 2)]), &nocache(small())).unwrap();
    let ab = rep.pairs.iter().find(|p| (p.a, p.b) == (0, 1)).unwrap().tensors.as_ref().unwrap();
    assert_eq!((ab.identical_count, ab.identical_bytes_a), (1, 32));
    assert_eq!((ab.same_key_different_bytes_count, ab.same_key_different_bytes_a), (1, 64)); // w1 differs
    let ac = rep.pairs.iter().find(|p| (p.a, p.b) == (0, 2)).unwrap().tensors.as_ref().unwrap();
    assert_eq!((ac.identical_count, ac.identical_bytes_a), (1, 32)); // matched under a different name
    assert_eq!(ac.same_key_different_bytes_count, 0);
}

#[test]
fn bad_safetensors_offsets_are_rejected() {
    let mut a = safetensors(&[("w", "F32", vec![4], rnd(40, 16))]);
    a.truncate(a.len() - 4); // data_offsets now point past EOF
    assert!(tensors::table("safetensors", &a).is_err());
}

#[test]
fn chunk_and_tensor_caches_are_hit_on_the_second_run() {
    let d = tempfile::tempdir().unwrap();
    let g = gguf(&[("t", vec![64], rnd(50, 4096)), ("u", vec![32], rnd(51, 2048))]);
    let mut big = rnd(52, 400_000);
    big.extend(&g);
    let files = vec![afile(d.path(), "m.gguf", &g), afile(d.path(), "blob.bin", &big)];
    let cfg = AnalyzeCfg { params: small(), chunk_dir: Some(d.path().join("cache/chunks")), tensor_dir: Some(d.path().join("cache/tensors")) };
    let r1 = run(files.clone(), None, &cfg).unwrap();
    assert_eq!((r1.stats.chunk_cache_hits, r1.stats.chunk_cache_misses), (0, 2));
    assert_eq!((r1.stats.tensor_cache_hits, r1.stats.tensor_cache_misses), (0, 1));
    assert!(d.path().join("cache/chunks").join(format!("{}.bin", files[0].hash)).exists());

    let r2 = run(files.clone(), None, &cfg).unwrap();
    assert_eq!((r2.stats.chunk_cache_hits, r2.stats.chunk_cache_misses), (2, 0));
    assert_eq!((r2.stats.tensor_cache_hits, r2.stats.tensor_cache_misses), (1, 0));
    assert_eq!(r1.files[1].chunks, r2.files[1].chunks);
    assert_eq!(r1.pairs[0].chunks.shared_bytes_a, r2.pairs[0].chunks.shared_bytes_a);

    // other params = a miss, and the entry is rewritten
    let cfg2 = AnalyzeCfg { params: ChunkParams { min: 4 << 10, avg: 16 << 10, max: 64 << 10 }, ..cfg };
    let r3 = run(files, None, &cfg2).unwrap();
    assert_eq!(r3.stats.chunk_cache_hits, 0);
}

#[test]
fn pairs_mode_analyzes_only_the_named_files() {
    let d = tempfile::tempdir().unwrap();
    let shared = rnd(60, 100_000);
    let mut a = rnd(61, 50_000);
    a.extend(&shared);
    let mut b = rnd(62, 70_000);
    b.extend(&shared);
    let c = rnd(63, 10_000);
    let pa = d.path().join("a.bin");
    let pb = d.path().join("b.bin");
    let pc = d.path().join("c.bin");
    for (p, x) in [(&pa, &a), (&pb, &b), (&pc, &c)] {
        fs::write(p, x).unwrap();
    }
    let mut cache = HashCache::load(None);
    let files = files_from_paths(&[pa, pb], &mut cache).unwrap();
    assert_eq!(files.len(), 2);
    let rep = run(files, Some(vec![(0, 1)]), &nocache(small())).unwrap();
    assert_eq!(rep.pairs.len(), 1);
    assert_eq!(rep.summary.files, 2);
    assert!(rep.pairs[0].chunks.shared_bytes_a > 50_000);
    assert!(rep.pairs[0].tensors.is_none());
    assert!(files_from_paths(&[d.path().join("missing")], &mut cache).is_err());
    let text = render_human(&rep, 10);
    assert!(text.contains("Verdict:"));
}

#[test]
fn summary_and_verdict_compare_chunk_saving_to_whole_file_saving() {
    let d = tempfile::tempdir().unwrap();
    let base = rnd(70, 600_000);
    let mut v2 = base.clone();
    v2[300_000] ^= 0xff; // one flipped byte: not a whole-file duplicate, nearly all chunks shared
    let files = vec![afile(d.path(), "a", &base), afile(d.path(), "b", &v2), afile(d.path(), "c", &base)];
    let rep = run(files, None, &nocache(small())).unwrap();
    let s = &rep.summary;
    assert_eq!(s.total_bytes, 1_800_000);
    assert_eq!(s.after_whole_file, 1_200_000); // c duplicates a
    assert!(s.after_chunks < 700_000, "{}", s.after_chunks);
    assert!(s.saving_chunks > s.saving_whole_file);
    assert!(s.verdict.starts_with("chunk store would save"), "{}", s.verdict);
    assert!(rep.pairs.iter().any(|p| p.whole_file_identical));
}

#[test]
fn pairing_rules() {
    let mk = |fmt: &str| AFile { label: "x".into(), path: "x".into(), size: 1, format: fmt.into(), hash: "00".into() };
    assert_eq!(default_pairs(&(0..3).map(|_| mk("gguf")).collect::<Vec<_>>()).len(), 3);
    let mut many: Vec<AFile> = (0..15).map(|_| mk("gguf")).collect();
    many.extend((0..10).map(|_| mk("safetensors")));
    // 25 files: only within a format: C(15,2) + C(10,2)
    assert_eq!(default_pairs(&many).len(), 105 + 45);
}
