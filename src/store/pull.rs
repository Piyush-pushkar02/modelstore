//! `pull hf:<org>/<repo>[/<file>]`: fetch models from Hugging Face straight into the store.
//! The resolver and downloader sit behind the `HfClient` trait (tests use a local HTTP server).
//! Nothing reaches the store unless its SHA-256 matches what Hugging Face publishes.
use super::registry::{ObjRef, Object, Registry};
use super::{describe, nearest_existing, now_iso, sha256_file, Store};
use crate::hashing::hash_file;
use crate::ops::{fsync_dir, protect, Ops};
use crate::report::gib;
use anyhow::{bail, Context, Result};
use serde::Serialize;
use std::fs;
use std::io::{Read, Write};
use std::path::{Path, PathBuf};

pub const DEFAULT_ENDPOINT: &str = "https://huggingface.co";

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct RemoteFile {
    pub name: String,
    pub size: Option<u64>,
    /// LFS sha256 from the API (`lfs.sha256`, with `?blobs=true`).
    pub sha256: Option<String>,
}

pub trait HfClient {
    fn list(&self, repo: &str, rev: &str) -> Result<Vec<RemoteFile>>;
    /// Fallback checksum: the `x-linked-etag` header of the resolve URL (LFS files only).
    fn linked_sha256(&self, repo: &str, rev: &str, file: &str) -> Option<String>;
    /// Download into `part`, resuming with an HTTP Range request when it already has bytes.
    /// `progress` gets the total bytes now in the file.
    fn download(&self, repo: &str, rev: &str, file: &str, part: &Path, progress: &mut dyn FnMut(u64)) -> Result<()>;
}

/// The token comes only from the environment (`HF_TOKEN`) and is never printed.
pub fn token_from(getenv: &dyn Fn(&str) -> Option<String>) -> Option<String> {
    getenv("HF_TOKEN").map(|t| t.trim().to_string()).filter(|t| !t.is_empty())
}

pub struct UreqHf {
    base: String,
    token: Option<String>,
    agent: ureq::Agent,
}

impl std::fmt::Debug for UreqHf {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "UreqHf {{ base: {:?}, token: {} }}", self.base, if self.token.is_some() { "<set>" } else { "<none>" })
    }
}

fn pct_encode(s: &str, keep_slash: bool) -> String {
    let mut o = String::new();
    for b in s.bytes() {
        if b.is_ascii_alphanumeric() || matches!(b, b'-' | b'_' | b'.' | b'~') || (keep_slash && b == b'/') {
            o.push(b as char);
        } else {
            o.push_str(&format!("%{b:02X}"));
        }
    }
    o
}

fn authority(url: &str) -> &str {
    let rest = url.split_once("://").map(|x| x.1).unwrap_or(url);
    rest.split('/').next().unwrap_or("")
}

fn resolve_location(cur: &str, loc: &str) -> String {
    if loc.starts_with("http://") || loc.starts_with("https://") {
        loc.to_string()
    } else if let Some(p) = loc.strip_prefix('/') {
        let scheme = cur.split_once("://").map(|x| x.0).unwrap_or("https");
        format!("{scheme}://{}/{p}", authority(cur))
    } else {
        let cut = cur.rfind('/').map(|i| &cur[..=i]).unwrap_or(cur);
        format!("{cut}{loc}")
    }
}

fn clean_etag(v: &str) -> Option<String> {
    let t = v.trim().trim_start_matches("W/").trim_matches('"').to_ascii_lowercase();
    (t.len() == 64 && t.chars().all(|c| c.is_ascii_hexdigit())).then_some(t)
}

impl UreqHf {
    pub fn new(base: &str, token: Option<String>) -> UreqHf {
        let agent = ureq::AgentBuilder::new().redirects(0).timeout_connect(std::time::Duration::from_secs(20)).timeout_read(std::time::Duration::from_secs(60)).build();
        UreqHf { base: base.trim_end_matches('/').to_string(), token, agent }
    }

    /// One request with manual redirect handling: the token is sent only to the original host
    /// (never to a CDN), and a Range header is repeated on every hop.
    fn fetch(&self, url: &str, head: bool, range_from: Option<u64>) -> Result<(ureq::Response, Option<String>)> {
        let mut cur = url.to_string();
        let mut linked: Option<String> = None;
        for _ in 0..10 {
            let mut req = if head { self.agent.head(&cur) } else { self.agent.get(&cur) }.set("User-Agent", "modelstore/0.1");
            if authority(&cur) == authority(&self.base) {
                if let Some(t) = &self.token {
                    req = req.set("Authorization", &format!("Bearer {t}"));
                }
            }
            if let Some(o) = range_from {
                req = req.set("Range", &format!("bytes={o}-"));
            }
            match req.call() {
                Ok(r) if (300..400).contains(&r.status()) => {
                    if linked.is_none() {
                        linked = r.header("x-linked-etag").and_then(clean_etag);
                    }
                    let Some(loc) = r.header("location") else { bail!("HTTP {} without a Location header", r.status()) };
                    cur = resolve_location(&cur, loc);
                }
                Ok(r) => {
                    if linked.is_none() {
                        linked = r.header("x-linked-etag").and_then(clean_etag);
                    }
                    return Ok((r, linked));
                }
                Err(ureq::Error::Status(416, r)) => return Ok((r, linked)),
                Err(ureq::Error::Status(c, _)) => bail!("HTTP {c} for {}", cur.split('?').next().unwrap_or("")),
                Err(e) => bail!("request to {} failed: {}", authority(&cur), e.to_string().replace(self.token.as_deref().unwrap_or("\u{0}"), "<token>")),
            }
        }
        bail!("too many redirects for {url}")
    }

    fn resolve_url(&self, repo: &str, rev: &str, file: &str) -> String {
        format!("{}/{repo}/resolve/{}/{}", self.base, pct_encode(rev, false), pct_encode(file, true))
    }
}

impl HfClient for UreqHf {
    fn list(&self, repo: &str, rev: &str) -> Result<Vec<RemoteFile>> {
        let url = format!("{}/api/models/{repo}/revision/{}?blobs=true", self.base, pct_encode(rev, false));
        let (r, _) = self.fetch(&url, false, None)?;
        let v: serde_json::Value = serde_json::from_reader(r.into_reader().take(64 << 20)).context("the Hugging Face API answer is not JSON")?;
        let sib = v.get("siblings").and_then(|s| s.as_array()).context("the API answer has no `siblings` list")?;
        Ok(sib
            .iter()
            .filter_map(|s| {
                Some(RemoteFile {
                    name: s.get("rfilename")?.as_str()?.to_string(),
                    size: s.get("size").and_then(|x| x.as_u64()).or_else(|| s.pointer("/lfs/size").and_then(|x| x.as_u64())),
                    sha256: s.pointer("/lfs/sha256").and_then(|x| x.as_str()).map(|x| x.to_ascii_lowercase()),
                })
            })
            .collect())
    }

    fn linked_sha256(&self, repo: &str, rev: &str, file: &str) -> Option<String> {
        self.fetch(&self.resolve_url(repo, rev, file), true, None).ok().and_then(|(_, l)| l)
    }

    fn download(&self, repo: &str, rev: &str, file: &str, part: &Path, progress: &mut dyn FnMut(u64)) -> Result<()> {
        let url = self.resolve_url(repo, rev, file);
        for attempt in 0..2 {
            let offset = fs::metadata(part).map(|m| m.len()).unwrap_or(0);
            let (resp, _) = self.fetch(&url, false, (offset > 0).then_some(offset))?;
            let append = match resp.status() {
                206 => {
                    let ok = resp.header("content-range").map(|c| c.trim().starts_with(&format!("bytes {offset}-"))).unwrap_or(false);
                    if !ok {
                        let _ = fs::remove_file(part);
                        if attempt == 0 {
                            continue;
                        }
                        bail!("server answered a different byte range than requested");
                    }
                    true
                }
                200 => false, // the server ignored Range: start over
                416 => {
                    // our partial file is not a prefix we can extend (already complete or stale)
                    let _ = fs::remove_file(part);
                    if attempt == 0 {
                        continue;
                    }
                    bail!("server rejected the resume range twice");
                }
                s => bail!("unexpected HTTP status {s}"),
            };
            if let Some(dir) = part.parent() {
                fs::create_dir_all(dir)?;
            }
            let mut f = if append { fs::OpenOptions::new().append(true).open(part)? } else { fs::File::create(part)? };
            let mut done = if append { offset } else { 0 };
            let mut r = resp.into_reader();
            let mut buf = vec![0u8; 256 << 10];
            loop {
                let n = r.read(&mut buf).context("download interrupted (re-run to resume)")?;
                if n == 0 {
                    break;
                }
                f.write_all(&buf[..n])?;
                done += n as u64;
                progress(done);
            }
            f.sync_all()?;
            return Ok(());
        }
        bail!("download failed")
    }
}

// ---- planning and execution -------------------------------------------------------------

pub fn parse_spec(spec: &str) -> Result<(String, Option<String>)> {
    let Some(rest) = spec.strip_prefix("hf:") else { bail!("only hf:<org>/<repo>[/<file>] is supported (got '{spec}')") };
    let seg: Vec<&str> = rest.split('/').filter(|s| !s.is_empty()).collect();
    if seg.len() < 2 {
        bail!("expected hf:<org>/<repo>[/<file>], got '{spec}'");
    }
    let file = (seg.len() > 2).then(|| seg[2..].join("/"));
    Ok((format!("{}/{}", seg[0], seg[1]), file))
}

pub fn glob_match(pat: &str, s: &str) -> bool {
    fn go(p: &[u8], s: &[u8]) -> bool {
        match p.first() {
            None => s.is_empty(),
            Some(b'*') => (0..=s.len()).any(|i| go(&p[1..], &s[i..])),
            Some(b'?') => !s.is_empty() && go(&p[1..], &s[1..]),
            Some(c) => s.first() == Some(c) && go(&p[1..], &s[1..]),
        }
    }
    go(pat.as_bytes(), s.as_bytes())
}

#[derive(Debug, Serialize)]
pub struct PullPlan {
    pub repo: String,
    pub revision: String,
    pub files: Vec<RemoteFile>,
    pub total_bytes: u64,
    pub unknown_sizes: usize,
}

pub fn plan(client: &dyn HfClient, repo: &str, rev: &str, file: Option<&str>, include: &[String]) -> Result<PullPlan> {
    let all = client.list(repo, rev)?;
    let files: Vec<RemoteFile> = match file {
        Some(f) => {
            let hit: Vec<RemoteFile> = all.iter().filter(|x| x.name == f).cloned().collect();
            if hit.is_empty() {
                bail!("{repo}@{rev} has no file '{f}'");
            }
            hit
        }
        None => all.into_iter().filter(|x| include.is_empty() || include.iter().any(|g| glob_match(g, &x.name))).collect(),
    };
    if files.is_empty() {
        bail!("no files in {repo}@{rev} match --include");
    }
    let total_bytes = files.iter().filter_map(|f| f.size).sum();
    let unknown_sizes = files.iter().filter(|f| f.size.is_none()).count();
    Ok(PullPlan { repo: repo.into(), revision: rev.into(), files, total_bytes, unknown_sizes })
}

pub fn render_plan(p: &PullPlan, free: Option<u64>) -> String {
    use std::fmt::Write as _;
    let mut o = String::new();
    let _ = writeln!(o, "modelstore pull: {}@{} (nothing downloaded yet)", p.repo, p.revision);
    for f in &p.files {
        let _ = writeln!(o, "  {:>10}  {}  {}", f.size.map(gib).unwrap_or_else(|| "?".into()), f.name, if f.sha256.is_some() { "sha256" } else { "(no sha256 from the API)" });
    }
    let _ = writeln!(o, "Total: {} in {} file(s){}.", gib(p.total_bytes), p.files.len(), if p.unknown_sizes > 0 { format!(" ({} of unknown size)", p.unknown_sizes) } else { String::new() });
    if let Some(f) = free {
        let _ = writeln!(o, "Free space where the store lives: {}.", gib(f));
    }
    let _ = writeln!(o, "Pass --yes to download.");
    o
}

pub fn part_path(store: &Store, repo: &str, rev: &str, file: &str) -> PathBuf {
    let key = blake3::hash(format!("{repo}\0{rev}\0{file}").as_bytes()).to_hex();
    store.tmp_dir().join(format!("hf-{}.part", &key.as_str()[..24]))
}

#[derive(Debug, Serialize)]
pub struct Pulled {
    pub file: String,
    pub hash: String,
    pub size: u64,
    pub already_in_store: bool,
}

/// Refuse before downloading anything if the volume cannot hold the files.
pub fn check_space(p: &PullPlan, store: &Store, reg: &Registry, ops: &dyn Ops) -> Result<()> {
    let mut need = 0u64;
    for f in &p.files {
        if f.sha256.as_ref().map(|s| reg.objects.values().any(|o| o.sha256.as_ref() == Some(s))).unwrap_or(false) {
            continue;
        }
        let have = fs::metadata(part_path(store, &p.repo, &p.revision, &f.name)).map(|m| m.len()).unwrap_or(0);
        need += f.size.unwrap_or(0).saturating_sub(have);
    }
    let probe = nearest_existing(&store.root);
    let free = ops.free_space(&probe).with_context(|| format!("cannot determine free space for {}", probe.display()))?;
    if need > free {
        bail!("not enough free space: need {} more but only {} is available where the store lives ({}); nothing was downloaded", gib(need), gib(free), probe.display());
    }
    Ok(())
}

pub fn execute(p: &PullPlan, client: &dyn HfClient, store: &Store, reg: &mut Registry, ops: &dyn Ops, out: &mut dyn Write) -> Result<Vec<Pulled>> {
    check_space(p, store, reg, ops)?;
    store.ensure_dirs()?;
    let mut done = Vec::new();
    for f in &p.files {
        let label = format!("{}/{}", p.repo, f.name);
        // already in the store (verified earlier by the same checksum)?
        if let Some(h) = f.sha256.as_ref().and_then(|s| reg.objects.iter().find(|(_, o)| o.sha256.as_ref() == Some(s)).map(|(h, _)| h.clone())) {
            let obj = store.object_path(&h);
            if let Some(o) = reg.objects.get_mut(&h) {
                o.source_name.get_or_insert_with(|| label.clone());
            }
            reg.add_ref(&h, ObjRef { path: obj, app: "modelstore".into(), label: label.clone(), linked_at: now_iso() });
            store.save(reg)?;
            writeln!(out, "{}: already in the store ({}), nothing to download", f.name, &h[..12])?;
            done.push(Pulled { file: f.name.clone(), hash: h, size: f.size.unwrap_or(0), already_in_store: true });
            continue;
        }
        let part = part_path(store, &p.repo, &p.revision, &f.name);
        let resumed = fs::metadata(&part).map(|m| m.len()).unwrap_or(0);
        writeln!(out, "{}: downloading {}{}", f.name, f.size.map(gib).unwrap_or_else(|| "?".into()), if resumed > 0 { format!(" (resuming at {})", gib(resumed)) } else { String::new() })?;
        let mut last_decile = 0u64;
        let total = f.size;
        let mut sink = |d: u64| {
            if let Some(t) = total.filter(|t| *t > 0) {
                let dec = d * 10 / t;
                if dec > last_decile {
                    last_decile = dec;
                    let _ = writeln!(out, "  {}: {} / {} ({}%)", f.name, gib(d), gib(t), dec * 10);
                }
            }
        };
        client.download(&p.repo, &p.revision, &f.name, &part, &mut sink)?;
        let len = fs::metadata(&part)?.len();
        if let Some(sz) = f.size {
            if len < sz {
                bail!("{}: incomplete ({} of {}); re-run the same command to resume", f.name, gib(len), gib(sz));
            }
            if len > sz {
                let _ = fs::remove_file(&part);
                bail!("{}: larger than expected ({len} > {sz} bytes); discarded", f.name);
            }
        }
        let expected = f.sha256.clone().or_else(|| client.linked_sha256(&p.repo, &p.revision, &f.name));
        let actual = sha256_file(&part)?;
        match &expected {
            Some(e) if *e != actual => {
                let _ = fs::remove_file(&part);
                bail!("{}: SHA-256 mismatch (expected {e}, got {actual}); the download was discarded and nothing was kept", f.name);
            }
            Some(_) => writeln!(out, "  {}: sha256 verified", f.name)?,
            None => writeln!(out, "  {}: WARNING no published sha256 for this file (non-LFS); stored unverified", f.name)?,
        }
        let hash = hash_file(&part)?;
        let obj = store.object_path(&hash);
        if let Some(dir) = obj.parent() {
            fs::create_dir_all(dir)?;
        }
        if obj.exists() {
            fs::remove_file(&part)?; // identical bytes already stored
        } else {
            protect(&part, 0o444)?;
            fs::rename(&part, &obj)?;
            if let Some(dir) = obj.parent() {
                let _ = fsync_dir(dir);
            }
        }
        let (format, header) = describe(&obj, Path::new(&f.name));
        let o = reg.objects.entry(hash.clone()).or_insert(Object { size: len, format, header, sha256: None, refs: vec![], source_name: None });
        o.sha256.get_or_insert(actual);
        o.source_name.get_or_insert_with(|| label.clone());
        reg.add_ref(&hash, ObjRef { path: obj, app: "modelstore".into(), label, linked_at: now_iso() });
        store.save(reg)?;
        writeln!(out, "  {}: stored as {}", f.name, &hash[..12])?;
        done.push(Pulled { file: f.name.clone(), hash, size: len, already_in_store: false });
    }
    Ok(done)
}
