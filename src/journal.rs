//! Append-only operation journal, one JSON object per line, in
//! ~/.cache/modelstore/journal/<run-id>.jsonl. A record is written AND fsynced before the
//! action it describes, so a crash can always be reconciled by `recover`.
use anyhow::{Context, Result};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::{self, File, OpenOptions};
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU32, Ordering};
use std::time::{SystemTime, UNIX_EPOCH};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum State {
    Pending,
    Committed,
    Aborted,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "lowercase")]
pub enum Kind {
    Dedup,
    Undo,
    /// Phase 3: creation of a store object (clone of an app file into the store).
    Import,
    /// Phase 3: a clone of a store object exposed to another app.
    Link,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Record {
    pub run: String,
    /// UTC, millisecond precision, sortable: 2026-12-06T10:15:30.123Z
    pub ts: String,
    pub kind: Kind,
    pub state: State,
    pub target: PathBuf,
    pub keeper: PathBuf,
    pub hash: String,
    pub size: u64,
    pub dev: u64,
    /// Target inode / mtime / mode as they were BEFORE this action.
    pub orig_ino: u64,
    pub orig_mtime_ns: i64,
    pub orig_mode: u32,
    /// "clone" | "hardlink" | "copy" (undo).
    pub method: String,
    /// Inode the target path has once the swap happened (the temp file's inode).
    #[serde(default)]
    pub new_ino: Option<u64>,
    #[serde(default)]
    pub keeper_ino: Option<u64>,
    pub tmp: PathBuf,
    /// For undo records: the dedup run being undone.
    #[serde(default)]
    pub ref_run: Option<String>,
    #[serde(default)]
    pub note: Option<String>,
    /// For link records: the directories the link created, below the app's root. `None` in
    /// journals written before this was recorded.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub created_dirs: Option<Vec<PathBuf>>,
    /// Hard-link records: permission bits the shared inode (the keeper) had before it was
    /// write-protected, so undo can restore them. `None` when nothing was changed.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keeper_orig_mode: Option<u32>,
    /// Hard-link records: how many names the keeper had before the link. Undo restores
    /// `keeper_orig_mode` once the keeper is back to that many.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub keeper_nlink: Option<u64>,
}

/// Where state lives: journals and the global lock (tests point this at a tempdir).
#[derive(Debug, Clone)]
pub struct Env {
    pub journal_dir: PathBuf,
    pub lock_path: PathBuf,
}

impl Env {
    pub fn default_env() -> Env {
        let base = dirs::home_dir().unwrap_or_else(|| PathBuf::from("/")).join(".cache/modelstore");
        Env { journal_dir: base.join("journal"), lock_path: base.join("lock") }
    }
}

static COUNTER: AtomicU32 = AtomicU32::new(0);

pub fn now_ms() -> u64 {
    SystemTime::now().duration_since(UNIX_EPOCH).map(|d| d.as_millis() as u64).unwrap_or(0)
}

/// 2026-12-06T10:15:30.123Z
pub fn iso(ms: u64) -> String {
    let secs = (ms / 1000) as i64;
    let date = crate::report::date(secs * 1_000_000_000);
    let t = secs.rem_euclid(86_400);
    format!("{date}T{:02}:{:02}:{:02}.{:03}Z", t / 3600, t % 3600 / 60, t % 60, ms % 1000)
}

pub fn new_run_id() -> String {
    let ts = iso(now_ms()); // 2026-12-06T10:15:30.123Z
    let compact: String = ts.chars().filter(|c| c.is_ascii_digit() || *c == 'T').take(15).collect();
    format!("{compact}-{}-{:04}", std::process::id(), COUNTER.fetch_add(1, Ordering::Relaxed))
}

pub fn tmp_name(target: &Path, run: &str) -> PathBuf {
    let name = target.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    target.with_file_name(format!(".{name}.modelstore-tmp-{run}"))
}

pub fn is_tmp_path(p: &Path) -> bool {
    p.file_name().map(|n| n.to_string_lossy().contains(".modelstore-tmp-")).unwrap_or(false)
}

/// The journal file of one run. The file is created on the first append, so a run that does
/// nothing leaves nothing behind.
pub struct Journal {
    dir: PathBuf,
    pub run: String,
    file: Option<File>,
}

impl Journal {
    pub fn open(dir: &Path, run: &str) -> Journal {
        Journal { dir: dir.to_path_buf(), run: run.to_string(), file: None }
    }

    pub fn path(&self) -> PathBuf {
        self.dir.join(format!("{}.jsonl", self.run))
    }

    /// Write one line and fsync it (file contents, and the directory entry on creation).
    pub fn append(&mut self, rec: &Record) -> Result<()> {
        if self.file.is_none() {
            fs::create_dir_all(&self.dir)?;
            let mut f = OpenOptions::new().create(true).append(true).open(self.path())?;
            // A crash can leave a torn last line; never glue a new record onto it.
            let torn = fs::read(self.path()).map(|b| b.last().is_some_and(|c| *c != b'\n')).unwrap_or(false);
            if torn {
                f.write_all(b"\n")?;
            }
            crate::ops::fsync_dir(&self.dir)?;
            self.file = Some(f);
        }
        let f = self.file.as_mut().unwrap();
        let mut line = serde_json::to_vec(rec)?;
        line.push(b'\n');
        f.write_all(&line).context("journal write")?;
        f.sync_all().context("journal fsync")?;
        Ok(())
    }
}

/// Every run's records, oldest run first. A torn last line (crash mid-write) is skipped.
pub fn read_all(dir: &Path) -> Vec<(String, Vec<Record>)> {
    let Ok(rd) = fs::read_dir(dir) else { return vec![] };
    let mut out: Vec<(String, Vec<Record>)> = Vec::new();
    for e in rd.filter_map(Result::ok) {
        let p = e.path();
        if p.extension().map(|x| x != "jsonl").unwrap_or(true) {
            continue;
        }
        let Some(run) = p.file_stem().map(|s| s.to_string_lossy().into_owned()) else { continue };
        let text = fs::read(&p).map(|b| String::from_utf8_lossy(&b).into_owned()).unwrap_or_default();
        let recs: Vec<Record> = text.lines().filter_map(|l| serde_json::from_str(l).ok()).collect();
        if !recs.is_empty() {
            out.push((run, recs));
        }
    }
    out.sort_by(|a, b| (&a.1[0].ts, &a.0).cmp(&(&b.1[0].ts, &b.0)));
    out
}

/// Collapse a run's append-only records to the latest state per (kind, target), in first-seen order.
pub fn latest(recs: &[Record]) -> Vec<Record> {
    let mut idx: HashMap<(Kind, &Path), usize> = HashMap::new();
    let mut out: Vec<Record> = Vec::new();
    for r in recs {
        match idx.get(&(r.kind, r.target.as_path())) {
            Some(&i) => out[i] = r.clone(),
            None => {
                idx.insert((r.kind, r.target.as_path()), out.len());
                out.push(r.clone());
            }
        }
    }
    out
}

pub fn base_record(run: &str, kind: Kind, target: &Path, keeper: &Path, hash: &str, size: u64) -> Record {
    Record {
        run: run.to_string(),
        ts: iso(now_ms()),
        kind,
        state: State::Pending,
        target: target.to_path_buf(),
        keeper: keeper.to_path_buf(),
        hash: hash.to_string(),
        size,
        dev: 0,
        orig_ino: 0,
        orig_mtime_ns: 0,
        orig_mode: 0,
        method: String::new(),
        new_ino: None,
        keeper_ino: None,
        tmp: PathBuf::new(),
        ref_run: None,
        note: None,
        created_dirs: None,
        keeper_orig_mode: None,
        keeper_nlink: None,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn iso_and_run_ids() {
        assert_eq!(iso(0), "1970-01-01T00:00:00.000Z");
        assert_eq!(iso(1_700_000_000_123), "2023-11-14T22:13:20.123Z");
        let a = new_run_id();
        let b = new_run_id();
        assert_ne!(a, b);
    }

    #[test]
    fn append_read_and_torn_line() {
        let d = tempfile::tempdir().unwrap();
        let mut j = Journal::open(d.path(), "r1");
        assert!(!j.path().exists(), "no file until the first record");
        let mut r = base_record("r1", Kind::Dedup, Path::new("/t"), Path::new("/k"), "h", 5);
        j.append(&r).unwrap();
        r.state = State::Committed;
        j.append(&r).unwrap();
        // simulate a crash in the middle of writing a third line
        let mut f = OpenOptions::new().append(true).open(j.path()).unwrap();
        f.write_all(b"{\"run\":\"r1\",\"ts\":\"2").unwrap();
        let all = read_all(d.path());
        assert_eq!(all.len(), 1);
        assert_eq!(all[0].1.len(), 2);
        let l = latest(&all[0].1);
        assert_eq!(l.len(), 1);
        assert_eq!(l[0].state, State::Committed);
    }
}
