//! `undo`: make every file a dedup run replaced an independent byte copy again.
//!
//! Undo restores INDEPENDENCE, not identity: the replaced file and the keeper had identical
//! bytes, so after undo each path again owns its own blocks (and, for clones, its own inode as
//! before) with the same content. Nothing is lost; the original inode number is not restored.
use crate::dedup::Status;
use crate::hashing::hash_file;
use crate::journal::{self, base_record, tmp_name, Env, Journal, Kind, Record, State};
use crate::ops::{copy_metadata, set_mode, set_times, Ops};
use crate::report::{gib, short};
use crate::txn::{swap, Crash, CrashPoint, Swap};
use anyhow::{anyhow, bail, Result};
use comfy_table::{presets::UTF8_FULL_CONDENSED, ContentArrangement, Table};
use serde::Serialize;
use std::collections::{BTreeMap, HashSet};
use std::fs;
use std::io::{Read, Write};
use std::os::unix::fs::MetadataExt;
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize)]
pub struct UndoItem {
    pub record: Record,
    pub status: Status,
}

#[derive(Debug, Serialize)]
pub struct UndoPlan {
    pub run: String,
    pub items: Vec<UndoItem>,
    pub bytes_needed: u64,
    pub free_bytes: Option<u64>,
    pub applied: bool,
    pub undo_run_id: Option<String>,
    /// Set when free space is insufficient: `apply` refuses.
    pub refused: Option<String>,
}

pub enum Select<'a> {
    Run(&'a str),
    Last,
}

/// Committed dedup records of a run that have not been undone yet.
fn candidates(env: &Env, sel: &Select) -> Result<(String, Vec<Record>)> {
    let all = journal::read_all(&env.journal_dir);
    let mut undone: HashSet<(String, PathBuf)> = HashSet::new();
    for (_, recs) in &all {
        for r in journal::latest(recs) {
            if r.kind == Kind::Undo && r.state == State::Committed {
                if let Some(rr) = r.ref_run {
                    undone.insert((rr, r.target));
                }
            }
        }
    }
    let live = |run: &str, recs: &[Record]| -> Vec<Record> {
        journal::latest(recs)
            .into_iter()
            .filter(|r| matches!(r.kind, Kind::Dedup | Kind::Link) && r.state == State::Committed && !undone.contains(&(run.to_string(), r.target.clone())))
            .collect()
    };
    match sel {
        Select::Run(id) => {
            let hits: Vec<_> = all.iter().filter(|(run, _)| run == id || run.starts_with(id)).collect();
            match hits.len() {
                0 => bail!("no journal run matches '{id}' (see `modelstore journal list`)"),
                1 => Ok((hits[0].0.clone(), live(&hits[0].0, &hits[0].1))),
                _ => bail!("'{id}' matches several runs; give more of the id"),
            }
        }
        Select::Last => {
            for (run, recs) in all.iter().rev() {
                let l = live(run, recs);
                if !l.is_empty() {
                    return Ok((run.clone(), l));
                }
            }
            bail!("nothing to undo: no dedup run has committed, not-yet-undone replacements")
        }
    }
}

pub fn plan(env: &Env, ops: &dyn Ops, sel: &Select) -> Result<UndoPlan> {
    let (run, mut recs) = candidates(env, sel)?;
    recs.reverse(); // newest first
    let mut items = Vec::new();
    let mut needed: BTreeMap<u64, (u64, PathBuf)> = BTreeMap::new();
    for r in recs {
        let status = match fs::symlink_metadata(&r.target) {
            Err(_) => Status::Skipped("target is missing".into()),
            Ok(m) if !m.is_file() => Status::Skipped("target is no longer a regular file".into()),
            Ok(m) if Some(m.ino()) != r.new_ino => Status::Skipped("replaced since dedup (not the deduplicated file any more)".into()),
            Ok(_) if r.kind == Kind::Link => Status::Planned,
            Ok(m) => {
                let e = needed.entry(m.dev()).or_insert((0, r.target.clone()));
                e.0 += r.size;
                Status::Planned
            }
        };
        items.push(UndoItem { record: r, status });
    }
    let bytes_needed: u64 = needed.values().map(|v| v.0).sum();
    let mut refused = None;
    let mut free_total = None;
    for (_, (need, sample)) in &needed {
        let dir = sample.parent().unwrap_or(sample);
        match ops.free_space(dir) {
            Ok(free) => {
                free_total = Some(free_total.map_or(free, |f: u64| f.min(free)));
                if free < *need {
                    refused = Some(format!(
                        "not enough free space: need {} but only {} is available on the volume holding {}",
                        gib(*need),
                        gib(free),
                        short(&dir.to_string_lossy())
                    ));
                }
            }
            Err(e) => refused = Some(format!("cannot determine free space for {}: {e}", dir.display())),
        }
    }
    Ok(UndoPlan { run, items, bytes_needed, free_bytes: free_total, applied: false, undo_run_id: None, refused })
}

pub fn apply(plan: &mut UndoPlan, env: &Env, ops: &dyn Ops, crash: Option<CrashPoint>) -> Result<String> {
    if let Some(r) = &plan.refused {
        bail!("refusing to undo: {r}");
    }
    let run = journal::new_run_id();
    let mut j = Journal::open(&env.journal_dir, &run);
    plan.undo_run_id = Some(run.clone());
    plan.applied = true;
    for it in &mut plan.items {
        if it.status != Status::Planned {
            continue;
        }
        let res = if it.record.kind == Kind::Link { Ok(undo_link(&run, &mut j, ops, &it.record)) } else { undo_one(&run, &mut j, &it.record, crash) };
        match res {
            Ok(s) => it.status = s,
            Err(c) => return Err(anyhow!(c)),
        }
    }
    Ok(run)
}

/// Undo of a `link`: move the file we created to the Trash. Only if it is still exactly what we
/// created (same inode, same bytes); anything the user changed or made is left alone.
fn undo_link(run: &str, j: &mut Journal, ops: &dyn Ops, rec: &Record) -> Status {
    let md = match fs::symlink_metadata(&rec.target) {
        Ok(m) if m.is_file() && Some(m.ino()) == rec.new_ino => m,
        _ => return Status::Skipped("replaced or missing since link; left untouched".into()),
    };
    match hash_file(&rec.target) {
        Ok(h) if h == rec.hash => {}
        Ok(_) => return Status::Skipped("modified since link (content differs); left untouched".into()),
        Err(e) => return Status::Skipped(format!("cannot read target: {e}")),
    }
    let mut u = base_record(run, Kind::Undo, &rec.target, &rec.keeper, &rec.hash, rec.size);
    u.dev = rec.dev;
    u.orig_ino = md.ino();
    u.orig_mtime_ns = md.mtime() * 1_000_000_000 + md.mtime_nsec();
    u.orig_mode = md.mode() & 0o7777;
    u.method = "trash".into();
    u.ref_run = Some(rec.run.clone());
    u.state = State::Pending;
    if let Err(e) = j.append(&u) {
        return Status::Failed(format!("journal write failed: {e:#}"));
    }
    match ops.trash(&rec.target) {
        Ok(()) => {
            u.state = State::Committed;
            u.ts = journal::iso(journal::now_ms());
            match j.append(&u) {
                Ok(()) => Status::Replaced,
                Err(e) => Status::Failed(format!("trashed, but the committed record was not written: {e:#}")),
            }
        }
        Err(e) => {
            u.state = State::Aborted;
            u.ts = journal::iso(journal::now_ms());
            u.note = Some(format!("trash failed: {e}"));
            let _ = j.append(&u);
            Status::Failed(format!("trash failed: {e}"))
        }
    }
}

/// A REAL byte copy (never a clone), verified by hash before it replaces anything.
fn byte_copy(src: &std::path::Path, dst: &std::path::Path) -> std::io::Result<()> {
    let mut r = fs::File::open(src)?;
    let mut w = fs::OpenOptions::new().write(true).create_new(true).open(dst)?;
    let mut buf = vec![0u8; 1 << 20];
    loop {
        let n = r.read(&mut buf)?;
        if n == 0 {
            break;
        }
        w.write_all(&buf[..n])?;
    }
    w.sync_all()
}

fn undo_one(run: &str, j: &mut Journal, rec: &Record, crash: Option<CrashPoint>) -> Result<Status, Crash> {
    let fail = |s: String| Ok(Status::Failed(s));
    let md = match fs::symlink_metadata(&rec.target) {
        Ok(m) if m.is_file() && Some(m.ino()) == rec.new_ino => m,
        _ => return Ok(Status::Skipped("replaced or missing since dedup".into())),
    };
    match hash_file(&rec.target) {
        Ok(h) if h == rec.hash => {}
        Ok(_) => return Ok(Status::Skipped("modified since dedup (content differs); left untouched".into())),
        Err(e) => return Ok(Status::Skipped(format!("cannot read target: {e}"))),
    }
    let tmp = tmp_name(&rec.target, run);
    if let Err(e) = byte_copy(&rec.target, &tmp) {
        let _ = fs::remove_file(&tmp);
        return fail(format!("copy failed: {e}"));
    }
    match hash_file(&tmp) {
        Ok(h) if h == rec.hash => {}
        _ => {
            let _ = fs::remove_file(&tmp);
            return fail("copy verification failed (hash mismatch); target untouched".into());
        }
    }
    let meta = if rec.method == "hardlink" {
        // the shared inode carries the keeper's metadata; restore what the target had before
        let (s, ns) = (rec.orig_mtime_ns.div_euclid(1_000_000_000), rec.orig_mtime_ns.rem_euclid(1_000_000_000));
        set_mode(&tmp, rec.orig_mode).and_then(|_| set_times(&tmp, (s, ns), (s, ns)))
    } else {
        copy_metadata(&md, &rec.target, &tmp)
    };
    if let Err(e) = meta {
        let _ = fs::remove_file(&tmp);
        return fail(format!("could not copy metadata: {e}"));
    }
    let new_ino = fs::symlink_metadata(&tmp).map(|m| m.ino()).unwrap_or(0);
    let mut u = base_record(run, Kind::Undo, &rec.target, &rec.keeper, &rec.hash, rec.size);
    u.dev = rec.dev;
    u.orig_ino = md.ino();
    u.orig_mtime_ns = md.mtime() * 1_000_000_000 + md.mtime_nsec();
    u.orig_mode = md.mode() & 0o7777;
    u.method = "copy".into();
    u.new_ino = Some(new_ino);
    u.keeper_ino = rec.keeper_ino;
    u.tmp = tmp;
    u.ref_run = Some(rec.run.clone());
    let (ino0, size0, mt0) = (md.ino(), md.len(), md.mtime_nsec());
    let guard = || match fs::symlink_metadata(&rec.target) {
        Ok(m) if m.ino() == ino0 && m.len() == size0 && m.mtime_nsec() == mt0 => None,
        _ => Some("target changed during undo".to_string()),
    };
    match swap(j, u, &guard, crash)? {
        Swap::Committed => Ok(Status::Replaced),
        Swap::Skipped(s) => Ok(Status::Skipped(s)),
        Swap::Failed(s) => Ok(Status::Failed(s)),
    }
}

pub fn render_human(p: &UndoPlan) -> String {
    use std::fmt::Write as _;
    let mut o = String::new();
    let mode = if p.applied { "APPLIED" } else { "DRY RUN (nothing was changed; pass --apply to perform it)" };
    let _ = writeln!(o, "modelstore undo of run {}: {mode}", p.run);
    let mut t = Table::new();
    t.load_preset(UTF8_FULL_CONDENSED).set_content_arrangement(ContentArrangement::Dynamic);
    t.set_header(["Action", "File", "Size", "Notes"]);
    let (mut done, mut skipped, mut failed) = (0, 0, 0);
    for it in &p.items {
        let (a, note) = match &it.status {
            Status::Planned if it.record.kind == Kind::Link => ("TRASH LINK", String::new()),
            Status::Replaced if it.record.kind == Kind::Link => ("TRASHED", String::new()),
            Status::Planned => ("RESTORE", String::new()),
            Status::Replaced => ("RESTORED", String::new()),
            Status::Skipped(r) => ("SKIP", r.clone()),
            Status::Failed(r) => ("FAILED", r.clone()),
        };
        match &it.status {
            Status::Planned | Status::Replaced => done += 1,
            Status::Skipped(_) => skipped += 1,
            Status::Failed(_) => failed += 1,
        }
        t.add_row([a.to_string(), short(&it.record.target.to_string_lossy()), gib(it.record.size), note]);
    }
    let _ = writeln!(o, "{t}");
    let verb = if p.applied { "restored" } else { "would restore" };
    let _ = writeln!(
        o,
        "\nSummary: {verb} {done} file(s) (dedup replacements become independent copies, links go to the Trash); skipped {skipped}; failed {failed}; extra disk needed {} (free {}).",
        gib(p.bytes_needed),
        p.free_bytes.map(gib).unwrap_or_else(|| "?".into())
    );
    if let Some(r) = &p.refused {
        let _ = writeln!(o, "REFUSED: {r}");
    }
    let _ = writeln!(o, "Undo run id: {}", p.undo_run_id.as_deref().unwrap_or("(none: dry run)"));
    o
}
