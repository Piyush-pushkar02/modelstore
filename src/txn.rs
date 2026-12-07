//! The journaled swap shared by dedup and undo, and crash recovery.
//!
//! INVARIANT: the target path always exists and always has identical content, at every step.
//! The only operation that changes what the path points at is the final atomic `rename(tmp,
//! target)`, and both the old and the new file hold the same bytes (we verified the hash
//! before, and the clone/copy was made from a verified source). A crash anywhere leaves
//! either the old file or the new file under the target name, plus at worst a stray
//! `.<name>.modelstore-tmp-<run>` file that `recover` removes.
use crate::hashing::hash_file;
use crate::journal::{self, iso, is_tmp_path, now_ms, Journal, Kind, Record, State};
use crate::ops::fsync_dir;
use std::fs;
use crate::plat;
use std::path::Path;

/// Test-only fault injection: stop dead (no cleanup), as a crash would.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[cfg_attr(not(test), allow(dead_code))]
pub enum CrashPoint {
    BeforeRename,
    AfterRename,
}

#[derive(Debug)]
pub struct Crash;
impl std::fmt::Display for Crash {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "simulated crash")
    }
}
impl std::error::Error for Crash {}

#[derive(Debug, PartialEq)]
pub enum Swap {
    Committed,
    Skipped(String),
    Failed(String),
}

/// Put a hard-linked keeper's permission bits back, once it is down to the number of names it
/// had before the link (so no other hard link of the same run still needs the protection).
/// Best effort; used by undo and by crash recovery. Never changes a file that is not the keeper.
pub fn restore_keeper_mode(rec: &Record) {
    let (Some(mode), Some(before)) = (rec.keeper_orig_mode, rec.keeper_nlink) else { return };
    let Ok(k) = plat::lstat(&rec.keeper) else { return };
    if k.is_file && Some(k.ino) == rec.keeper_ino && k.nlink <= before {
        let _ = plat::set_mode(&rec.keeper, mode);
    }
}

/// Steps 5-7 of the transaction. `rec` describes the action with the temp file already created
/// (`rec.tmp`) and `rec.new_ino` set. `guard` re-checks the world right before the rename and
/// returns a reason to abort.
pub fn swap(
    j: &mut Journal,
    rec: Record,
    guard: &dyn Fn() -> Option<String>,
    crash: Option<CrashPoint>,
) -> Result<Swap, Crash> {
    swap_with(j, rec, guard, None, crash)
}

/// `swap` with a `before` step that runs after the `pending` record is durable and the guard
/// passed, right before the rename (used to write-protect the shared inode of a hard link; if
/// the rename then fails, the protection is taken off again).
pub fn swap_with(
    j: &mut Journal,
    mut rec: Record,
    guard: &dyn Fn() -> Option<String>,
    before: Option<&dyn Fn() -> Result<(), String>>,
    crash: Option<CrashPoint>,
) -> Result<Swap, Crash> {
    let abort = |j: &mut Journal, mut r: Record, why: &str| {
        let _ = fs::remove_file(&r.tmp);
        r.state = State::Aborted;
        r.ts = iso(now_ms());
        r.note = Some(why.to_string());
        let _ = j.append(&r);
    };
    rec.state = State::Pending;
    rec.ts = iso(now_ms());
    // 5. journal (fsynced) BEFORE the swap
    if let Err(e) = j.append(&rec) {
        let _ = fs::remove_file(&rec.tmp);
        return Ok(Swap::Failed(format!("journal write failed: {e:#}")));
    }
    if let Some(reason) = guard() {
        abort(j, rec, &reason);
        return Ok(Swap::Skipped(reason));
    }
    if let Some(b) = before {
        if let Err(why) = b() {
            abort(j, rec, &why);
            return Ok(Swap::Failed(why));
        }
    }
    if crash == Some(CrashPoint::BeforeRename) {
        return Err(Crash);
    }
    // 6. atomic swap, then make the directory entry durable
    if let Err(e) = plat::replace_file(&rec.tmp, &rec.target) {
        let why = plat::explain_replace_error(&e);
        let snapshot = rec.clone();
        abort(j, rec, &why);
        restore_keeper_mode(&snapshot);
        return Ok(Swap::Failed(why));
    }
    if let Some(dir) = rec.target.parent() {
        let _ = fsync_dir(dir);
    }
    if crash == Some(CrashPoint::AfterRename) {
        return Err(Crash);
    }
    // 7. committed record
    rec.state = State::Committed;
    rec.ts = iso(now_ms());
    if let Err(e) = j.append(&rec) {
        return Ok(Swap::Failed(format!(
            "swapped, but the committed record was not written ({e:#}); the next mutating command reconciles it"
        )));
    }
    Ok(Swap::Committed)
}

/// Reconcile pending records left by a crash. Returns one line per record handled.
pub fn recover(dir: &Path) -> Vec<String> {
    let mut msgs = Vec::new();
    for (run, recs) in journal::read_all(dir) {
        for r in journal::latest(&recs).into_iter().filter(|r| r.state == State::Pending) {
            let swapped = match plat::lstat(&r.target) {
                Ok(m) => {
                    let ino_ok = match r.new_ino {
                        Some(n) => m.ino == n,
                        None => m.ino != r.orig_ino,
                    };
                    ino_ok && hash_file(&r.target).map(|h| h == r.hash).unwrap_or(false)
                }
                Err(_) => {
                    msgs.push(format!("WARNING run {run}: target {} is missing", r.target.display()));
                    false
                }
            };
            let mut removed = false;
            if is_tmp_path(&r.tmp) && fs::symlink_metadata(&r.tmp).map(|m| m.is_file()).unwrap_or(false) {
                removed = fs::remove_file(&r.tmp).is_ok();
            }
            if !swapped {
                restore_keeper_mode(&r);
            }
            let mut done = r.clone();
            done.state = if swapped { State::Committed } else { State::Aborted };
            done.ts = iso(now_ms());
            done.note = Some(format!(
                "recovered after interruption: {}{}",
                if swapped { "swap had completed" } else { "swap had not happened" },
                if removed { ", leftover temp file removed" } else { "" }
            ));
            if r.kind == Kind::Undo && !swapped {
                done.note = done.note.map(|n| format!("{n} (undo not applied)"));
            }
            match Journal::open(dir, &run).append(&done) {
                Ok(()) => msgs.push(format!(
                    "recovered run {run}: {} -> {:?}{}",
                    r.target.display(),
                    done.state,
                    if removed { " (temp file removed)" } else { "" }
                )),
                Err(e) => msgs.push(format!("could not record recovery for {}: {e:#}", r.target.display())),
            }
        }
    }
    msgs
}
