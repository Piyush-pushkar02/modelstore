//! `journal list` / `journal show`.
use crate::journal::{self, Env, Kind, Record, State};
use crate::report::{gib, short};
use anyhow::{bail, Result};
use comfy_table::{presets::UTF8_FULL_CONDENSED, ContentArrangement, Table};
use serde::Serialize;
use std::collections::HashSet;

#[derive(Debug, Serialize)]
pub struct RunSummary {
    pub run: String,
    pub kind: Kind,
    pub started: String,
    pub committed: usize,
    pub aborted: usize,
    pub pending: usize,
    pub bytes: u64,
    /// Dedup runs only: replacements already undone.
    pub undone: usize,
}

pub fn list(env: &Env) -> Vec<RunSummary> {
    let all = journal::read_all(&env.journal_dir);
    let mut undone: HashSet<(String, std::path::PathBuf)> = HashSet::new();
    for (_, recs) in &all {
        for r in journal::latest(recs) {
            if r.kind == Kind::Undo && r.state == State::Committed {
                if let Some(rr) = r.ref_run {
                    undone.insert((rr, r.target));
                }
            }
        }
    }
    all.iter()
        .map(|(run, recs)| {
            let l = journal::latest(recs);
            let count = |s: State| l.iter().filter(|r| r.state == s).count();
            RunSummary {
                run: run.clone(),
                kind: recs[0].kind,
                started: recs[0].ts.clone(),
                committed: count(State::Committed),
                aborted: count(State::Aborted),
                pending: count(State::Pending),
                bytes: l.iter().filter(|r| r.state == State::Committed).map(|r| r.size).sum(),
                undone: l.iter().filter(|r| undone.contains(&(run.clone(), r.target.clone()))).count(),
            }
        })
        .collect()
}

pub fn show(env: &Env, id: &str) -> Result<(String, Vec<Record>)> {
    let all = journal::read_all(&env.journal_dir);
    let hits: Vec<_> = all.iter().filter(|(r, _)| r == id || r.starts_with(id)).collect();
    match hits.len() {
        0 => bail!("no journal run matches '{id}'"),
        1 => Ok((hits[0].0.clone(), journal::latest(&hits[0].1))),
        _ => bail!("'{id}' matches several runs; give more of the id"),
    }
}

pub fn render_list(rows: &[RunSummary]) -> String {
    if rows.is_empty() {
        return "No journal runs yet.\n".into();
    }
    let mut t = Table::new();
    t.load_preset(UTF8_FULL_CONDENSED).set_content_arrangement(ContentArrangement::Dynamic);
    t.set_header(["Run", "Kind", "Started (UTC)", "Committed", "Aborted", "Pending", "Bytes", "Undone"]);
    for r in rows {
        t.add_row([
            r.run.clone(),
            format!("{:?}", r.kind).to_lowercase(),
            r.started.clone(),
            r.committed.to_string(),
            r.aborted.to_string(),
            r.pending.to_string(),
            gib(r.bytes),
            r.undone.to_string(),
        ]);
    }
    format!("{t}\n")
}

pub fn render_show(run: &str, recs: &[Record]) -> String {
    let mut t = Table::new();
    t.load_preset(UTF8_FULL_CONDENSED).set_content_arrangement(ContentArrangement::Dynamic);
    t.set_header(["State", "Method", "Target", "Keeper", "Size", "Hash", "Orig inode", "Orig mtime", "Orig mode"]);
    for r in recs {
        t.add_row([
            format!("{:?}", r.state).to_lowercase(),
            r.method.clone(),
            short(&r.target.to_string_lossy()),
            short(&r.keeper.to_string_lossy()),
            gib(r.size),
            r.hash.chars().take(12).collect::<String>(),
            r.orig_ino.to_string(),
            crate::report::date(r.orig_mtime_ns),
            format!("{:o}", r.orig_mode),
        ]);
    }
    format!("Run {run} ({} record(s), latest state per file)\n{t}\n", recs.len())
}
