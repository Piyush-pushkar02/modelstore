//! `clean --partial`: list (and, with --apply, move to the OS Trash) partial downloads.
//! Never a hard delete. Plugins already know what is partial; this only acts on their findings.
use crate::dedup::Status;
use crate::ops::Ops;
use crate::report::{gib, short};
use crate::sources::Partial;
use comfy_table::{presets::UTF8_FULL_CONDENSED, ContentArrangement, Table};
use serde::Serialize;
use std::fs;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};
use walkdir::WalkDir;

#[derive(Debug, Clone, Serialize)]
pub struct CleanItem {
    pub app: String,
    pub model: String,
    pub path: PathBuf,
    /// "incomplete file" or "snapshot dir"
    pub kind: String,
    pub allocated_bytes: u64,
    pub apparent_bytes: u64,
    pub status: Status,
}

#[derive(Debug, Serialize)]
pub struct CleanPlan {
    pub items: Vec<CleanItem>,
    pub min_age_secs: u64,
    pub applied: bool,
}

impl CleanPlan {
    pub fn reclaimable_bytes(&self) -> u64 {
        self.items
            .iter()
            .filter(|i| matches!(i.status, Status::Planned | Status::Replaced))
            .map(|i| i.allocated_bytes)
            .sum()
    }
}

fn allocated(p: &Path) -> u64 {
    WalkDir::new(p)
        .follow_links(false)
        .into_iter()
        .filter_map(Result::ok)
        .filter_map(|e| e.path().symlink_metadata().ok())
        .filter(|m| m.is_file())
        .map(|m| m.blocks() * 512)
        .sum()
}

/// `now_ns`: current time; entries modified within `min_age_secs` are skipped (a download
/// may still be running).
pub fn plan(partials: &[Partial], now_ns: i64, min_age_secs: u64) -> CleanPlan {
    let mut items = Vec::new();
    let too_new = |mtime_ns: i64| now_ns.saturating_sub(mtime_ns) < (min_age_secs as i64).saturating_mul(1_000_000_000);
    for p in partials {
        for f in &p.incomplete_files {
            let status = match fs::symlink_metadata(f) {
                Err(_) => Status::Skipped("already gone".into()),
                Ok(m) if !m.is_file() => Status::Skipped("not a regular file (not touching it)".into()),
                Ok(m) if too_new(m.mtime() * 1_000_000_000 + m.mtime_nsec()) => {
                    Status::Skipped(format!("modified within the last {min_age_secs}s; a download may still be running"))
                }
                Ok(_) => Status::Planned,
            };
            let (a, ap) = fs::symlink_metadata(f).map(|m| (m.blocks() * 512, m.len())).unwrap_or((0, 0));
            items.push(CleanItem {
                app: p.app.clone(),
                model: p.model.clone(),
                path: f.clone(),
                kind: "incomplete file".into(),
                allocated_bytes: a,
                apparent_bytes: ap,
                status,
            });
        }
        for d in &p.useless_snapshots {
            let status = match fs::symlink_metadata(d) {
                Err(_) => Status::Skipped("already gone".into()),
                Ok(m) if !m.is_dir() => Status::Skipped("not a directory (not touching it)".into()),
                Ok(_) if p.mtime_ns.map(too_new).unwrap_or(false) => {
                    Status::Skipped(format!("download modified within the last {min_age_secs}s"))
                }
                Ok(_) => Status::Planned,
            };
            items.push(CleanItem {
                app: p.app.clone(),
                model: p.model.clone(),
                path: d.clone(),
                kind: "snapshot dir".into(),
                allocated_bytes: allocated(d),
                apparent_bytes: 0,
                status,
            });
        }
    }
    CleanPlan { items, min_age_secs, applied: false }
}

pub fn apply(plan: &mut CleanPlan, ops: &dyn Ops) {
    plan.applied = true;
    for it in &mut plan.items {
        if it.status != Status::Planned {
            continue;
        }
        // re-check right before acting: still the same kind of thing, still not a symlink
        let ok = fs::symlink_metadata(&it.path).map(|m| if it.kind == "snapshot dir" { m.is_dir() } else { m.is_file() }).unwrap_or(false);
        if !ok {
            it.status = Status::Skipped("changed since listing".into());
            continue;
        }
        it.status = match ops.trash(&it.path) {
            Ok(()) => Status::Replaced,
            Err(e) => Status::Failed(format!("trash failed: {e}")),
        };
    }
}

pub fn render_human(p: &CleanPlan) -> String {
    use std::fmt::Write as _;
    let mut o = String::new();
    let mode = if p.applied { "APPLIED (moved to the Trash)" } else { "DRY RUN (nothing was changed; pass --apply to move these to the Trash)" };
    let _ = writeln!(o, "modelstore clean --partial: {mode}");
    if p.items.is_empty() {
        let _ = writeln!(o, "\nNo partial downloads found.");
        return o;
    }
    let mut t = Table::new();
    t.load_preset(UTF8_FULL_CONDENSED).set_content_arrangement(ContentArrangement::Dynamic);
    t.set_header(["Action", "App / model", "Kind", "Path", "Allocated", "Apparent", "Notes"]);
    for i in &p.items {
        let (a, n) = match &i.status {
            Status::Planned => ("TRASH", String::new()),
            Status::Replaced => ("TRASHED", String::new()),
            Status::Skipped(r) => ("SKIP", r.clone()),
            Status::Failed(r) => ("FAILED", r.clone()),
        };
        t.add_row([
            a.to_string(),
            format!("{}:{}", i.app, i.model),
            i.kind.clone(),
            short(&i.path.to_string_lossy()),
            gib(i.allocated_bytes),
            if i.apparent_bytes > 0 { gib(i.apparent_bytes) } else { String::new() },
            n,
        ]);
    }
    let _ = writeln!(o, "{t}");
    let _ = writeln!(
        o,
        "\nSummary: {} {} allocated on disk{}.",
        if p.applied { "moved to Trash:" } else { "reclaimable:" },
        gib(p.reclaimable_bytes()),
        if p.applied { "" } else { " (snapshot dirs hold only symlinks and free nothing themselves; the blobs they point to are kept)" }
    );
    o
}
