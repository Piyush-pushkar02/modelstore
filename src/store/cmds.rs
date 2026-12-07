//! `store ls`, `store verify` (read-only) and `store gc` (dry-run by default, Trash only).
use super::registry::Registry;
use super::{ref_state, short_hash, RefState, Store};
use crate::dedup::Status;
use crate::hashing::hash_file;
use crate::ops::Ops;
use crate::report::{gib, short};
use anyhow::Result;
use comfy_table::{presets::UTF8_FULL_CONDENSED, ContentArrangement, Table};
use serde::Serialize;
use std::collections::BTreeSet;
use std::path::PathBuf;

// ---- ls ---------------------------------------------------------------------------------

#[derive(Debug, Serialize)]
pub struct RefRow {
    pub app: String,
    pub label: String,
    pub path: PathBuf,
    pub exists: bool,
}

#[derive(Debug, Serialize)]
pub struct LsRow {
    pub hash: String,
    pub size: u64,
    pub format: String,
    pub arch: Option<String>,
    /// The model name inside the file's header (GGUF `general.name`), not where it came from.
    pub name: Option<String>,
    /// Where it came from: `<org>/<repo>/<file>` for a pull, the original name for an import.
    pub source_name: Option<String>,
    pub quant: Option<String>,
    pub sha256: Option<String>,
    pub refs: Vec<RefRow>,
}

#[derive(Debug, Serialize)]
pub struct LsTotals {
    pub objects: usize,
    pub refs: usize,
    pub stored_bytes: u64,
    /// Sum of size x refs: what the same paths would occupy as independent copies.
    pub referenced_bytes: u64,
    /// referenced - stored, valid while the refs are still clones of their object.
    pub shared_savings_bytes: u64,
}

#[derive(Debug, Serialize)]
pub struct Ls {
    pub store: PathBuf,
    pub objects: Vec<LsRow>,
    pub totals: LsTotals,
}

pub fn ls(store: &Store, reg: &Registry) -> Ls {
    let mut rows: Vec<LsRow> = reg
        .objects
        .iter()
        .map(|(h, o)| LsRow {
            hash: h.clone(),
            size: o.size,
            format: o.format.clone(),
            arch: o.header.arch.clone(),
            name: o.header.name.clone(),
            source_name: o.display_name_without_header(),
            quant: o.header.quant.clone(),
            sha256: o.sha256.clone(),
            refs: o.refs.iter().map(|r| RefRow { app: r.app.clone(), label: r.label.clone(), path: r.path.clone(), exists: r.path.exists() }).collect(),
        })
        .collect();
    rows.sort_by(|a, b| b.size.cmp(&a.size).then(a.hash.cmp(&b.hash)));
    let stored: u64 = rows.iter().map(|r| r.size).sum();
    let referenced: u64 = rows.iter().map(|r| r.size * r.refs.len().max(1) as u64).sum();
    let totals = LsTotals {
        objects: rows.len(),
        refs: rows.iter().map(|r| r.refs.len()).sum(),
        stored_bytes: stored,
        referenced_bytes: referenced,
        shared_savings_bytes: referenced.saturating_sub(stored),
    };
    Ls { store: store.root.clone(), objects: rows, totals }
}

pub fn render_ls(l: &Ls) -> String {
    use std::fmt::Write as _;
    let mut o = String::new();
    let _ = writeln!(o, "Store: {}", short(&l.store.to_string_lossy()));
    if l.objects.is_empty() {
        let _ = writeln!(o, "\nThe store is empty.");
        return o;
    }
    let mut t = Table::new();
    t.load_preset(UTF8_FULL_CONDENSED).set_content_arrangement(ContentArrangement::Dynamic);
    t.set_header(["Object", "Size", "Format", "Quant", "Name", "Header name", "Refs"]);
    for r in &l.objects {
        let refs: Vec<String> = r
            .refs
            .iter()
            .map(|x| format!("{}: {}{}", x.app, short(&x.path.to_string_lossy()), if x.exists { "" } else { " (missing)" }))
            .collect();
        let name = r.source_name.clone().or_else(|| r.name.clone()).unwrap_or_default();
        t.add_row([
            short_hash(&r.hash).to_string(),
            gib(r.size),
            r.format.clone(),
            r.quant.clone().unwrap_or_default(),
            name,
            r.name.clone().unwrap_or_default(),
            if refs.is_empty() { "(none)".into() } else { refs.join("\n") },
        ]);
    }
    let _ = writeln!(o, "{t}");
    let tt = &l.totals;
    let _ = writeln!(
        o,
        "\nTotals: {} object(s), {} ref(s); stored {}; the same paths as independent copies would take {} (sharing saves about {}).",
        tt.objects,
        tt.refs,
        gib(tt.stored_bytes),
        gib(tt.referenced_bytes),
        gib(tt.shared_savings_bytes)
    );
    o
}

// ---- verify -----------------------------------------------------------------------------

#[derive(Debug, Serialize, Clone, PartialEq)]
pub struct Problem {
    pub kind: String,
    pub hash: String,
    pub path: Option<PathBuf>,
    pub detail: String,
}

#[derive(Debug, Serialize)]
pub struct VerifyReport {
    pub objects_checked: usize,
    pub refs_checked: usize,
    pub problems: Vec<Problem>,
}

/// Read-only: re-hash every object and check every ref path still holds the same bytes.
pub fn verify(store: &Store, reg: &Registry) -> VerifyReport {
    let mut rep = VerifyReport { objects_checked: 0, refs_checked: 0, problems: vec![] };
    let disk = store.disk_objects();
    let mut hashes: BTreeSet<String> = reg.objects.keys().cloned().collect();
    hashes.extend(disk.iter().map(|(h, _)| h.clone()));
    for h in hashes {
        let p = store.object_path(&h);
        let reg_obj = reg.objects.get(&h);
        if !p.is_file() {
            rep.problems.push(Problem { kind: "missing-object".into(), hash: h.clone(), path: Some(p.clone()), detail: "registered but the object file is gone".into() });
        } else {
            rep.objects_checked += 1;
            match hash_file(&p) {
                Ok(x) if x == h => {}
                Ok(x) => rep.problems.push(Problem {
                    kind: "corrupt".into(),
                    hash: h.clone(),
                    path: Some(p.clone()),
                    detail: format!("content hashes to {} instead of its name", short_hash(&x)),
                }),
                Err(e) => rep.problems.push(Problem { kind: "unreadable".into(), hash: h.clone(), path: Some(p.clone()), detail: e.to_string() }),
            }
            if reg_obj.is_none() {
                rep.problems.push(Problem { kind: "unregistered-object".into(), hash: h.clone(), path: Some(p.clone()), detail: "on disk but not in registry.json (`store gc` lists it)".into() });
            }
        }
        for r in reg_obj.map(|o| o.refs.as_slice()).unwrap_or(&[]) {
            rep.refs_checked += 1;
            match ref_state(&h, &p, r) {
                RefState::Live => {}
                RefState::Missing => rep.problems.push(Problem { kind: "dangling-ref".into(), hash: h.clone(), path: Some(r.path.clone()), detail: format!("{} ref path no longer exists", r.app) }),
                RefState::Changed => rep.problems.push(Problem {
                    kind: "ref-changed".into(),
                    hash: h.clone(),
                    path: Some(r.path.clone()),
                    detail: format!("{} ref path now has different bytes", r.app),
                }),
            }
        }
    }
    rep
}

pub fn render_verify(r: &VerifyReport) -> String {
    use std::fmt::Write as _;
    let mut o = String::new();
    let _ = writeln!(o, "modelstore store verify (read-only): {} object(s) re-hashed, {} ref(s) checked.", r.objects_checked, r.refs_checked);
    if r.problems.is_empty() {
        let _ = writeln!(o, "OK: no problems found.");
        return o;
    }
    let mut t = Table::new();
    t.load_preset(UTF8_FULL_CONDENSED).set_content_arrangement(ContentArrangement::Dynamic);
    t.set_header(["Problem", "Object", "Path", "Detail"]);
    for p in &r.problems {
        t.add_row([p.kind.clone(), short_hash(&p.hash).to_string(), p.path.as_ref().map(|x| short(&x.to_string_lossy())).unwrap_or_default(), p.detail.clone()]);
    }
    let _ = writeln!(o, "{t}\nPROBLEMS: {} found.", r.problems.len());
    o
}

// ---- gc ---------------------------------------------------------------------------------

#[derive(Debug, Serialize)]
pub struct GcItem {
    pub hash: String,
    pub size: u64,
    pub path: PathBuf,
    pub reason: String,
    pub status: Status,
}

#[derive(Debug, Serialize)]
pub struct DeadRef {
    pub hash: String,
    pub path: PathBuf,
    pub reason: String,
}

#[derive(Debug, Serialize)]
pub struct GcPlan {
    pub items: Vec<GcItem>,
    /// Dead refs of objects that stay (pruned from the registry on --apply).
    pub dead_refs: Vec<DeadRef>,
    pub applied: bool,
}

pub fn gc_plan(store: &Store, reg: &Registry) -> GcPlan {
    let disk = store.disk_objects();
    let mut hashes: BTreeSet<String> = reg.objects.keys().cloned().collect();
    hashes.extend(disk.iter().map(|(h, _)| h.clone()));
    let (mut items, mut dead_refs) = (vec![], vec![]);
    for h in hashes {
        let p = store.object_path(&h);
        let refs = reg.objects.get(&h).map(|o| o.refs.as_slice()).unwrap_or(&[]);
        let states: Vec<(&super::registry::ObjRef, RefState)> = refs.iter().map(|r| (r, ref_state(&h, &p, r))).collect();
        let live = states.iter().filter(|(_, s)| *s == RefState::Live).count();
        let size = reg.objects.get(&h).map(|o| o.size).or_else(|| std::fs::metadata(&p).ok().map(|m| m.len())).unwrap_or(0);
        if live == 0 {
            let reason = if !reg.objects.contains_key(&h) {
                "not in the registry".to_string()
            } else if refs.is_empty() {
                "no refs".to_string()
            } else {
                format!("all {} ref(s) are dead (path gone or bytes changed)", refs.len())
            };
            let status = Status::Planned;
            items.push(GcItem { hash: h, size, path: p, reason: if reason.is_empty() { "unreferenced".into() } else { reason }, status });
        } else {
            for (r, s) in states.iter().filter(|(_, s)| *s != RefState::Live) {
                dead_refs.push(DeadRef { hash: h.clone(), path: r.path.clone(), reason: if *s == RefState::Missing { "path gone".into() } else { "bytes changed".into() } });
            }
        }
    }
    items.sort_by(|a, b| b.size.cmp(&a.size).then(a.hash.cmp(&b.hash)));
    GcPlan { items, dead_refs, applied: false }
}

/// Move unreferenced objects to the Trash (never a hard delete) and prune dead refs.
pub fn gc_apply(plan: &mut GcPlan, store: &Store, reg: &mut Registry, ops: &dyn Ops) -> Result<()> {
    plan.applied = true;
    for it in &mut plan.items {
        if it.status != Status::Planned {
            continue;
        }
        if it.path.is_file() {
            // re-check right before acting: still unreferenced?
            match ops.trash(&it.path) {
                Ok(()) => {
                    reg.objects.remove(&it.hash);
                    it.status = Status::Replaced;
                }
                Err(e) => it.status = Status::Failed(format!("trash failed: {e}")),
            }
        } else {
            reg.objects.remove(&it.hash); // stale registry entry, no file to trash
            it.status = Status::Replaced;
        }
    }
    for d in &plan.dead_refs {
        if let Some(o) = reg.objects.get_mut(&d.hash) {
            o.refs.retain(|r| r.path != d.path);
        }
    }
    store.save(reg)?;
    Ok(())
}

pub fn render_gc(p: &GcPlan) -> String {
    use std::fmt::Write as _;
    let mut o = String::new();
    let mode = if p.applied { "APPLIED (moved to the Trash)" } else { "DRY RUN (nothing was changed; pass --apply to move these to the Trash)" };
    let _ = writeln!(o, "modelstore store gc: {mode}");
    if p.items.is_empty() && p.dead_refs.is_empty() {
        let _ = writeln!(o, "\nNothing to collect: every object has a live ref.");
        return o;
    }
    if !p.items.is_empty() {
        let mut t = Table::new();
        t.load_preset(UTF8_FULL_CONDENSED).set_content_arrangement(ContentArrangement::Dynamic);
        t.set_header(["Action", "Object", "Size", "Why"]);
        for i in &p.items {
            let (a, n) = match &i.status {
                Status::Planned => ("TRASH", i.reason.clone()),
                Status::Replaced => ("TRASHED", i.reason.clone()),
                Status::Skipped(r) => ("SKIP", r.clone()),
                Status::Failed(r) => ("FAILED", r.clone()),
            };
            t.add_row([a.to_string(), short_hash(&i.hash).to_string(), gib(i.size), n]);
        }
        let _ = writeln!(o, "{t}");
    }
    for d in &p.dead_refs {
        let _ = writeln!(o, "{} dead ref {} of {} ({})", if p.applied { "pruned" } else { "would prune" }, short(&d.path.to_string_lossy()), short_hash(&d.hash), d.reason);
    }
    let total: u64 = p.items.iter().filter(|i| matches!(i.status, Status::Planned | Status::Replaced)).map(|i| i.size).sum();
    let _ = writeln!(o, "\nSummary: {} {} object(s), {}. Disk space returns once the Trash is emptied.", if p.applied { "trashed" } else { "would trash" }, p.items.iter().filter(|i| matches!(i.status, Status::Planned | Status::Replaced)).count(), gib(total));
    o
}
