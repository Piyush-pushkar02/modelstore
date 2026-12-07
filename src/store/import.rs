//! `store import`: for every model file, (1) clone it into the store (temp + journaled atomic
//! rename), (2) replace the original path with a clone of the store object through the Phase 2
//! transaction, (3) record a ref. Apps keep working: their paths still exist with identical bytes.
use super::registry::{Header, ObjRef, Object, Registry};
use super::{fileref_of, now_iso, short_hash, Store};
use crate::dedup::{apply_one, fref, plan_target, restat, ApplyOptions, FileRef, Linked, Method, Status};
use crate::hashing::hash_file;
use crate::inventory::{Inventory, PhysFile};
use crate::journal::{self, base_record, tmp_name, Env, Journal, Kind};
use crate::method::Policy;
use crate::ops::{protect, Ops};
use crate::report::{gib, short};
use crate::txn::{swap, CrashPoint, Swap};
use anyhow::Result;
use comfy_table::{presets::UTF8_FULL_CONDENSED, ContentArrangement, Table};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::PathBuf;

#[derive(Debug, Clone, Serialize)]
pub struct Item {
    pub path: PathBuf,
    pub hash: String,
    pub size: u64,
    pub format: String,
    pub app: String,
    pub label: String,
    pub header: Header,
    /// The object does not exist yet (the first file of its hash creates it).
    pub new_object: bool,
    pub status: Status,
    pub file: FileRef,
}

#[derive(Debug, Serialize)]
pub struct ImportPlan {
    pub store: PathBuf,
    pub items: Vec<Item>,
    pub applied: bool,
    pub run_id: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct Summary {
    pub imported: usize,
    pub new_objects: usize,
    pub skipped: usize,
    pub failed: usize,
    pub cross_device: usize,
    pub reclaimed_bytes: u64,
}

impl ImportPlan {
    pub fn summary(&self) -> Summary {
        let mut s = Summary { imported: 0, new_objects: 0, skipped: 0, failed: 0, cross_device: 0, reclaimed_bytes: 0 };
        let mut per_hash: BTreeMap<&str, (usize, bool, u64)> = BTreeMap::new();
        for it in &self.items {
            match &it.status {
                Status::Planned | Status::Replaced => {
                    s.imported += 1;
                    let e = per_hash.entry(&it.hash).or_insert((0, false, it.size));
                    e.0 += 1;
                    e.1 |= it.new_object;
                    if it.new_object {
                        s.new_objects += 1;
                    }
                }
                Status::Skipped(r) => {
                    s.skipped += 1;
                    if r.contains("different filesystem") {
                        s.cross_device += 1;
                    }
                }
                Status::Failed(_) => s.failed += 1,
            }
        }
        // n copies collapse onto one physical file; if the object already existed, all n are reclaimed
        s.reclaimed_bytes = per_hash.values().map(|(n, new, size)| (if *new { n - 1 } else { *n }) as u64 * size).sum();
        s
    }
}

fn label_of(f: &PhysFile) -> (String, String) {
    let fname = f.canonical.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    match f.refs.first() {
        Some(r) => {
            let label = if r.app == "hf" {
                format!("{}/{}", r.model, r.tag)
            } else if r.model.is_empty() {
                r.tag.clone()
            } else {
                format!("{}:{}", r.model, r.tag)
            };
            (r.app.clone(), label)
        }
        None => (f.app_hint.clone().unwrap_or_else(|| "unknown".into()), fname),
    }
}

pub fn plan(inv: &Inventory, store: &Store, reg: &Registry, ops: &dyn Ops) -> ImportPlan {
    let store_dev = store.device(ops);
    let objects_probe = super::nearest_existing(&store.objects_dir());
    let cap = ops.capability(&objects_probe);
    let clones_ok = cap.clone;
    let no_clone_reason = format!(
        "this volume cannot clone{}; store import needs clones; use `dedup` instead",
        if cap.fs.is_empty() { String::new() } else { format!(" ({})", cap.fs) }
    );
    let mut seen: HashSet<String> = HashSet::new();
    let mut items = Vec::new();
    for f in inv.files.iter().filter(|f| !f.is_dir) {
        let Some(hash) = f.hash.clone() else { continue };
        let file = fref(f);
        let (app, label) = label_of(f);
        let obj = store.object_path(&hash);
        let exists = obj.is_file() && reg.objects.contains_key(&hash);
        let decide = || -> Result<(), String> {
            if store.contains(&f.canonical) {
                return Err("inside the store itself".into());
            }
            if let Some(o) = reg.objects.get(&hash) {
                if o.refs.iter().any(|r| r.path == f.canonical) && exists {
                    return Err("already in the store (a ref for this path exists)".into());
                }
            }
            if ops.device_id(&f.canonical, f.dev) != store_dev {
                return Err(format!(
                    "on a different filesystem than the store {}: clones cannot cross filesystems and modelstore never byte-copies; use a store on this volume (`--store <dir>`)",
                    short(&store.root.to_string_lossy())
                ));
            }
            if !clones_ok {
                return Err(no_clone_reason.clone());
            }
            let dummy = FileRef { path: obj.clone(), dev: store_dev, ino: 0, size: f.size, mtime_ns: 0 };
            plan_target(&file, &dummy, store_dev, &Linked::empty(), ops, &Policy::clone_only()).map(|_: Method| ())
        };
        let status = match decide() {
            Ok(()) => Status::Planned,
            Err(why) => Status::Skipped(why),
        };
        let new_object = status == Status::Planned && !exists && seen.insert(hash.clone());
        if status == Status::Planned && exists {
            seen.insert(hash.clone());
        }
        items.push(Item {
            path: f.canonical.clone(),
            hash,
            size: f.size,
            format: f.format.clone(),
            app,
            label,
            header: Header { arch: f.info.architecture.clone(), name: f.info.name.clone(), quant: f.info.quant.clone() },
            new_object,
            status,
            file,
        });
    }
    items.sort_by(|a, b| b.size.cmp(&a.size).then(a.path.cmp(&b.path)));
    ImportPlan { store: store.root.clone(), items, applied: false, run_id: None }
}

pub struct ImportOptions {
    pub trust_cache: bool,
    pub crash: Option<CrashPoint>,
}

/// Create the object by cloning `src` into the store: temp file next to the final path, then the
/// journaled atomic rename. The object path must not exist (the guard re-checks right before).
fn create_object(run: &str, j: &mut Journal, store: &Store, ops: &dyn Ops, it: &Item, opts: &ImportOptions) -> Result<(), Status> {
    let obj = store.object_path(&it.hash);
    if let Some(dir) = obj.parent() {
        fs::create_dir_all(dir).map_err(|e| Status::Failed(format!("cannot create {}: {e}", dir.display())))?;
    }
    let tmp = tmp_name(&obj, run);
    if let Err(e) = ops.clone_file(&it.file.path, &tmp) {
        let _ = fs::remove_file(&tmp);
        return Err(Status::Skipped(format!("cannot clone into the store ({e}); never falling back to a byte copy")));
    }
    let fail = |s: String| {
        let _ = fs::remove_file(&tmp);
        Err(Status::Failed(s))
    };
    if let Err(e) = protect(&tmp, 0o444) {
        return fail(format!("chmod 0444 failed: {e}"));
    }
    match hash_file(&tmp) {
        Ok(h) if h == it.hash => {}
        _ => return fail("store object failed verification right after cloning; nothing was changed".into()),
    }
    let new_ino = fileref_of(&tmp).map(|f| f.ino).unwrap_or(0);
    let mut rec = base_record(run, Kind::Import, &obj, &it.file.path, &it.hash, it.size);
    rec.dev = it.file.dev;
    rec.method = "clone".into();
    rec.new_ino = Some(new_ino);
    rec.keeper_ino = Some(it.file.ino);
    rec.tmp = tmp;
    rec.note = Some("store object created".into());
    let src = it.file.clone();
    let guard = || {
        if obj.exists() {
            return Some("store object appeared concurrently".to_string());
        }
        restat(&src).err().map(|e| format!("source {e} (during apply)"))
    };
    match swap(j, rec, &guard, opts.crash) {
        Ok(Swap::Committed) => Ok(()),
        Ok(Swap::Skipped(s)) => Err(Status::Skipped(s)),
        Ok(Swap::Failed(s)) => Err(Status::Failed(s)),
        Err(c) => Err(Status::Failed(c.to_string())),
    }
}

pub fn apply(plan: &mut ImportPlan, store: &Store, reg: &mut Registry, env: &Env, ops: &dyn Ops, opts: &ImportOptions) -> Result<String> {
    store.ensure_dirs()?;
    let run = journal::new_run_id();
    let mut j = Journal::open(&env.journal_dir, &run);
    plan.run_id = Some(run.clone());
    plan.applied = true;
    let mut objects: HashMap<String, FileRef> = HashMap::new();
    for it in &mut plan.items {
        if it.status != Status::Planned {
            continue;
        }
        if let Err(e) = restat(&it.file) {
            it.status = Status::Skipped(format!("source {e}"));
            continue;
        }
        if !opts.trust_cache {
            match hash_file(&it.file.path) {
                Ok(h) if h == it.hash => {}
                Ok(_) => {
                    it.status = Status::Skipped("changed since scan (hash differs)".into());
                    continue;
                }
                Err(e) => {
                    it.status = Status::Skipped(format!("cannot hash source: {e}"));
                    continue;
                }
            }
        }
        let obj = store.object_path(&it.hash);
        if !objects.contains_key(&it.hash) {
            if obj.is_file() {
                match hash_file(&obj) {
                    Ok(h) if h == it.hash => {}
                    _ => {
                        it.status = Status::Failed(format!("store object {} is corrupt; run `modelstore store verify`", short_hash(&it.hash)));
                        continue;
                    }
                }
            } else if let Err(st) = create_object(&run, &mut j, store, ops, it, opts) {
                it.status = st;
                continue;
            }
            let Ok(k) = fileref_of(&obj) else {
                it.status = Status::Failed("store object vanished".into());
                continue;
            };
            objects.insert(it.hash.clone(), k);
        }
        if !reg.objects.contains_key(&it.hash) {
            reg.objects.insert(it.hash.clone(), Object { size: it.size, format: it.format.clone(), header: it.header.clone(), sha256: None, refs: vec![], source_name: Some(it.label.clone()) });
            store.save(reg)?;
        } else if let Some(o) = reg.objects.get_mut(&it.hash).filter(|o| o.source_name.is_none()) {
            o.source_name = Some(it.label.clone());
            store.save(reg)?;
        }
        let keeper = objects[&it.hash].clone();
        // the swap itself is the Phase 2 transaction (journaled, atomic, guarded)
        let o = ApplyOptions { trust_cache: true, crash: opts.crash };
        let mut keeper_ok = crate::dedup::KeeperMemo::default();
        match apply_one(&run, &mut j, ops, &o, false, &it.hash, &keeper, &mut keeper_ok, &it.file, Method::Clone) {
            Ok((st, _)) => it.status = st,
            Err(c) => return Err(anyhow::anyhow!(c)),
        }
        if it.status == Status::Replaced {
            reg.add_ref(&it.hash, ObjRef { path: it.path.clone(), app: it.app.clone(), label: it.label.clone(), linked_at: now_iso() });
            store.save(reg)?;
        }
    }
    Ok(run)
}

pub fn render_human(p: &ImportPlan) -> String {
    use std::fmt::Write as _;
    let mut o = String::new();
    let mode = if p.applied { "APPLIED" } else { "DRY RUN (nothing was changed; pass --apply to perform it)" };
    let _ = writeln!(o, "modelstore store import: {mode}\nStore: {}", short(&p.store.to_string_lossy()));
    if p.items.is_empty() {
        let _ = writeln!(o, "\nNo model files found.");
        return o;
    }
    let mut t = Table::new();
    t.load_preset(UTF8_FULL_CONDENSED).set_content_arrangement(ContentArrangement::Dynamic);
    t.set_header(["Action", "File", "App", "Size", "Object", "Notes"]);
    for i in &p.items {
        let (a, n) = match &i.status {
            Status::Planned => (if i.new_object { "IMPORT (new object)" } else { "IMPORT (existing object)" }, String::new()),
            Status::Replaced => (if i.new_object { "IMPORTED (new object)" } else { "IMPORTED (existing object)" }, String::new()),
            Status::Skipped(r) => ("SKIP", r.clone()),
            Status::Failed(r) => ("FAILED", r.clone()),
        };
        t.add_row([a.to_string(), short(&i.path.to_string_lossy()), i.app.clone(), gib(i.size), short_hash(&i.hash).to_string(), n]);
    }
    let _ = writeln!(o, "{t}");
    // The reason for every file that was not imported, as plain lines (a narrow or non-tty
    // terminal can squeeze the table's Notes column away).
    let mut any = false;
    for i in &p.items {
        if let Status::Skipped(r) | Status::Failed(r) = &i.status {
            if !any {
                let _ = writeln!(o, "\nNot imported:");
                any = true;
            }
            let _ = writeln!(o, "  {}: {r}", short(&i.path.to_string_lossy()));
        }
    }
    let s = p.summary();
    let _ = writeln!(
        o,
        "\nSummary: {} {} file(s) into {} new object(s); skipped {}; failed {}; {} {}",
        if p.applied { "imported" } else { "would import" },
        s.imported,
        s.new_objects,
        s.skipped,
        s.failed,
        if p.applied { "reclaimed" } else { "reclaimable" },
        gib(s.reclaimed_bytes)
    );
    if s.cross_device > 0 {
        let _ = writeln!(o, "REFUSED: {} file(s) are on another filesystem than the store (see notes above).", s.cross_device);
    }
    let _ = writeln!(o, "Run id: {}", p.run_id.as_deref().unwrap_or("(none: dry run)"));
    o
}
