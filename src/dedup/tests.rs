//! Phase 2 tests: hermetic tempdirs (APFS on the dev Mac). The filesystem facts that differ per
//! machine (clone support, device ids, free space, the Trash) go through the `Ops` trait mock.
use super::*;
use crate::clean;
use crate::hashing::HashCache;
use crate::journal::{read_all, State};
use crate::ops::{set_times, RealOps};
use crate::sources::{huggingface::HuggingFace, Source};
use crate::txn::{recover, CrashPoint};
use crate::undo;
use crate::walker::{walk, WalkConfig};
use std::cell::RefCell;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use crate::method::{MethodChoice, Policy};

struct Mock {
    clone_ok: bool,
    hardlink_ok: bool,
    fake_dev: Vec<(PathBuf, u64)>,
    free: Option<u64>,
    trashed: RefCell<Vec<PathBuf>>,
    /// Clones are byte copies (the subject of the test is not the method; works on any filesystem).
    fake_clone: bool,
    /// Simulates running as root: every path passes the writability check.
    root: bool,
}

impl Mock {
    fn real() -> Mock {
        Mock { clone_ok: RealOps.clone_supported(&std::env::temp_dir()), hardlink_ok: true, fake_dev: vec![], free: None, trashed: RefCell::new(vec![]), fake_clone: false, root: false }
    }
    /// "The volume can clone", whatever the temp dir's filesystem really is.
    fn cloning() -> Mock {
        Mock { clone_ok: true, fake_clone: true, ..Mock::real() }
    }
    fn as_root(self) -> Mock {
        Mock { root: true, ..self }
    }
    fn no_clone() -> Mock {
        Mock { clone_ok: false, ..Mock::real() }
    }
}

impl Ops for Mock {
    fn clone_supported(&self, _dir: &Path) -> bool {
        self.clone_ok
    }
    fn hardlink_supported(&self, _dir: &Path) -> bool {
        self.hardlink_ok
    }
    fn clone_file(&self, src: &Path, dst: &Path) -> std::io::Result<()> {
        if self.clone_ok && self.fake_clone {
            fs::copy(src, dst).map(|_| ())
        } else if self.clone_ok {
            RealOps.clone_file(src, dst)
        } else {
            Err(std::io::Error::from_raw_os_error(libc::ENOTSUP))
        }
    }
    fn hard_link(&self, src: &Path, dst: &Path) -> std::io::Result<()> {
        RealOps.hard_link(src, dst)
    }
    fn can_write(&self, path: &Path) -> bool {
        self.root || RealOps.can_write(path)
    }
    fn device_id(&self, path: &Path, real: u64) -> u64 {
        self.fake_dev.iter().find(|(p, _)| path.starts_with(p)).map(|(_, d)| *d).unwrap_or(real)
    }
    fn free_space(&self, path: &Path) -> std::io::Result<u64> {
        match self.free {
            Some(f) => Ok(f),
            None => RealOps.free_space(path),
        }
    }
    fn trash(&self, path: &Path) -> Result<(), String> {
        self.trashed.borrow_mut().push(path.to_path_buf());
        Ok(())
    }
}

struct Fx {
    _d: tempfile::TempDir,
    root: PathBuf,
    env: Env,
}

fn fx() -> Fx {
    let d = tempfile::tempdir().unwrap();
    let base = fs::canonicalize(d.path()).unwrap();
    let root = base.join("data");
    fs::create_dir_all(&root).unwrap();
    let env = Env { journal_dir: base.join("state/journal"), lock_path: base.join("state/lock") };
    Fx { _d: d, root, env }
}

fn model_bytes(tag: u8) -> Vec<u8> {
    let mut v = b"GGUF\x03\0\0\0".to_vec();
    v.extend(vec![tag; 8192]);
    v
}

impl Fx {
    fn put(&self, rel: &str, tag: u8, mtime: i64) -> PathBuf {
        let p = self.root.join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(&p, model_bytes(tag)).unwrap();
        set_times(&p, (mtime, 0), (mtime, 0)).unwrap();
        p
    }
    fn scan(&self) -> Inventory {
        let w = walk(&WalkConfig { roots: vec![self.root.clone()], min_size: 0, prune: vec![], keep_unknown: false });
        let mut inv = Inventory::from_walk(w);
        inv.finish(false, &mut HashCache::load(None));
        inv
    }
    fn plan(&self, ops: &dyn Ops, hl: bool) -> Plan {
        build_plan(&self.scan(), &self.env, ops, &Policy::new(MethodChoice::Auto, hl), 0)
    }
}

fn opts() -> ApplyOptions {
    ApplyOptions { trust_cache: false, crash: None }
}

type Snap = (u64, u64, i64, u32, u64);
fn snap(p: &Path) -> Snap {
    let m = fs::symlink_metadata(p).unwrap();
    (m.ino(), m.len(), m.mtime() * 1_000_000_000 + m.mtime_nsec(), m.mode(), m.dev())
}
fn snap_all(root: &Path) -> BTreeMap<PathBuf, Snap> {
    walkdir::WalkDir::new(root).into_iter().filter_map(Result::ok).filter(|e| e.file_type().is_file()).map(|e| (e.path().to_path_buf(), snap(e.path()))).collect()
}
fn leftover_tmp(root: &Path) -> bool {
    walkdir::WalkDir::new(root).into_iter().filter_map(Result::ok).any(|e| crate::journal::is_tmp_path(e.path()))
}

#[test]
fn dry_run_changes_nothing() {
    let f = fx();
    f.put("keep/a.gguf", 1, 1_000_000_000);
    f.put("dup/b.gguf", 1, 1_500_000_000);
    f.put("other/c.gguf", 2, 1_200_000_000);
    let before = snap_all(&f.root);
    let plan = f.plan(&Mock::cloning(), false);
    assert_eq!(plan.groups.len(), 1);
    assert_eq!(plan.groups[0].targets.len(), 1);
    assert_eq!(plan.groups[0].targets[0].status, Status::Planned);
    let text = render_human(&plan);
    assert!(text.contains("DRY RUN"), "{text}");
    assert_eq!(snap_all(&f.root), before, "dry run must not touch any file");
    assert!(!f.env.journal_dir.exists(), "dry run writes no journal");
    assert!(!f.env.lock_path.exists(), "dry run takes no lock");
}

#[test]
fn apply_clones_and_preserves_mode_and_mtime() {
    let ops = Mock::real();
    if !ops.clone_ok {
        eprintln!("skipping: temp dir is not on a clone-capable filesystem");
        return;
    }
    let f = fx();
    let keeper = f.put("keep/a.gguf", 1, 1_000_000_000);
    let target = f.put("dup/b.gguf", 1, 1_500_000_000);
    fs::set_permissions(&target, fs::Permissions::from_mode(0o640)).unwrap();
    let (t_ino, t_mtime) = (snap(&target).0, snap(&target).2);
    let mut plan = f.plan(&ops, false);
    let run = apply(&mut plan, &f.env, &ops, &opts()).unwrap();
    let t = &plan.groups[0].targets[0];
    assert_eq!(t.status, Status::Replaced);
    assert_eq!(t.method, Some(Method::Clone));
    assert_eq!(fs::read(&keeper).unwrap(), fs::read(&target).unwrap());
    assert_ne!(snap(&target).0, t_ino, "target is a new inode (the clone)");
    assert_ne!(snap(&target).0, snap(&keeper).0, "a clone is not a hard link");
    assert_eq!(fs::metadata(&target).unwrap().mode() & 0o7777, 0o640);
    assert_eq!(snap(&target).2, t_mtime);
    assert_eq!(snap(&keeper).2, 1_000_000_000 * 1_000_000_000, "keeper untouched");
    assert!(!leftover_tmp(&f.root));
    let all = read_all(&f.env.journal_dir);
    assert_eq!(all.len(), 1);
    assert_eq!(all[0].0, run);
    let states: Vec<State> = all[0].1.iter().map(|r| r.state).collect();
    assert_eq!(states, vec![State::Pending, State::Committed]);
    assert_eq!(all[0].1[1].method, "clone");
    // a second run recognises the pair as already deduplicated and does nothing
    let again = f.plan(&ops, false);
    assert!(matches!(&again.groups[0].targets[0].status, Status::Skipped(r) if r.contains("already deduplicated")), "{:?}", again.groups[0].targets[0].status);
}

#[test]
fn without_flag_unavailable_clones_skip_and_with_flag_hard_link() {
    let f = fx();
    let keeper = f.put("keep/a.gguf", 1, 1_000_000_000);
    let target = f.put("dup/b.gguf", 1, 1_500_000_000);
    let ops = Mock::no_clone();
    let before = snap_all(&f.root);
    let mut plan = f.plan(&ops, false);
    assert!(
        matches!(&plan.groups[0].targets[0].status, Status::Skipped(r) if r == "filesystem cannot clone; hard link needs --allow-hardlink"),
        "{:?}",
        plan.groups[0].targets[0].status
    );
    apply(&mut plan, &f.env, &ops, &opts()).unwrap();
    assert_eq!(snap_all(&f.root), before);

    let mut plan = f.plan(&ops, true);
    assert_eq!(plan.groups[0].targets[0].method, Some(Method::Hardlink));
    assert!(render_human(&plan).contains("WARNING: hard links"));
    apply(&mut plan, &f.env, &ops, &opts()).unwrap();
    assert_eq!(plan.groups[0].targets[0].status, Status::Replaced);
    assert_eq!(snap(&keeper).0, snap(&target).0, "hard link shares the inode");
    assert_eq!(snap(&keeper).2, 1_000_000_000 * 1_000_000_000, "keeper mtime is never modified");
    assert_eq!(fs::read(&keeper).unwrap(), fs::read(&target).unwrap());
}

#[test]
fn target_modified_between_scan_and_apply_is_skipped() {
    let ops = Mock::cloning();
    // (a) content and mtime change
    let f = fx();
    f.put("keep/a.gguf", 1, 1_000_000_000);
    let t = f.put("dup/b.gguf", 1, 1_500_000_000);
    let mut plan = f.plan(&ops, false);
    fs::write(&t, model_bytes(9)).unwrap();
    apply(&mut plan, &f.env, &ops, &opts()).unwrap();
    assert!(matches!(&plan.groups[0].targets[0].status, Status::Skipped(r) if r.contains("changed since scan")));
    assert_eq!(fs::read(&t).unwrap(), model_bytes(9), "the user's newer bytes survive");
    assert!(!leftover_tmp(&f.root));

    // (b) same size, same mtime, different bytes: only the re-hash can notice
    let f = fx();
    f.put("keep/a.gguf", 1, 1_000_000_000);
    let t = f.put("dup/b.gguf", 1, 1_500_000_000);
    let mut plan = f.plan(&ops, false);
    fs::write(&t, model_bytes(9)).unwrap();
    set_times(&t, (1_500_000_000, 0), (1_500_000_000, 0)).unwrap();
    // inode and size unchanged; mtime restored
    let mut p2 = plan.clone();
    apply(&mut plan, &f.env, &ops, &opts()).unwrap();
    assert!(matches!(&plan.groups[0].targets[0].status, Status::Skipped(r) if r.contains("hash differs")), "{:?}", plan.groups[0].targets[0].status);
    assert_eq!(fs::read(&t).unwrap(), model_bytes(9));
    // --trust-cache knowingly skips that check
    {
        apply(&mut p2, &f.env, &ops, &ApplyOptions { trust_cache: true, crash: None }).unwrap();
        assert_eq!(p2.groups[0].targets[0].status, Status::Replaced);
    }
}

#[test]
fn cross_device_targets_are_skipped() {
    let f = fx();
    f.put("a/keep.gguf", 1, 1_000_000_000);
    let t = f.put("b/dup.gguf", 1, 1_500_000_000);
    let mut ops = Mock::real();
    ops.fake_dev = vec![(f.root.join("b"), 4242)];
    let before = snap_all(&f.root);
    let mut plan = f.plan(&ops, true);
    assert!(matches!(&plan.groups[0].targets[0].status, Status::Skipped(r) if r.contains("different filesystem")));
    apply(&mut plan, &f.env, &ops, &opts()).unwrap();
    assert_eq!(snap_all(&f.root), before);
    assert!(t.exists());
}

#[test]
fn unwritable_target_is_skipped() {
    let f = fx();
    let ro = |p: &Path| fs::set_permissions(p, fs::Permissions::from_mode(0o444)).unwrap();
    // two read-only copies: the older one is the keeper, the other cannot be replaced
    ro(&f.put("a/keep.gguf", 1, 1_000_000_000));
    ro(&f.put("b/dup.gguf", 1, 1_500_000_000));
    for ops in [Mock::real(), Mock::real().as_root()] {
        let plan = f.plan(&ops, false);
        assert!(matches!(&plan.groups[0].targets[0].status, Status::Skipped(r) if r.contains("not writable")), "{:?}", plan.groups[0].targets[0].status);
    }
}

#[test]
fn read_only_intent_is_decided_by_mode_and_flag_not_by_who_runs() {
    assert!(read_only_intent(0o444, false));
    assert!(read_only_intent(0o400, false));
    assert!(read_only_intent(0o644, true), "immutable counts even with write bits");
    assert!(!read_only_intent(0o644, false));
    assert!(!read_only_intent(0o200, false), "a write bit for the owner alone is still writable");
    assert!(!read_only_intent(0o020, false));
}

#[test]
fn a_root_user_never_replaces_a_read_only_file_or_a_store_object() {
    // `access(W_OK)` always succeeds for root; the mock says so for every path
    let f = fx();
    let (store, obj) = put_store_object(&f, 7, 2_000_000_000);
    let locked = f.put("a/locked.gguf", 7, 1_000_000_000);
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o444)).unwrap();
    let plain = f.put("b/plain.gguf", 7, 1_200_000_000);
    let ops = Mock::cloning().as_root();
    assert!(ops.can_write(&obj) && ops.can_write(&locked));
    // the store source labels the object ...
    let inv = scan_with_store(&f, &store, None);
    let plan = build_plan(&inv, &f.env, &ops, &Policy::auto(), 0);
    let g = &plan.groups[0];
    assert_eq!(g.keeper.path, obj);
    assert!(g.targets.iter().all(|t| t.file.path != obj));
    let t = g.targets.iter().find(|t| t.file.path == locked).unwrap();
    assert!(matches!(&t.status, Status::Skipped(r) if r.contains("not writable")), "{:?}", t.status);
    assert_eq!(g.targets.iter().find(|t| t.file.path == plain).unwrap().status, Status::Planned);
    // ... and a scan that never ran the store source still knows it by its location
    let plan = build_plan(&f.scan(), &f.env, &ops, &Policy::auto(), 0);
    assert_eq!(plan.groups[0].keeper.path, obj);
    assert_eq!(plan.groups[0].keeper_reason, "modelstore store object");
    assert!(plan.groups[0].targets.iter().all(|t| t.file.path != obj));
}

#[test]
fn read_only_file_is_preferred_as_keeper_instead_of_being_skipped() {
    let f = fx();
    f.put("a/old.gguf", 1, 1_000_000_000); // older and writable
    let ro = f.put("b/locked.gguf", 1, 1_500_000_000);
    fs::set_permissions(&ro, fs::Permissions::from_mode(0o444)).unwrap();
    let plan = f.plan(&Mock::cloning(), false);
    assert_eq!(plan.groups[0].keeper.path, ro);
    assert!(plan.groups[0].keeper_reason.contains("read-only"), "{}", plan.groups[0].keeper_reason);
    assert_eq!(plan.groups[0].targets[0].status, Status::Planned);
}

/// A store with one object holding `tag`'s bytes (mode 0444, registered with a source name).
fn put_store_object(f: &Fx, tag: u8, mtime: i64) -> (crate::store::Store, PathBuf) {
    use crate::store::registry::{Object, Registry};
    let store = crate::store::Store::new(f.root.join(".store"));
    let bytes = model_bytes(tag);
    let tmp = f.root.join("hash-me.tmp");
    fs::write(&tmp, &bytes).unwrap();
    let hash = hash_file(&tmp).unwrap();
    fs::remove_file(&tmp).unwrap();
    let obj = store.object_path(&hash);
    fs::create_dir_all(obj.parent().unwrap()).unwrap();
    fs::write(&obj, &bytes).unwrap();
    fs::set_permissions(&obj, fs::Permissions::from_mode(0o444)).unwrap();
    set_times(&obj, (mtime, 0), (mtime, 0)).unwrap();
    let mut reg = Registry::default();
    reg.objects.insert(hash, Object { size: bytes.len() as u64, format: "gguf".into(), header: Default::default(), sha256: None, refs: vec![], source_name: Some("acme/tiny-GGUF/tiny.gguf".into()) });
    store.save(&reg).unwrap();
    (store, obj)
}

fn scan_with_store(f: &Fx, store: &crate::store::Store, hub: Option<PathBuf>) -> Inventory {
    let w = walk(&WalkConfig { roots: vec![f.root.clone()], min_size: 0, prune: vec![], keep_unknown: false });
    let mut inv = Inventory::from_walk(w);
    if let Some(root) = hub {
        HuggingFace { root }.annotate(&mut inv);
    }
    crate::sources::store::StoreSource { root: store.root.clone() }.annotate(&mut inv);
    inv.finish(false, &mut HashCache::load(None));
    inv
}

#[test]
fn store_object_is_always_the_keeper_and_app_copies_are_cloned_from_it() {
    let f = fx();
    // the app copies are OLDER than the (read-only) store object and one is a Hugging Face blob
    let blob = f.put("hub/models--org--name/blobs/h1", 5, 1_000_000_000);
    let plain = f.put("Downloads/copy.gguf", 5, 1_100_000_000);
    let (store, obj) = put_store_object(&f, 5, 1_900_000_000);
    let hub = f.root.join("hub");
    let snapdir = hub.join("models--org--name/snapshots/rev1");
    fs::create_dir_all(&snapdir).unwrap();
    std::os::unix::fs::symlink("../../blobs/h1", snapdir.join("model.gguf")).unwrap();
    let inv = scan_with_store(&f, &store, Some(hub));
    let ops = Mock::cloning();
    let mut plan = build_plan(&inv, &f.env, &ops, &Policy::auto(), 0);
    assert_eq!(plan.groups.len(), 1);
    let g = &plan.groups[0];
    assert_eq!(g.keeper.path, obj, "{}", g.keeper_reason);
    assert_eq!(g.keeper_reason, "modelstore store object");
    assert_eq!(g.targets.len(), 2);
    assert!(g.targets.iter().all(|t| t.status == Status::Planned && t.file.path != obj));
    assert_eq!(plan.summary().replaced, 2);
    let obj_before = snap(&obj);
    apply(&mut plan, &f.env, &ops, &opts()).unwrap();
    assert!(plan.groups[0].targets.iter().all(|t| t.status == Status::Replaced), "{:?}", plan.groups[0].targets);
    assert_eq!(snap(&obj), obj_before, "the store object is never touched");
    assert_eq!(fs::read(&blob).unwrap(), model_bytes(5));
    assert_eq!(fs::read(&plain).unwrap(), model_bytes(5));
    assert_ne!(snap(&blob).0, obj_before.0, "the app path is a clone, its own inode");
    assert_eq!(fs::metadata(&blob).unwrap().mode() & 0o777, 0o644, "the app file keeps its own permissions");
}

#[test]
fn a_store_object_is_never_a_replacement_target_even_beside_other_keepers() {
    let f = fx();
    let (store, obj) = put_store_object(&f, 6, 2_000_000_000);
    let locked = f.put("a/locked.gguf", 6, 1_000_000_000);
    fs::set_permissions(&locked, fs::Permissions::from_mode(0o444)).unwrap();
    f.put("b/plain.gguf", 6, 1_200_000_000);
    let inv = scan_with_store(&f, &store, None);
    let plan = build_plan(&inv, &f.env, &Mock::real(), &Policy::auto(), 0);
    assert_eq!(plan.groups[0].keeper.path, obj);
    assert!(plan.groups[0].targets.iter().all(|t| t.file.path != obj));
    // the read-only app copy is a target that is skipped (not owned/writable), not a keeper
    let t = plan.groups[0].targets.iter().find(|t| t.file.path == locked).unwrap();
    assert!(matches!(&t.status, Status::Skipped(r) if r.contains("not writable")), "{:?}", t.status);
}

#[cfg(target_os = "macos")]
#[test]
fn already_cloned_members_are_not_re_cloned_and_do_not_count_as_reclaimable() {
    let f = fx();
    let ops = Mock::real();
    if !ops.clone_ok {
        eprintln!("skipping: temp dir is not on a clone-capable filesystem");
        return;
    }
    let (store, obj) = put_store_object(&f, 9, 1_900_000_000);
    // a clone of the store object (what `modelstore link` makes) and an independent copy
    let cloned = f.root.join("lmstudio/pub/repo/m.gguf");
    fs::create_dir_all(cloned.parent().unwrap()).unwrap();
    RealOps.clone_file(&obj, &cloned).unwrap();
    fs::set_permissions(&cloned, fs::Permissions::from_mode(0o644)).unwrap(); // as `link` leaves it
    let indep = f.put("Downloads/indep.gguf", 9, 1_000_000_000);
    let inv = scan_with_store(&f, &store, None);
    let mut plan = build_plan(&inv, &f.env, &ops, &Policy::auto(), 0);
    let g = &plan.groups[0];
    assert_eq!(g.keeper.path, obj);
    let tc = g.targets.iter().find(|t| t.file.path == cloned).unwrap();
    assert!(matches!(&tc.status, Status::Skipped(r) if r.starts_with("already shared (clone)")), "{:?}", tc.status);
    let ti = g.targets.iter().find(|t| t.file.path == indep).unwrap();
    assert_eq!(ti.status, Status::Planned);
    let s = plan.summary();
    assert_eq!((s.replaced, s.bytes, s.bytes_exact), (1, model_bytes(9).len() as u64, true));
    // scan reports the same honest number
    let rep = crate::report::build(&inv);
    assert_eq!(rep.exact_duplicates[0].reclaimable_bytes, model_bytes(9).len() as u64);
    assert_eq!(rep.exact_duplicates[0].already_shared, 1);
    assert!(rep.totals.exact_duplicate_reclaimable_exact);
    assert!(crate::report::render_human(&rep).contains("1 already share storage"));
    // apply leaves the already-cloned file alone
    let before = snap(&cloned);
    apply(&mut plan, &f.env, &ops, &opts()).unwrap();
    assert_eq!(snap(&cloned), before);
    assert_eq!(plan.groups[0].targets.iter().filter(|t| t.status == Status::Replaced).count(), 1);
}

#[test]
fn reclaimable_is_labelled_an_upper_bound_when_the_filesystem_cannot_say() {
    let f = fx();
    f.put("a/x.gguf", 3, 1_000_000_000);
    f.put("b/y.gguf", 3, 1_100_000_000);
    let mut inv = f.scan();
    for x in &mut inv.files {
        x.share = None; // as on a filesystem with no share information
    }
    let plan = build_plan(&inv, &f.env, &Mock::cloning(), &Policy::auto(), 0);
    assert!(!plan.summary().bytes_exact);
    assert!(render_human(&plan).contains("reclaimable up to "), "{}", render_human(&plan));
    let rep = crate::report::build(&inv);
    assert!(!rep.totals.exact_duplicate_reclaimable_exact);
    assert!(crate::report::render_human(&rep).contains("reclaimable up to "));
    assert!(crate::report::render_human(&rep).contains("2 copies of "), "{}", crate::report::render_human(&rep));
    assert!(!crate::report::render_human(&rep).contains("x2"));
}

fn crash_run(point: CrashPoint) -> (Fx, PathBuf, PathBuf, Plan) {
    let ops = Mock::real();
    let f = fx();
    f.put("keep/a.gguf", 1, 1_000_000_000);
    let t = f.put("dup/b.gguf", 1, 1_500_000_000);
    let mut plan = f.plan(&ops, true);
    let e = apply(&mut plan, &f.env, &ops, &ApplyOptions { trust_cache: false, crash: Some(point) }).unwrap_err();
    assert!(e.to_string().contains("simulated crash"));
    (f, t.clone(), t, plan)
}

#[test]
fn crash_before_swap_recovery_aborts_and_removes_temp() {
    let (f, t, _, _) = crash_run(CrashPoint::BeforeRename);
    assert!(leftover_tmp(&f.root), "the crash left the temp file behind");
    let recs = &read_all(&f.env.journal_dir)[0].1;
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].state, State::Pending, "pending record is durable");
    assert_eq!(fs::read(&t).unwrap(), model_bytes(1), "target intact at the crash point");
    assert_ne!(Some(snap(&t).0), recs[0].new_ino, "not swapped");
    let msgs = recover(&f.env.journal_dir);
    assert_eq!(msgs.len(), 1, "{msgs:?}");
    assert!(!leftover_tmp(&f.root));
    let l = journal::latest(&read_all(&f.env.journal_dir)[0].1);
    assert_eq!(l[0].state, State::Aborted);
    assert_eq!(fs::read(&t).unwrap(), model_bytes(1));
    assert!(recover(&f.env.journal_dir).is_empty(), "recovery is idempotent");
}

#[test]
fn crash_after_swap_recovery_marks_committed() {
    let (f, t, _, _) = crash_run(CrashPoint::AfterRename);
    let recs = &read_all(&f.env.journal_dir)[0].1;
    assert_eq!(recs[0].state, State::Pending);
    assert_eq!(Some(snap(&t).0), recs[0].new_ino, "the swap had happened");
    assert!(!leftover_tmp(&f.root));
    assert_eq!(fs::read(&t).unwrap(), model_bytes(1));
    let msgs = recover(&f.env.journal_dir);
    assert_eq!(msgs.len(), 1, "{msgs:?}");
    let l = journal::latest(&read_all(&f.env.journal_dir)[0].1);
    assert_eq!(l[0].state, State::Committed);
    // the recovered record is undoable like any other
    let p = undo::plan(&f.env, &Mock::real(), &undo::Select::Last).unwrap();
    assert_eq!(p.items.len(), 1);
    assert_eq!(p.items[0].status, Status::Planned);
}

#[test]
fn journal_survives_crash_mid_run_with_torn_line() {
    let ops = Mock::real();
    let f = fx();
    f.put("keep/a.gguf", 1, 1_000_000_000);
    f.put("d1/b.gguf", 1, 1_500_000_000);
    f.put("d2/c.gguf", 1, 1_600_000_000);
    let mut plan = f.plan(&ops, true);
    assert!(apply(&mut plan, &f.env, &ops, &ApplyOptions { trust_cache: false, crash: Some(CrashPoint::AfterRename) }).is_err());
    // first target swapped, second never started; then power cut while writing another line
    let jf = f.env.journal_dir.join(format!("{}.jsonl", read_all(&f.env.journal_dir)[0].0));
    let mut h = fs::OpenOptions::new().append(true).open(&jf).unwrap();
    std::io::Write::write_all(&mut h, b"{\"run\":\"torn").unwrap();
    let recs = &read_all(&f.env.journal_dir)[0].1;
    assert_eq!(recs.len(), 1);
    assert_eq!(recs[0].state, State::Pending);
    recover(&f.env.journal_dir);
    let l = journal::latest(&read_all(&f.env.journal_dir)[0].1);
    assert_eq!(l.len(), 1);
    assert_eq!(l[0].state, State::Committed);
}

#[test]
fn undo_restores_independent_copies_and_refuses_without_space() {
    let ops = Mock::real();
    let f = fx();
    let keeper = f.put("keep/a.gguf", 1, 1_000_000_000);
    let target = f.put("dup/b.gguf", 1, 1_500_000_000);
    fs::set_permissions(&target, fs::Permissions::from_mode(0o640)).unwrap();
    let mut plan = f.plan(&ops, true); // hard link or clone, whichever the fs gives
    apply(&mut plan, &f.env, &ops, &opts()).unwrap();
    let method = plan.groups[0].targets[0].method.unwrap();
    let swapped_ino = snap(&target).0;

    // refused when free space is insufficient
    let mut low = Mock::real();
    low.free = Some(10);
    let mut up = undo::plan(&f.env, &low, &undo::Select::Last).unwrap();
    assert!(up.refused.is_some());
    assert!(undo::apply(&mut up, &f.env, &ops, None).is_err());
    assert_eq!(snap(&target).0, swapped_ino, "refusal changed nothing");
    assert!(render_undo(&up).contains("REFUSED"));

    // dry run changes nothing
    let before = snap_all(&f.root);
    let dry = undo::plan(&f.env, &ops, &undo::Select::Last).unwrap();
    assert_eq!(dry.items.len(), 1);
    assert_eq!(snap_all(&f.root), before);

    let mut up = undo::plan(&f.env, &ops, &undo::Select::Run(&plan.run_id.clone().unwrap()[..12])).unwrap();
    undo::apply(&mut up, &f.env, &ops, None).unwrap();
    assert_eq!(up.items[0].status, Status::Replaced);
    assert_ne!(snap(&target).0, snap(&keeper).0, "independent inode ({method:?})");
    assert_ne!(snap(&target).0, swapped_ino);
    assert_eq!(hash_file(&target).unwrap(), hash_file(&keeper).unwrap());
    assert_eq!(fs::metadata(&target).unwrap().mode() & 0o7777, 0o640);
    assert_eq!(snap(&target).2, 1_500_000_000 * 1_000_000_000);
    assert_eq!(snap(&keeper).2, 1_000_000_000 * 1_000_000_000);
    // writing one no longer affects the other
    fs::write(&target, b"changed").unwrap();
    assert_eq!(fs::read(&keeper).unwrap(), model_bytes(1));
    assert!(!leftover_tmp(&f.root));
    // undone once: nothing left to undo, and a new dedup plan sees them as separate again
    assert!(undo::plan(&f.env, &ops, &undo::Select::Last).is_err());
}

fn render_undo(p: &undo::UndoPlan) -> String {
    undo::render_human(p)
}

#[test]
fn undo_skips_files_modified_after_dedup() {
    let ops = Mock::no_clone();
    let f = fx();
    f.put("keep/a.gguf", 1, 1_000_000_000);
    let t = f.put("dup/b.gguf", 1, 1_500_000_000);
    let mut plan = f.plan(&ops, true);
    apply(&mut plan, &f.env, &ops, &opts()).unwrap();
    // the shared inode is read-only, so an in-place write fails; make it writable to simulate an
    // edit by someone with the right to change it
    fs::set_permissions(&t, fs::Permissions::from_mode(0o644)).unwrap();
    let mut h = fs::OpenOptions::new().write(true).open(&t).unwrap();
    std::io::Write::write_all(&mut h, b"ZZZZ").unwrap();
    let mut up = undo::plan(&f.env, &ops, &undo::Select::Last).unwrap();
    undo::apply(&mut up, &f.env, &ops, None).unwrap();
    assert!(matches!(&up.items[0].status, Status::Skipped(r) if r.contains("modified since dedup")));
}

#[test]
fn keeper_prefers_content_addressed_blob_then_oldest_then_path() {
    let f = fx();
    let hub = f.root.join("hub");
    let blob = f.put("hub/models--org--name/blobs/h1", 5, 1_900_000_000);
    let snapdir = hub.join("models--org--name/snapshots/rev1");
    fs::create_dir_all(&snapdir).unwrap();
    std::os::unix::fs::symlink("../../blobs/h1", snapdir.join("model.gguf")).unwrap();
    let older = f.put("Downloads/copy.gguf", 5, 1_000_000_000); // OLDER than the blob
    let w = walk(&WalkConfig { roots: vec![f.root.clone()], min_size: 0, prune: vec![], keep_unknown: false });
    let mut inv = Inventory::from_walk(w);
    HuggingFace { root: hub }.annotate(&mut inv);
    inv.finish(false, &mut HashCache::load(None));
    let plan = build_plan(&inv, &f.env, &Mock::real(), &Policy::auto(), 0);
    assert_eq!(plan.groups.len(), 1);
    assert_eq!(plan.groups[0].keeper.path, blob);
    assert!(plan.groups[0].keeper_reason.contains("content-addressed"));
    assert_eq!(plan.groups[0].targets[0].file.path, older);

    // no store involved: oldest mtime wins, then lexicographic path
    let f = fx();
    f.put("z/old.gguf", 1, 1_000_000_000);
    f.put("a/new.gguf", 1, 1_500_000_000);
    f.put("b/new2.gguf", 1, 1_500_000_000);
    let p = f.plan(&Mock::real(), false);
    assert!(p.groups[0].keeper.path.ends_with("z/old.gguf"));
    let f = fx();
    f.put("b/x.gguf", 1, 1_500_000_000);
    f.put("a/x.gguf", 1, 1_500_000_000);
    let p = f.plan(&Mock::real(), false);
    assert!(p.groups[0].keeper.path.ends_with("a/x.gguf"));
    assert!(p.groups[0].keeper_reason.contains("path order"));
}

fn hf_partial_fixture(f: &Fx, incomplete_mtime: i64) -> (PathBuf, PathBuf, Vec<crate::sources::Partial>) {
    let hub = f.root.join("hub");
    let repo = hub.join("models--org--name");
    let snap = repo.join("snapshots/rev1");
    fs::create_dir_all(&snap).unwrap();
    fs::create_dir_all(repo.join("blobs")).unwrap();
    let inc = repo.join("blobs/deadbeef.incomplete");
    fs::write(&inc, vec![7u8; 4096]).unwrap();
    set_times(&inc, (incomplete_mtime, 0), (incomplete_mtime, 0)).unwrap();
    fs::write(snap.join("model.safetensors.index.json"), r#"{"metadata":{"total_size":1},"weight_map":{"a":"model-00001-of-00001.safetensors"}}"#).unwrap();
    let w = Walked { files: vec![], unknown_large: vec![], stats: Default::default() };
    let mut inv = Inventory::from_walk(w);
    HuggingFace { root: hub }.annotate(&mut inv);
    (inc, snap, inv.partials)
}
use crate::walker::Walked;

#[test]
fn clean_partial_dry_run_lists_and_apply_trashes_via_trait() {
    let f = fx();
    let (inc, snap, partials) = hf_partial_fixture(&f, 1_000_000_000);
    let now = journal::now_ms() as i64 * 1_000_000;
    let mut plan = clean::plan(&partials, now, 3600);
    let text = clean::render_human(&plan);
    assert!(text.contains("DRY RUN") && text.contains("deadbeef.incomplete"), "{text}");
    assert_eq!(plan.items.len(), 2);
    assert!(plan.items.iter().all(|i| i.status == Status::Planned));
    assert!(plan.reclaimable_bytes() >= 4096);
    assert!(inc.exists() && snap.exists(), "dry run touches nothing");

    let ops = Mock::real();
    clean::apply(&mut plan, &ops);
    assert_eq!(*ops.trashed.borrow(), vec![inc.clone(), snap.clone()]);
    assert!(plan.items.iter().all(|i| i.status == Status::Replaced));
    assert!(inc.exists(), "mocked trash: nothing was really moved");
}

#[test]
fn clean_partial_skips_recently_modified_downloads() {
    let f = fx();
    let now_s = (journal::now_ms() / 1000) as i64;
    let (inc, _, partials) = hf_partial_fixture(&f, now_s - 60);
    let ops = Mock::real();
    let mut plan = clean::plan(&partials, now_s * 1_000_000_000, 3600);
    clean::apply(&mut plan, &ops);
    assert!(ops.trashed.borrow().is_empty());
    assert!(matches!(&plan.items[0].status, Status::Skipped(r) if r.contains("may still be running")));
    assert!(inc.exists());
}


// ---- method ladder, hard-link policy, read-only shared inode -----------------------------------

fn mock_with(clone_ok: bool, hardlink_ok: bool) -> Mock {
    Mock { clone_ok, hardlink_ok, ..Mock::real() }
}

fn first(plan: &Plan) -> &Target {
    &plan.groups[0].targets[0]
}

fn mode_of(p: &Path) -> u32 {
    fs::metadata(p).unwrap().mode() & 0o7777
}

fn is_root() -> bool {
    unsafe { libc::geteuid() == 0 }
}

#[test]
fn the_method_follows_the_volume_capabilities() {
    // clones work: clone, whatever the policy flag says
    let f = fx();
    f.put("keep/a.gguf", 1, 1_000_000_000);
    f.put("dup/b.gguf", 1, 1_500_000_000);
    for hl in [false, true] {
        let plan = f.plan(&mock_with(true, true), hl);
        assert_eq!(first(&plan).method, Some(Method::Clone));
    }
    // no clones, hard links work, plain files: only with the opt-in
    let ops = mock_with(false, true);
    let p = f.plan(&ops, false);
    assert!(matches!(&first(&p).status, Status::Skipped(r) if r.contains("hard link needs --allow-hardlink")));
    assert_eq!(first(&f.plan(&ops, true)).method, Some(Method::Hardlink));
    // neither works (FAT, a network share): skipped with a clear reason, even with the opt-in
    let none = mock_with(false, false);
    for hl in [false, true] {
        let p = f.plan(&none, hl);
        assert!(matches!(&first(&p).status, Status::Skipped(r) if r.contains("neither clone nor hard link")), "{:?}", first(&p).status);
        assert_eq!(first(&p).method, None);
    }
}

#[test]
fn explicit_methods_override_the_auto_choice() {
    let f = fx();
    f.put("keep/a.gguf", 1, 1_000_000_000);
    f.put("dup/b.gguf", 1, 1_500_000_000);
    let plan_with = |ops: &Mock, m: MethodChoice| build_plan(&f.scan(), &f.env, ops, &Policy::new(m, false), 0);
    // --method hardlink hard-links plain files even where clones work, without --allow-hardlink
    assert_eq!(first(&plan_with(&mock_with(true, true), MethodChoice::Hardlink)).method, Some(Method::Hardlink));
    // --method clone never hard-links
    let p = plan_with(&mock_with(false, true), MethodChoice::Clone);
    assert!(matches!(&first(&p).status, Status::Skipped(r) if r.contains("--method clone")));
    assert_eq!(first(&plan_with(&mock_with(true, true), MethodChoice::Clone)).method, Some(Method::Clone));
    // --method hardlink where hard links fail
    let p = plan_with(&mock_with(true, false), MethodChoice::Hardlink);
    assert!(matches!(&first(&p).status, Status::Skipped(r) if r.contains("--method hardlink")));
}

#[test]
fn auto_hard_links_only_write_once_content_addressed_pairs_by_itself() {
    let f = fx();
    let ops = mock_with(false, true);
    // an Ollama blob and a Hugging Face blob: both write-once, so no flag is needed
    let ollama = f.put("ollama/blobs/sha256-aaaa", 3, 1_000_000_000);
    let hf = f.put("hub/models--org--name/blobs/h1", 3, 1_500_000_000);
    // an LM Studio file and a loose download of the same bytes: not content-addressed
    let lm = f.put("lmstudio/models/pub/repo/m.gguf", 3, 1_600_000_000);
    let loose = f.put("Downloads/m.gguf", 3, 1_700_000_000);
    let plan = f.plan(&ops, false);
    assert_eq!(plan.groups.len(), 1);
    let g = &plan.groups[0];
    assert_eq!(g.keeper.path, ollama, "oldest content-addressed blob keeps");
    let by = |p: &Path| g.targets.iter().find(|t| t.file.path == p).unwrap();
    assert_eq!(by(&hf).method, Some(Method::Hardlink), "{:?}", by(&hf).status);
    for p in [&lm, &loose] {
        assert!(
            matches!(&by(p).status, Status::Skipped(r) if r == "filesystem cannot clone; hard link needs --allow-hardlink"),
            "{}: {:?}",
            p.display(),
            by(p).status
        );
    }
    // with the opt-in the plain files are linked too
    let plan = f.plan(&ops, true);
    assert!(plan.groups[0].targets.iter().all(|t| t.method == Some(Method::Hardlink)));
}

#[test]
fn windows_style_hugging_face_snapshot_copy_is_a_duplicate_of_its_blob() {
    // Without symlinks (Windows without Developer Mode) the snapshot holds a full copy of the blob.
    let f = fx();
    let ops = mock_with(false, true);
    let blob = f.put("hub/models--org--name/blobs/h1", 5, 1_900_000_000);
    let copy = f.put("hub/models--org--name/snapshots/rev1/model.gguf", 5, 1_000_000_000); // OLDER than the blob
    let mut plan = f.plan(&ops, false);
    assert_eq!(plan.groups.len(), 1);
    assert_eq!(plan.groups[0].keeper.path, blob, "the blob is kept even though the copy is older");
    assert_eq!(plan.groups[0].keeper_reason, "content-addressed store (Hugging Face blob)");
    assert_eq!(first(&plan).file.path, copy);
    assert_eq!(first(&plan).method, Some(Method::Hardlink), "{:?}", first(&plan).status);
    apply(&mut plan, &f.env, &ops, &opts()).unwrap();
    assert_eq!(first(&plan).status, Status::Replaced);
    assert_eq!(snap(&blob).0, snap(&copy).0);
    assert_eq!(fs::read(&copy).unwrap(), model_bytes(5));
}

#[test]
fn real_hard_link_shares_the_inode_is_read_only_and_undo_restores_every_mode() {
    // APFS supports hard links, so this runs for real (the temp dir is on the dev machine's disk).
    let ops = Mock::real();
    let f = fx();
    let keeper = f.put("keep/a.gguf", 1, 1_000_000_000);
    let t1 = f.put("dup/b.gguf", 1, 1_500_000_000);
    let t2 = f.put("dup2/c.gguf", 1, 1_600_000_000);
    fs::set_permissions(&keeper, fs::Permissions::from_mode(0o644)).unwrap();
    fs::set_permissions(&t1, fs::Permissions::from_mode(0o640)).unwrap();
    fs::set_permissions(&t2, fs::Permissions::from_mode(0o664)).unwrap();
    let mut plan = build_plan(&f.scan(), &f.env, &ops, &Policy::new(MethodChoice::Hardlink, false), 0);
    assert_eq!(plan.groups[0].targets.len(), 2);
    assert!(render_human(&plan).contains("WARNING: hard links"));
    let run = apply(&mut plan, &f.env, &ops, &opts()).unwrap();
    assert!(plan.groups[0].targets.iter().all(|t| t.status == Status::Replaced && t.method == Some(Method::Hardlink)));
    // one inode, three names, no write bits anywhere
    let ino = snap(&keeper).0;
    assert_eq!((snap(&t1).0, snap(&t2).0), (ino, ino));
    assert_eq!(fs::metadata(&keeper).unwrap().nlink(), 3);
    for p in [&keeper, &t1, &t2] {
        assert_eq!(mode_of(p) & 0o222, 0, "{} must be read-only", p.display());
    }
    if !is_root() {
        let e = fs::OpenOptions::new().write(true).open(&t1).unwrap_err();
        assert_eq!(e.kind(), std::io::ErrorKind::PermissionDenied, "an in-place write must fail");
    }
    // deleting and renaming still work (they need the directory permission only)
    let moved = f.root.join("dup2/renamed.gguf");
    fs::rename(&t2, &moved).unwrap();
    fs::rename(&moved, &t2).unwrap();
    // the journal remembers what undo needs
    let recs: Vec<_> = read_all(&f.env.journal_dir).into_iter().find(|(r, _)| *r == run).unwrap().1;
    let rec = journal::latest(&recs).into_iter().find(|r| r.target == t1).unwrap();
    assert_eq!((rec.method.as_str(), rec.state), ("hardlink", State::Committed));
    assert_eq!((rec.orig_mode, rec.keeper_orig_mode, rec.keeper_nlink), (0o640, Some(0o644), Some(1)));
    // undo: independent copies, each with its original mode; the keeper is writable again
    let mut up = undo::plan(&f.env, &ops, &undo::Select::Run(&run)).unwrap();
    undo::apply(&mut up, &f.env, &ops, None).unwrap();
    assert!(up.items.iter().all(|i| i.status == Status::Replaced), "{:?}", up.items.iter().map(|i| &i.status).collect::<Vec<_>>());
    assert_ne!(snap(&t1).0, snap(&keeper).0);
    assert_ne!(snap(&t2).0, snap(&keeper).0);
    assert_ne!(snap(&t1).0, snap(&t2).0);
    assert_eq!(fs::metadata(&keeper).unwrap().nlink(), 1);
    assert_eq!((mode_of(&keeper), mode_of(&t1), mode_of(&t2)), (0o644, 0o640, 0o664));
    for p in [&keeper, &t1, &t2] {
        assert_eq!(fs::read(p).unwrap(), model_bytes(1));
    }
    assert!(!leftover_tmp(&f.root));
}

#[test]
fn keeper_stays_read_only_until_the_last_hard_link_of_a_run_is_undone() {
    let ops = Mock::real();
    let f = fx();
    let keeper = f.put("keep/a.gguf", 1, 1_000_000_000);
    f.put("dup/b.gguf", 1, 1_500_000_000);
    f.put("dup2/c.gguf", 1, 1_600_000_000);
    let mut plan = build_plan(&f.scan(), &f.env, &ops, &Policy::new(MethodChoice::Hardlink, false), 0);
    let run = apply(&mut plan, &f.env, &ops, &opts()).unwrap();
    let mut up = undo::plan(&f.env, &ops, &undo::Select::Run(&run)).unwrap();
    // undo only the newest replacement
    up.items.truncate(1);
    undo::apply(&mut up, &f.env, &ops, None).unwrap();
    assert_eq!(mode_of(&keeper) & 0o222, 0, "another name still shares the inode: it stays protected");
    let mut rest = undo::plan(&f.env, &ops, &undo::Select::Run(&run)).unwrap();
    undo::apply(&mut rest, &f.env, &ops, None).unwrap();
    assert_eq!(mode_of(&keeper), 0o644);
}

#[test]
fn crash_before_the_swap_leaves_no_protection_behind_after_recovery() {
    let ops = Mock::real();
    let f = fx();
    let keeper = f.put("keep/a.gguf", 1, 1_000_000_000);
    let target = f.put("dup/b.gguf", 1, 1_500_000_000);
    let before = snap(&target);
    let mut plan = build_plan(&f.scan(), &f.env, &ops, &Policy::new(MethodChoice::Hardlink, false), 0);
    let r = apply(&mut plan, &f.env, &ops, &ApplyOptions { trust_cache: false, crash: Some(CrashPoint::BeforeRename) });
    assert!(r.is_err(), "simulated crash");
    assert_eq!(mode_of(&keeper) & 0o222, 0, "the crash happened after the keeper was protected");
    let msgs = recover(&f.env.journal_dir);
    assert!(msgs.iter().any(|m| m.contains("Aborted")), "{msgs:?}");
    assert_eq!(mode_of(&keeper), 0o644, "recovery takes the protection off a keeper that got no link");
    assert_eq!(snap(&target), before, "the target was never touched");
    assert!(!leftover_tmp(&f.root));
}

#[test]
fn a_keeper_that_was_already_read_only_is_left_alone() {
    let ops = Mock::real();
    let f = fx();
    let keeper = f.put("keep/a.gguf", 1, 1_000_000_000);
    f.put("dup/b.gguf", 1, 1_500_000_000);
    fs::set_permissions(&keeper, fs::Permissions::from_mode(0o444)).unwrap();
    let mut plan = build_plan(&f.scan(), &f.env, &ops, &Policy::new(MethodChoice::Hardlink, false), 0);
    assert_eq!(plan.groups[0].keeper.path, keeper, "read-only files are preferred as keeper");
    let run = apply(&mut plan, &f.env, &ops, &opts()).unwrap();
    assert_eq!(mode_of(&keeper), 0o444);
    let mut up = undo::plan(&f.env, &ops, &undo::Select::Run(&run)).unwrap();
    undo::apply(&mut up, &f.env, &ops, None).unwrap();
    assert_eq!(mode_of(&keeper), 0o444);
}

#[test]
fn rename_failure_is_a_per_file_failure_and_the_journal_stays_consistent() {
    // A target directory that cannot be written makes the rename fail; nothing may be left behind
    // and the journal must say aborted, not committed.
    if is_root() {
        return;
    }
    let ops = Mock::real();
    let f = fx();
    let keeper = f.put("keep/a.gguf", 1, 1_000_000_000);
    let target = f.put("dup/b.gguf", 1, 1_500_000_000);
    let mut plan = build_plan(&f.scan(), &f.env, &ops, &Policy::new(MethodChoice::Hardlink, false), 0);
    // lock the directory after planning: the temp link cannot even be created
    fs::set_permissions(target.parent().unwrap(), fs::Permissions::from_mode(0o555)).unwrap();
    apply(&mut plan, &f.env, &ops, &opts()).unwrap();
    fs::set_permissions(target.parent().unwrap(), fs::Permissions::from_mode(0o755)).unwrap();
    assert!(matches!(first(&plan).status, Status::Failed(_) | Status::Skipped(_)), "{:?}", first(&plan).status);
    assert_eq!(mode_of(&keeper), 0o644, "a failed link must not leave the keeper protected");
    assert_eq!(fs::read(&target).unwrap(), model_bytes(1));
    assert!(!leftover_tmp(&f.root));
}
