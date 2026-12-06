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
use std::os::unix::fs::PermissionsExt;

struct Mock {
    clone_ok: bool,
    fake_dev: Vec<(PathBuf, u64)>,
    free: Option<u64>,
    trashed: RefCell<Vec<PathBuf>>,
}

impl Mock {
    fn real() -> Mock {
        Mock { clone_ok: RealOps.clone_supported(&std::env::temp_dir()), fake_dev: vec![], free: None, trashed: RefCell::new(vec![]) }
    }
    fn no_clone() -> Mock {
        Mock { clone_ok: false, ..Mock::real() }
    }
}

impl Ops for Mock {
    fn clone_supported(&self, _dir: &Path) -> bool {
        self.clone_ok
    }
    fn clone_file(&self, src: &Path, dst: &Path) -> std::io::Result<()> {
        if self.clone_ok {
            RealOps.clone_file(src, dst)
        } else {
            Err(std::io::Error::from_raw_os_error(libc::ENOTSUP))
        }
    }
    fn hard_link(&self, src: &Path, dst: &Path) -> std::io::Result<()> {
        RealOps.hard_link(src, dst)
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
        build_plan(&self.scan(), &self.env, ops, hl, 0)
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
    let plan = f.plan(&Mock::real(), false);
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
    assert!(matches!(&plan.groups[0].targets[0].status, Status::Skipped(r) if r == "filesystem does not support clones"));
    apply(&mut plan, &f.env, &ops, &opts()).unwrap();
    assert_eq!(snap_all(&f.root), before);

    let mut plan = f.plan(&ops, true);
    assert_eq!(plan.groups[0].targets[0].method, Some(Method::Hardlink));
    assert!(render_human(&plan).contains("WARNING: hard links"));
    apply(&mut plan, &f.env, &ops, &opts()).unwrap();
    assert_eq!(plan.groups[0].targets[0].status, Status::Replaced);
    assert_eq!(snap(&keeper).0, snap(&target).0, "hard link shares the inode");
    assert_eq!(snap(&keeper).2, 1_000_000_000 * 1_000_000_000, "keeper metadata is never modified");
    assert_eq!(fs::read(&keeper).unwrap(), fs::read(&target).unwrap());
}

#[test]
fn target_modified_between_scan_and_apply_is_skipped() {
    let ops = Mock::real();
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
    if ops.clone_ok {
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
    f.put("a/keep.gguf", 1, 1_000_000_000);
    let t = f.put("b/dup.gguf", 1, 1_500_000_000);
    fs::set_permissions(&t, fs::Permissions::from_mode(0o444)).unwrap();
    let plan = f.plan(&Mock::real(), false);
    assert!(matches!(&plan.groups[0].targets[0].status, Status::Skipped(r) if r.contains("not writable")), "{:?}", plan.groups[0].targets[0].status);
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
    // an in-place write through the hard link changes both paths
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
    let plan = build_plan(&inv, &f.env, &Mock::real(), false, 0);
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
