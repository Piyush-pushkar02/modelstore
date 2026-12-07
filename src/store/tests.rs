//! Phase 3 tests: hermetic tempdirs. Clones run for real on the temp dir (APFS on the dev Mac);
//! clone support, device ids, free space, the Trash and the Ollama CLI go through mockable traits.
//! Pull is tested against a local in-process HTTP server (tiny_http): no real network.
use super::cmds::{gc_apply, gc_plan, ls, verify};
use super::import::{self, ImportOptions};
use super::link::{self, Ctx, LinkOpts, Target};
use super::pull::{self, HfClient, UreqHf};
use super::registry::{ObjRef, Object, Registry};
use super::*;
use crate::dedup::Status;
use crate::hashing::{hash_file, HashCache};
use crate::inventory::Inventory;
use crate::journal::{self, read_all, Env, Kind, State};
use crate::ollama::OllamaCli;
use crate::ops::RealOps;
use crate::undo;
use crate::walker::{walk, WalkConfig};
use std::cell::RefCell;
use std::collections::HashMap;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use crate::method::Policy;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

struct Mock {
    clone_ok: bool,
    hardlink_ok: bool,
    fake_dev: Vec<(PathBuf, u64)>,
    free: Option<u64>,
    trashed: RefCell<Vec<PathBuf>>,
    /// Make the fake Trash actually take the file away (as the real one does).
    remove_trashed: bool,
}

impl Mock {
    fn real() -> Mock {
        Mock { clone_ok: RealOps.clone_supported(&std::env::temp_dir()), hardlink_ok: true, fake_dev: vec![], free: None, trashed: RefCell::new(vec![]), remove_trashed: false }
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
        if self.remove_trashed {
            fs::remove_file(path).map_err(|e| e.to_string())?;
        }
        Ok(())
    }
}

struct Fx {
    _d: tempfile::TempDir,
    base: PathBuf,
    store: Store,
    env: Env,
}

fn fx() -> Fx {
    let d = tempfile::tempdir().unwrap();
    let base = fs::canonicalize(d.path()).unwrap();
    let env = Env { journal_dir: base.join("state/journal"), lock_path: base.join("state/lock") };
    let store = Store::new(base.join("store"));
    Fx { _d: d, base, store, env }
}

fn model_bytes(tag: u8) -> Vec<u8> {
    let mut v = b"GGUF\x03\0\0\0".to_vec();
    v.extend(vec![tag; 16384]);
    v
}

impl Fx {
    fn put(&self, rel: &str, tag: u8) -> PathBuf {
        let p = self.base.join("apps").join(rel);
        fs::create_dir_all(p.parent().unwrap()).unwrap();
        fs::write(&p, model_bytes(tag)).unwrap();
        p
    }
    fn scan(&self) -> Inventory {
        let w = walk(&WalkConfig { roots: vec![self.base.join("apps")], min_size: 0, prune: vec![], keep_unknown: false });
        let mut inv = Inventory::from_walk(w);
        inv.finish(true, &mut HashCache::load(None));
        inv
    }
    fn import(&self, ops: &dyn Ops) -> import::ImportPlan {
        let mut reg = self.store.load().unwrap();
        let mut plan = import::plan(&self.scan(), &self.store, &reg, ops);
        import::apply(&mut plan, &self.store, &mut reg, &self.env, ops, &ImportOptions { trust_cache: false, crash: None }).unwrap();
        plan
    }
}

fn skip_unless_clones(ops: &Mock) -> bool {
    if !ops.clone_ok {
        eprintln!("skipping: temp dir is not on a clone-capable filesystem");
    }
    !ops.clone_ok
}

fn ino(p: &Path) -> u64 {
    fs::metadata(p).unwrap().ino()
}

// ---- import -------------------------------------------------------------------------------

#[test]
fn import_two_identical_files_collapses_onto_one_object() {
    let ops = Mock::real();
    if skip_unless_clones(&ops) {
        return;
    }
    let f = fx();
    let a = f.put("appA/model.gguf", 1);
    let b = f.put("appB/blobs/sha256-xyz", 1);
    let other = f.put("appA/other.gguf", 2);
    let plan = f.import(&ops);
    let s = plan.summary();
    assert_eq!((s.imported, s.new_objects, s.failed), (3, 2, 0));
    // dup pair: one object, both paths readable and identical
    let h = hash_file(&a).unwrap();
    assert_eq!(h, hash_file(&b).unwrap());
    let obj = f.store.object_path(&h);
    assert!(obj.starts_with(f.store.root.join("objects/blake3")) && obj.parent().unwrap().file_name().unwrap().to_string_lossy() == h[..2]);
    assert_eq!(fs::read(&a).unwrap(), model_bytes(1));
    assert_eq!(fs::read(&b).unwrap(), model_bytes(1));
    assert_eq!(fs::read(&other).unwrap(), model_bytes(2));
    assert_eq!(fs::metadata(&obj).unwrap().mode() & 0o7777, 0o444, "objects are read-only");
    assert_ne!(ino(&a), ino(&obj), "app paths are clones, not the object itself");
    assert_eq!(f.store.disk_objects().len(), 2);
    let reg = f.store.load().unwrap();
    assert_eq!(reg.objects[&h].refs.len(), 2);
    assert_eq!(reg.objects[&h].format, "gguf");
    assert_eq!(reg.objects[&h].size, model_bytes(1).len() as u64);
    // journal: one Import record (the object) and a Dedup record per replaced path, all committed
    let all = read_all(&f.env.journal_dir);
    assert_eq!(all.len(), 1);
    let latest = journal::latest(&all[0].1);
    let count = |k: Kind| latest.iter().filter(|r| r.kind == k && r.state == State::Committed).count();
    assert_eq!((count(Kind::Import), count(Kind::Dedup)), (2, 3));
    assert!(latest.iter().filter(|r| r.kind == Kind::Dedup).all(|r| r.keeper.starts_with(&f.store.root)));
    // no leftovers
    assert!(!walkdir::WalkDir::new(&f.base).into_iter().filter_map(Result::ok).any(|e| journal::is_tmp_path(e.path())));
    // the existing undo restores independence for imported paths
    let mut up = undo::plan(&f.env, &ops, &undo::Select::Last).unwrap();
    assert_eq!(up.items.len(), 3);
    undo::apply(&mut up, &f.env, &ops, None).unwrap();
    assert_eq!(fs::read(&a).unwrap(), model_bytes(1));
    assert!(up.items.iter().all(|i| i.status == Status::Replaced));
}

#[test]
fn import_says_why_it_refuses_on_a_volume_without_clones() {
    let f = fx();
    let a = f.put("appA/model.gguf", 1);
    let ops = Mock { clone_ok: false, ..Mock::real() };
    let mut reg = f.store.load().unwrap();
    let mut plan = import::plan(&f.scan(), &f.store, &reg, &ops);
    import::apply(&mut plan, &f.store, &mut reg, &f.env, &ops, &ImportOptions { trust_cache: false, crash: None }).unwrap();
    assert!(matches!(&plan.items[0].status, Status::Skipped(r) if r.contains("this volume cannot clone")), "{:?}", plan.items[0].status);
    let text = import::render_human(&plan);
    assert!(text.contains("Not imported:"), "{text}");
    assert!(
        text.contains(&format!("{}: this volume cannot clone", crate::report::short(&a.to_string_lossy()))),
        "the per-file reason is a plain line: {text}"
    );
    assert!(text.contains("store import needs clones; use `dedup` instead"), "{text}");
    assert!(text.contains("Summary: imported 0 file(s) into 0 new object(s); skipped 1"), "{text}");
    assert_eq!(fs::read(&a).unwrap(), model_bytes(1), "nothing was changed");
}

#[test]
fn dry_run_import_changes_nothing() {
    let ops = Mock::real();
    let f = fx();
    let a = f.put("appA/model.gguf", 1);
    f.put("appB/model.gguf", 1);
    let before = ino(&a);
    let plan = import::plan(&f.scan(), &f.store, &Registry::default(), &ops);
    assert_eq!(plan.items.len(), 2);
    assert!(import::render_human(&plan).contains("DRY RUN"));
    assert_eq!(ino(&a), before);
    assert!(!f.store.root.exists(), "a dry run creates nothing, not even the store dir");
    assert!(!f.env.journal_dir.exists());
}

#[test]
fn import_refuses_across_devices() {
    let f = fx();
    let ops = Mock { fake_dev: vec![(f.store.root.clone(), 424242)], ..Mock::real() };
    let a = f.put("appA/model.gguf", 1);
    f.put("appB/model.gguf", 1);
    let before = ino(&a);
    let plan = f.import(&ops);
    for it in &plan.items {
        assert!(matches!(&it.status, Status::Skipped(r) if r.contains("different filesystem") && r.contains("--store")), "{:?}", it.status);
    }
    assert_eq!(plan.summary().cross_device, 2);
    assert!(import::render_human(&plan).contains("REFUSED"));
    assert_eq!(ino(&a), before);
    assert!(f.store.disk_objects().is_empty(), "never byte-copies across devices");
}

#[test]
fn reimport_is_idempotent() {
    let ops = Mock::real();
    if skip_unless_clones(&ops) {
        return;
    }
    let f = fx();
    let a = f.put("appA/model.gguf", 1);
    f.put("appB/model.gguf", 1);
    f.import(&ops);
    let (i1, reg1) = (ino(&a), f.store.load().unwrap());
    let again = f.import(&ops);
    assert!(again.items.iter().all(|i| matches!(&i.status, Status::Skipped(r) if r.contains("already in the store"))), "{:?}", again.items.iter().map(|i| &i.status).collect::<Vec<_>>());
    assert_eq!(ino(&a), i1);
    assert_eq!(f.store.load().unwrap(), reg1);
    assert_eq!(f.store.disk_objects().len(), 1);
    assert_eq!(read_all(&f.env.journal_dir).len(), 1, "the second run journals nothing");
    // a third copy that appears later joins the existing object
    f.put("appC/copy.gguf", 1);
    let third = f.import(&ops);
    let new: Vec<_> = third.items.iter().filter(|i| i.status == Status::Replaced).collect();
    assert_eq!(new.len(), 1);
    assert!(!new[0].new_object);
    assert_eq!(f.store.disk_objects().len(), 1);
    assert_eq!(f.store.load().unwrap().objects.values().next().unwrap().refs.len(), 3);
}

// ---- verify / gc --------------------------------------------------------------------------

#[test]
fn verify_detects_corrupt_object_changed_ref_and_dangling_ref() {
    let ops = Mock::real();
    if skip_unless_clones(&ops) {
        return;
    }
    let f = fx();
    let a = f.put("appA/model.gguf", 1);
    let b = f.put("appB/model.gguf", 1);
    let c = f.put("appC/model.gguf", 1);
    f.import(&ops);
    let reg = f.store.load().unwrap();
    assert!(verify(&f.store, &reg).problems.is_empty());
    // dangling ref
    fs::remove_file(&a).unwrap();
    // ref whose bytes changed (clone: the write cannot reach the object)
    fs::write(&b, model_bytes(9)).unwrap();
    let h = reg.objects.keys().next().unwrap().clone();
    let r = verify(&f.store, &reg);
    let kinds: Vec<&str> = r.problems.iter().map(|p| p.kind.as_str()).collect();
    assert!(kinds.contains(&"dangling-ref") && kinds.contains(&"ref-changed"), "{kinds:?}");
    assert!(!kinds.contains(&"corrupt"));
    assert_eq!(fs::read(&c).unwrap(), model_bytes(1));
    // corrupt the object: change its mode in the test, then write
    let obj = f.store.object_path(&h);
    fs::set_permissions(&obj, fs::Permissions::from_mode(0o644)).unwrap();
    let mut bytes = fs::read(&obj).unwrap();
    bytes[100] ^= 0xff;
    fs::write(&obj, bytes).unwrap();
    let r = verify(&f.store, &reg);
    assert!(r.problems.iter().any(|p| p.kind == "corrupt" && p.hash == h), "{:?}", r.problems);
    assert!(render_ok(&r));
}

fn render_ok(r: &cmds::VerifyReport) -> bool {
    cmds::render_verify(r).contains("PROBLEMS")
}

#[test]
fn verify_is_read_only() {
    let ops = Mock::real();
    if skip_unless_clones(&ops) {
        return;
    }
    let f = fx();
    f.put("appA/model.gguf", 1);
    f.import(&ops);
    let before = fs::read(f.store.registry_path()).unwrap();
    let _ = verify(&f.store, &f.store.load().unwrap());
    assert_eq!(fs::read(f.store.registry_path()).unwrap(), before);
}

#[test]
fn gc_dry_run_lists_only_unreferenced_and_apply_trashes() {
    let ops = Mock::real();
    if skip_unless_clones(&ops) {
        return;
    }
    let f = fx();
    let a = f.put("appA/a.gguf", 1);
    let a2 = f.put("appB/a.gguf", 1);
    let keep = f.put("appA/keep.gguf", 2);
    f.import(&ops);
    let (ha, hk) = (hash_file(&a).unwrap(), hash_file(&keep).unwrap());
    fs::remove_file(&a).unwrap();
    fs::remove_file(&a2).unwrap(); // object A now has no live refs
    let mut reg = f.store.load().unwrap();
    let mut plan = gc_plan(&f.store, &reg);
    assert_eq!(plan.items.len(), 1);
    assert_eq!(plan.items[0].hash, ha);
    assert!(cmds::render_gc(&plan).contains("DRY RUN"));
    assert!(ops.trashed.borrow().is_empty(), "dry run never trashes");
    assert!(f.store.object_path(&ha).exists());
    // an object whose only ref changed bytes also counts as unreferenced
    gc_apply(&mut plan, &f.store, &mut reg, &ops).unwrap();
    assert_eq!(*ops.trashed.borrow(), vec![f.store.object_path(&ha)]);
    assert!(!f.store.load().unwrap().objects.contains_key(&ha));
    assert!(f.store.load().unwrap().objects.contains_key(&hk));
    fs::remove_file(f.store.object_path(&ha)).unwrap(); // the mock Trash only records; emulate the move
    // an object file on disk but unknown to the registry is also reported
    let stray = f.store.object_path(&"ab".repeat(32));
    fs::create_dir_all(stray.parent().unwrap()).unwrap();
    fs::write(&stray, b"x").unwrap();
    let plan = gc_plan(&f.store, &f.store.load().unwrap());
    assert_eq!(plan.items.iter().map(|i| i.path.clone()).collect::<Vec<_>>(), vec![stray]);
}

#[test]
fn ls_reports_objects_refs_and_totals() {
    let ops = Mock::real();
    if skip_unless_clones(&ops) {
        return;
    }
    let f = fx();
    f.put("appA/model.gguf", 1);
    f.put("appB/model.gguf", 1);
    f.import(&ops);
    let l = ls(&f.store, &f.store.load().unwrap());
    assert_eq!((l.totals.objects, l.totals.refs), (1, 2));
    assert_eq!(l.totals.shared_savings_bytes, model_bytes(1).len() as u64);
    let text = cmds::render_ls(&l);
    assert!(text.contains("gguf") && text.contains("Totals"), "{text}");
    assert!(serde_json::to_string(&l).unwrap().contains("\"refs\""));
}

// ---- registry -----------------------------------------------------------------------------

#[test]
fn registry_write_is_atomic_a_crash_keeps_the_old_registry() {
    let d = tempfile::tempdir().unwrap();
    let p = d.path().join("registry.json");
    let mut old = Registry::default();
    old.objects.insert("aa".repeat(32), Object { size: 5, format: "gguf".into(), header: Default::default(), sha256: None, refs: vec![], source_name: None });
    old.save(&p).unwrap();
    let mut newer = old.clone();
    newer.objects.insert("bb".repeat(32), Object { size: 6, format: "gguf".into(), header: Default::default(), sha256: None, refs: vec![], source_name: None });
    newer.save_crashing_before_rename(&p);
    assert!(p.with_extension("json.tmp").exists(), "the crash left a temp file");
    assert_eq!(Registry::load(&p).unwrap(), old, "the next load uses the old registry");
    // a half-written temp file is just as harmless
    fs::write(p.with_extension("json.tmp"), b"{\"version\":1,\"obj").unwrap();
    assert_eq!(Registry::load(&p).unwrap(), old);
    // the next save replaces it
    newer.save(&p).unwrap();
    assert!(!p.with_extension("json.tmp").exists());
    assert_eq!(Registry::load(&p).unwrap(), newer);
    // a corrupt registry is an error, never silently treated as empty
    fs::write(&p, b"not json").unwrap();
    assert!(Registry::load(&p).is_err());
    assert_eq!(Registry::load(&d.path().join("missing.json")).unwrap(), Registry::default());
}

#[test]
fn resolve_by_prefix_or_name() {
    let mut reg = Registry::default();
    let h1 = format!("ab12{}", "0".repeat(60));
    let h2 = format!("ab34{}", "0".repeat(60));
    let r = |l: &str, p: &str| ObjRef { path: PathBuf::from(p), app: "x".into(), label: l.into(), linked_at: String::new() };
    reg.objects.insert(h1.clone(), Object { size: 1, format: "gguf".into(), header: registry::Header { name: Some("Qwen3 8B".into()), ..Default::default() }, sha256: None, refs: vec![r("q", "/a/qwen.gguf")], source_name: None });
    reg.objects.insert(h2.clone(), Object { size: 1, format: "gguf".into(), header: Default::default(), sha256: None, refs: vec![r("llama:8b", "/a/llama.gguf")], source_name: None });
    assert_eq!(reg.resolve("ab12").unwrap(), h1);
    assert!(reg.resolve("ab").unwrap_err().to_string().contains("no stored object") || reg.resolve("ab").is_err());
    assert_eq!(reg.resolve("qwen3").unwrap(), h1);
    assert_eq!(reg.resolve("llama").unwrap(), h2);
    assert!(reg.resolve("nothing-like-this").is_err());
}

// ---- link ---------------------------------------------------------------------------------

struct MockOllama {
    models: PathBuf,
    calls: RefCell<Vec<(String, String)>>,
}

impl OllamaCli for MockOllama {
    fn create(&self, name: &str, modelfile: &Path) -> Result<(), String> {
        let text = fs::read_to_string(modelfile).map_err(|e| e.to_string())?;
        self.calls.borrow_mut().push((name.to_string(), text.clone()));
        // what real Ollama does: copy the FROM file into its own blob store (a byte copy)
        let from = text.trim().strip_prefix("FROM ").ok_or("no FROM")?;
        let sha = sha256_file(Path::new(from)).map_err(|e| e.to_string())?;
        fs::create_dir_all(self.models.join("blobs")).map_err(|e| e.to_string())?;
        let blob = self.models.join("blobs").join(format!("sha256-{sha}"));
        fs::copy(from, &blob).map_err(|e| e.to_string())?;
        fs::set_permissions(&blob, fs::Permissions::from_mode(0o644)).map_err(|e| e.to_string())?; // Ollama's own blobs are plain 0644
        Ok(())
    }
    fn models_dir(&self) -> PathBuf {
        self.models.clone()
    }
}

fn imported_one(f: &Fx, ops: &Mock) -> (PathBuf, String) {
    let a = f.put("appA/model.gguf", 1);
    f.import(ops);
    let h = hash_file(&a).unwrap();
    (a, h)
}

fn no_ollama(f: &Fx) -> MockOllama {
    MockOllama { models: f.base.join("ollama-models"), calls: RefCell::new(vec![]) }
}

#[test]
fn link_to_lmstudio_clones_records_a_ref_and_undo_trashes_only_the_link() {
    let ops = Mock::real();
    if skip_unless_clones(&ops) {
        return;
    }
    let f = fx();
    let (a, h) = imported_one(&f, &ops);
    let lm = f.base.join("lmstudio/models");
    let ol = no_ollama(&f);
    let mut reg = f.store.load().unwrap();
    let opts = LinkOpts { publisher: Some("acme".into()), repo: Some("tiny-GGUF".into()), name: Some("tiny-q4".into()) };
    let mut plan = link::plan(&reg, &f.store, &ops, &ol, &h[..8], &Target::LmStudio, &opts, &Policy::auto(), &lm).unwrap();
    let dest = lm.join("acme/tiny-GGUF/tiny-q4.gguf");
    assert_eq!(plan.dest.as_deref(), Some(dest.as_path()));
    assert!(!lm.exists(), "dry run creates nothing");
    let cx = Ctx { store: &f.store, env: &f.env, ops: &ops, ollama: &ol, policy: Policy::auto() };
    let run = link::apply(&mut plan, &mut reg, &cx).unwrap();
    assert_eq!(plan.status, Status::Replaced);
    assert_eq!(fs::read(&dest).unwrap(), model_bytes(1));
    assert_ne!(ino(&dest), ino(&f.store.object_path(&h)), "a clone, not a hard link");
    let reg2 = f.store.load().unwrap();
    assert!(reg2.objects[&h].refs.iter().any(|r| r.path == dest && r.app == "lmstudio"));
    assert_eq!(reg2.objects[&h].refs.len(), 2);
    let recs = read_all(&f.env.journal_dir);
    let lr = recs.iter().find(|(r, _)| *r == run).unwrap();
    assert!(journal::latest(&lr.1).iter().any(|r| r.kind == Kind::Link && r.state == State::Committed && r.target == dest));
    // linking again never overwrites
    let again = link::plan(&reg2, &f.store, &ops, &ol, &h[..8], &Target::LmStudio, &opts, &Policy::auto(), &lm).unwrap();
    assert!(matches!(&again.status, Status::Skipped(r) if r.contains("already linked")), "{:?}", again.status);
    // a user-made file at the destination is never touched either
    let mine = lm.join("acme/tiny-GGUF/mine.gguf");
    fs::write(&mine, b"mine").unwrap();
    let o2 = LinkOpts { name: Some("mine".into()), ..opts.clone() };
    let clash = link::plan(&reg2, &f.store, &ops, &ol, &h[..8], &Target::LmStudio, &o2, &Policy::auto(), &lm).unwrap();
    assert!(matches!(&clash.status, Status::Skipped(r) if r.contains("never overwritten")));
    // undo: only the created link goes to the (mock) Trash; the app file, the object and my file stay
    let mut up = undo::plan(&f.env, &ops, &undo::Select::Run(&run)).unwrap();
    assert_eq!(up.items.len(), 1);
    assert!(undo::render_human(&up).contains("TRASH LINK"));
    undo::apply(&mut up, &f.env, &ops, None).unwrap();
    assert_eq!(*ops.trashed.borrow(), vec![dest.clone()]);
    assert!(a.exists() && mine.exists() && f.store.object_path(&h).exists());
    // a second undo has nothing left to do
    assert!(undo::plan(&f.env, &ops, &undo::Select::Run(&run)).unwrap().items.is_empty());
}

#[test]
fn undo_of_a_modified_link_leaves_it_alone() {
    let ops = Mock::real();
    if skip_unless_clones(&ops) {
        return;
    }
    let f = fx();
    let (_a, h) = imported_one(&f, &ops);
    let ol = no_ollama(&f);
    let mut reg = f.store.load().unwrap();
    let dir = f.base.join("llamacpp");
    let mut plan = link::plan(&reg, &f.store, &ops, &ol, &h, &Target::Path(dir.clone()), &LinkOpts::default(), &Policy::auto(), &Path::new("/unused")).unwrap();
    let cx = Ctx { store: &f.store, env: &f.env, ops: &ops, ollama: &ol, policy: Policy::auto() };
    let run = link::apply(&mut plan, &mut reg, &cx).unwrap();
    let dest = plan.dest.clone().unwrap();
    assert_eq!(dest.parent().unwrap(), dir);
    fs::write(&dest, model_bytes(7)).unwrap(); // the user edited it (new bytes, same inode)
    let mut up = undo::plan(&f.env, &ops, &undo::Select::Run(&run)).unwrap();
    undo::apply(&mut up, &f.env, &ops, None).unwrap();
    assert!(ops.trashed.borrow().is_empty());
    assert!(matches!(&up.items[0].status, Status::Skipped(r) if r.contains("modified")), "{:?}", up.items[0].status);
}

#[test]
fn link_to_ollama_uses_the_cli_then_dedups_the_blob() {
    let ops = Mock::real();
    if skip_unless_clones(&ops) {
        return;
    }
    let f = fx();
    let (_a, h) = imported_one(&f, &ops);
    let ol = no_ollama(&f);
    let mut reg = f.store.load().unwrap();
    let opts = LinkOpts { name: Some("tiny:q4".into()), ..Default::default() };
    let mut plan = link::plan(&reg, &f.store, &ops, &ol, &h, &Target::Ollama, &opts, &Policy::auto(), Path::new("/unused")).unwrap();
    assert!(ol.calls.borrow().is_empty(), "dry run never calls ollama");
    let obj = f.store.object_path(&h);
    assert_eq!(plan.ollama.as_ref().unwrap().modelfile, format!("FROM {}\n", obj.display()));
    let cx = Ctx { store: &f.store, env: &f.env, ops: &ops, ollama: &ol, policy: Policy::auto() };
    let run = link::apply(&mut plan, &mut reg, &cx).unwrap();
    assert_eq!(plan.status, Status::Replaced, "{:?}", plan.status);
    let calls = ol.calls.borrow();
    assert_eq!(calls.len(), 1);
    assert_eq!(calls[0], ("tiny:q4".to_string(), format!("FROM {}\n", obj.display())));
    // the blob Ollama made was replaced by a clone of the store object (journaled dedup record)
    let sha = sha256_file(&obj).unwrap();
    let blob = ol.models.join("blobs").join(format!("sha256-{sha}"));
    assert_eq!(fs::read(&blob).unwrap(), model_bytes(1));
    let recs = read_all(&f.env.journal_dir);
    let lr = recs.iter().find(|(r, _)| *r == run).unwrap();
    let rec = journal::latest(&lr.1).into_iter().find(|r| r.kind == Kind::Dedup && r.target == blob).expect("dedup record for the blob");
    assert_eq!((rec.state, rec.keeper.clone(), rec.method.as_str()), (State::Committed, obj.clone(), "clone"));
    assert_eq!(Some(ino(&blob)), rec.new_ino);
    assert!(f.store.load().unwrap().objects[&h].refs.iter().any(|r| r.app == "ollama" && r.path == blob));
    assert_eq!(f.store.load().unwrap().objects[&h].sha256.as_deref(), Some(sha.as_str()));
    // no Modelfile left behind
    assert!(fs::read_dir(f.store.tmp_dir()).unwrap().next().is_none());
}

#[test]
fn hugging_face_cache_is_not_a_link_target_and_bad_targets_are_rejected() {
    let e = link::parse_target("hf").unwrap_err().to_string();
    assert!(e.contains("not a link target") && e.contains("path"), "{e}");
    assert!(link::parse_target("nonsense").is_err());
    assert_eq!(link::parse_target("path:/x/y").unwrap(), Target::Path(PathBuf::from("/x/y")));
}

// ---- pull ---------------------------------------------------------------------------------

#[derive(Debug, Clone)]
struct Hit {
    path: String,
    range: Option<String>,
    auth: Option<String>,
}

struct Srv {
    base: String,
    hits: Arc<Mutex<Vec<Hit>>>,
    stop: Arc<AtomicBool>,
    handle: Option<std::thread::JoinHandle<()>>,
}

impl Drop for Srv {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::SeqCst);
        if let Some(h) = self.handle.take() {
            let _ = h.join();
        }
    }
}

struct SrvCfg {
    files: Vec<(String, Vec<u8>)>,
    /// API sha256 overrides (to simulate a mismatch)
    api_sha: HashMap<String, String>,
    /// omit lfs info from the API (checksum then comes from x-linked-etag)
    no_lfs: bool,
    ignore_range: bool,
}

fn sha_of(b: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    Sha256::digest(b).iter().map(|x| format!("{x:02x}")).collect()
}

fn serve(cfg: SrvCfg) -> Srv {
    let server = tiny_http::Server::http("127.0.0.1:0").unwrap();
    let base = format!("http://{}", server.server_addr().to_ip().unwrap());
    let hits: Arc<Mutex<Vec<Hit>>> = Arc::default();
    let stop = Arc::new(AtomicBool::new(false));
    let (h2, s2) = (hits.clone(), stop.clone());
    let handle = std::thread::spawn(move || {
        let hdr = |k: &str, v: &str| tiny_http::Header::from_bytes(k.as_bytes(), v.as_bytes()).unwrap();
        while !s2.load(Ordering::SeqCst) {
            let Ok(Some(req)) = server.recv_timeout(std::time::Duration::from_millis(50)) else { continue };
            let url = req.url().to_string();
            let path = url.split('?').next().unwrap().to_string();
            let find = |name: &'static str| req.headers().iter().find(|h| h.field.equiv(name)).map(|h| h.value.as_str().to_string());
            let (range, auth) = (find("Range"), find("Authorization"));
            h2.lock().unwrap().push(Hit { path: path.clone(), range: range.clone(), auth });
            if let Some(rest) = path.strip_prefix("/api/models/org/repo/revision/") {
                assert!(rest == "main" || rest == "v1", "{rest}");
                let sib: Vec<serde_json::Value> = cfg
                    .files
                    .iter()
                    .map(|(n, b)| {
                        let mut o = serde_json::json!({ "rfilename": n });
                        if !cfg.no_lfs {
                            let sha = cfg.api_sha.get(n).cloned().unwrap_or_else(|| sha_of(b));
                            o["size"] = b.len().into();
                            o["lfs"] = serde_json::json!({ "sha256": sha, "size": b.len(), "pointerSize": 134 });
                        }
                        o
                    })
                    .collect();
                let body = serde_json::json!({ "id": "org/repo", "siblings": sib }).to_string();
                let _ = req.respond(tiny_http::Response::from_string(body).with_header(hdr("Content-Type", "application/json")));
                continue;
            }
            let (name, via_cdn) = if let Some(n) = path.strip_prefix("/org/repo/resolve/main/") {
                (n.to_string(), false)
            } else if let Some(n) = path.strip_prefix("/cdn/") {
                (n.to_string(), true)
            } else {
                let _ = req.respond(tiny_http::Response::from_string("nope").with_status_code(404));
                continue;
            };
            let Some((_, bytes)) = cfg.files.iter().find(|(n, _)| *n == name) else {
                let _ = req.respond(tiny_http::Response::from_string("nope").with_status_code(404));
                continue;
            };
            if !via_cdn {
                // like the real Hub: redirect to a CDN path, advertising the LFS checksum
                let _ = req.respond(
                    tiny_http::Response::empty(302)
                        .with_header(hdr("Location", &format!("/cdn/{name}")))
                        .with_header(hdr("x-linked-etag", &format!("\"{}\"", sha_of(bytes)))),
                );
                continue;
            }
            let start = range
                .as_deref()
                .filter(|_| !cfg.ignore_range)
                .and_then(|r| r.strip_prefix("bytes="))
                .and_then(|r| r.strip_suffix('-'))
                .and_then(|n| n.parse::<usize>().ok());
            match start {
                Some(s) if s < bytes.len() => {
                    let resp = tiny_http::Response::from_data(bytes[s..].to_vec())
                        .with_status_code(206)
                        .with_header(hdr("Content-Range", &format!("bytes {s}-{}/{}", bytes.len() - 1, bytes.len())));
                    let _ = req.respond(resp);
                }
                Some(_) => {
                    let _ = req.respond(tiny_http::Response::empty(416));
                }
                None => {
                    let _ = req.respond(tiny_http::Response::from_data(bytes.clone()));
                }
            }
        }
    });
    Srv { base, hits, stop, handle: Some(handle) }
}

fn payload(n: usize) -> Vec<u8> {
    let mut v = b"GGUF\x03\0\0\0".to_vec();
    v.extend((0..n).map(|i| (i * 31 % 251) as u8));
    v
}

fn cfg(files: Vec<(&str, Vec<u8>)>) -> SrvCfg {
    SrvCfg { files: files.into_iter().map(|(n, b)| (n.to_string(), b)).collect(), api_sha: HashMap::new(), no_lfs: false, ignore_range: false }
}

fn pull_all(srv: &Srv, f: &Fx, ops: &dyn Ops, token: Option<&str>, file: Option<&str>, include: &[String]) -> (anyhow::Result<Vec<pull::Pulled>>, String) {
    let client = UreqHf::new(&srv.base, token.map(|t| t.to_string()));
    let plan = pull::plan(&client, "org/repo", "main", file, include).unwrap();
    let mut reg = f.store.load().unwrap();
    let mut out: Vec<u8> = vec![];
    let r = pull::execute(&plan, &client, &f.store, &mut reg, ops, &mut out);
    (r, String::from_utf8(out).unwrap())
}

fn parts(f: &Fx) -> Vec<PathBuf> {
    fs::read_dir(f.store.tmp_dir()).map(|rd| rd.filter_map(Result::ok).map(|e| e.path()).collect()).unwrap_or_default()
}

#[test]
fn pull_happy_path_verifies_sha_stores_object_and_never_prints_the_token() {
    let bytes = payload(300_000);
    let srv = serve(cfg(vec![("model.gguf", bytes.clone()), ("README.md", b"hello".to_vec())]));
    let f = fx();
    let (r, out) = pull_all(&srv, &f, &RealOps, Some("hf_SECRET_token"), None, &[]);
    let done = r.unwrap();
    assert_eq!(done.len(), 2);
    let h = blake3::hash(&bytes).to_hex().to_string();
    let obj = f.store.object_path(&h);
    assert_eq!(fs::read(&obj).unwrap(), bytes);
    assert_eq!(fs::metadata(&obj).unwrap().mode() & 0o7777, 0o444);
    let reg = f.store.load().unwrap();
    let o = &reg.objects[&h];
    assert_eq!((o.format.as_str(), o.sha256.as_deref()), ("gguf", Some(sha_of(&bytes).as_str())));
    assert_eq!(o.refs.len(), 1);
    assert_eq!((o.refs[0].app.as_str(), o.refs[0].label.as_str()), ("modelstore", "org/repo/model.gguf"));
    assert!(parts(&f).is_empty(), "no .part left");
    assert!(out.contains("sha256 verified"), "{out}");
    assert!(!out.contains("hf_SECRET_token"));
    // the token was sent as a bearer header to the API and the resolve URL
    let hits = srv.hits.lock().unwrap();
    assert!(hits.iter().any(|h| h.path.starts_with("/api/") && h.auth.as_deref() == Some("Bearer hf_SECRET_token")));
    assert!(!format!("{:?}", UreqHf::new("http://x", Some("hf_SECRET_token".into()))).contains("hf_SECRET_token"));
    // a gc leaves store-owned (pulled) objects alone
    assert!(gc_plan(&f.store, &reg).items.is_empty());
    assert!(verify(&f.store, &reg).problems.is_empty());
}

#[test]
fn pull_resumes_a_partial_file_with_a_range_request() {
    let bytes = payload(300_000);
    let srv = serve(cfg(vec![("model.gguf", bytes.clone())]));
    let f = fx();
    f.store.ensure_dirs().unwrap();
    let part = pull::part_path(&f.store, "org/repo", "main", "model.gguf");
    fs::write(&part, &bytes[..100_000]).unwrap();
    let (r, out) = pull_all(&srv, &f, &RealOps, None, Some("model.gguf"), &[]);
    r.unwrap();
    assert!(out.contains("resuming"), "{out}");
    let hits = srv.hits.lock().unwrap();
    assert!(hits.iter().any(|h| h.path.starts_with("/cdn/") && h.range.as_deref() == Some("bytes=100000-")), "{hits:?}");
    let h = blake3::hash(&bytes).to_hex().to_string();
    assert_eq!(fs::read(f.store.object_path(&h)).unwrap(), bytes);
    assert!(parts(&f).is_empty());
}

#[test]
fn pull_restarts_when_the_server_ignores_range() {
    let bytes = payload(200_000);
    let mut c = cfg(vec![("model.gguf", bytes.clone())]);
    c.ignore_range = true;
    let srv = serve(c);
    let f = fx();
    f.store.ensure_dirs().unwrap();
    fs::write(pull::part_path(&f.store, "org/repo", "main", "model.gguf"), &bytes[..5000]).unwrap();
    pull_all(&srv, &f, &RealOps, None, None, &[]).0.unwrap();
    assert_eq!(fs::read(f.store.object_path(&blake3::hash(&bytes).to_hex().to_string())).unwrap(), bytes);
}

#[test]
fn pull_rejects_a_sha_mismatch_and_keeps_nothing() {
    let bytes = payload(100_000);
    let mut c = cfg(vec![("model.gguf", bytes.clone())]);
    c.api_sha.insert("model.gguf".into(), "0".repeat(64));
    let srv = serve(c);
    let f = fx();
    let (r, _) = pull_all(&srv, &f, &RealOps, None, None, &[]);
    let e = r.unwrap_err().to_string();
    assert!(e.contains("mismatch") && e.contains("nothing was kept"), "{e}");
    assert!(parts(&f).is_empty(), "no .part left");
    assert!(f.store.disk_objects().is_empty());
    assert!(f.store.load().unwrap().objects.is_empty());
}

#[test]
fn pull_falls_back_to_x_linked_etag_when_the_api_has_no_lfs_info() {
    let bytes = payload(50_000);
    let mut c = cfg(vec![("model.gguf", bytes.clone())]);
    c.no_lfs = true;
    let srv = serve(c);
    let f = fx();
    let (r, out) = pull_all(&srv, &f, &RealOps, None, None, &[]);
    r.unwrap();
    assert!(out.contains("sha256 verified"), "{out}");
}

#[test]
fn pull_refuses_when_free_space_is_insufficient_before_downloading() {
    let srv = serve(cfg(vec![("model.gguf", payload(100_000))]));
    let f = fx();
    let ops = Mock { free: Some(1000), ..Mock::real() };
    let (r, _) = pull_all(&srv, &f, &ops, None, None, &[]);
    let e = r.unwrap_err().to_string();
    assert!(e.contains("not enough free space") && e.contains("nothing was downloaded"), "{e}");
    assert!(!srv.hits.lock().unwrap().iter().any(|h| h.path.contains("resolve") || h.path.starts_with("/cdn")), "no download was attempted");
    assert!(f.store.disk_objects().is_empty());
}

#[test]
fn pull_again_skips_what_the_store_already_has() {
    let bytes = payload(80_000);
    let srv = serve(cfg(vec![("model.gguf", bytes.clone())]));
    let f = fx();
    pull_all(&srv, &f, &RealOps, None, None, &[]).0.unwrap();
    let n = srv.hits.lock().unwrap().iter().filter(|h| h.path.starts_with("/cdn")).count();
    let (r, out) = pull_all(&srv, &f, &RealOps, None, None, &[]);
    assert!(r.unwrap()[0].already_in_store);
    assert!(out.contains("already in the store"));
    assert_eq!(srv.hits.lock().unwrap().iter().filter(|h| h.path.starts_with("/cdn")).count(), n);
    assert_eq!(f.store.load().unwrap().objects.len(), 1);
}

#[test]
fn pull_listing_filters_with_include_and_rejects_unknown_files() {
    let srv = serve(cfg(vec![("a-Q4.gguf", payload(10)), ("a-Q8.gguf", payload(20)), ("README.md", payload(5))]));
    let client = UreqHf::new(&srv.base, None);
    let p = pull::plan(&client, "org/repo", "main", None, &["*Q4*".into(), "README*".into()]).unwrap();
    assert_eq!(p.files.iter().map(|f| f.name.as_str()).collect::<Vec<_>>(), vec!["a-Q4.gguf", "README.md"]);
    assert_eq!(p.total_bytes, 8 + 10 + 8 + 5);
    let text = pull::render_plan(&p, Some(1 << 30));
    assert!(text.contains("Pass --yes") && text.contains("a-Q4.gguf"));
    assert!(pull::plan(&client, "org/repo", "main", Some("nope.gguf"), &[]).is_err());
    assert!(pull::plan(&client, "org/repo", "main", None, &["*.zip".into()]).is_err());
    // listing alone downloads nothing
    assert!(!srv.hits.lock().unwrap().iter().any(|h| h.path.contains("resolve") || h.path.starts_with("/cdn")));
}

#[test]
fn spec_parsing_globs_and_token_env() {
    assert_eq!(pull::parse_spec("hf:org/repo").unwrap(), ("org/repo".into(), None));
    assert_eq!(pull::parse_spec("hf:org/repo/sub/dir/m.gguf").unwrap(), ("org/repo".into(), Some("sub/dir/m.gguf".into())));
    assert!(pull::parse_spec("org/repo").is_err() && pull::parse_spec("hf:solo").is_err());
    assert!(pull::glob_match("*.gguf", "dir/x.gguf") && pull::glob_match("m?.bin", "m1.bin") && !pull::glob_match("*.gguf", "x.bin"));
    assert_eq!(pull::token_from(&|k| (k == "HF_TOKEN").then(|| " tok \n".to_string())).as_deref(), Some("tok"));
    assert_eq!(pull::token_from(&|_| Some("".into())), None);
    assert_eq!(pull::token_from(&|_| None), None);
}

#[test]
fn client_trait_is_object_safe() {
    fn _takes(_: &dyn HfClient) {}
}


// ---- source names, store labelling ---------------------------------------------------------

#[test]
fn pulled_objects_show_where_they_came_from_and_keep_the_header_name_separately() {
    let bytes = payload(100_000);
    let srv = serve(cfg(vec![("model.gguf", bytes.clone())]));
    let f = fx();
    pull_all(&srv, &f, &RealOps, None, None, &[]).0.unwrap();
    let h = blake3::hash(&bytes).to_hex().to_string();
    let mut reg = f.store.load().unwrap();
    assert_eq!(reg.objects[&h].source_name.as_deref(), Some("org/repo/model.gguf"));
    // a GGUF carries its own internal name; it must not replace the source name
    reg.objects.get_mut(&h).unwrap().header.name = Some("Smollm2 135M 8k Lc100K Mix1 Ep2".into());
    let l = ls(&f.store, &reg);
    assert_eq!(l.objects[0].source_name.as_deref(), Some("org/repo/model.gguf"));
    assert_eq!(l.objects[0].name.as_deref(), Some("Smollm2 135M 8k Lc100K Mix1 Ep2"));
    let json = serde_json::to_value(&l).unwrap();
    assert_eq!(json["objects"][0]["source_name"], "org/repo/model.gguf");
    assert_eq!(json["objects"][0]["name"], "Smollm2 135M 8k Lc100K Mix1 Ep2");
    let text = super::cmds::render_ls(&l);
    assert!(text.contains("org/repo/model.gguf") && text.contains("Smollm2 135M 8k Lc100K Mix1 Ep2") && text.contains("Header name"), "{text}");
    // `link` can still find it by the source name
    assert_eq!(reg.resolve("org/repo/model.gguf").unwrap(), h);
}

#[test]
fn old_registries_without_a_source_name_still_load_and_fall_back_to_the_ref_label() {
    let h = "ab".repeat(32);
    let old = format!(
        r#"{{"version":1,"objects":{{"{h}":{{"size":5,"format":"gguf","header":{{"arch":null,"name":"Internal Name","quant":null}},"sha256":null,"refs":[{{"path":"/x/obj","app":"modelstore","label":"HuggingFaceTB/SmolLM2/model.safetensors","linked_at":"t"}}]}}}}}}"#
    );
    let reg: Registry = serde_json::from_str(&old).unwrap();
    assert_eq!(reg.objects[&h].source_name, None);
    let f = fx();
    let l = ls(&f.store, &reg);
    assert_eq!(l.objects[0].source_name.as_deref(), Some("HuggingFaceTB/SmolLM2/model.safetensors"));
    assert_eq!(l.objects[0].name.as_deref(), Some("Internal Name"));
    // and a registry without the field serializes without it (format unchanged for old readers)
    assert!(!serde_json::to_string(&reg).unwrap().contains("source_name"));
}

#[test]
fn imported_objects_are_named_after_the_original_file() {
    let ops = Mock::real();
    if skip_unless_clones(&ops) {
        return;
    }
    let f = fx();
    let a = f.put("appA/Qwen-7B-Q4.gguf", 1);
    f.import(&ops);
    let h = hash_file(&a).unwrap();
    let reg = f.store.load().unwrap();
    assert_eq!(reg.objects[&h].source_name.as_deref(), Some("Qwen-7B-Q4.gguf"));
    assert_eq!(ls(&f.store, &reg).objects[0].source_name.as_deref(), Some("Qwen-7B-Q4.gguf"));
}

#[test]
fn scan_labels_store_objects_as_modelstore_with_the_registry_name() {
    let ops = Mock::real();
    if skip_unless_clones(&ops) {
        return;
    }
    let f = fx();
    let a = f.put("appA/Qwen-7B-Q4.gguf", 1);
    f.import(&ops);
    let h = hash_file(&a).unwrap();
    let scan_store = |f: &Fx| {
        let w = walk(&WalkConfig { roots: vec![f.base.clone()], min_size: 0, prune: vec![], keep_unknown: false });
        let mut inv = Inventory::from_walk(w);
        for s in crate::sources::default_sources(&f.store.root).into_iter().filter(|s| s.name() == "modelstore") {
            s.annotate(&mut inv);
        }
        inv.finish(true, &mut HashCache::load(None));
        inv
    };
    let inv = scan_store(&f);
    let rep = crate::report::build(&inv);
    let row = rep.files.iter().find(|r| r.path == f.store.object_path(&h).display().to_string()).unwrap();
    assert_eq!(row.app, "modelstore", "{row:?}");
    assert_eq!(row.model, "Qwen-7B-Q4.gguf");
    assert!(row.refs.iter().any(|r| r.starts_with("modelstore:")));
    // without a registry the object is still labelled, by its hash
    fs::remove_file(f.store.registry_path()).unwrap();
    let rep = crate::report::build(&scan_store(&f));
    let row = rep.files.iter().find(|r| r.path == f.store.object_path(&h).display().to_string()).unwrap();
    assert_eq!(row.app, "modelstore");
    assert_ne!(row.model, "unknown");
}

// ---- undo of a link: empty folders, summary ------------------------------------------------

fn do_link(f: &Fx, ops: &Mock, target: Target, opts: &LinkOpts, lm: &Path) -> (String, PathBuf, String) {
    let ol = no_ollama(f);
    let mut reg = f.store.load().unwrap();
    let h = reg.objects.keys().next().unwrap().clone();
    let mut plan = link::plan(&reg, &f.store, ops, &ol, &h, &target, opts, &Policy::auto(), lm).unwrap();
    let cx = Ctx { store: &f.store, env: &f.env, ops, ollama: &ol, policy: Policy::auto() };
    let run = link::apply(&mut plan, &mut reg, &cx).unwrap();
    assert_eq!(plan.status, Status::Replaced, "{:?}", plan.status);
    (run, plan.dest.clone().unwrap(), h)
}

fn lm_opts() -> LinkOpts {
    LinkOpts { publisher: Some("bartowski".into()), repo: Some("SmolLM2-GGUF".into()), name: Some("smol-q4".into()) }
}

#[test]
fn undo_of_a_link_removes_the_folders_the_link_created_but_never_the_root() {
    let ops = Mock { remove_trashed: true, ..Mock::real() };
    if skip_unless_clones(&ops) {
        return;
    }
    let f = fx();
    imported_one(&f, &ops);
    let lm = f.base.join("lmstudio/models"); // does not exist yet
    let (run, dest, _) = do_link(&f, &ops, Target::LmStudio, &lm_opts(), &lm);
    assert!(dest.is_file());
    let recs = read_all(&f.env.journal_dir);
    let created: Vec<PathBuf> = journal::latest(&recs.iter().find(|(r, _)| *r == run).unwrap().1).into_iter().find(|r| r.kind == Kind::Link).unwrap().created_dirs.unwrap();
    assert_eq!(created, vec![lm.join("bartowski/SmolLM2-GGUF"), lm.join("bartowski")], "deepest first, root excluded");
    let mut up = undo::plan(&f.env, &ops, &undo::Select::Run(&run)).unwrap();
    let text = undo::render_human(&up);
    assert!(!text.contains("free ?") && text.contains("extra disk needed 0 B."), "{text}");
    undo::apply(&mut up, &f.env, &ops, None).unwrap();
    assert!(!dest.exists());
    assert!(!lm.join("bartowski").exists(), "created folders are gone");
    assert!(lm.exists(), "the models root stays");
    let text = undo::render_human(&up);
    assert!(!text.contains("free ?") && text.contains("extra disk needed 0 B."), "{text}");
}

#[test]
fn undo_of_a_link_keeps_folders_that_existed_or_are_not_empty() {
    let ops = Mock { remove_trashed: true, ..Mock::real() };
    if skip_unless_clones(&ops) {
        return;
    }
    let f = fx();
    imported_one(&f, &ops);
    let lm = f.base.join("lmstudio/models");
    // the publisher folder already existed and holds another model
    fs::create_dir_all(lm.join("bartowski/Other-GGUF")).unwrap();
    fs::write(lm.join("bartowski/Other-GGUF/other.gguf"), b"x").unwrap();
    let (run, dest, _) = do_link(&f, &ops, Target::LmStudio, &lm_opts(), &lm);
    // the user drops a file next to the link
    fs::write(dest.parent().unwrap().join("notes.txt"), b"mine").unwrap();
    let mut up = undo::plan(&f.env, &ops, &undo::Select::Run(&run)).unwrap();
    undo::apply(&mut up, &f.env, &ops, None).unwrap();
    assert!(!dest.exists());
    assert!(dest.parent().unwrap().join("notes.txt").exists(), "a folder with other content stays");
    assert!(lm.join("bartowski/Other-GGUF/other.gguf").exists());

    // second link: the repo folder is new, the publisher folder pre-exists -> only the repo folder goes
    let f2 = fx();
    imported_one(&f2, &ops);
    let lm2 = f2.base.join("lm/models");
    fs::create_dir_all(lm2.join("bartowski")).unwrap();
    let (run2, dest2, _) = do_link(&f2, &ops, Target::LmStudio, &lm_opts(), &lm2);
    let mut up = undo::plan(&f2.env, &ops, &undo::Select::Run(&run2)).unwrap();
    undo::apply(&mut up, &f2.env, &ops, None).unwrap();
    assert!(!dest2.parent().unwrap().exists());
    assert!(lm2.join("bartowski").exists(), "a folder that existed before the link is never removed");
}

#[test]
fn undo_of_a_path_link_never_removes_the_given_directory() {
    let ops = Mock { remove_trashed: true, ..Mock::real() };
    if skip_unless_clones(&ops) {
        return;
    }
    let f = fx();
    imported_one(&f, &ops);
    let dir = f.base.join("models/llamacpp"); // created by the link
    let (run, dest, _) = do_link(&f, &ops, Target::Path(dir.clone()), &LinkOpts::default(), Path::new("/unused"));
    let mut up = undo::plan(&f.env, &ops, &undo::Select::Run(&run)).unwrap();
    undo::apply(&mut up, &f.env, &ops, None).unwrap();
    assert!(!dest.exists());
    assert!(dir.is_dir(), "the user-given directory stays");
}

#[test]
fn failed_link_does_not_leave_new_empty_folders_behind() {
    let ops = Mock::real(); // the import must really clone, so this needs a clone-capable temp dir
    if skip_unless_clones(&ops) {
        return;
    }
    let f = fx();
    imported_one(&f, &ops);
    let lm = f.base.join("lmstudio/models");
    let ol = no_ollama(&f);
    let mut reg = f.store.load().unwrap();
    let h = reg.objects.keys().next().unwrap().clone();
    let mut plan = link::plan(&reg, &f.store, &ops, &ol, &h, &Target::LmStudio, &lm_opts(), &Policy::auto(), &lm).unwrap();
    // the clone is refused after the plan was made (e.g. the volume changed under us)
    let refusing = Mock { clone_ok: false, ..Mock::real() };
    let cx = Ctx { store: &f.store, env: &f.env, ops: &refusing, ollama: &ol, policy: Policy::auto() };
    link::apply(&mut plan, &mut reg, &cx).unwrap();
    assert!(matches!(&plan.status, Status::Skipped(r) if r.contains("cannot clone")), "{:?}", plan.status);
    assert!(!lm.join("bartowski").exists());
}


// ---- hard links where clones are unavailable -------------------------------------------------

fn no_clone_mock() -> Mock {
    Mock { clone_ok: false, ..Mock::real() }
}

#[test]
fn link_to_lmstudio_without_clones_needs_the_hard_link_opt_in() {
    let real = Mock::real();
    if skip_unless_clones(&real) {
        return;
    }
    let f = fx();
    let (_a, h) = imported_one(&f, &real);
    let lm = f.base.join("lmstudio/models");
    let ol = no_ollama(&f);
    let reg = f.store.load().unwrap();
    let ops = no_clone_mock();
    let opts = LinkOpts { name: Some("m".into()), ..Default::default() };
    // LM Studio files are not content-addressed: auto alone refuses
    let p = link::plan(&reg, &f.store, &ops, &ol, &h, &Target::LmStudio, &opts, &Policy::auto(), &lm).unwrap();
    assert!(matches!(&p.status, Status::Skipped(r) if r == "filesystem cannot clone; hard link needs --allow-hardlink"), "{:?}", p.status);
    assert_eq!(p.method, None);
    // with the opt-in (or --method hardlink) it hard-links, and the object stays read-only
    for policy in [Policy::new(crate::method::MethodChoice::Auto, true), Policy::new(crate::method::MethodChoice::Hardlink, false)] {
        let ops = no_clone_mock(); // fresh: it records what the fake Trash received
        let f2 = fx();
        let (_a2, h2) = imported_one(&f2, &real);
        let mut reg = f2.store.load().unwrap();
        let lm2 = f2.base.join("lmstudio/models");
        let mut plan = link::plan(&reg, &f2.store, &ops, &ol, &h2, &Target::LmStudio, &opts, &policy, &lm2).unwrap();
        assert_eq!(plan.method, Some(crate::dedup::Method::Hardlink));
        assert!(link::render_human(&plan).contains("Hard link to"));
        let cx = Ctx { store: &f2.store, env: &f2.env, ops: &ops, ollama: &ol, policy };
        let run = link::apply(&mut plan, &mut reg, &cx).unwrap();
        assert_eq!(plan.status, Status::Replaced, "{:?}", plan.status);
        let (dest, obj) = (plan.dest.clone().unwrap(), f2.store.object_path(&h2));
        assert_eq!(ino(&dest), ino(&obj), "the link and the store object are one file");
        assert_eq!(fs::metadata(&obj).unwrap().mode() & 0o7777, 0o444, "the object stays read-only");
        let rec = journal::latest(&read_all(&f2.env.journal_dir).into_iter().find(|(r, _)| *r == run).unwrap().1).into_iter().next().unwrap();
        assert_eq!((rec.kind, rec.method.as_str()), (Kind::Link, "hardlink"));
        // undo moves only the link's name to the Trash; the object is untouched
        let mut up = undo::plan(&f2.env, &ops, &undo::Select::Run(&run)).unwrap();
        undo::apply(&mut up, &f2.env, &ops, None).unwrap();
        assert_eq!(ops.trashed.borrow().as_slice(), &[dest.clone()]);
        assert!(f2.store.object_path(&h2).is_file());
    }
}

#[test]
fn link_to_ollama_without_clones_hard_links_the_blob_to_the_store_object() {
    let real = Mock::real();
    if skip_unless_clones(&real) {
        return;
    }
    let f = fx();
    let (_a, h) = imported_one(&f, &real);
    let ol = no_ollama(&f);
    let mut reg = f.store.load().unwrap();
    let ops = no_clone_mock();
    let opts = LinkOpts { name: Some("tiny:q4".into()), ..Default::default() };
    // Ollama blobs are content-addressed, so plain `auto` is enough
    let mut plan = link::plan(&reg, &f.store, &ops, &ol, &h, &Target::Ollama, &opts, &Policy::auto(), Path::new("/unused")).unwrap();
    assert_eq!(plan.status, Status::Planned, "{:?}", plan.status);
    assert_eq!(plan.method, Some(crate::dedup::Method::Hardlink));
    let cx = Ctx { store: &f.store, env: &f.env, ops: &ops, ollama: &ol, policy: Policy::auto() };
    let run = link::apply(&mut plan, &mut reg, &cx).unwrap();
    assert_eq!(plan.status, Status::Replaced, "{:?}", plan.status);
    let obj = f.store.object_path(&h);
    let blob = ol.models.join("blobs").join(format!("sha256-{}", sha256_file(&obj).unwrap()));
    assert_eq!(ino(&blob), ino(&obj), "Ollama's blob is now the store object's inode");
    assert_eq!(fs::read(&blob).unwrap(), model_bytes(1));
    assert_eq!(fs::metadata(&obj).unwrap().mode() & 0o7777, 0o444);
    let recs = read_all(&f.env.journal_dir);
    let lr = recs.iter().find(|(r, _)| *r == run).unwrap();
    let rec = journal::latest(&lr.1).into_iter().find(|r| r.kind == Kind::Dedup && r.target == blob).unwrap();
    assert_eq!((rec.method.as_str(), rec.state, rec.orig_mode), ("hardlink", State::Committed, 0o644));
    // undo: Ollama's blob is an independent 0644 copy again, the object stays read-only
    let mut up = undo::plan(&f.env, &ops, &undo::Select::Run(&run)).unwrap();
    undo::apply(&mut up, &f.env, &ops, None).unwrap();
    assert_ne!(ino(&blob), ino(&obj));
    assert_eq!(fs::metadata(&blob).unwrap().mode() & 0o7777, 0o644);
    assert_eq!(fs::metadata(&obj).unwrap().mode() & 0o7777, 0o444);
    assert_eq!(fs::read(&blob).unwrap(), model_bytes(1));
}

#[test]
fn link_to_ollama_on_a_volume_with_neither_method_runs_nothing() {
    let real = Mock::real();
    if skip_unless_clones(&real) {
        return;
    }
    let f = fx();
    let (_a, h) = imported_one(&f, &real);
    let ol = no_ollama(&f);
    let reg = f.store.load().unwrap();
    let ops = Mock { clone_ok: false, hardlink_ok: false, ..Mock::real() };
    let p = link::plan(&reg, &f.store, &ops, &ol, &h, &Target::Ollama, &LinkOpts::default(), &Policy::auto(), Path::new("/unused")).unwrap();
    assert!(matches!(&p.status, Status::Skipped(r) if r.contains("nothing was run") && r.contains("neither clone nor hard link")), "{:?}", p.status);
}
