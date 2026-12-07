//! Phase 2: plan and apply safe deduplication of exact-duplicate files.
//!
//! The plan is pure data (`Plan`), built from a finished `Inventory`; `apply` mutates the
//! filesystem one target at a time through the journaled transaction in `txn`.
//!
//! INVARIANT (see `txn`): the target path always exists with identical content at every step.
use crate::hashing::hash_file;
use crate::inventory::{Inventory, PhysFile};
use crate::journal::{self, base_record, tmp_name, Env, Journal, Kind, State};
use crate::method::{cas_kind, choose, pair_is_write_once, Cas, Policy};
use crate::ops::{copy_metadata, protect, Ops};
use crate::plat;
use crate::report::{gib, short};
use crate::sources::is_partial_name;
use crate::txn::{swap_with, Crash, CrashPoint, Swap};
use crate::walker;
use anyhow::{anyhow, Result};
use comfy_table::{presets::UTF8_FULL_CONDENSED, ContentArrangement, Table};
use serde::Serialize;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Serialize)]
pub struct FileRef {
    pub path: PathBuf,
    pub dev: u64,
    pub ino: u64,
    pub size: u64,
    pub mtime_ns: i64,
}

pub use crate::method::Method;

#[derive(Debug, Clone, PartialEq, Serialize)]
#[serde(tag = "status", content = "detail", rename_all = "snake_case")]
pub enum Status {
    Planned,
    Replaced,
    Skipped(String),
    Failed(String),
}

#[derive(Debug, Clone, Serialize)]
pub struct Target {
    pub file: FileRef,
    pub method: Option<Method>,
    pub status: Status,
    /// Bytes replacing this file frees: its private (unshared) bytes when the filesystem can
    /// say, else its whole size.
    pub reclaim_bytes: u64,
    /// `reclaim_bytes` is measured (false: an upper bound, the filesystem cannot tell).
    pub reclaim_exact: bool,
}

#[derive(Debug, Clone, Serialize)]
pub struct Group {
    pub hash: String,
    pub size: u64,
    pub keeper: FileRef,
    pub keeper_reason: String,
    pub targets: Vec<Target>,
}

#[derive(Debug, Clone, Serialize)]
pub struct OtherSkip {
    pub path: PathBuf,
    pub reason: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct Plan {
    pub groups: Vec<Group>,
    pub other_skips: Vec<OtherSkip>,
    pub policy: Policy,
    pub min_size: u64,
    pub applied: bool,
    pub run_id: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct Summary {
    pub groups: usize,
    /// Planned (dry run) or replaced (applied).
    pub replaced: usize,
    pub skipped: usize,
    pub failed: usize,
    pub bytes: u64,
    /// `bytes` is exact (false: at most this much; the filesystem cannot report shared blocks).
    pub bytes_exact: bool,
    pub methods: BTreeMap<String, usize>,
}

impl Plan {
    pub fn summary(&self) -> Summary {
        let mut s = Summary { groups: self.groups.len(), replaced: 0, skipped: 0, failed: 0, bytes: 0, bytes_exact: true, methods: BTreeMap::new() };
        for g in &self.groups {
            for t in &g.targets {
                match &t.status {
                    Status::Planned | Status::Replaced => {
                        s.replaced += 1;
                        s.bytes += t.reclaim_bytes;
                        s.bytes_exact &= t.reclaim_exact;
                        if let Some(m) = t.method {
                            *s.methods.entry(m.name().to_string()).or_default() += 1;
                        }
                    }
                    Status::Skipped(_) => s.skipped += 1,
                    Status::Failed(_) => s.failed += 1,
                }
            }
        }
        s.skipped += self.other_skips.len();
        s
    }
}

// ---- planning -------------------------------------------------------------------------

pub(crate) fn fref(f: &PhysFile) -> FileRef {
    FileRef { path: f.canonical.clone(), dev: f.dev, ino: f.ino, size: f.size, mtime_ns: f.mtime_ns }
}

/// Re-stat a file and compare with what the scan saw. Returns the fresh metadata.
pub(crate) fn restat(f: &FileRef) -> Result<plat::Stat, String> {
    let md = fs::symlink_metadata(&f.path).map_err(|e| format!("is gone or unreadable ({e})"))?;
    if md.file_type().is_symlink() || !md.is_file() {
        return Err("is no longer a regular file".into());
    }
    if walker::dataless(&md) {
        return Err("is a cloud placeholder (not downloaded)".into());
    }
    let st = plat::stat_of(&md, &f.path, false).map_err(|e| format!("is gone or unreadable ({e})"))?;
    if st.dev != f.dev || st.ino != f.ino || st.size != f.size || st.mtime_ns != f.mtime_ns {
        return Err("changed since scan (size, mtime or inode differ)".into());
    }
    Ok(st)
}

/// Owned by a content-addressed store: an Ollama or Hugging Face blob (or a Hugging Face
/// snapshot copy, which a Windows cache holds instead of a symlink). Those apps verify digests
/// and never rewrite such a file in place, so it is the safest one to keep. Blobs rank above
/// snapshot copies.
fn cas_app(f: &PhysFile) -> Option<&'static str> {
    match cas_kind(&f.canonical) {
        Some(Cas::Blob) => return Some(if f.refs.iter().any(|r| r.app == "hf") || f.canonical.to_string_lossy().contains("models--") { "Hugging Face blob" } else { "Ollama blob" }),
        Some(Cas::HfSnapshot) => return Some("Hugging Face snapshot copy"),
        _ => {}
    }
    let in_blobs = f.canonical.parent().and_then(|p| p.file_name()).map(|n| n == "blobs").unwrap_or(false);
    if !in_blobs {
        return None;
    }
    f.refs.iter().map(|r| r.app.as_str()).find(|a| *a == "ollama" || *a == "hf").map(|a| if a == "hf" { "Hugging Face blob" } else { "Ollama blob" })
}

/// Keeper preference among content-addressed files: blobs before snapshot copies.
fn cas_rank(f: &PhysFile) -> u8 {
    match cas_app(f) {
        Some("Hugging Face snapshot copy") => 1,
        Some(_) => 0,
        None => 2,
    }
}

/// An object of the modelstore store in use (labelled by the store source plugin).
/// Decided by identity and location, never by permissions or uid: either the store source
/// labelled it, or its path has the shape `<root>/objects/blake3/<2 hex>/<64 hex>` beside a
/// `registry.json`.
pub fn is_store_object(f: &PhysFile) -> bool {
    f.refs.iter().any(|r| r.app == crate::sources::store::APP) || looks_like_store_object(&f.canonical)
}

fn looks_like_store_object(p: &Path) -> bool {
    let hex = |s: &std::ffi::OsStr, n: usize| s.len() == n && s.to_string_lossy().bytes().all(|b| b.is_ascii_hexdigit());
    let comps: Vec<_> = p.components().rev().take(4).map(|c| c.as_os_str()).collect();
    if comps.len() < 4 || !hex(comps[0], 64) || !hex(comps[1], 2) || comps[2] != "blake3" || comps[3] != "objects" {
        return false;
    }
    p.ancestors().nth(4).map(|root| root.join("registry.json").is_file()).unwrap_or(false)
}

/// The owner's intent from the mode alone: no write bit for anyone, or an immutable flag. This
/// does not depend on who is running, so it holds for root too (root passes `access(W_OK)` on a
/// 0444 file, which says nothing about whether the file was meant to change).
pub(crate) fn read_only_intent(mode: u32, immutable: bool) -> bool {
    mode & 0o222 == 0 || immutable
}

/// Read-only (by intent) or owned by someone else: dedup could never replace this file, so it
/// is only useful as a keeper.
fn unreplaceable(f: &PhysFile) -> bool {
    match plat::stat(&f.canonical) {
        Ok(m) => read_only_intent(m.mode, plat::immutable(&f.canonical)) || !m.mine,
        Err(_) => false,
    }
}

/// Keeper rule: (1) an object of the modelstore store, else (2) a read-only file (it cannot be
/// a target, so keeping it loses nothing), else (3) a content-addressed app blob, else
/// (4) oldest mtime, (5) path order. Returns the index into `files` and the reason.
pub fn pick_keeper(files: &[&PhysFile]) -> (usize, String) {
    let key = |i: usize| {
        let f = files[i];
        (!is_store_object(f), !unreplaceable(f), cas_rank(f), f.mtime_ns, f.canonical.clone())
    };
    let best = (0..files.len()).min_by_key(|&i| key(i)).unwrap_or(0);
    let f = files[best];
    let reason = if is_store_object(f) {
        "modelstore store object".to_string()
    } else if unreplaceable(f) {
        "read-only file (cannot be replaced)".to_string()
    } else if let Some(app) = cas_app(f) {
        format!("content-addressed store ({app})")
    } else {
        let tied = files.iter().filter(|x| x.mtime_ns == f.mtime_ns).count() > 1;
        if tied { "oldest mtime (tie: path order)".into() } else { "oldest mtime".into() }
    };
    (best, reason)
}

/// What replacing `f` by a clone of `keeper` would free.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Reclaim {
    pub bytes: u64,
    /// `bytes` is measured, not an upper bound.
    pub exact: bool,
    /// Already shares its blocks with the keeper (a clone): nothing to swap.
    pub shared: bool,
}

pub fn reclaim_of(keeper: &PhysFile, f: &PhysFile) -> Reclaim {
    let s = f.share.unwrap_or_default();
    let k = keeper.share.unwrap_or_default();
    let Some(private) = s.private_bytes else { return Reclaim { bytes: f.size, exact: false, shared: false } };
    let private = private.min(f.size);
    // Same clone family (macOS), or no family information at all (Linux FIEMAP): every byte of
    // the file is shared, so a swap would free nothing.
    let family = match (s.clone_id, k.clone_id) {
        (Some(a), Some(b)) => a == b,
        _ => s.clone_id.is_none(),
    };
    Reclaim { bytes: private, exact: true, shared: private == 0 && family }
}

/// Pairs of inodes that earlier, still-committed dedup runs already made share storage, so a
/// second run does not re-clone them (and does not swap keeper and target roles).
pub(crate) struct Linked {
    comp: HashMap<(u64, u64), usize>,
    run: HashMap<(u64, u64), String>,
}

impl Linked {
    pub(crate) fn empty() -> Linked {
        Linked { comp: HashMap::new(), run: HashMap::new() }
    }

    pub(crate) fn load(dir: &Path) -> Linked {
        let all = journal::read_all(dir);
        let mut undone: HashSet<(String, PathBuf)> = HashSet::new();
        let mut committed = Vec::new();
        for (_, recs) in &all {
            for r in journal::latest(recs) {
                if r.state != State::Committed {
                    continue;
                }
                match r.kind {
                    Kind::Undo => {
                        if let Some(rr) = &r.ref_run {
                            undone.insert((rr.clone(), r.target.clone()));
                        }
                    }
                    Kind::Dedup | Kind::Link => committed.push(r),
                    Kind::Import => {}
                }
            }
        }
        let mut l = Linked { comp: HashMap::new(), run: HashMap::new() };
        let mut next = 0usize;
        for r in committed {
            if r.method != "clone" || undone.contains(&(r.run.clone(), r.target.clone())) {
                continue;
            }
            let (Some(k), Some(n)) = (r.keeper_ino, r.new_ino) else { continue };
            let (a, b) = ((r.dev, k), (r.dev, n));
            let (ca, cb) = (l.comp.get(&a).copied(), l.comp.get(&b).copied());
            let c = match (ca, cb) {
                (Some(x), Some(y)) if x != y => {
                    for v in l.comp.values_mut() {
                        if *v == y {
                            *v = x;
                        }
                    }
                    x
                }
                (Some(x), _) | (_, Some(x)) => x,
                (None, None) => {
                    next += 1;
                    next
                }
            };
            l.comp.insert(a, c);
            l.comp.insert(b, c);
            l.run.entry(b).or_insert_with(|| r.run.clone());
        }
        l
    }

    fn shared(&self, dev: u64, a: u64, b: u64) -> Option<String> {
        let (ca, cb) = (self.comp.get(&(dev, a))?, self.comp.get(&(dev, b))?);
        if ca != cb {
            return None;
        }
        Some(self.run.get(&(dev, b)).or_else(|| self.run.get(&(dev, a))).cloned().unwrap_or_default())
    }
}

pub fn build_plan(inv: &Inventory, env: &Env, ops: &dyn Ops, policy: &Policy, min_size: u64) -> Plan {
    let linked = Linked::load(&env.journal_dir);
    let mut other_skips: Vec<OtherSkip> = inv
        .files
        .iter()
        .filter(|f| f.is_dir)
        .map(|f| OtherSkip { path: f.canonical.clone(), reason: "Core ML directory model (out of scope for now)".into() })
        .collect();
    other_skips.sort_by(|a, b| a.path.cmp(&b.path));

    let mut groups = Vec::new();
    for g in &inv.dup_groups {
        let members: Vec<&PhysFile> = g.files.iter().map(|&i| &inv.files[i]).filter(|f| !f.is_dir).collect();
        if members.len() < 2 {
            continue;
        }
        let (ki, keeper_reason) = pick_keeper(&members);
        let keeper = fref(members[ki]);
        let keeper_problem = restat(&keeper).err().map(|e| format!("keeper {e}"));
        let keeper_dev = ops.device_id(&keeper.path, keeper.dev);
        let mut targets: Vec<Target> = Vec::new();
        for (i, f) in members.iter().enumerate() {
            if i == ki {
                continue;
            }
            let file = fref(f);
            let reclaim = reclaim_of(members[ki], f);
            let decision = match &keeper_problem {
                Some(p) => Err(p.clone()),
                None if is_store_object(f) => Err("modelstore store object (never replaced)".into()),
                None => plan_target(&file, &keeper, keeper_dev, &linked, ops, policy).and_then(|m| {
                    if reclaim.shared {
                        Err("already shared (clone): its data blocks are already shared, nothing to reclaim".to_string())
                    } else {
                        Ok(m)
                    }
                }),
            };
            let (method, status) = match decision {
                Ok(m) => (Some(m), Status::Planned),
                Err(why) => (None, Status::Skipped(why)),
            };
            targets.push(Target { file, method, status, reclaim_bytes: reclaim.bytes, reclaim_exact: reclaim.exact });
        }
        targets.sort_by(|a, b| a.file.path.cmp(&b.file.path));
        groups.push(Group { hash: g.hash.clone(), size: g.size, keeper, keeper_reason, targets });
    }
    groups.sort_by(|a, b| b.size.cmp(&a.size).then(a.hash.cmp(&b.hash)));
    Plan { groups, other_skips, policy: *policy, min_size, applied: false, run_id: None }
}

pub(crate) fn plan_target(
    file: &FileRef,
    keeper: &FileRef,
    keeper_dev: u64,
    linked: &Linked,
    ops: &dyn Ops,
    policy: &Policy,
) -> Result<Method, String> {
    let name = file.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
    if is_partial_name(&name) {
        return Err("incomplete download (.incomplete)".into());
    }
    let md = restat(file).map_err(|e| format!("target {e}"))?;
    if let Some(run) = linked.shared(file.dev, keeper.ino, file.ino) {
        return Err(format!("already deduplicated (shares storage with the keeper; run {run})"));
    }
    if md.nlink > 1 {
        return Err(format!("target has {} hard links; replacing one name would not free space", md.nlink));
    }
    if !md.mine {
        return Err("not owned by the current user".into());
    }
    let parent = file.path.parent().unwrap_or(Path::new("/"));
    if read_only_intent(md.mode, ops.is_immutable(&file.path)) {
        return Err("file not writable by the user (read-only by mode or immutable flag, even for root)".into());
    }
    if !ops.can_write(&file.path) {
        return Err("file not writable by the user".into());
    }
    if !ops.can_write(parent) {
        return Err("directory not writable by the user".into());
    }
    if ops.device_id(&file.path, file.dev) != keeper_dev {
        return Err("on a different filesystem than the keeper (never across filesystems)".into());
    }
    choose(&ops.capability(parent), policy, pair_is_write_once(&keeper.path, &file.path))
}

// ---- applying -------------------------------------------------------------------------

pub struct ApplyOptions {
    /// Skip the pre-swap re-hash (the re-stat still happens).
    pub trust_cache: bool,
    pub crash: Option<CrashPoint>,
}

/// What is remembered about one keeper while its targets are replaced one after the other.
#[derive(Default)]
pub struct KeeperMemo {
    /// Result of the one re-hash of the keeper.
    verified: Option<Result<(), String>>,
    /// Hard links: the keeper's mode and name count BEFORE the first link of this keeper, so every
    /// record carries the true original even though the first link already write-protected it.
    before_link: Option<(u32, u64)>,
}

/// Perform the plan. The caller holds the global lock and has run crash recovery.
pub fn apply(plan: &mut Plan, env: &Env, ops: &dyn Ops, opts: &ApplyOptions) -> Result<String> {
    let run = journal::new_run_id();
    let mut j = Journal::open(&env.journal_dir, &run);
    plan.run_id = Some(run.clone());
    plan.applied = true;
    let policy = plan.policy;
    for g in &mut plan.groups {
        let mut keeper_ok = KeeperMemo::default();
        for t in &mut g.targets {
            let Some(planned) = t.method.filter(|_| t.status == Status::Planned) else { continue };
            let fallback = policy.fallback_to_hardlink(pair_is_write_once(&g.keeper.path, &t.file.path));
            match apply_one(&run, &mut j, ops, opts, fallback, &g.hash, &g.keeper, &mut keeper_ok, &t.file, planned) {
                Ok((st, m)) => {
                    t.method = Some(m);
                    t.status = st;
                }
                Err(c) => return Err(anyhow!(c)),
            }
        }
    }
    Ok(run)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn apply_one(
    run: &str,
    j: &mut Journal,
    ops: &dyn Ops,
    opts: &ApplyOptions,
    fallback_hardlink: bool,
    hash: &str,
    keeper: &FileRef,
    keeper_ok: &mut KeeperMemo,
    target: &FileRef,
    planned: Method,
) -> Result<(Status, Method), Crash> {
    let skip = |s: String| Ok((Status::Skipped(s), planned));
    let fail = |s: String| Ok((Status::Failed(s), planned));
    // 2. re-stat both; unless --trust-cache, re-hash both now
    let tmd = match restat(target) {
        Ok(m) => m,
        Err(e) => return skip(format!("target {e}")),
    };
    let kmd = match restat(keeper) {
        Ok(m) => m,
        Err(e) => return skip(format!("keeper {e}")),
    };
    if !opts.trust_cache {
        let k = keeper_ok.verified.get_or_insert_with(|| match hash_file(&keeper.path) {
            Ok(h) if h == hash => Ok(()),
            Ok(_) => Err("keeper changed since scan (hash differs)".to_string()),
            Err(e) => Err(format!("cannot hash keeper: {e}")),
        });
        if let Err(e) = k {
            return skip(e.clone());
        }
        match hash_file(&target.path) {
            Ok(h) if h == hash => {}
            Ok(_) => return skip("changed since scan (hash differs)".into()),
            Err(e) => return skip(format!("cannot hash target: {e}")),
        }
    }
    // 3. create the clone/link at a temp path in the target's own directory
    let tmp = tmp_name(&target.path, run);
    let mut method = planned;
    let made = match planned {
        Method::Clone => match ops.clone_file(&keeper.path, &tmp) {
            Ok(()) => Ok(()),
            Err(e) if fallback_hardlink => {
                let _ = fs::remove_file(&tmp);
                method = Method::Hardlink;
                ops.hard_link(&keeper.path, &tmp).map_err(|e2| format!("clone failed ({e}); hard link failed: {e2}"))
            }
            Err(e) => return skip(format!("filesystem does not support clones here ({e})")),
        },
        Method::Hardlink => ops.hard_link(&keeper.path, &tmp).map_err(|e| format!("hard link failed: {e}")),
    };
    if let Err(e) = made {
        let _ = fs::remove_file(&tmp);
        return fail(e);
    }
    // 4. permissions, mtime, xattrs. A hard link IS the keeper's inode: touching its metadata
    //    would modify the keeper, so nothing is copied in that case.
    if method == Method::Clone {
        if let Err(e) = copy_metadata(&tmd, &target.path, &tmp) {
            let _ = fs::remove_file(&tmp);
            return fail(format!("could not copy metadata: {e}"));
        }
    }
    let new_ino = match plat::lstat(&tmp) {
        Ok(m) => m.ino,
        Err(e) => return fail(format!("temp file vanished: {e}")),
    };
    // A hard link shares the keeper's inode: remember its mode and name count so undo can put
    // them back, and write-protect the inode right before the swap (see `before` below).
    let kbefore = if method == Method::Hardlink { Some(*keeper_ok.before_link.get_or_insert((kmd.mode, kmd.nlink))) } else { None };
    let mut rec = base_record(run, Kind::Dedup, &target.path, &keeper.path, hash, target.size);
    rec.dev = target.dev;
    rec.orig_ino = tmd.ino;
    rec.orig_mtime_ns = tmd.mtime_ns;
    rec.orig_mode = tmd.mode;
    if let Some((mode, nlink)) = kbefore {
        rec.keeper_orig_mode = Some(mode);
        rec.keeper_nlink = Some(nlink);
    }
    rec.method = method.name().into();
    rec.new_ino = Some(new_ino);
    rec.keeper_ino = Some(keeper.ino);
    rec.tmp = tmp;
    // Last look right before the swap: neither file may have changed since we verified it.
    let guard = || {
        if let Err(e) = restat(target) {
            return Some(format!("target {e} (during apply)"));
        }
        restat(keeper).err().map(|e| format!("keeper {e} (during apply)"))
    };
    // Hard link: make the shared inode read-only so an in-place write fails instead of changing
    // every path (deleting and renaming still work). A no-op on Windows, where the attribute
    // would block deleting the file.
    let kpath = keeper.path.clone();
    let kmode = kbefore.map(|_| kmd.mode);
    let protect_shared = move || match kmode {
        Some(m) if m & 0o222 != 0 => protect(&kpath, m & !0o222).map_err(|e| format!("could not write-protect the shared file: {e}")),
        _ => Ok(()),
    };
    let before: Option<&dyn Fn() -> Result<(), String>> = if method == Method::Hardlink { Some(&protect_shared) } else { None };
    match swap_with(j, rec, &guard, before, opts.crash)? {
        Swap::Committed => Ok((Status::Replaced, method)),
        Swap::Skipped(s) => skip(s),
        Swap::Failed(s) => fail(s),
    }
}

// ---- output ---------------------------------------------------------------------------

pub fn render_human(plan: &Plan) -> String {
    use std::fmt::Write;
    let mut o = String::new();
    let mode = if plan.applied { "APPLIED" } else { "DRY RUN (nothing was changed; pass --apply to perform it)" };
    let _ = writeln!(o, "modelstore dedup: {mode}");
    if plan.groups.is_empty() {
        let _ = writeln!(o, "\nNo exact-duplicate groups found (files under {} are not examined).", gib(plan.min_size));
    } else {
        let mut t = Table::new();
        t.load_preset(UTF8_FULL_CONDENSED).set_content_arrangement(ContentArrangement::Dynamic);
        t.set_header(["Group", "Role", "File", "Method", "Reclaim", "Notes"]);
        for g in &plan.groups {
            t.add_row([
                format!("{}\n{}", &g.hash[..12.min(g.hash.len())], gib(g.size)),
                "KEEP".into(),
                short(&g.keeper.path.to_string_lossy()),
                String::new(),
                String::new(),
                g.keeper_reason.clone(),
            ]);
            for x in &g.targets {
                let (role, note) = match &x.status {
                    Status::Planned => ("REPLACE", String::new()),
                    Status::Replaced => ("REPLACED", String::new()),
                    Status::Skipped(r) => ("SKIP", r.clone()),
                    Status::Failed(r) => ("FAILED", r.clone()),
                };
                let reclaim = matches!(x.status, Status::Planned | Status::Replaced);
                t.add_row([
                    String::new(),
                    role.into(),
                    short(&x.file.path.to_string_lossy()),
                    x.method.map(|m| m.name().to_string()).unwrap_or_default(),
                    if reclaim { gib(x.reclaim_bytes) } else { String::new() },
                    note,
                ]);
            }
        }
        let _ = writeln!(o, "{t}");
    }
    if !plan.other_skips.is_empty() {
        let _ = writeln!(o, "\nSkipped (not file duplicates):");
        for s in &plan.other_skips {
            let _ = writeln!(o, "  {}: {}", short(&s.path.to_string_lossy()), s.reason);
        }
    }
    let s = plan.summary();
    let verb = if plan.applied { "replaced" } else { "would replace" };
    let methods: Vec<String> = s.methods.iter().map(|(k, v)| format!("{k} {v}")).collect();
    let _ = writeln!(
        o,
        "\nSummary: {} group(s); {verb} {} file(s) ({}); skipped {}; failed {}; {} {}{}",
        s.groups,
        s.replaced,
        if methods.is_empty() { "-".to_string() } else { methods.join(", ") },
        s.skipped,
        s.failed,
        if plan.applied { "reclaimed" } else { "reclaimable" },
        if s.bytes_exact { "" } else { "up to " },
        gib(s.bytes),
    );
    let _ = writeln!(o, "Run id: {}", plan.run_id.as_deref().unwrap_or("(none: dry run)"));
    if plan.groups.iter().flat_map(|g| &g.targets).any(|t| t.method == Some(Method::Hardlink)) {
        let _ = writeln!(
            o,
            "WARNING: hard links in this plan: the linked paths share ONE file, so a write through either path changes both. On Unix the shared file is made read-only so an in-place write fails; `undo` makes independent copies again."
        );
    }
    o
}

#[cfg(all(test, unix))]
mod tests;
