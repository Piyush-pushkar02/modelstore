//! `link`: expose a stored model to another app by cloning it into place.
//! lmstudio and path:<dir> are plain journaled clones (undo = move the created file to the Trash).
//! ollama goes through `ollama create` (never hand-written blobs), then the resulting blob is
//! replaced by a clone of the store object through the Phase 2 transaction.
use super::registry::{ObjRef, Object, Registry};
use super::{fileref_of, nearest_existing, now_iso, sha256_file, short_hash, Store};
use crate::dedup::{apply_one, plan_target, restat, ApplyOptions, Linked, Method, Status};
use crate::hashing::hash_file;
use crate::journal::{self, base_record, tmp_name, Env, Journal, Kind};
use crate::method::{choose, Policy};
use crate::ollama::OllamaCli;
use crate::ops::{remove_empty_dirs, set_mode, Ops};
use crate::plat;
use crate::report::short;
use crate::txn::{swap, Swap};
use anyhow::{bail, Result};
use serde::Serialize;
use std::fs;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, PartialEq)]
pub enum Target {
    LmStudio,
    Path(PathBuf),
    Ollama,
}

pub fn parse_target(s: &str) -> Result<Target> {
    match s {
        "lmstudio" => Ok(Target::LmStudio),
        "ollama" => Ok(Target::Ollama),
        "hf" | "huggingface" => bail!("Hugging Face cache is not a link target: its layout (blobs/ + snapshots/ symlinks) is internal to huggingface_hub. Load the model from a path instead, e.g. `link ... --to path:<dir>` and point your code at that file."),
        _ => match s.strip_prefix("path:") {
            Some(d) if !d.is_empty() => Ok(Target::Path(PathBuf::from(d))),
            _ => bail!("unknown target '{s}': use lmstudio, ollama or path:<dir>"),
        },
    }
}

#[derive(Debug, Default, Clone)]
pub struct LinkOpts {
    pub publisher: Option<String>,
    pub repo: Option<String>,
    pub name: Option<String>,
}

#[derive(Debug, Serialize)]
pub struct OllamaPlan {
    pub name: String,
    pub modelfile: String,
    pub command: String,
    pub models_dir: PathBuf,
}

#[derive(Debug, Serialize)]
pub struct LinkPlan {
    pub hash: String,
    pub size: u64,
    pub target: String,
    pub app: String,
    pub label: String,
    pub dest: Option<PathBuf>,
    /// The app's models root (lmstudio) or the user-given directory (path:): it and everything
    /// above it is never created or removed by a link or its undo.
    pub root: Option<PathBuf>,
    pub ollama: Option<OllamaPlan>,
    /// How the app's file is made: a clone, or a hard link where the volume cannot clone.
    pub method: Option<Method>,
    pub status: Status,
    pub applied: bool,
    pub run_id: Option<String>,
}

pub fn sanitize(s: &str) -> String {
    let t: String = s.chars().map(|c| if c.is_ascii_alphanumeric() || matches!(c, '.' | '_' | '-') { c } else { '-' }).collect();
    let t = t.trim_matches(|c| c == '-' || c == '.').to_string();
    if t.is_empty() { "model".into() } else { t }
}

fn ext_for(format: &str) -> &'static str {
    match format {
        "gguf" => "gguf",
        "safetensors" => "safetensors",
        _ => "bin",
    }
}

fn has_model_ext(n: &str) -> bool {
    !n.starts_with("sha256-") && n.rsplit_once('.').map(|(b, e)| !b.is_empty() && !e.is_empty() && e.len() <= 12).unwrap_or(false)
}

fn file_name_for(hash: &str, o: &Object, opts: &LinkOpts) -> String {
    let ext = ext_for(&o.format);
    if let Some(n) = &opts.name {
        return if n.ends_with(&format!(".{ext}")) || o.format != "gguf" && has_model_ext(n) { n.clone() } else { format!("{n}.{ext}") };
    }
    for r in &o.refs {
        let tail = r.label.rsplit('/').next().unwrap_or("").to_string();
        let from_path = r.path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let cands: Vec<String> = if matches!(r.app.as_str(), "hf" | "modelstore") { vec![tail, from_path] } else { vec![from_path, tail] };
        if let Some(n) = cands.into_iter().find(|n| has_model_ext(n)) {
            return n;
        }
    }
    let base = o.header.name.clone().unwrap_or_else(|| format!("model-{}", short_hash(hash)));
    match &o.header.quant {
        Some(q) => format!("{}-{}.{ext}", sanitize(&base), sanitize(q)),
        None => format!("{}.{ext}", sanitize(&base)),
    }
}

fn publisher_repo(hash: &str, o: &Object, opts: &LinkOpts) -> (String, String) {
    let mut derived: Option<(String, String)> = None;
    for r in &o.refs {
        if r.app == "lmstudio" {
            let repo = r.path.parent().and_then(|p| p.file_name());
            let publ = r.path.parent().and_then(|p| p.parent()).and_then(|p| p.file_name());
            if let (Some(a), Some(b)) = (publ, repo) {
                derived = Some((a.to_string_lossy().into_owned(), b.to_string_lossy().into_owned()));
                break;
            }
        }
        if matches!(r.app.as_str(), "hf" | "modelstore") {
            let seg: Vec<&str> = r.label.split('/').collect();
            if seg.len() >= 3 {
                derived = Some((seg[0].to_string(), seg[1].to_string()));
                break;
            }
        }
    }
    let (dp, dr) = derived.unwrap_or_else(|| ("modelstore".into(), sanitize(&o.header.name.clone().unwrap_or_else(|| format!("model-{}", short_hash(hash))))));
    (opts.publisher.clone().map(|p| sanitize(&p)).unwrap_or(dp), opts.repo.clone().map(|p| sanitize(&p)).unwrap_or(dr))
}

fn ollama_name(hash: &str, o: &Object, opts: &LinkOpts) -> String {
    if let Some(n) = &opts.name {
        return n.clone();
    }
    let base = o.header.name.clone().unwrap_or_else(|| format!("model-{}", short_hash(hash)));
    let name = sanitize(&base).to_ascii_lowercase();
    match &o.header.quant {
        Some(q) => format!("{name}:{}", sanitize(q).to_ascii_lowercase()),
        None => name,
    }
}

#[allow(clippy::too_many_arguments)]
pub fn plan(
    reg: &Registry,
    store: &Store,
    ops: &dyn Ops,
    ollama: &dyn OllamaCli,
    query: &str,
    target: &Target,
    opts: &LinkOpts,
    policy: &Policy,
    lmstudio_root: &Path,
) -> Result<LinkPlan> {
    let hash = reg.resolve(query)?;
    let o = &reg.objects[&hash];
    let obj = store.object_path(&hash);
    let mut p = LinkPlan {
        hash: hash.clone(),
        size: o.size,
        target: String::new(),
        app: String::new(),
        label: String::new(),
        dest: None,
        root: None,
        ollama: None,
        method: None,
        status: Status::Planned,
        applied: false,
        run_id: None,
    };
    if !obj.is_file() {
        p.status = Status::Skipped("the store object file is missing; run `modelstore store verify`".into());
    }
    match target {
        Target::LmStudio | Target::Path(_) => {
            let fname = file_name_for(&hash, o, opts);
            let (dest, app) = match target {
                Target::LmStudio => {
                    if o.format != "gguf" {
                        bail!("LM Studio links need a GGUF model; this object is '{}'", o.format);
                    }
                    let (publ, repo) = publisher_repo(&hash, o, opts);
                    p.target = "lmstudio".into();
                    p.root = Some(lmstudio_root.to_path_buf());
                    (lmstudio_root.join(publ).join(repo).join(&fname), "lmstudio")
                }
                Target::Path(d) => {
                    p.target = format!("path:{}", d.display());
                    let d = if d.is_absolute() { d.clone() } else { std::env::current_dir()?.join(d) };
                    p.root = Some(d.clone());
                    (d.join(&fname), "path")
                }
                Target::Ollama => unreachable!(),
            };
            p.app = app.into();
            p.label = fname;
            if p.status == Status::Planned {
                if fs::symlink_metadata(&dest).is_ok() {
                    p.status = Status::Skipped(if o.refs.iter().any(|r| r.path == dest) {
                        "already linked (a ref for this path exists)".into()
                    } else {
                        "destination already exists; never overwritten (pick another --name)".into()
                    });
                } else {
                    let probe = nearest_existing(dest.parent().unwrap_or(Path::new("/")));
                    let dev = plat::stat(&probe).map(|m| m.dev).unwrap_or(0);
                    if ops.device_id(&dest, dev) != store.device(ops) {
                        p.status = Status::Skipped(format!(
                            "{} is on a different filesystem than the store: clones and hard links cannot cross filesystems and modelstore never byte-copies; use `--store` on that volume",
                            short(&probe.to_string_lossy())
                        ));
                    } else {
                        // LM Studio and `path:` files are not content-addressed: a hard link there
                        // needs --allow-hardlink (or --method hardlink)
                        match choose(&ops.capability(&probe), policy, false) {
                            Ok(m) => p.method = Some(m),
                            Err(why) => p.status = Status::Skipped(why),
                        }
                    }
                }
            }
            p.dest = Some(dest);
        }
        Target::Ollama => {
            if o.format != "gguf" {
                bail!("`link --to ollama` supports GGUF only (this object is '{}'): `ollama create` imports safetensors from a directory, not from a single file", o.format);
            }
            let name = ollama_name(&hash, o, opts);
            let modelfile = format!("FROM {}\n", obj.display());
            // Ollama blobs are content-addressed, so `auto` may hard-link the blob to the store object
            if p.status == Status::Planned {
                let models = ollama.models_dir();
                let probe = nearest_existing(&models.join("blobs"));
                let dev = plat::stat(&probe).map(|m| m.dev).unwrap_or(0);
                if ops.device_id(&probe, dev) != store.device(ops) {
                    p.status = Status::Skipped(format!(
                        "Ollama's models directory {} is on a different filesystem than the store: clones and hard links cannot cross filesystems; use `--store` on that volume",
                        short(&models.to_string_lossy())
                    ));
                } else {
                    match choose(&ops.capability(&probe), policy, true) {
                        Ok(m) => p.method = Some(m),
                        Err(why) => p.status = Status::Skipped(format!("the Ollama blob could not be shared with the store ({why}); nothing was run")),
                    }
                }
            }
            p.target = "ollama".into();
            p.app = "ollama".into();
            p.label = name.clone();
            p.ollama = Some(OllamaPlan {
                command: format!("ollama create {name} -f <Modelfile>"),
                name,
                modelfile,
                models_dir: ollama.models_dir(),
            });
        }
    }
    Ok(p)
}

pub struct Ctx<'a> {
    pub store: &'a Store,
    pub env: &'a Env,
    pub ops: &'a dyn Ops,
    pub ollama: &'a dyn OllamaCli,
    pub policy: Policy,
}

pub fn apply(plan: &mut LinkPlan, reg: &mut Registry, cx: &Ctx) -> Result<String> {
    let run = journal::new_run_id();
    plan.applied = true;
    plan.run_id = Some(run.clone());
    if plan.status != Status::Planned {
        return Ok(run);
    }
    let obj = cx.store.object_path(&plan.hash);
    match hash_file(&obj) {
        Ok(h) if h == plan.hash => {}
        _ => {
            plan.status = Status::Failed(format!("store object {} is corrupt; run `modelstore store verify`", short_hash(&plan.hash)));
            return Ok(run);
        }
    }
    let mut j = Journal::open(&cx.env.journal_dir, &run);
    if plan.ollama.is_some() {
        plan.status = apply_ollama(plan, reg, cx, &run, &mut j)?;
    } else {
        plan.status = apply_file(plan, reg, cx, &run, &mut j)?;
    }
    Ok(run)
}

fn apply_file(plan: &LinkPlan, reg: &mut Registry, cx: &Ctx, run: &str, j: &mut Journal) -> Result<Status> {
    let dest = plan.dest.clone().expect("dest");
    let method = plan.method.unwrap_or(Method::Clone);
    let obj = cx.store.object_path(&plan.hash);
    if fs::symlink_metadata(&dest).is_ok() {
        return Ok(Status::Skipped("destination appeared; never overwritten".into()));
    }
    // Remember which directories this link creates (below the app's root), so undo can remove
    // exactly those and nothing that existed before.
    let created = match (&plan.root, dest.parent()) {
        (Some(root), Some(dir)) => missing_dirs_below(dir, root),
        _ => vec![],
    };
    if let Some(dir) = dest.parent() {
        if let Err(e) = fs::create_dir_all(dir) {
            remove_empty_dirs(&created);
            return Ok(Status::Failed(format!("cannot create {}: {e}", dir.display())));
        }
    }
    let tmp = tmp_name(&dest, run);
    match method {
        Method::Clone => {
            if let Err(e) = cx.ops.clone_file(&obj, &tmp) {
                let _ = fs::remove_file(&tmp);
                remove_empty_dirs(&created);
                return Ok(Status::Skipped(format!("cannot clone ({e}); never falling back to a byte copy")));
            }
            // a normal, writable file for the app; it is a copy-on-write clone, so writes never reach the object
            if let Err(e) = set_mode(&tmp, 0o644) {
                let _ = fs::remove_file(&tmp);
                remove_empty_dirs(&created);
                return Ok(Status::Failed(format!("chmod failed: {e}")));
            }
        }
        Method::Hardlink => {
            // the new name IS the store object's inode: its mode (read-only, 0444) is left alone,
            // so an in-place write through the app's path fails instead of changing the object
            if let Err(e) = cx.ops.hard_link(&obj, &tmp) {
                let _ = fs::remove_file(&tmp);
                remove_empty_dirs(&created);
                return Ok(Status::Skipped(format!("cannot hard link ({e}); never falling back to a byte copy")));
            }
        }
    }
    let new_ino = fileref_of(&tmp).map(|f| f.ino).unwrap_or(0);
    let keeper = fileref_of(&obj)?;
    let mut rec = base_record(run, Kind::Link, &dest, &obj, &plan.hash, plan.size);
    rec.dev = keeper.dev;
    rec.method = method.name().into();
    rec.new_ino = Some(new_ino);
    rec.keeper_ino = Some(keeper.ino);
    rec.tmp = tmp;
    rec.note = Some(format!("link to {}", plan.target));
    rec.created_dirs = Some(created.clone());
    let (d2, o2) = (dest.clone(), obj.clone());
    let guard = || {
        if fs::symlink_metadata(&d2).is_ok() {
            return Some("destination appeared concurrently; never overwritten".to_string());
        }
        (!o2.exists()).then(|| "store object vanished".to_string())
    };
    match swap(j, rec, &guard, None).map_err(|c| anyhow::anyhow!(c))? {
        Swap::Committed => {
            reg.add_ref(&plan.hash, ObjRef { path: dest, app: plan.app.clone(), label: plan.label.clone(), linked_at: now_iso() });
            cx.store.save(reg)?;
            Ok(Status::Replaced)
        }
        Swap::Skipped(s) => {
            remove_empty_dirs(&created);
            Ok(Status::Skipped(s))
        }
        Swap::Failed(s) => {
            remove_empty_dirs(&created);
            Ok(Status::Failed(s))
        }
    }
}

/// Directories from `dir` upwards that do not exist yet, stopping at `root` (never included),
/// deepest first.
fn missing_dirs_below(dir: &Path, root: &Path) -> Vec<PathBuf> {
    let mut out = Vec::new();
    let mut c = dir.to_path_buf();
    while c.starts_with(root) && c != root && fs::symlink_metadata(&c).is_err() {
        out.push(c.clone());
        if !c.pop() {
            break;
        }
    }
    out
}

fn apply_ollama(plan: &LinkPlan, reg: &mut Registry, cx: &Ctx, run: &str, j: &mut Journal) -> Result<Status> {
    let op = plan.ollama.as_ref().expect("ollama plan");
    let obj = cx.store.object_path(&plan.hash);
    cx.store.ensure_dirs()?;
    let mf = cx.store.tmp_dir().join(format!("Modelfile-{run}"));
    fs::write(&mf, &op.modelfile)?;
    // Ollama copies the file into its own blob store: it needs the extra space until we dedup it.
    let created = cx.ollama.create(&op.name, &mf);
    let _ = fs::remove_file(&mf);
    if let Err(e) = created {
        return Ok(Status::Failed(e));
    }
    let sha = match reg.objects.get(&plan.hash).and_then(|o| o.sha256.clone()) {
        Some(s) => s,
        None => {
            let s = sha256_file(&obj)?;
            if let Some(o) = reg.objects.get_mut(&plan.hash) {
                o.sha256 = Some(s.clone());
            }
            cx.store.save(reg)?;
            s
        }
    };
    let blob = cx.ollama.models_dir().join("blobs").join(format!("sha256-{sha}"));
    let Ok(target) = fileref_of(&blob) else {
        return Ok(Status::Failed(format!("`ollama create` succeeded but the expected blob {} does not exist; nothing was deduplicated (undo it with `ollama rm {}`)", blob.display(), op.name)));
    };
    let keeper = fileref_of(&obj)?;
    // The existing dedup machinery, with the store object pinned as keeper. The blob is
    // content-addressed, so under `auto` a hard link is allowed where clones are not.
    let method = match restat(&target).map_err(|e| format!("blob {e}")).and_then(|_| plan_target(&target, &keeper, keeper.dev, &Linked::empty(), cx.ops, &cx.policy)) {
        Ok(m) => m,
        Err(why) => return Ok(Status::Skipped(format!("ollama model created, but its blob was not deduplicated: {why}"))),
    };
    let o = ApplyOptions { trust_cache: false, crash: None };
    let mut keeper_ok = crate::dedup::KeeperMemo::default();
    let fallback = cx.policy.fallback_to_hardlink(crate::method::pair_is_write_once(&keeper.path, &target.path));
    let (st, _) = apply_one(run, j, cx.ops, &o, fallback, &plan.hash, &keeper, &mut keeper_ok, &target, method).map_err(|c| anyhow::anyhow!(c))?;
    if st == Status::Replaced {
        reg.add_ref(&plan.hash, ObjRef { path: blob, app: "ollama".into(), label: op.name.clone(), linked_at: now_iso() });
        cx.store.save(reg)?;
    }
    Ok(st)
}

pub fn render_human(p: &LinkPlan) -> String {
    use std::fmt::Write as _;
    let mut o = String::new();
    let mode = if p.applied { "APPLIED" } else { "DRY RUN (nothing was changed; pass --apply to perform it)" };
    let _ = writeln!(o, "modelstore link: {mode}");
    let _ = writeln!(o, "Object: {} ({} bytes), target: {}", short_hash(&p.hash), p.size, p.target);
    if let Some(d) = &p.dest {
        let how = if p.method == Some(Method::Hardlink) { "Hard link" } else { "Clone" };
        let _ = writeln!(o, "{how} to: {}", short(&d.to_string_lossy()));
        if p.method == Some(Method::Hardlink) {
            let _ = writeln!(o, "WARNING: a hard link makes the path and the store object ONE file. The object is read-only, so an app that writes the model in place fails instead of changing it.");
        }
    }
    if let Some(op) = &p.ollama {
        let _ = writeln!(o, "Modelfile:\n  {}Run: {}\nThen the new blob in {} is replaced by a {} of the store object (journaled; `undo` makes it an independent copy again; remove the Ollama model itself with `ollama rm {}`).\nNote: Ollama copies the file into its own store first, so it briefly needs the model's size in extra free space.", op.modelfile, op.command, short(&op.models_dir.to_string_lossy()), if p.method == Some(Method::Hardlink) { "hard link" } else { "clone" }, op.name);
    }
    match &p.status {
        Status::Planned => {}
        Status::Replaced => {
            let _ = writeln!(o, "Result: linked. Run id: {}", p.run_id.as_deref().unwrap_or(""));
        }
        Status::Skipped(r) => {
            let _ = writeln!(o, "SKIPPED: {r}");
        }
        Status::Failed(r) => {
            let _ = writeln!(o, "FAILED: {r}");
        }
    }
    o
}
