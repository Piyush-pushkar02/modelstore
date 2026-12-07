mod analyze;
mod clean;
mod dedup;
mod formats;
mod hashing;
mod inventory;
mod journal;
mod jview;
mod lock;
mod method;
mod ollama;
mod ops;
mod plat;
mod progress;
mod report;
mod share;
mod sniff;
mod sources;
mod store;
mod txn;
mod undo;
mod walker;

use anyhow::{bail, Result};
use method::{MethodChoice, Policy};
use ops::Ops;
use clap::{Args, Parser, Subcommand};
use std::path::PathBuf;

/// Find, deduplicate and share local AI model weight files across apps (Ollama, Hugging Face,
/// LM Studio, llama.cpp). `scan`, `analyze` and `store verify` are read-only; commands that change
/// files (`dedup`, `undo`, `clean`, `store import`, `store gc`, `link`) are dry runs unless --apply,
/// and `pull` needs --yes.
#[derive(Parser)]
#[command(name = "modelstore", version, about)]
struct Cli {
    /// Store directory for `store`, `link` and `pull` (default: $MODELSTORE_HOME, else ~/.modelstore).
    /// One store serves one filesystem: clones cannot cross volumes, so use another --store per drive.
    #[arg(long, global = true, value_name = "DIR")]
    store: Option<PathBuf>,
    /// Do not draw live progress on stderr. (It is also off when stderr is not a terminal, or TERM=dumb;
    /// NO_COLOR keeps it but drops the colors.)
    #[arg(long, global = true)]
    no_progress: bool,
    #[command(subcommand)]
    cmd: Cmd,
}

/// Flags shared by `scan` and `dedup`.
#[derive(Args, Clone)]
struct ScanArgs {
    /// Extra root to scan (repeatable). Default root is $HOME.
    #[arg(long = "path", value_name = "DIR")]
    path: Vec<PathBuf>,
    /// Do not scan $HOME; scan only the --path roots.
    #[arg(long)]
    root_only: bool,
    /// Only files at least this large are opened (e.g. 50MB, 1G, 4096). Decimal units.
    #[arg(long, default_value = "50MB", value_parser = parse_size)]
    min_size: u64,
    /// Extra directory pattern to prune (repeatable): a name, or trailing path like Library/Caches/foo*.
    #[arg(long, value_name = "PATTERN")]
    prune: Vec<String>,
    /// Do not use the built-in prune list (.git, node_modules, target, ...; on Windows also the
    /// system directories, AppData\\Local\\Temp and the recycle bin).
    #[arg(long)]
    no_default_prune: bool,
    /// Hash every file instead of only files whose size collides.
    #[arg(long)]
    hash_all: bool,
    /// Emit structured JSON instead of a table.
    #[arg(long)]
    json: bool,
    /// List large files whose format was not recognised.
    #[arg(long, short)]
    verbose: bool,
    /// Use the original single-threaded walker (kept as the test oracle and for timing comparisons).
    #[arg(long, hide = true)]
    sequential_walk: bool,
}

#[derive(Subcommand)]
enum Cmd {
    /// Walk the filesystem, identify model weight files by content, and report (read-only).
    Scan(ScanArgs),
    /// Measure how much a chunk-level or tensor-level store would save over whole-file dedup (read-only).
    Analyze {
        #[command(flatten)]
        scan: ScanArgs,
        /// Compare only this pair of files instead of scanning (repeatable: --pairs A B --pairs C D).
        #[arg(long, num_args = 2, value_names = ["A", "B"])]
        pairs: Vec<PathBuf>,
        /// FastCDC minimum chunk size (binary units: 256KiB).
        #[arg(long, default_value = "256KiB", value_parser = analyze::parse_bin_size)]
        chunk_min: u32,
        /// FastCDC average chunk size.
        #[arg(long, default_value = "1MiB", value_parser = analyze::parse_bin_size)]
        chunk_avg: u32,
        /// FastCDC maximum chunk size.
        #[arg(long, default_value = "4MiB", value_parser = analyze::parse_bin_size)]
        chunk_max: u32,
        /// Pairs shown in the human report (the JSON always has all).
        #[arg(long, default_value_t = 40)]
        top: usize,
    },
    /// Replace exact-duplicate files with copy-on-write clones, or hard links where a volume cannot clone. DRY-RUN unless --apply.
    Dedup {
        #[command(flatten)]
        scan: ScanArgs,
        /// Actually perform the plan (default: print it only).
        #[arg(long)]
        apply: bool,
        /// auto: clone where the volume can; else a hard link, but only when every file of the pair
        /// is write-once content-addressed data (store objects, Ollama blobs, Hugging Face cache
        /// files), else skip. clone: clones only. hardlink: hard links only, for any file.
        #[arg(long, value_enum, default_value = "auto")]
        method: MethodChoice,
        /// Alias that widens `--method auto`: also hard-link files that are NOT content-addressed
        /// (LM Studio files, loose files) where the volume cannot clone. Linked paths then share writes.
        #[arg(long)]
        allow_hardlink: bool,
        /// Skip the pre-swap re-hash of keeper and target (the re-stat still happens).
        #[arg(long)]
        trust_cache: bool,
    },
    /// Make files replaced by a dedup run independent byte copies again. DRY-RUN unless --apply.
    Undo {
        /// Journal run id (or a unique prefix) to undo.
        #[arg(long, conflicts_with = "last")]
        run: Option<String>,
        /// Undo the most recent dedup run that still has replacements to undo.
        #[arg(long)]
        last: bool,
        #[arg(long)]
        apply: bool,
        #[arg(long)]
        json: bool,
    },
    /// Inspect the operation journal.
    Journal {
        #[command(subcommand)]
        cmd: JournalCmd,
    },
    /// The shared content-addressed store (import, ls, verify, gc).
    Store {
        #[command(subcommand)]
        cmd: StoreCmd,
    },
    /// Expose a stored model to another app by cloning (or hard-linking) it into place. DRY-RUN unless --apply.
    Link {
        /// Object hash prefix (4+ hex chars) or a model name from `store ls`.
        query: String,
        /// lmstudio, ollama, or path:<dir>. (Hugging Face cache is not supported.)
        #[arg(long)]
        to: String,
        #[arg(long)]
        publisher: Option<String>,
        #[arg(long)]
        repo: Option<String>,
        /// File name (lmstudio, path) or model name (ollama).
        #[arg(long)]
        name: Option<String>,
        /// auto (default): clone where the volume can; else a hard link for Ollama (its blobs are
        /// content-addressed) and, for lmstudio and path: targets, only with --allow-hardlink.
        #[arg(long, value_enum, default_value = "auto")]
        method: MethodChoice,
        /// Alias that widens `--method auto` to lmstudio and path: targets.
        #[arg(long)]
        allow_hardlink: bool,
        #[arg(long)]
        apply: bool,
        #[arg(long)]
        json: bool,
    },
    /// Download from Hugging Face straight into the store. Lists the files; downloads only with --yes.
    Pull {
        /// hf:<org>/<repo>[/<file>]
        spec: String,
        #[arg(long, default_value = "main")]
        revision: String,
        /// Only files matching this glob (repeatable; * and ?).
        #[arg(long, value_name = "GLOB")]
        include: Vec<String>,
        /// Actually download (default: print the file list and total size).
        #[arg(long)]
        yes: bool,
        /// API/CDN base URL (default https://huggingface.co, or $MODELSTORE_HF_ENDPOINT). The token comes only from $HF_TOKEN.
        #[arg(long)]
        endpoint: Option<String>,
        #[arg(long)]
        json: bool,
    },
    /// Remove things apps left behind. DRY-RUN unless --apply; files go to the OS Trash.
    Clean {
        /// Partial downloads (HF `.incomplete` blobs, broken snapshots, .part files).
        #[arg(long)]
        partial: bool,
        #[arg(long)]
        apply: bool,
        #[arg(long)]
        json: bool,
        /// Skip anything modified more recently than this (a download may still be running).
        #[arg(long, default_value_t = 3600)]
        min_age_secs: u64,
    },
}

#[derive(Subcommand)]
enum StoreCmd {
    /// Clone model files into the store and replace the originals with clones of the objects.
    /// DRY-RUN unless --apply. With no PATH, imports every model file the scanner finds.
    Import {
        #[command(flatten)]
        scan: ScanArgs,
        /// Files or directories to import (default: scan like `scan` does).
        #[arg(value_name = "PATH")]
        paths: Vec<PathBuf>,
        #[arg(long)]
        apply: bool,
        /// Skip the pre-swap re-hash of the source (the re-stat still happens).
        #[arg(long)]
        trust_cache: bool,
    },
    /// List objects with size, format, quant and refs.
    Ls {
        #[arg(long)]
        json: bool,
    },
    /// Re-hash every object and check every ref still holds the same bytes (read-only).
    Verify {
        #[arg(long)]
        json: bool,
    },
    /// Find objects with no live refs; --apply moves them to the Trash (never a hard delete).
    Gc {
        #[arg(long)]
        apply: bool,
        #[arg(long)]
        json: bool,
    },
}

#[derive(Subcommand)]
enum JournalCmd {
    /// List all runs.
    List {
        #[arg(long)]
        json: bool,
    },
    /// Show one run (id or unique prefix).
    Show {
        id: String,
        #[arg(long)]
        json: bool,
    },
}

fn parse_size(s: &str) -> Result<u64, String> {
    let t = s.trim().to_ascii_lowercase();
    let t = t.trim_end_matches('b').trim_end_matches('i');
    let (num, mult) = match t.chars().last() {
        Some('k') => (&t[..t.len() - 1], 1e3),
        Some('m') => (&t[..t.len() - 1], 1e6),
        Some('g') => (&t[..t.len() - 1], 1e9),
        Some('t') => (&t[..t.len() - 1], 1e12),
        _ => (t, 1.0),
    };
    num.trim().parse::<f64>().map(|n| (n * mult) as u64).map_err(|_| format!("bad size '{s}'"))
}

fn build_inventory(a: &ScanArgs, progress: &progress::Progress, store: &store::Store) -> inventory::Inventory {
    let mut roots = a.path.clone();
    if !a.root_only {
        roots.insert(0, sources::home());
    }
    let mut patterns: Vec<String> =
        if a.no_default_prune { vec![] } else { walker::default_prune() };
    patterns.extend(a.prune.clone());
    // 1. generic core
    let wc = walker::WalkConfig { roots, min_size: a.min_size, prune: patterns, keep_unknown: a.verbose };
    let walked = if a.sequential_walk { walker::walk_sequential_with(&wc, progress) } else { walker::walk_with(&wc, progress) };
    let mut inv = inventory::Inventory::from_walk(walked);
    // 2. optional app plugins annotate what the core found
    for src in sources::default_sources(&store.root) {
        src.annotate(&mut inv);
    }
    // 3. size buckets, hashing, duplicates
    let mut cache = hashing::HashCache::load(hashing::HashCache::default_path());
    inv.finish_with(a.hash_all, &mut cache, progress);
    if let Err(e) = cache.save() {
        eprintln!("warning: could not save hash cache: {e}");
    }
    inv
}

/// Lock first, then reconcile any interrupted run, before a mutating command does anything.
fn lock_and_recover(env: &journal::Env) -> Result<lock::Lock> {
    let l = lock::Lock::acquire(&env.lock_path)?;
    for m in txn::recover(&env.journal_dir) {
        eprintln!("{m}");
    }
    Ok(l)
}

fn main() -> Result<()> {
    let env = journal::Env::default_env();
    let real = ops::RealOps;
    let cli = Cli::parse();
    let store = store::Store::resolve(cli.store.clone());
    let progress = progress::Progress::auto(cli.no_progress);
    match cli.cmd {
        Cmd::Scan(a) => {
            if a.root_only && a.path.is_empty() {
                bail!("--root-only needs at least one --path");
            }
            let inv = build_inventory(&a, &progress, &store);
            let mut rep = report::build(&inv);
            rep.volumes = report::volumes(&inv, &real);
            if !rep.exact_duplicates.is_empty() {
                let plan = dedup::build_plan(&inv, &env, &real, &Policy::auto(), a.min_size);
                report::attach_plan(&mut rep, &plan);
            }
            if a.json {
                println!("{}", serde_json::to_string_pretty(&rep)?);
            } else {
                print!("{}", report::render_human(&rep));
            }
        }
        Cmd::Analyze { mut scan, pairs, chunk_min, chunk_avg, chunk_max, top } => {
            let params = analyze::chunks::ChunkParams { min: chunk_min, avg: chunk_avg, max: chunk_max };
            params.validate()?;
            let cfg = analyze::AnalyzeCfg::with_default_cache(params);
            let t0 = std::time::Instant::now();
            let report = if pairs.is_empty() {
                if scan.root_only && scan.path.is_empty() {
                    bail!("--root-only needs at least one --path");
                }
                scan.hash_all = true;
                let inv = build_inventory(&scan, &progress, &store);
                eprintln!("scan + hash: {:.1}s ({} files)", t0.elapsed().as_secs_f64(), inv.files.len());
                analyze::run(analyze::files_from_inventory(&inv), None, &cfg)?
            } else {
                let mut cache = hashing::HashCache::load(hashing::HashCache::default_path());
                let mut uniq: Vec<PathBuf> = Vec::new();
                let mut idx = Vec::new();
                for pair in pairs.chunks(2) {
                    let mut ids = [0usize; 2];
                    for (k, p) in pair.iter().enumerate() {
                        ids[k] = match uniq.iter().position(|u| u == p) {
                            Some(i) => i,
                            None => {
                                uniq.push(p.clone());
                                uniq.len() - 1
                            }
                        };
                    }
                    idx.push((ids[0], ids[1]));
                }
                let files = analyze::files_from_paths(&uniq, &mut cache)?;
                if let Err(e) = cache.save() {
                    eprintln!("warning: could not save hash cache: {e}");
                }
                analyze::run(files, Some(idx), &cfg)?
            };
            if scan.json {
                println!("{}", serde_json::to_string_pretty(&report)?);
            } else {
                print!("{}", analyze::render_human(&report, top));
                println!("Total wall time: {:.1}s", t0.elapsed().as_secs_f64());
            }
        }
        Cmd::Dedup { scan, apply, method, allow_hardlink, trust_cache } => {
            if scan.root_only && scan.path.is_empty() {
                bail!("--root-only needs at least one --path");
            }
            let _lock = if apply { Some(lock_and_recover(&env)?) } else { None };
            let inv = build_inventory(&scan, &progress, &store);
            let mut plan = dedup::build_plan(&inv, &env, &real, &Policy::new(method, allow_hardlink), scan.min_size);
            if apply {
                dedup::apply(&mut plan, &env, &real, &dedup::ApplyOptions { trust_cache, crash: None })?;
            }
            if scan.json {
                println!("{}", serde_json::to_string_pretty(&serde_json::json!({ "plan": plan, "summary": plan.summary() }))?);
            } else {
                print!("{}", dedup::render_human(&plan));
            }
            if plan.summary().failed > 0 {
                std::process::exit(1);
            }
        }
        Cmd::Undo { run, last, apply, json } => {
            let sel = match (&run, last) {
                (Some(r), _) => undo::Select::Run(r),
                (None, true) => undo::Select::Last,
                (None, false) => bail!("say which run: --run <id> or --last (see `modelstore journal list`)"),
            };
            let _lock = if apply { Some(lock_and_recover(&env)?) } else { None };
            let mut plan = undo::plan(&env, &real, &sel)?;
            if apply {
                if let Err(e) = undo::apply(&mut plan, &env, &real, None) {
                    print!("{}", undo::render_human(&plan));
                    return Err(e);
                }
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&plan)?);
            } else {
                print!("{}", undo::render_human(&plan));
            }
        }
        Cmd::Journal { cmd } => match cmd {
            JournalCmd::List { json } => {
                let rows = jview::list(&env);
                if json {
                    println!("{}", serde_json::to_string_pretty(&rows)?);
                } else {
                    print!("{}", jview::render_list(&rows));
                }
            }
            JournalCmd::Show { id, json } => {
                let (run, recs) = jview::show(&env, &id)?;
                if json {
                    println!("{}", serde_json::to_string_pretty(&recs)?);
                } else {
                    print!("{}", jview::render_show(&run, &recs));
                }
            }
        },
        Cmd::Store { cmd } => store_cmd(cmd, &store, &env, &real, &progress)?,
        Cmd::Link { query, to, publisher, repo, name, method, allow_hardlink, apply, json } => {
            let target = store::link::parse_target(&to)?;
            let _lock = if apply { Some(lock_and_recover(&env)?) } else { None };
            let mut reg = store.load()?;
            let ollama = ollama::RealOllama::from_env();
            let lm = sources::home().join(".lmstudio/models");
            let opts = store::link::LinkOpts { publisher, repo, name };
            let policy = Policy::new(method, allow_hardlink);
            let mut plan = store::link::plan(&reg, &store, &real, &ollama, &query, &target, &opts, &policy, &lm)?;
            if apply {
                let cx = store::link::Ctx { store: &store, env: &env, ops: &real, ollama: &ollama, policy };
                store::link::apply(&mut plan, &mut reg, &cx)?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&plan)?);
            } else {
                print!("{}", store::link::render_human(&plan));
            }
            if matches!(plan.status, dedup::Status::Failed(_)) || (apply && matches!(plan.status, dedup::Status::Skipped(_))) {
                std::process::exit(1);
            }
        }
        Cmd::Pull { spec, revision, include, yes, endpoint, json } => {
            let (repo, file) = store::pull::parse_spec(&spec)?;
            let base = endpoint
                .or_else(|| std::env::var("MODELSTORE_HF_ENDPOINT").ok().filter(|v| !v.is_empty()))
                .unwrap_or_else(|| store::pull::DEFAULT_ENDPOINT.to_string());
            let token = store::pull::token_from(&|k| std::env::var(k).ok());
            let client = store::pull::UreqHf::new(&base, token);
            let _lock = if yes { Some(lock_and_recover(&env)?) } else { None };
            let plan = store::pull::plan(&client, &repo, &revision, file.as_deref(), &include)?;
            if !yes {
                let free = real.free_space(&store::nearest_existing(&store.root)).ok();
                if json {
                    println!("{}", serde_json::to_string_pretty(&plan)?);
                } else {
                    print!("{}", store::pull::render_plan(&plan, free));
                }
                return Ok(());
            }
            let mut reg = store.load()?;
            let mut out = std::io::stdout();
            let done = store::pull::execute(&plan, &client, &store, &mut reg, &real, &mut out)?;
            if json {
                println!("{}", serde_json::to_string_pretty(&done)?);
            } else {
                println!("Pulled {} file(s) into {}.", done.len(), report::short(&store.root.to_string_lossy()));
            }
        }
        Cmd::Clean { partial, apply, json, min_age_secs } => {
            if !partial {
                bail!("nothing to clean: pass --partial");
            }
            let _lock = if apply { Some(lock_and_recover(&env)?) } else { None };
            // Plugins find partial downloads directly; no filesystem walk is needed.
            let empty = walker::Walked { files: vec![], unknown_large: vec![], stats: Default::default() };
            let mut inv = inventory::Inventory::from_walk(empty);
            for src in sources::default_sources(&store.root) {
                src.annotate(&mut inv);
            }
            let now_ns = journal::now_ms() as i64 * 1_000_000;
            let mut plan = clean::plan(&inv.partials, now_ns, min_age_secs);
            if apply {
                clean::apply(&mut plan, &real);
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&plan)?);
            } else {
                print!("{}", clean::render_human(&plan));
            }
        }
    }
    Ok(())
}

fn store_cmd(cmd: StoreCmd, store: &store::Store, env: &journal::Env, real: &ops::RealOps, progress: &progress::Progress) -> Result<()> {
    match cmd {
        StoreCmd::Import { mut scan, paths, apply, trust_cache } => {
            if !paths.is_empty() {
                scan.path.extend(paths);
                scan.root_only = true;
            }
            if scan.root_only && scan.path.is_empty() {
                bail!("--root-only needs at least one --path");
            }
            scan.hash_all = true;
            let _lock = if apply { Some(lock_and_recover(env)?) } else { None };
            let mut reg = store.load()?;
            let inv = build_inventory(&scan, progress, store);
            let mut plan = store::import::plan(&inv, store, &reg, real);
            if apply {
                store::import::apply(&mut plan, store, &mut reg, env, real, &store::import::ImportOptions { trust_cache, crash: None })?;
            }
            if scan.json {
                println!("{}", serde_json::to_string_pretty(&serde_json::json!({ "plan": plan, "summary": plan.summary() }))?);
            } else {
                print!("{}", store::import::render_human(&plan));
            }
            let s = plan.summary();
            if s.failed > 0 || s.cross_device > 0 {
                std::process::exit(1);
            }
        }
        StoreCmd::Ls { json } => {
            let l = store::cmds::ls(store, &store.load()?);
            if json {
                println!("{}", serde_json::to_string_pretty(&l)?);
            } else {
                print!("{}", store::cmds::render_ls(&l));
            }
        }
        StoreCmd::Verify { json } => {
            let r = store::cmds::verify(store, &store.load()?);
            if json {
                println!("{}", serde_json::to_string_pretty(&r)?);
            } else {
                print!("{}", store::cmds::render_verify(&r));
            }
            if !r.problems.is_empty() {
                std::process::exit(1);
            }
        }
        StoreCmd::Gc { apply, json } => {
            let _lock = if apply { Some(lock_and_recover(env)?) } else { None };
            let mut reg = store.load()?;
            let mut plan = store::cmds::gc_plan(store, &reg);
            if apply {
                store::cmds::gc_apply(&mut plan, store, &mut reg, real)?;
            }
            if json {
                println!("{}", serde_json::to_string_pretty(&plan)?);
            } else {
                print!("{}", store::cmds::render_gc(&plan));
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod cli_tests {
    use super::*;

    #[test]
    fn analyze_pairs_flag_takes_two_paths_and_chunk_sizes_are_binary() {
        let c = Cli::try_parse_from(["modelstore", "analyze", "--pairs", "/a", "/b", "--chunk-avg", "512KiB"]).unwrap();
        match c.cmd {
            Cmd::Analyze { pairs, chunk_min, chunk_avg, chunk_max, .. } => {
                assert_eq!(pairs, vec![PathBuf::from("/a"), PathBuf::from("/b")]);
                assert_eq!((chunk_min, chunk_avg, chunk_max), (256 << 10, 512 << 10, 4 << 20));
            }
            _ => panic!("expected analyze"),
        }
        assert!(Cli::try_parse_from(["modelstore", "analyze", "--pairs", "/only-one"]).is_err());
    }
}
