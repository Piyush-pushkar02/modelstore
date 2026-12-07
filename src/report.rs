//! Turn an Inventory into rows, statuses and totals; render as a table or JSON.
use crate::hashing::HashStats;
use crate::dedup::{pick_keeper, reclaim_of, Plan, Status};
use crate::ops::Ops;
use crate::plat;
use crate::inventory::{Inventory, PhysFile};
use crate::walker::WalkStats;
use comfy_table::{presets::UTF8_FULL_CONDENSED, ContentArrangement, Table};
use serde::Serialize;
use std::collections::{BTreeMap, BTreeSet};

#[derive(Debug, Serialize)]
pub struct Row {
    pub model: String,
    pub app: String,
    pub refs: Vec<String>,
    pub paths: Vec<String>,
    pub confidence: String,
    pub format: String,
    pub quant: Option<String>,
    pub architecture: Option<String>,
    pub params: Option<u64>,
    pub context_length: Option<u64>,
    pub size_bytes: u64,
    pub modified: String,
    pub path: String,
    pub hash: Option<String>,
    pub statuses: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct DupGroupOut {
    pub hash: String,
    pub size_bytes: u64,
    pub reclaimable_bytes: u64,
    /// `reclaimable_bytes` is measured (false: an upper bound, the filesystem cannot report
    /// which blocks are shared).
    pub reclaimable_exact: bool,
    /// Members that already share storage with the keeper (clones) and free nothing.
    pub already_shared: usize,
    pub paths: Vec<String>,
    /// What `dedup` would do with each member (filled in by `attach_plan`): the keeper, the
    /// method (`clone` / `hardlink`) for each replacement, or why a member is skipped.
    pub planned: Vec<PlannedMember>,
}

#[derive(Debug, Serialize)]
pub struct PlannedMember {
    pub path: String,
    /// `keep`, `replace` or `skip`.
    pub role: String,
    pub method: Option<String>,
    pub note: Option<String>,
}

/// What one volume holding model files can do (probed, see `ops::RealOps::capability`).
#[derive(Debug, Serialize)]
pub struct VolumeOut {
    pub mount: String,
    /// Filesystem name for display only.
    pub fs: String,
    pub clone: bool,
    pub hardlink: bool,
    /// `no clones, hard links available`
    pub summary: String,
    pub files: usize,
}

#[derive(Debug, Serialize)]
pub struct HeuristicGroup {
    pub note: String,
    pub family: String,
    pub members: Vec<String>,
}

#[derive(Debug, Serialize)]
pub struct Totals {
    pub physical_files: usize,
    pub total_bytes: u64,
    /// Bytes saved by sharing: size x (references - 1) per shared physical file.
    pub already_shared_bytes: u64,
    pub shared_files: usize,
    pub exact_duplicate_reclaimable_bytes: u64,
    /// The reclaimable figure is measured, not an upper bound.
    pub exact_duplicate_reclaimable_exact: bool,
    pub partial_download_waste_bytes: u64,
    pub orphan_bytes: u64,
}

#[derive(Debug, Serialize)]
pub struct PartialOut {
    pub app: String,
    pub model: String,
    pub path: String,
    pub incomplete_files: usize,
    pub allocated_bytes: u64,
    pub apparent_bytes: u64,
    pub missing_shards: Vec<String>,
    pub expected_bytes: Option<u64>,
    pub modified: String,
}

#[derive(Debug, Serialize)]
pub struct OrphanOut {
    pub app: String,
    pub path: String,
    pub bytes: u64,
    pub modified: String,
}

#[derive(Debug, Serialize)]
pub struct UnknownLarge {
    pub path: String,
    pub bytes: u64,
}

#[derive(Debug, Serialize)]
pub struct Report {
    pub files: Vec<Row>,
    pub exact_duplicates: Vec<DupGroupOut>,
    pub same_model_different_bytes: Vec<HeuristicGroup>,
    pub partial_downloads: Vec<PartialOut>,
    pub orphans: Vec<OrphanOut>,
    pub totals: Totals,
    pub hash: HashStats,
    pub walk: WalkStats,
    pub unknown_large_files: Vec<UnknownLarge>,
    pub warnings: Vec<String>,
    pub volumes: Vec<VolumeOut>,
}

pub fn short(p: &str) -> String {
    match dirs::home_dir() {
        Some(h) => match p.strip_prefix(h.to_string_lossy().as_ref()) {
            Some(rest) => format!("~{rest}"),
            None => p.to_string(),
        },
        None => p.to_string(),
    }
}

pub fn gib(b: u64) -> String {
    const U: [&str; 5] = ["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = b as f64;
    let mut i = 0;
    while v >= 1024.0 && i < U.len() - 1 {
        v /= 1024.0;
        i += 1;
    }
    if i == 0 {
        format!("{b} B")
    } else {
        format!("{v:.2} {}", U[i])
    }
}

/// UTC date from nanoseconds since epoch (Howard Hinnant's civil-from-days).
pub fn date(ns: i64) -> String {
    let days = ns.div_euclid(1_000_000_000).div_euclid(86_400);
    let z = days + 719_468;
    let era = z.div_euclid(146_097);
    let doe = z.rem_euclid(146_097);
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146_096) / 365;
    let y = yoe + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    format!("{:04}-{:02}-{:02}", if m <= 2 { y + 1 } else { y }, m, d)
}

/// Normalize a model name to a loose family key: "mlx-community/Qwen3-32B-4bit" -> "qwen3 32b".
pub fn normalize(name: &str) -> String {
    const DROP: [&str; 14] = [
        "latest", "instruct", "chat", "it", "gguf", "mlx", "awq", "gptq", "bf16", "fp16", "f16", "f32", "fp8", "int4",
    ];
    name.rsplit('/').next().unwrap_or(name).to_ascii_lowercase()
        .split(|c: char| matches!(c, '-' | '_' | ':' | ' ' | '/'))
        .filter(|t| !t.is_empty())
        .filter(|t| !DROP.contains(t))
        .filter(|t| {
            let digits_then = |suffix: &str| t.strip_suffix(suffix).map_or(false, |d| !d.is_empty() && d.chars().all(|c| c.is_ascii_digit()));
            !(digits_then("bit") || digits_then("k") || t.starts_with('q') && t.chars().nth(1).map_or(false, |c| c.is_ascii_digit()) || t.starts_with("iq"))
        })
        .collect::<Vec<_>>()
        .join(" ")
}

pub fn build(inv: &Inventory) -> Report {
    let mut rows: Vec<Row> = Vec::new();
    let mut keys: Vec<BTreeSet<String>> = Vec::new(); // per row, family keys
    let mut apps: Vec<BTreeSet<String>> = Vec::new();

    let dup_of: BTreeMap<usize, usize> =
        inv.dup_groups.iter().enumerate().flat_map(|(g, d)| d.files.iter().map(move |&f| (f, g))).collect();

    let (mut shared_bytes, mut shared_files) = (0u64, 0usize);
    let (mut orphan_bytes, mut orphan_out) = (0u64, Vec::new());
    for (i, f) in inv.files.iter().enumerate() {
        let mut statuses = Vec::new();
        if dup_of.contains_key(&i) {
            statuses.push("exact-duplicate".to_string());
        }
        let n_refs = if f.refs.is_empty() { f.paths.len() } else { f.refs.len() };
        if n_refs >= 2 {
            statuses.push("shared".into());
            shared_bytes += f.size * (n_refs as u64 - 1);
            shared_files += 1;
        }
        for fl in &f.flags {
            statuses.push(fl.clone());
        }
        if f.flags.contains("orphan") {
            orphan_bytes += f.size;
            orphan_out.push(OrphanOut { app: f.app_hint.clone().unwrap_or_default(), path: f.canonical.display().to_string(), bytes: f.size, modified: date(f.mtime_ns) });
        }
        let first_path = f.paths.first().unwrap_or(&f.canonical);
        let file_name = first_path.file_name().map(|n| n.to_string_lossy().into_owned()).unwrap_or_default();
        let models: BTreeSet<&str> = f.refs.iter().map(|r| r.model.as_str()).collect();
        let model = if !models.is_empty() {
            models.into_iter().collect::<Vec<_>>().join(", ")
        } else {
            f.info.name.clone().unwrap_or(file_name.clone())
        };
        let mut k: BTreeSet<String> = f
            .refs
            .iter()
            .map(|r| if r.app == "ollama" { normalize(&format!("{} {}", r.model, r.tag)) } else { normalize(&r.model) })
            .filter(|s| !s.is_empty())
            .collect();
        if k.is_empty() {
            let hexish = |t: &str| t.len() >= 16 && t.chars().all(|c| c.is_ascii_hexdigit() || c == '-' || c == '_');
            let cand = f.info.name.clone().or_else(|| {
                let stem = first_path.file_stem()?.to_string_lossy().into_owned();
                (!hexish(&stem) && !stem.starts_with("sha256")).then_some(stem)
            });
            if let Some(c) = cand.map(|c| normalize(&c)).filter(|c| !c.is_empty()) {
                k.insert(c);
            }
        }
        keys.push(k);
        let app = if f.refs.is_empty() {
            f.app_hint.clone().unwrap_or_else(|| "unknown".into())
        } else {
            f.refs.iter().map(|r| r.app.clone()).collect::<BTreeSet<_>>().into_iter().collect::<Vec<_>>().join("+")
        };
        apps.push(f.refs.iter().map(|r| r.app.clone()).chain(f.app_hint.clone()).collect());
        rows.push(Row {
            model,
            app,
            refs: f.refs.iter().map(|r| r.label()).collect(),
            paths: f.paths.iter().map(|p| p.display().to_string()).collect(),
            confidence: f.confidence.clone(),
            format: f.format.clone(),
            quant: f.info.quant.clone(),
            architecture: f.info.architecture.clone().or_else(|| f.info.model_type.clone()),
            params: f.info.params,
            context_length: f.info.context_length,
            size_bytes: f.size,
            modified: date(f.mtime_ns),
            path: f.canonical.display().to_string(),
            hash: f.hash.clone(),
            statuses,
        });
    }
    let n_files = rows.len();

    let mut partial_out = Vec::new();
    let mut partial_waste = 0;
    for p in &inv.partials {
        partial_waste += p.bytes;
        let statuses = vec!["partial-download".to_string()];
        let k: BTreeSet<String> = [normalize(&p.model)].into_iter().filter(|s| !s.is_empty()).collect();
        keys.push(k);
        apps.push([p.app.clone()].into_iter().collect());
        rows.push(Row {
            model: p.model.clone(),
            app: p.app.clone(),
            refs: vec![p.app.clone()],
            paths: vec![p.path.display().to_string()],
            confidence: "-".into(),
            format: if p.missing_shards.is_empty() && p.incomplete_files.is_empty() { "?".into() } else { "safetensors".into() },
            quant: None,
            architecture: None,
            params: None,
            context_length: None,
            size_bytes: p.bytes,
            modified: p.mtime_ns.map(date).unwrap_or_else(|| "-".into()),
            path: p.path.display().to_string(),
            hash: None,
            statuses,
        });
        partial_out.push(PartialOut {
            app: p.app.clone(),
            model: p.model.clone(),
            path: p.path.display().to_string(),
            incomplete_files: p.incomplete_files.len(),
            allocated_bytes: p.bytes,
            apparent_bytes: p.apparent_bytes,
            missing_shards: p.missing_shards.clone(),
            expected_bytes: p.expected_bytes,
            modified: p.mtime_ns.map(date).unwrap_or_else(|| "-".into()),
        });
    }

    // Heuristic: same family key across different physical files (rows of files + partial models).
    let mut by_key: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (i, ks) in keys.iter().enumerate() {
        for k in ks {
            by_key.entry(k.as_str()).or_default().push(i);
        }
    }
    let mut heur = Vec::new();
    let mut flag: BTreeSet<usize> = BTreeSet::new();
    for (k, idx) in &by_key {
        if idx.len() < 2 {
            continue;
        }
        let fmts: BTreeSet<&str> = idx.iter().map(|&i| rows[i].format.as_str()).collect();
        let aps: BTreeSet<&String> = idx.iter().flat_map(|&i| apps[i].iter()).collect();
        let same_dup = idx.iter().all(|&i| i < n_files && dup_of.get(&i) == dup_of.get(&idx[0]) && dup_of.contains_key(&i));
        if (fmts.len() > 1 || aps.len() > 1) && !same_dup {
            heur.push(HeuristicGroup {
                note: "heuristic: names normalize to the same family; bytes differ (different quantization or format)".into(),
                family: k.to_string(),
                members: idx
                    .iter()
                    .map(|&i| {
                        let r = &rows[i];
                        let what = if i >= n_files && r.statuses.first().map(|s| s == "partial-download").unwrap_or(false) { " [incomplete]" } else { "" };
                        format!("{} {} {} ({}){}", r.refs.join("+"), r.model, r.format, gib(r.size_bytes), what)
                    })
                    .collect(),
            });
            flag.extend(idx.iter().copied());
        }
    }
    for i in flag {
        rows[i].statuses.push("same-model-different-bytes (heuristic)".into());
    }

    let mut dups = Vec::new();
    let (mut reclaim, mut reclaim_exact) = (0, true);
    for g in &inv.dup_groups {
        // Same keeper the dedup plan would use; only members that are not already clones of
        // it, and only their private bytes, are reclaimable.
        let members: Vec<&PhysFile> = g.files.iter().map(|&i| &inv.files[i]).collect();
        let (ki, _) = pick_keeper(&members);
        let (mut r, mut exact, mut shared) = (0u64, true, 0usize);
        for (_, f) in members.iter().enumerate().filter(|(i, _)| *i != ki) {
            let rc = reclaim_of(members[ki], f);
            r += rc.bytes;
            exact &= rc.exact;
            shared += rc.shared as usize;
        }
        reclaim += r;
        reclaim_exact &= exact;
        dups.push(DupGroupOut {
            hash: g.hash.clone(),
            size_bytes: g.size,
            reclaimable_bytes: r,
            reclaimable_exact: exact,
            already_shared: shared,
            paths: g.files.iter().map(|&i| inv.files[i].canonical.display().to_string()).collect(),
            planned: vec![],
        });
    }

    let total = inv.files.iter().map(|f| f.size).sum::<u64>() + partial_waste + orphan_bytes;
    rows.sort_by(|a, b| b.size_bytes.cmp(&a.size_bytes).then(a.path.cmp(&b.path)));
    Report {
        files: rows,
        exact_duplicates: dups,
        same_model_different_bytes: heur,
        partial_downloads: partial_out,
        orphans: orphan_out,
        totals: Totals {
            physical_files: inv.files.len(),
            total_bytes: total,
            already_shared_bytes: shared_bytes,
            shared_files,
            exact_duplicate_reclaimable_bytes: reclaim,
            exact_duplicate_reclaimable_exact: reclaim_exact,
            partial_download_waste_bytes: partial_waste,
            orphan_bytes,
        },
        hash: inv.hash_stats.clone(),
        walk: inv.walk.clone(),
        unknown_large_files: inv.unknown_large.iter().map(|(p, b)| UnknownLarge { path: p.display().to_string(), bytes: *b }).collect(),
        warnings: inv.warnings.clone(),
        volumes: vec![],
    }
}

/// Capability of every volume that holds a model file: one probe per volume, in a writable
/// directory of the volume when there is one (the probe creates and removes a tiny temp file).
pub fn volumes(inv: &Inventory, ops: &dyn Ops) -> Vec<VolumeOut> {
    use std::collections::BTreeMap;
    let mut by_dev: BTreeMap<u64, Vec<&PhysFile>> = BTreeMap::new();
    for f in inv.files.iter().filter(|f| !f.is_dir) {
        by_dev.entry(ops.device_id(&f.canonical, f.dev)).or_default().push(f);
    }
    let mut out: Vec<VolumeOut> = by_dev
        .values()
        .map(|files| {
            let dirs: Vec<&std::path::Path> = files.iter().map(|f| plat::dir_of(&f.canonical)).collect();
            let dir = dirs.iter().find(|d| plat::writable(d)).or(dirs.first()).copied().unwrap_or(std::path::Path::new("."));
            let cap = ops.capability(dir);
            let info = plat::fs_info(dir);
            let fs = if cap.fs.is_empty() { info.name } else { cap.fs.clone() };
            VolumeOut { mount: info.mount.display().to_string(), fs, clone: cap.clone, hardlink: cap.hardlink, summary: cap.describe(), files: files.len() }
        })
        .collect();
    out.sort_by(|a, b| a.mount.cmp(&b.mount));
    out
}

/// Add, per duplicate group, what `dedup` (default policy) would do with each member.
pub fn attach_plan(rep: &mut Report, plan: &Plan) {
    for g in &mut rep.exact_duplicates {
        let Some(pg) = plan.groups.iter().find(|p| p.hash == g.hash) else { continue };
        let mut v = vec![PlannedMember { path: pg.keeper.path.display().to_string(), role: "keep".into(), method: None, note: Some(pg.keeper_reason.clone()) }];
        for t in &pg.targets {
            let (role, note) = match &t.status {
                Status::Planned | Status::Replaced => ("replace", None),
                Status::Skipped(r) | Status::Failed(r) => ("skip", Some(r.clone())),
            };
            v.push(PlannedMember { path: t.file.path.display().to_string(), role: role.into(), method: t.method.map(|m| m.name().to_string()), note });
        }
        g.planned = v;
    }
}

pub fn render_human(r: &Report) -> String {
    use std::fmt::Write;
    let mut s = String::new();
    let mut t = Table::new();
    t.load_preset(UTF8_FULL_CONDENSED).set_content_arrangement(ContentArrangement::Dynamic).set_width(170);
    t.set_header(["model", "app / refs", "format", "quant", "size", "modified", "status"]);
    for row in &r.files {
        let mut model = row.model.clone();
        if let Some(a) = &row.architecture {
            model.push_str(&format!("\n[{a}]"));
        }
        if let Some(p) = row.params {
            model.push_str(&if p >= 1_000_000_000 { format!(" {:.1}B", p as f64 / 1e9) } else { format!(" {:.0}M", p as f64 / 1e6) });
        }
        t.add_row([
            model,
            if row.refs.is_empty() { format!("{}\n{}", row.app, short(&row.paths.first().cloned().unwrap_or_default())) } else { row.refs.join("\n") },
            if row.confidence == "low" { format!("{} (low confidence)", row.format) } else { row.format.clone() },
            row.quant.clone().unwrap_or_else(|| "-".into()),
            gib(row.size_bytes),
            row.modified.clone(),
            if row.statuses.is_empty() { "ok".into() } else { row.statuses.join("\n") },
        ]);
    }
    let _ = writeln!(s, "{t}");

    if !r.exact_duplicates.is_empty() {
        let _ = writeln!(s, "\nExact duplicates:");
        for g in &r.exact_duplicates {
            let shared = if g.already_shared > 0 { format!(", {} already share storage (clones)", g.already_shared) } else { String::new() };
            let _ = writeln!(
                s,
                "  {} copies of {} each (reclaimable {}{}{}), blake3 {}",
                g.paths.len(),
                gib(g.size_bytes),
                if g.reclaimable_exact { "" } else { "up to " },
                gib(g.reclaimable_bytes),
                shared,
                &g.hash[..16]
            );
            if g.planned.is_empty() {
                for p in &g.paths {
                    let _ = writeln!(s, "    {p}");
                }
            }
            for m in &g.planned {
                let what = match (m.role.as_str(), &m.method) {
                    ("replace", Some(x)) => format!("replace ({x})"),
                    ("skip", _) => "skip".to_string(),
                    (r, _) => r.to_string(),
                };
                let note = m.note.as_deref().map(|n| format!("  [{n}]")).unwrap_or_default();
                let _ = writeln!(s, "    {what:<18}{}{note}", short(&m.path));
            }
        }
    }
    if !r.volumes.is_empty() {
        let _ = writeln!(s, "\nVolumes (what dedup can use on each, found by trying):");
        for v in &r.volumes {
            let _ = writeln!(s, "  {} ({}): {}", short(&v.mount), v.fs, v.summary);
        }
    }
    if !r.same_model_different_bytes.is_empty() {
        let _ = writeln!(s, "\nSame model, different bytes (heuristic, name-based; not proof of equivalence):");
        for g in &r.same_model_different_bytes {
            let _ = writeln!(s, "  family \"{}\"", g.family);
            for m in &g.members {
                let _ = writeln!(s, "    - {m}");
            }
        }
    }
    if !r.partial_downloads.is_empty() {
        let _ = writeln!(s, "\nPartial downloads:");
        for p in &r.partial_downloads {
            let _ = writeln!(s, "  {}:{}  {} incomplete file(s), {} on disk ({} apparent)", p.app, p.model, p.incomplete_files, gib(p.allocated_bytes), gib(p.apparent_bytes));
            if !p.missing_shards.is_empty() {
                let _ = writeln!(s, "    snapshot is missing {} shard(s): {}", p.missing_shards.len(), p.missing_shards.join(", "));
            }
            if let Some(e) = p.expected_bytes {
                let _ = writeln!(s, "    index.json expects {} of weights", gib(e));
            }
        }
    }
    if !r.orphans.is_empty() {
        let _ = writeln!(s, "\nOrphans (weights an app stores but nothing references):");
        for o in &r.orphans {
            let _ = writeln!(s, "  {}  {}  {}", gib(o.bytes), o.modified, short(&o.path));
        }
    }
    for w in &r.warnings {
        let _ = writeln!(s, "warning: {w}");
    }
    let t = &r.totals;
    let _ = writeln!(s, "\nTotals ({} physical weight files):", t.physical_files);
    let _ = writeln!(s, "  total on disk                 {}", gib(t.total_bytes));
    let _ = writeln!(s, "  already shared (saved)        {}  ({} shared file(s))", gib(t.already_shared_bytes), t.shared_files);
    let _ = writeln!(
        s,
        "  exact-duplicate reclaimable   {}{}",
        if t.exact_duplicate_reclaimable_exact { "" } else { "up to " },
        gib(t.exact_duplicate_reclaimable_bytes)
    );
    let _ = writeln!(s, "  partial-download waste        {}", gib(t.partial_download_waste_bytes));
    let _ = writeln!(s, "  orphans                       {}", gib(t.orphan_bytes));
    if !r.unknown_large_files.is_empty() {
        let _ = writeln!(s, "\nUnknown large files (not a recognised model format):");
        for u in &r.unknown_large_files {
            let _ = writeln!(s, "  {}  {}", gib(u.bytes), short(&u.path));
        }
    }
    let w = &r.walk;
    let _ = writeln!(
        s,
        "walk: {} entries, {} pruned dirs, {} files >= min-size, {} opened, {} identified, {} unknown large, {} errors in {:.1}s",
        w.entries, w.pruned_dirs, w.candidates, w.opened, w.identified, w.unknown_large, w.errors, w.seconds
    );
    let _ = writeln!(
        s,
        "hashed {} files / {} in {:.1}s, {} cache hits",
        r.hash.hashed_files,
        gib(r.hash.hashed_bytes),
        r.hash.seconds,
        r.hash.cache_hits
    );
    s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn normalizes_names() {
        assert_eq!(normalize("mlx-community/Qwen3-32B-4bit"), "qwen3 32b");
        assert_eq!(normalize("qwen3 32b"), "qwen3 32b");
        assert_eq!(normalize("qwen3 14b-16k"), "qwen3 14b");
        assert_eq!(normalize("llama3.2 latest"), "llama3.2");
        assert_eq!(normalize("Qwen2.5-7B-Instruct-4bit"), "qwen2.5 7b");
    }

    struct Caps(bool, bool);
    impl crate::ops::Ops for Caps {
        fn clone_supported(&self, _: &std::path::Path) -> bool {
            self.0
        }
        fn hardlink_supported(&self, _: &std::path::Path) -> bool {
            self.1
        }
        fn clone_file(&self, _: &std::path::Path, _: &std::path::Path) -> std::io::Result<()> {
            Err(std::io::ErrorKind::Unsupported.into())
        }
        fn hard_link(&self, _: &std::path::Path, _: &std::path::Path) -> std::io::Result<()> {
            Err(std::io::ErrorKind::Unsupported.into())
        }
        fn free_space(&self, _: &std::path::Path) -> std::io::Result<u64> {
            Ok(0)
        }
        fn trash(&self, _: &std::path::Path) -> Result<(), String> {
            Ok(())
        }
    }

    #[test]
    fn scan_prints_each_volumes_capability_and_the_method_per_file() {
        use crate::dedup::build_plan;
        use crate::hashing::HashCache;
        use crate::journal::Env;
        use crate::method::Policy;
        use crate::walker::{walk, WalkConfig};
        let d = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(d.path()).unwrap();
        for n in ["a", "b"] {
            std::fs::create_dir_all(root.join(n)).unwrap();
            let mut v = b"GGUF\x03\0\0\0".to_vec();
            v.extend([7u8; 64]);
            std::fs::write(root.join(n).join("m.gguf"), v).unwrap();
        }
        let w = walk(&WalkConfig { roots: vec![root.clone()], min_size: 0, prune: vec![], keep_unknown: false });
        let mut inv = crate::inventory::Inventory::from_walk(w);
        inv.finish(true, &mut HashCache::load(None));
        let env = Env { journal_dir: root.join("state/journal"), lock_path: root.join("state/lock") };
        for (ops, want, method) in [
            (Caps(false, true), "no clones, hard links available", None),
            (Caps(true, true), "clones and hard links available", Some("clone")),
            (Caps(false, false), "neither clones nor hard links", None),
        ] {
            let mut rep = build(&inv);
            rep.volumes = volumes(&inv, &ops);
            assert_eq!(rep.volumes.len(), 1);
            assert_eq!((rep.volumes[0].files, rep.volumes[0].summary.as_str()), (2, want));
            attach_plan(&mut rep, &build_plan(&inv, &env, &ops, &Policy::auto(), 0));
            let planned = &rep.exact_duplicates[0].planned;
            assert_eq!(planned.len(), 2);
            assert_eq!(planned[0].role, "keep");
            assert_eq!(planned[1].method.as_deref(), method, "{planned:?}");
            let text = render_human(&rep);
            assert!(text.contains("Volumes") && text.contains(want), "{text}");
            match method {
                Some(m) => assert!(text.contains(&format!("replace ({m})")), "{text}"),
                None => assert!(text.contains("skip"), "{text}"),
            }
            assert!(serde_json::to_string(&rep).unwrap().contains("\"volumes\""));
        }
    }

    #[test]
    fn formats_date() {
        assert_eq!(date(0), "1970-01-01");
        assert_eq!(date(1_765_000_000 * 1_000_000_000), "2025-12-06");
    }
}
