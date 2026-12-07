//! Live progress on stderr for the long scan phases (walk, sniff, hash).
//!
//! `Progress` is a cheap clonable handle. `Progress::off()` is a no-op: every method returns at once,
//! so library code and tests call it unconditionally. Output goes to stderr only and only when stderr is
//! a terminal (see `enabled`); stdout and `--json` are never touched. Hot paths (one call per directory
//! entry) only bump atomics; a ticker thread redraws at ~10 Hz.
use indicatif::{HumanBytes, HumanCount, ProgressBar, ProgressDrawTarget, ProgressStyle};
use std::io::IsTerminal;
use std::path::Path;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering::Relaxed};
use std::sync::{Arc, Mutex};
use std::thread::JoinHandle;
use std::time::{Duration, Instant};

/// Pure decision, separated from the environment so it can be tested.
pub fn enabled(no_progress_flag: bool, stderr_is_tty: bool, term: Option<&str>) -> bool {
    !no_progress_flag && stderr_is_tty && term != Some("dumb")
}

#[derive(Default)]
struct Counters {
    dirs: AtomicU64,
    files: AtomicU64,
    cands: AtomicU64,
    cand_bytes: AtomicU64,
    hash_files_done: AtomicU64,
}

struct Inner {
    color: bool,
    c: Counters,
    root: Mutex<String>,
    bar: Mutex<Option<ProgressBar>>,
    started: Mutex<Instant>,
    stop: Arc<AtomicBool>,
    ticker: Mutex<Option<JoinHandle<()>>>,
    hash_total_files: AtomicU64,
    hash_hits: AtomicU64,
}

#[derive(Clone)]
pub struct Progress {
    inner: Option<Arc<Inner>>,
}

impl Progress {
    /// No-op handle.
    pub fn off() -> Self {
        Progress { inner: None }
    }

    /// Live handle (stderr, 10 Hz). `color` false = plain output (NO_COLOR).
    pub fn live(color: bool) -> Self {
        Progress {
            inner: Some(Arc::new(Inner {
                color,
                c: Counters::default(),
                root: Mutex::new(String::new()),
                bar: Mutex::new(None),
                started: Mutex::new(Instant::now()),
                stop: Arc::new(AtomicBool::new(false)),
                ticker: Mutex::new(None),
                hash_total_files: AtomicU64::new(0),
                hash_hits: AtomicU64::new(0),
            })),
        }
    }

    /// Live only when stderr is a terminal, `--no-progress` is absent and TERM is not `dumb`.
    pub fn auto(no_progress_flag: bool) -> Self {
        let term = std::env::var("TERM").ok();
        if !enabled(no_progress_flag, std::io::stderr().is_terminal(), term.as_deref()) {
            return Self::off();
        }
        Self::live(std::env::var_os("NO_COLOR").map_or(true, |v| v.is_empty()))
    }

    pub fn is_live(&self) -> bool {
        self.inner.is_some()
    }

    fn style(&self, tpl: &str) -> ProgressStyle {
        let tpl = if self.inner.as_ref().is_some_and(|i| i.color) { tpl.to_string() } else { tpl.replace(".cyan/blue", "").replace(".cyan", "") };
        ProgressStyle::with_template(&tpl).unwrap_or_else(|_| ProgressStyle::default_bar())
    }

    fn mark(&self, i: &Inner) -> &'static str {
        if i.color { "\x1b[32m✔\x1b[0m" } else { "done" }
    }

    fn begin(&self, i: &Inner, bar: ProgressBar) {
        *i.started.lock().unwrap() = Instant::now();
        *i.bar.lock().unwrap() = Some(bar);
    }

    /// Stop the ticker, clear the live line and leave a one-line summary.
    fn finish(&self, summary: String) {
        let Some(i) = &self.inner else { return };
        i.stop.store(true, Relaxed);
        if let Some(t) = i.ticker.lock().unwrap().take() {
            let _ = t.join();
        }
        if let Some(b) = i.bar.lock().unwrap().take() {
            b.finish_and_clear();
        }
        eprintln!("{} {}", self.mark(i), summary);
    }

    fn secs(i: &Inner) -> f64 {
        i.started.lock().unwrap().elapsed().as_secs_f64()
    }

    // ---- walk ----------------------------------------------------------------------------------

    pub fn walk_start(&self) {
        let Some(i) = &self.inner else { return };
        let bar = ProgressBar::with_draw_target(None, ProgressDrawTarget::stderr_with_hz(10));
        bar.set_style(self.style("{spinner:.cyan} walking {elapsed:>4} {wide_msg}"));
        self.begin(i, bar.clone());
        i.stop.store(false, Relaxed);
        let me = Arc::clone(i);
        let t = std::thread::spawn(move || {
            while !me.stop.load(Relaxed) {
                let root = me.root.lock().unwrap().clone();
                bar.set_message(format!(
                    "{} dirs · {} files · {} candidates ({}){}",
                    HumanCount(me.c.dirs.load(Relaxed)),
                    HumanCount(me.c.files.load(Relaxed)),
                    HumanCount(me.c.cands.load(Relaxed)),
                    HumanBytes(me.c.cand_bytes.load(Relaxed)),
                    if root.is_empty() { String::new() } else { format!(" · {root}") },
                ));
                bar.tick();
                std::thread::sleep(Duration::from_millis(100));
            }
        });
        *i.ticker.lock().unwrap() = Some(t);
    }

    /// One call per directory entry: atomics only.
    #[inline]
    pub fn walk_entry(&self, is_dir: bool) {
        if let Some(i) = &self.inner {
            if is_dir { &i.c.dirs } else { &i.c.files }.fetch_add(1, Relaxed);
        }
    }

    #[inline]
    pub fn walk_candidate(&self, bytes: u64) {
        if let Some(i) = &self.inner {
            i.c.cands.fetch_add(1, Relaxed);
            i.c.cand_bytes.fetch_add(bytes, Relaxed);
        }
    }

    /// Current top-level directory (called only for root and depth-1 directories).
    pub fn walk_root(&self, path: &Path) {
        if let Some(i) = &self.inner {
            let s = crate::report::short(&path.to_string_lossy());
            let s = if s.chars().count() > 40 { format!("…{}", s.chars().skip(s.chars().count() - 39).collect::<String>()) } else { s };
            *i.root.lock().unwrap() = s;
        }
    }

    pub fn walk_end(&self) {
        let Some(i) = &self.inner else { return };
        let s = format!(
            "walked {} files in {} dirs in {:.1}s, {} candidates ({})",
            HumanCount(i.c.files.load(Relaxed)),
            HumanCount(i.c.dirs.load(Relaxed)),
            Self::secs(i),
            HumanCount(i.c.cands.load(Relaxed)),
            HumanBytes(i.c.cand_bytes.load(Relaxed)),
        );
        self.finish(s);
    }

    // ---- sniff ---------------------------------------------------------------------------------

    pub fn sniff_start(&self, total: u64) {
        let Some(i) = &self.inner else { return };
        let bar = ProgressBar::with_draw_target(Some(total), ProgressDrawTarget::stderr_with_hz(10));
        bar.set_style(self.style("{spinner:.cyan} identifying [{bar:28.cyan/blue}] {pos}/{len} files"));
        bar.enable_steady_tick(Duration::from_millis(100));
        self.begin(i, bar);
    }

    pub fn sniff_inc(&self) {
        if let Some(i) = &self.inner {
            if let Some(b) = i.bar.lock().unwrap().as_ref() {
                b.inc(1);
            }
        }
    }

    pub fn sniff_end(&self, identified: u64, bytes: u64) {
        let Some(i) = &self.inner else { return };
        let s = format!("identified {} model files ({}) in {:.1}s", HumanCount(identified), HumanBytes(bytes), Self::secs(i));
        self.finish(s);
    }

    // ---- hash ----------------------------------------------------------------------------------

    /// `total_bytes` is the bytes of cache misses (what will really be read).
    pub fn hash_start(&self, total_files: u64, total_bytes: u64, cache_hits: u64) {
        let Some(i) = &self.inner else { return };
        i.c.hash_files_done.store(0, Relaxed);
        i.hash_total_files.store(total_files, Relaxed);
        i.hash_hits.store(cache_hits, Relaxed);
        let bar = ProgressBar::with_draw_target(Some(total_bytes), ProgressDrawTarget::stderr_with_hz(10));
        bar.set_style(self.style(
            "{spinner:.cyan} hashing [{bar:28.cyan/blue}] {bytes}/{total_bytes} {binary_bytes_per_sec} ETA {eta} {wide_msg}",
        ));
        bar.set_message(self.hash_msg(i));
        bar.enable_steady_tick(Duration::from_millis(100));
        self.begin(i, bar);
    }

    fn hash_msg(&self, i: &Inner) -> String {
        format!(
            "· {}/{} files · {} cache hits",
            i.c.hash_files_done.load(Relaxed),
            i.hash_total_files.load(Relaxed),
            i.hash_hits.load(Relaxed)
        )
    }

    /// Bytes read so far (called per chunk from the hashing threads).
    pub fn hash_inc(&self, bytes: u64) {
        if let Some(i) = &self.inner {
            if let Some(b) = i.bar.lock().unwrap().as_ref() {
                b.inc(bytes);
            }
        }
    }

    pub fn hash_file_done(&self) {
        if let Some(i) = &self.inner {
            i.c.hash_files_done.fetch_add(1, Relaxed);
            if let Some(b) = i.bar.lock().unwrap().as_ref() {
                b.set_message(self.hash_msg(i));
            }
        }
    }

    pub fn hash_end(&self, hashed_files: usize, hashed_bytes: u64, cache_hits: usize, skipped: usize) {
        let Some(i) = &self.inner else { return };
        let mut s = format!("hashed {} files ({}) in {:.1}s", hashed_files, HumanBytes(hashed_bytes), Self::secs(i));
        s.push_str(&format!(", {cache_hits} cache hits, {skipped} skipped (unique size)"));
        self.finish(s);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn enabled_only_for_a_real_terminal_without_opt_out() {
        assert!(enabled(false, true, Some("xterm-256color")));
        assert!(enabled(false, true, None));
        assert!(!enabled(true, true, Some("xterm")));
        assert!(!enabled(false, false, Some("xterm")));
        assert!(!enabled(false, true, Some("dumb")));
    }

    #[test]
    fn off_handle_is_a_silent_no_op() {
        let p = Progress::off();
        assert!(!p.is_live());
        p.walk_start();
        p.walk_entry(true);
        p.walk_candidate(5);
        p.walk_root(Path::new("/x"));
        p.walk_end();
        p.sniff_start(3);
        p.sniff_inc();
        p.sniff_end(1, 1);
        p.hash_start(1, 1, 0);
        p.hash_inc(1);
        p.hash_file_done();
        p.hash_end(1, 1, 0, 0);
    }
}
