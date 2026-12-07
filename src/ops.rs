//! The filesystem operations dedup needs that are platform specific or that tests must be able
//! to fake: clone, hard link, per-volume capability, device id, free space, trash. Everything
//! goes through the small `Ops` trait so tests can simulate "no clone support", "no hard links",
//! "another device", "disk full" and "trash" without a real ext4 or a real Trash. The real
//! implementation calls the OS layer in `plat`.
use crate::plat;
use serde::Serialize;
use std::collections::HashMap;
use std::fs;
use std::io;
use std::path::Path;
use std::sync::{Mutex, OnceLock};

pub use crate::plat::{copy_metadata, fsync_dir, protect, remove_empty_dirs, set_mode, set_times};

/// What one volume can do, found by trying (see `RealOps::capability`), never by name.
#[derive(Debug, Clone, PartialEq, Eq, Serialize)]
pub struct Capability {
    /// Copy-on-write clones work.
    pub clone: bool,
    /// Hard links work.
    pub hardlink: bool,
    /// Filesystem name for display only.
    pub fs: String,
    /// Why neither works (or why the probe could not run).
    pub note: Option<String>,
}

impl Capability {
    pub fn new(clone: bool, hardlink: bool) -> Capability {
        Capability { clone, hardlink, fs: String::new(), note: None }
    }

    /// `no clones, hard links available`
    pub fn describe(&self) -> String {
        match (self.clone, self.hardlink) {
            (true, true) => "clones and hard links available".into(),
            (true, false) => "clones available, no hard links".into(),
            (false, true) => "no clones, hard links available".into(),
            (false, false) => match &self.note {
                Some(n) => format!("neither clones nor hard links ({n})"),
                None => "neither clones nor hard links".into(),
            },
        }
    }
}

pub trait Ops {
    /// Can `clone_file` work for files on the filesystem that holds `dir`?
    fn clone_supported(&self, dir: &Path) -> bool;
    /// Can `hard_link` work there? (Tests that only fake clones keep the default.)
    fn hardlink_supported(&self, _dir: &Path) -> bool {
        true
    }
    /// Both answers at once, plus the filesystem name for display.
    fn capability(&self, dir: &Path) -> Capability {
        Capability::new(self.clone_supported(dir), self.hardlink_supported(dir))
    }
    /// Can the current user write `path`? Real: `access(W_OK)`, which root always passes, so
    /// dedup never relies on it alone (see `dedup::read_only_intent`). Tests fake "root" here.
    fn can_write(&self, path: &Path) -> bool {
        plat::writable(path)
    }
    /// Does the file carry an immutable flag (chattr +i, chflags uchg/schg)?
    fn is_immutable(&self, path: &Path) -> bool {
        plat::immutable(path)
    }
    /// Copy-on-write clone `src` to the NEW path `dst`. Must fail if the filesystem cannot
    /// clone. It must NEVER fall back to a byte copy.
    fn clone_file(&self, src: &Path, dst: &Path) -> io::Result<()>;
    fn hard_link(&self, src: &Path, dst: &Path) -> io::Result<()>;
    /// Device id used for the "never across filesystems" rule. `real` is what stat said.
    fn device_id(&self, _path: &Path, real: u64) -> u64 {
        real
    }
    /// Bytes available to an unprivileged user on the filesystem holding `path`.
    fn free_space(&self, path: &Path) -> io::Result<u64>;
    /// Move to the OS Trash / Recycle Bin (never a hard delete).
    fn trash(&self, path: &Path) -> Result<(), String>;
}

pub struct RealOps;

/// Capability per volume, probed once per run. Keyed by device / volume id.
fn cache() -> &'static Mutex<HashMap<u64, Capability>> {
    static C: OnceLock<Mutex<HashMap<u64, Capability>>> = OnceLock::new();
    C.get_or_init(|| Mutex::new(HashMap::new()))
}

/// Size of the probe file: a multiple of every common cluster size (4 KiB and 64 KiB).
const PROBE_BYTES: usize = 128 * 1024;

/// Try a clone, then a hard link, in `dir` with a tiny temp file that is removed again.
/// `Err` when the probe could not run at all (for example the directory is not writable).
fn probe(dir: &Path) -> Result<(bool, bool), String> {
    use std::io::Write;
    use std::sync::atomic::{AtomicU32, Ordering};
    static N: AtomicU32 = AtomicU32::new(0);
    let id = format!("{}-{}", std::process::id(), N.fetch_add(1, Ordering::Relaxed));
    let src = dir.join(format!(".modelstore-probe-{id}"));
    let (c, l) = (dir.join(format!(".modelstore-probe-{id}-c")), dir.join(format!(".modelstore-probe-{id}-l")));
    let cleanup = || {
        for p in [&c, &l, &src] {
            let _ = fs::remove_file(p);
        }
    };
    let data: Vec<u8> = (0..PROBE_BYTES as u32 / 4).flat_map(|i| i.wrapping_mul(2_654_435_761).to_le_bytes()).collect();
    let made = fs::OpenOptions::new().write(true).create_new(true).open(&src).and_then(|mut f| {
        f.write_all(&data)?;
        f.sync_all()
    });
    if let Err(e) = made {
        cleanup();
        return Err(format!("cannot write a probe file in {}: {e}", dir.display()));
    }
    let clone = plat::clone_file(&src, &c).is_ok();
    let hardlink = fs::hard_link(&src, &l).is_ok();
    cleanup();
    Ok((clone, hardlink))
}

impl Ops for RealOps {
    fn clone_supported(&self, dir: &Path) -> bool {
        self.capability(dir).clone
    }
    fn hardlink_supported(&self, dir: &Path) -> bool {
        self.capability(dir).hardlink
    }

    /// Probed once per volume and remembered. Network filesystems are refused without probing.
    /// The filesystem name is for display only; it never decides what is possible.
    fn capability(&self, dir: &Path) -> Capability {
        let dev = plat::stat(dir).map(|s| s.dev).ok();
        if let Some(c) = dev.and_then(|d| cache().lock().ok().and_then(|m| m.get(&d).cloned())) {
            return c;
        }
        let info = plat::fs_info(dir);
        let cap = if info.remote {
            Capability { clone: false, hardlink: false, fs: info.name, note: Some("network filesystem: never touched".into()) }
        } else {
            match probe(dir) {
                Ok((clone, hardlink)) => {
                    let note = (!clone && !hardlink).then(|| format!("{} supports neither", info.name));
                    Capability { clone, hardlink, fs: info.name, note }
                }
                Err(e) => return Capability { clone: false, hardlink: false, fs: info.name, note: Some(e) },
            }
        };
        if let (Some(d), Ok(mut m)) = (dev, cache().lock()) {
            m.insert(d, cap.clone());
        }
        cap
    }

    fn clone_file(&self, src: &Path, dst: &Path) -> io::Result<()> {
        plat::clone_file(src, dst)
    }

    fn hard_link(&self, src: &Path, dst: &Path) -> io::Result<()> {
        fs::hard_link(src, dst)
    }

    fn free_space(&self, path: &Path) -> io::Result<u64> {
        plat::free_space(path)
    }

    fn trash(&self, path: &Path) -> Result<(), String> {
        plat::trash(path)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn capability_is_probed_by_trying_and_leaves_nothing_behind() {
        let d = tempfile::tempdir().unwrap();
        let cap = RealOps.capability(d.path());
        // every filesystem a dev machine puts its temp dir on can hard link
        assert!(cap.hardlink, "{cap:?}");
        assert_eq!(cap.clone, RealOps.clone_supported(d.path()));
        assert_eq!(cap.hardlink, RealOps.hardlink_supported(d.path()));
        assert!(!cap.fs.is_empty(), "the filesystem name is reported for display");
        // asking again (same volume) gives the remembered answer
        assert_eq!(RealOps.capability(d.path()), cap);
        let left: Vec<_> = fs::read_dir(d.path()).unwrap().map(|e| e.unwrap().file_name()).collect();
        assert!(left.is_empty(), "probe files must be removed: {left:?}");
    }

    #[test]
    fn the_probe_really_clones_and_links_and_cleans_up() {
        let d = tempfile::tempdir().unwrap();
        let (clone, hardlink) = probe(d.path()).unwrap();
        assert!(hardlink);
        let again = probe(d.path()).unwrap();
        assert_eq!((clone, hardlink), again, "deterministic");
        assert_eq!(fs::read_dir(d.path()).unwrap().count(), 0);
    }

    #[cfg(unix)]
    #[test]
    fn a_directory_that_cannot_be_written_cannot_be_probed() {
        use std::os::unix::fs::PermissionsExt;
        if unsafe { libc::geteuid() } == 0 {
            return;
        }
        let d = tempfile::tempdir().unwrap();
        fs::set_permissions(d.path(), fs::Permissions::from_mode(0o555)).unwrap();
        let r = probe(d.path());
        fs::set_permissions(d.path(), fs::Permissions::from_mode(0o755)).unwrap();
        assert!(r.unwrap_err().contains("cannot write a probe file"));
    }

    #[test]
    fn capability_descriptions() {
        let mut c = Capability::new(false, true);
        assert_eq!(c.describe(), "no clones, hard links available");
        c.clone = true;
        assert_eq!(c.describe(), "clones and hard links available");
        c.hardlink = false;
        assert_eq!(c.describe(), "clones available, no hard links");
        c.clone = false;
        assert_eq!(c.describe(), "neither clones nor hard links");
        c.note = Some("network filesystem: never touched".into());
        assert_eq!(c.describe(), "neither clones nor hard links (network filesystem: never touched)");
    }
}
