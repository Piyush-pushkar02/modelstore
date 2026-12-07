//! The operating-system layer: everything that differs between Unix and Windows lives here
//! (file identity, locking, free space, permissions, timestamps, atomic replace, clone
//! primitives, filesystem facts). The rest of the crate calls these functions and never
//! touches `std::os::unix`, `libc` or `windows-sys` directly.
//!
//! * Unix (macOS, Linux): `libc` and `std::os::unix`.
//! * Windows: `windows-sys` (minimal features) and `std::os::windows`.
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

#[cfg(unix)]
mod unix;
#[cfg(unix)]
pub use unix::*;

#[cfg(windows)]
mod windows;
#[cfg(windows)]
pub use self::windows::*;

/// The few facts about a file the tool needs, in one portable shape.
///
/// `(dev, ino)` is the identity of a physical file: the device and inode on Unix, the volume
/// serial number and file id on Windows. Two paths with the same identity are one file.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Stat {
    pub dev: u64,
    pub ino: u64,
    pub size: u64,
    pub mtime_ns: i64,
    pub atime_ns: i64,
    /// Number of directory entries (hard links) pointing at the file.
    pub nlink: u64,
    /// Unix permission bits. On Windows `0o444` when the read-only attribute is set, else `0o666`.
    pub mode: u32,
    /// Owned by the current user (always true on Windows, where the ACLs decide at open time).
    pub mine: bool,
    pub is_file: bool,
    pub is_symlink: bool,
    pub is_dir: bool,
}

impl Stat {
    pub fn identity(&self) -> (u64, u64) {
        (self.dev, self.ino)
    }
}

/// `stat` following symlinks.
pub fn stat(p: &Path) -> io::Result<Stat> {
    let md = fs::metadata(p)?;
    stat_of(&md, p, true)
}

/// `lstat`: a symlink is described, not followed.
pub fn lstat(p: &Path) -> io::Result<Stat> {
    let md = fs::symlink_metadata(p)?;
    stat_of(&md, p, false)
}

/// What a volume can do and what it is called. Facts only; capabilities are probed in `ops`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct FsInfo {
    /// Filesystem name as the OS reports it (display only: `apfs`, `ext4`, `NTFS`, ...).
    pub name: String,
    /// A network filesystem (NFS, SMB, ...): modelstore never links or clones there.
    pub remote: bool,
    /// Mount point (Unix) or volume root (Windows) of the volume holding the path.
    pub mount: PathBuf,
}

/// Remove each directory in `dirs` (deepest first) if, and only if, it is empty.
pub fn remove_empty_dirs(dirs: &[PathBuf]) {
    let mut v: Vec<&PathBuf> = dirs.iter().collect();
    v.sort_by_key(|d| std::cmp::Reverse(d.components().count()));
    for d in v {
        let _ = fs::remove_dir(d);
    }
}

/// The directory a file's volume is probed in: the file's own directory.
pub fn dir_of(p: &Path) -> &Path {
    p.parent().filter(|d| !d.as_os_str().is_empty()).unwrap_or(Path::new("."))
}

/// `\\?\C:\x` -> `C:\x` and `\\?\UNC\srv\share` -> `\\srv\share`: `canonicalize` on Windows returns
/// verbatim paths, which never compare equal to the ones users and apps write. Pure string work,
/// used on Windows and tested everywhere.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn strip_verbatim(p: &Path) -> PathBuf {
    let Some(s) = p.to_str() else { return p.to_path_buf() };
    if let Some(rest) = s.strip_prefix(r"\\?\UNC\") {
        return PathBuf::from(format!(r"\\{rest}"));
    }
    if let Some(rest) = s.strip_prefix(r"\\?\") {
        let b = rest.as_bytes();
        if b.len() >= 2 && b[0].is_ascii_alphabetic() && b[1] == b':' {
            return PathBuf::from(rest);
        }
    }
    p.to_path_buf()
}

/// Windows FILETIME (100 ns ticks since 1601-01-01) <-> nanoseconds since the Unix epoch.
#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn filetime_to_unix_ns(ft: u64) -> i64 {
    (ft as i64 - 116_444_736_000_000_000).saturating_mul(100)
}

#[cfg_attr(not(windows), allow(dead_code))]
pub(crate) fn unix_ns_to_filetime(ns: i64) -> u64 {
    (ns / 100 + 116_444_736_000_000_000).max(0) as u64
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn verbatim_prefixes_are_stripped_only_where_it_is_safe() {
        let s = |x: &str| strip_verbatim(Path::new(x));
        assert_eq!(s(r"\\?\C:\Users\me\.ollama"), PathBuf::from(r"C:\Users\me\.ollama"));
        assert_eq!(s(r"\\?\UNC\srv\share\m"), PathBuf::from(r"\\srv\share\m"));
        assert_eq!(s(r"C:\plain"), PathBuf::from(r"C:\plain"));
        assert_eq!(s(r"\\?\Volume{1234}\x"), PathBuf::from(r"\\?\Volume{1234}\x"), "not a drive path: left alone");
    }

    #[test]
    fn filetime_round_trips_and_matches_the_epoch() {
        assert_eq!(filetime_to_unix_ns(116_444_736_000_000_000), 0);
        assert_eq!(unix_ns_to_filetime(0), 116_444_736_000_000_000);
        let ns = 1_700_000_000_123_456_700i64;
        assert_eq!(filetime_to_unix_ns(unix_ns_to_filetime(ns)), ns);
    }

    #[test]
    fn stat_reports_identity_nlink_and_kind() {
        let d = tempfile::tempdir().unwrap();
        let a = d.path().join("a");
        std::fs::write(&a, b"hello").unwrap();
        let s = stat(&a).unwrap();
        assert!(s.is_file && !s.is_dir && !s.is_symlink);
        assert_eq!((s.size, s.nlink, s.mine), (5, 1, true));
        let b = d.path().join("b");
        std::fs::hard_link(&a, &b).unwrap();
        let (sa, sb) = (stat(&a).unwrap(), stat(&b).unwrap());
        assert_eq!(sa.identity(), sb.identity(), "hard links are one physical file");
        assert_eq!(sa.nlink, 2);
        let c = d.path().join("c");
        std::fs::write(&c, b"other").unwrap();
        assert_ne!(stat(&c).unwrap().identity(), sa.identity());
        assert!(stat(&d.path().join("missing")).is_err());
        assert!(stat(d.path()).unwrap().is_dir);
    }

    #[test]
    fn set_times_and_mode_round_trip() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("f");
        std::fs::write(&p, b"x").unwrap();
        set_times(&p, (1_000_000_000, 5), (1_500_000_000, 7)).unwrap();
        let s = lstat(&p).unwrap();
        assert_eq!(s.mtime_ns / 1_000_000_000, 1_500_000_000);
        set_mode(&p, 0o444).unwrap();
        assert!(!writable(&p) || cfg!(unix) && unsafe_is_root());
        set_mode(&p, 0o644).unwrap();
        assert!(writable(&p));
    }

    #[cfg(unix)]
    fn unsafe_is_root() -> bool {
        euid() == 0
    }
    #[cfg(not(unix))]
    fn unsafe_is_root() -> bool {
        false
    }

    #[test]
    fn protect_clears_write_bits_on_unix_and_is_a_no_op_on_windows() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("f");
        std::fs::write(&p, b"x").unwrap();
        protect(&p, 0o444).unwrap();
        let ro = lstat(&p).unwrap().mode & 0o222 == 0;
        assert_eq!(ro, cfg!(unix), "Windows must never get the read-only attribute from `protect`");
        set_mode(&p, 0o644).unwrap();
    }
}
