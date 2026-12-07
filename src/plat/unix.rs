//! Unix (macOS and Linux) implementation of the OS layer.
use super::{FsInfo, Stat};
use std::ffi::{CStr, CString};
use std::fs;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::{Path, PathBuf};

fn cstr(p: &Path) -> io::Result<CString> {
    CString::new(p.as_os_str().as_bytes()).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL in path"))
}

pub fn euid() -> u32 {
    unsafe { libc::geteuid() }
}

pub fn stat_of(md: &fs::Metadata, _path: &Path, _follow: bool) -> io::Result<Stat> {
    Ok(Stat {
        dev: md.dev(),
        ino: md.ino(),
        size: md.len(),
        mtime_ns: md.mtime() * 1_000_000_000 + md.mtime_nsec(),
        atime_ns: md.atime() * 1_000_000_000 + md.atime_nsec(),
        nlink: md.nlink(),
        mode: md.mode() & 0o7777,
        mine: md.uid() == euid(),
        is_file: md.is_file(),
        is_symlink: md.file_type().is_symlink(),
        is_dir: md.is_dir(),
    })
}

/// Bytes allocated on disk (sparse files count only what is there).
pub fn allocated(md: &fs::Metadata, _path: &Path) -> u64 {
    md.blocks() * 512
}

/// Cloud placeholder (macOS dataless file): reading it would trigger a download.
#[cfg(target_os = "macos")]
pub fn dataless(md: &fs::Metadata) -> bool {
    use std::os::macos::fs::MetadataExt as _;
    md.st_flags() & 0x4000_0000 != 0 // SF_DATALESS
}
#[cfg(not(target_os = "macos"))]
pub fn dataless(_: &fs::Metadata) -> bool {
    false
}

/// access(2) with W_OK: can the current user write this path (file or directory)?
pub fn writable(p: &Path) -> bool {
    cstr(p).map(|c| unsafe { libc::access(c.as_ptr(), libc::W_OK) == 0 }).unwrap_or(false)
}

/// Immutable flag set (Linux `chattr +i`, macOS `uchg`/`schg`)? Root cannot write such a file
/// either, and the owner never meant it to change. `false` when it cannot be told.
#[cfg(target_os = "macos")]
pub fn immutable(p: &Path) -> bool {
    use std::os::macos::fs::MetadataExt as _;
    const UF_IMMUTABLE: u32 = 0x0000_0002;
    const SF_IMMUTABLE: u32 = 0x0002_0000;
    fs::symlink_metadata(p).map(|m| m.st_flags() & (UF_IMMUTABLE | SF_IMMUTABLE) != 0).unwrap_or(false)
}
#[cfg(target_os = "linux")]
pub fn immutable(p: &Path) -> bool {
    use std::os::unix::io::AsRawFd;
    const FS_IMMUTABLE_FL: libc::c_long = 0x10;
    // _IOR('f', 1, long): not every libc target exports FS_IOC_GETFLAGS with the same type.
    let req: u64 = if std::mem::size_of::<libc::c_long>() == 8 { 0x8008_6601 } else { 0x8004_6601 };
    let Ok(f) = fs::File::open(p) else { return false };
    let mut flags: libc::c_long = 0;
    unsafe { libc::ioctl(f.as_raw_fd(), req as _, &mut flags as *mut libc::c_long) == 0 && flags & FS_IMMUTABLE_FL != 0 }
}
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn immutable(_p: &Path) -> bool {
    false
}

/// fsync a directory so a rename inside it is durable.
pub fn fsync_dir(dir: &Path) -> io::Result<()> {
    fs::File::open(dir)?.sync_all()
}

/// Atomically replace `to` with `from` (rename(2)). Directory durability is the caller's `fsync_dir`.
pub fn replace_file(from: &Path, to: &Path) -> io::Result<()> {
    fs::rename(from, to)
}

/// A human reason for a failed `replace_file`.
pub fn explain_replace_error(e: &io::Error) -> String {
    format!("rename failed: {e}")
}

pub fn canonicalize(p: &Path) -> io::Result<PathBuf> {
    fs::canonicalize(p)
}

/// Take an exclusive, non-blocking advisory lock on `f` (flock). `WouldBlock` when held elsewhere.
pub fn lock_exclusive(f: &fs::File) -> io::Result<()> {
    use std::os::unix::io::AsRawFd;
    if unsafe { libc::flock(f.as_raw_fd(), libc::LOCK_EX | libc::LOCK_NB) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// Bytes available to an unprivileged user on the filesystem holding `path`.
pub fn free_space(path: &Path) -> io::Result<u64> {
    let c = cstr(path)?;
    let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statvfs(c.as_ptr(), &mut s) } != 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(s.f_bavail as u64 * s.f_frsize as u64)
}

// ---- permissions and times ---------------------------------------------------------------

/// Set atime and mtime (nanosecond precision) without following symlinks.
pub fn set_times(p: &Path, atime: (i64, i64), mtime: (i64, i64)) -> io::Result<()> {
    let c = cstr(p)?;
    let ts = [
        libc::timespec { tv_sec: atime.0 as _, tv_nsec: atime.1 as _ },
        libc::timespec { tv_sec: mtime.0 as _, tv_nsec: mtime.1 as _ },
    ];
    if unsafe { libc::utimensat(libc::AT_FDCWD, c.as_ptr(), ts.as_ptr(), libc::AT_SYMLINK_NOFOLLOW) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

pub fn set_mode(p: &Path, mode: u32) -> io::Result<()> {
    use std::os::unix::fs::PermissionsExt;
    fs::set_permissions(p, fs::Permissions::from_mode(mode & 0o7777))
}

/// Write-protect `p`: on Unix this is `set_mode` (clear the write bits to protect a shared
/// inode). On Windows the same call is a no-op, because the read-only attribute would block
/// deleting and renaming every name of a hard-linked file.
pub fn protect(p: &Path, mode: u32) -> io::Result<()> {
    set_mode(p, mode)
}

#[cfg(target_os = "macos")]
mod xa {
    use super::*;
    const OPT: libc::c_int = 1; // XATTR_NOFOLLOW
    pub fn list(p: &CStr, buf: *mut libc::c_char, n: usize) -> isize {
        unsafe { libc::listxattr(p.as_ptr(), buf, n, OPT) }
    }
    pub fn get(p: &CStr, name: &CStr, buf: *mut libc::c_void, n: usize) -> isize {
        unsafe { libc::getxattr(p.as_ptr(), name.as_ptr(), buf, n, 0, OPT) }
    }
    pub fn set(p: &CStr, name: &CStr, buf: *const libc::c_void, n: usize) -> i32 {
        unsafe { libc::setxattr(p.as_ptr(), name.as_ptr(), buf, n, 0, OPT) }
    }
    pub fn remove(p: &CStr, name: &CStr) -> i32 {
        unsafe { libc::removexattr(p.as_ptr(), name.as_ptr(), OPT) }
    }
}
#[cfg(target_os = "linux")]
mod xa {
    use super::*;
    pub fn list(p: &CStr, buf: *mut libc::c_char, n: usize) -> isize {
        unsafe { libc::llistxattr(p.as_ptr(), buf, n) }
    }
    pub fn get(p: &CStr, name: &CStr, buf: *mut libc::c_void, n: usize) -> isize {
        unsafe { libc::lgetxattr(p.as_ptr(), name.as_ptr(), buf, n) }
    }
    pub fn set(p: &CStr, name: &CStr, buf: *const libc::c_void, n: usize) -> i32 {
        unsafe { libc::lsetxattr(p.as_ptr(), name.as_ptr(), buf, n, 0) }
    }
    pub fn remove(p: &CStr, name: &CStr) -> i32 {
        unsafe { libc::lremovexattr(p.as_ptr(), name.as_ptr()) }
    }
}
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
mod xa {
    use super::*;
    pub fn list(_: &CStr, _: *mut libc::c_char, _: usize) -> isize {
        -1
    }
    pub fn get(_: &CStr, _: &CStr, _: *mut libc::c_void, _: usize) -> isize {
        -1
    }
    pub fn set(_: &CStr, _: &CStr, _: *const libc::c_void, _: usize) -> i32 {
        -1
    }
    pub fn remove(_: &CStr, _: &CStr) -> i32 {
        -1
    }
}

fn xattr_names(p: &CStr) -> Vec<CString> {
    let n = xa::list(p, std::ptr::null_mut(), 0);
    if n <= 0 {
        return vec![];
    }
    let mut buf = vec![0u8; n as usize];
    let n = xa::list(p, buf.as_mut_ptr() as *mut libc::c_char, buf.len());
    if n <= 0 {
        return vec![];
    }
    buf.truncate(n as usize);
    buf.split(|b| *b == 0).filter(|s| !s.is_empty()).filter_map(|s| CString::new(s).ok()).collect()
}

/// Best effort: make `to` carry exactly the extended attributes of `from`. Errors are ignored
/// (some attributes, like com.apple.provenance, are protected by the OS).
pub fn copy_xattrs(from: &Path, to: &Path) {
    let (Ok(f), Ok(t)) = (cstr(from), cstr(to)) else { return };
    for name in xattr_names(&t) {
        xa::remove(&t, &name);
    }
    for name in xattr_names(&f) {
        let n = xa::get(&f, &name, std::ptr::null_mut(), 0);
        if n < 0 {
            continue;
        }
        let mut v = vec![0u8; n as usize];
        let n = xa::get(&f, &name, v.as_mut_ptr() as *mut libc::c_void, v.len());
        if n < 0 {
            continue;
        }
        xa::set(&t, &name, v.as_ptr() as *const libc::c_void, n as usize);
    }
}

/// Copy permissions, mtime/atime and (best effort) xattrs onto `tmp`.
pub fn copy_metadata(st: &Stat, xattr_src: &Path, tmp: &Path) -> io::Result<()> {
    copy_xattrs(xattr_src, tmp);
    set_mode(tmp, st.mode)?;
    let split = |ns: i64| (ns.div_euclid(1_000_000_000), ns.rem_euclid(1_000_000_000));
    set_times(tmp, split(st.atime_ns), split(st.mtime_ns))
}

// ---- clone primitive ---------------------------------------------------------------------

#[cfg(target_os = "macos")]
extern "C" {
    fn clonefile(src: *const libc::c_char, dst: *const libc::c_char, flags: u32) -> libc::c_int;
}

/// Copy-on-write clone `src` to the NEW path `dst`. Fails if the filesystem cannot clone; it
/// never falls back to a byte copy.
#[cfg(target_os = "macos")]
pub fn clone_file(src: &Path, dst: &Path) -> io::Result<()> {
    // CLONE_NOFOLLOW | CLONE_NOOWNERCOPY. Fails with EEXIST if dst exists, ENOTSUP if the
    // volume cannot clone, EXDEV across volumes.
    let (s, d) = (cstr(src)?, cstr(dst)?);
    if unsafe { clonefile(s.as_ptr(), d.as_ptr(), 0x3) } == 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}
#[cfg(target_os = "linux")]
pub fn clone_file(src: &Path, dst: &Path) -> io::Result<()> {
    use std::os::unix::fs::OpenOptionsExt;
    use std::os::unix::io::AsRawFd;
    const FICLONE: libc::c_ulong = 0x4004_9409;
    let s = fs::File::open(src)?;
    let d = fs::OpenOptions::new().write(true).create_new(true).mode(0o600).open(dst)?;
    if unsafe { libc::ioctl(d.as_raw_fd(), FICLONE as _, s.as_raw_fd()) } == 0 {
        Ok(())
    } else {
        let e = io::Error::last_os_error();
        drop(d);
        let _ = fs::remove_file(dst);
        Err(e)
    }
}
#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn clone_file(_src: &Path, _dst: &Path) -> io::Result<()> {
    Err(io::Error::new(io::ErrorKind::Unsupported, "clones are not supported on this platform"))
}

// ---- filesystem facts --------------------------------------------------------------------

/// The highest ancestor of `p` that is on the same device: the mount point, found by stat.
fn mount_by_stat(p: &Path) -> PathBuf {
    let dev = fs::metadata(p).map(|m| m.dev()).ok();
    let mut cur = p.to_path_buf();
    while let Some(parent) = cur.parent() {
        match (dev, fs::metadata(parent).map(|m| m.dev()).ok()) {
            (Some(a), Some(b)) if a == b => cur = parent.to_path_buf(),
            _ => break,
        }
    }
    cur
}

#[cfg(target_os = "macos")]
pub fn fs_info(p: &Path) -> FsInfo {
    let mut out = FsInfo { name: "unknown".into(), remote: false, mount: mount_by_stat(p) };
    let Ok(c) = cstr(p) else { return out };
    let mut s: libc::statfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statfs(c.as_ptr(), &mut s) } != 0 {
        return out;
    }
    out.name = unsafe { CStr::from_ptr(s.f_fstypename.as_ptr()) }.to_string_lossy().into_owned();
    // MNT_LOCAL is set for local filesystems; network ones (nfs, smbfs, afpfs, webdav) lack it.
    out.remote = s.f_flags & 0x0000_1000 == 0;
    let mnt = unsafe { CStr::from_ptr(s.f_mntonname.as_ptr()) }.to_string_lossy().into_owned();
    if !mnt.is_empty() {
        out.mount = PathBuf::from(mnt);
    }
    out
}

#[cfg(target_os = "linux")]
pub fn fs_info(p: &Path) -> FsInfo {
    let mut out = FsInfo { name: "unknown".into(), remote: false, mount: mount_by_stat(p) };
    let Ok(c) = cstr(p) else { return out };
    let mut s: libc::statfs = unsafe { std::mem::zeroed() };
    if unsafe { libc::statfs(c.as_ptr(), &mut s) } != 0 {
        return out;
    }
    let t = s.f_type as u64 & 0xFFFF_FFFF;
    let (name, remote) = match t {
        0xEF53 => ("ext2/3/4", false),
        0x9123_683E => ("btrfs", false),
        0x5846_5342 => ("xfs", false),
        0x2FC1_2FC1 => ("zfs", false),
        0xCA45_1A4E => ("bcachefs", false),
        0xF2F5_2010 => ("f2fs", false),
        0x0102_1994 => ("tmpfs", false),
        0x8584_58F6 => ("ramfs", false),
        0x794C_7630 => ("overlayfs", false),
        0x3153_464A => ("jfs", false),
        0x5265_4973 => ("reiserfs", false),
        0x4D44 => ("vfat", false),
        0x2011_BAB0 => ("exfat", false),
        0x5346_544E => ("ntfs", false),
        0x7366_746E => ("ntfs3", false),
        0x482B => ("hfsplus", false),
        0x7375_7245 => ("erofs", false),
        0x7371_7368 => ("squashfs", false),
        0x6573_5546 => ("fuse", false),
        0x6969 => ("nfs", true),
        0x517B => ("smb", true),
        0xFF53_4D42 => ("cifs", true),
        0xFE53_4D42 => ("smb2", true),
        0x00C3_6400 => ("ceph", true),
        0x0102_1997 => ("9p", true),
        0x5346_414F => ("afs", true),
        0x0BD0_0BD0 => ("lustre", true),
        _ => ("", false),
    };
    out.name = if name.is_empty() { format!("0x{t:x}") } else { name.to_string() };
    out.remote = remote;
    out
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn fs_info(p: &Path) -> FsInfo {
    FsInfo { name: "unknown".into(), remote: false, mount: mount_by_stat(p) }
}

/// Trash the path with the OS facility (never a hard delete).
pub fn trash(path: &Path) -> Result<(), String> {
    #[cfg(target_os = "macos")]
    {
        use trash::macos::{DeleteMethod, TrashContextExtMacos};
        let mut ctx = trash::TrashContext::default();
        // NSFileManager: no Finder/AppleScript automation prompt.
        ctx.set_delete_method(DeleteMethod::NsFileManager);
        ctx.delete(path).map_err(|e| e.to_string())
    }
    #[cfg(not(target_os = "macos"))]
    {
        trash::delete(path).map_err(|e| e.to_string())
    }
}

/// Directories no scan should enter on this OS (none beyond the built-in list on Unix).
pub fn system_prune_patterns() -> Vec<String> {
    vec![]
}
