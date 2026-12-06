//! The few filesystem operations Phase 2 needs that are platform specific or that tests must be
//! able to fake: clone, hard link, device id, free space, trash. Everything goes through the
//! small `Ops` trait so tests can simulate "no clone support", "another device", "disk full"
//! and "trash" without a real ext4 or a real Trash.
use std::ffi::{CStr, CString};
use std::fs;
use std::io;
use std::os::unix::ffi::OsStrExt;
use std::os::unix::fs::MetadataExt;
use std::path::Path;

pub trait Ops {
    /// Predict (without touching the disk) whether `clone_file` can work for files on the
    /// filesystem that holds `dir`.
    fn clone_supported(&self, dir: &Path) -> bool;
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
    /// Move to the OS Trash (never a hard delete).
    fn trash(&self, path: &Path) -> Result<(), String>;
}

pub struct RealOps;

fn cstr(p: &Path) -> io::Result<CString> {
    CString::new(p.as_os_str().as_bytes()).map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "NUL in path"))
}

#[cfg(target_os = "macos")]
extern "C" {
    fn clonefile(src: *const libc::c_char, dst: *const libc::c_char, flags: u32) -> libc::c_int;
}

impl Ops for RealOps {
    #[cfg(target_os = "macos")]
    fn clone_supported(&self, dir: &Path) -> bool {
        let Ok(c) = cstr(dir) else { return false };
        let mut s: libc::statfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statfs(c.as_ptr(), &mut s) } != 0 {
            return false;
        }
        unsafe { CStr::from_ptr(s.f_fstypename.as_ptr()) }.to_bytes() == b"apfs"
    }
    #[cfg(target_os = "linux")]
    fn clone_supported(&self, dir: &Path) -> bool {
        let Ok(c) = cstr(dir) else { return false };
        let mut s: libc::statfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statfs(c.as_ptr(), &mut s) } != 0 {
            return false;
        }
        matches!(s.f_type as u64, 0x9123_683E | 0x5846_5342) // btrfs, xfs
    }
    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    fn clone_supported(&self, _dir: &Path) -> bool {
        false
    }

    #[cfg(target_os = "macos")]
    fn clone_file(&self, src: &Path, dst: &Path) -> io::Result<()> {
        // CLONE_NOFOLLOW | CLONE_NOOWNERCOPY. Fails with EEXIST if dst exists, ENOTSUP if the
        // volume cannot clone, EXDEV across volumes. There is no copy fallback.
        let (s, d) = (cstr(src)?, cstr(dst)?);
        if unsafe { clonefile(s.as_ptr(), d.as_ptr(), 0x3) } == 0 {
            Ok(())
        } else {
            Err(io::Error::last_os_error())
        }
    }
    #[cfg(target_os = "linux")]
    fn clone_file(&self, src: &Path, dst: &Path) -> io::Result<()> {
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
    fn clone_file(&self, _src: &Path, _dst: &Path) -> io::Result<()> {
        Err(io::Error::new(io::ErrorKind::Unsupported, "clones are not supported on this platform"))
    }

    fn hard_link(&self, src: &Path, dst: &Path) -> io::Result<()> {
        fs::hard_link(src, dst)
    }

    fn free_space(&self, path: &Path) -> io::Result<u64> {
        let c = cstr(path)?;
        let mut s: libc::statvfs = unsafe { std::mem::zeroed() };
        if unsafe { libc::statvfs(c.as_ptr(), &mut s) } != 0 {
            return Err(io::Error::last_os_error());
        }
        Ok(s.f_bavail as u64 * s.f_frsize as u64)
    }

    fn trash(&self, path: &Path) -> Result<(), String> {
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
}

pub fn euid() -> u32 {
    unsafe { libc::geteuid() }
}

/// access(2) with W_OK: can the current user write this path (file or directory)?
pub fn writable(p: &Path) -> bool {
    cstr(p).map(|c| unsafe { libc::access(c.as_ptr(), libc::W_OK) == 0 }).unwrap_or(false)
}

/// fsync a directory so a rename inside it is durable.
pub fn fsync_dir(dir: &Path) -> io::Result<()> {
    fs::File::open(dir)?.sync_all()
}

// ---- metadata preservation -------------------------------------------------------------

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
pub fn copy_metadata(md: &fs::Metadata, xattr_src: &Path, tmp: &Path) -> io::Result<()> {
    copy_xattrs(xattr_src, tmp);
    set_mode(tmp, md.mode())?;
    set_times(tmp, (md.atime(), md.atime_nsec()), (md.mtime(), md.mtime_nsec()))
}
