//! Windows implementation of the OS layer (`windows-sys`, minimal features).
//!
//! Notes that differ from Unix:
//!
//! * File identity is the volume serial number plus the file id (`FILE_ID_INFO`, 128 bits
//!   folded to 64, falling back to the 64-bit index of `GetFileInformationByHandle`).
//! * Directories cannot be fsynced. Crash safety of the atomic replace relies on
//!   `MoveFileExW(MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)`, which returns only after
//!   the move is flushed to disk.
//! * The read-only attribute is never set to protect a file (see `protect`): it blocks
//!   deletion, so `ollama rm` would fail on a hard-linked blob.
//! * Block cloning (ReFS, Dev Drive) uses `FSCTL_DUPLICATE_EXTENTS_TO_FILE`.
use super::{filetime_to_unix_ns, strip_verbatim, unix_ns_to_filetime, FsInfo, Stat};
use std::fs;
use std::io;
use std::os::windows::ffi::OsStrExt;
use std::os::windows::fs::MetadataExt;
use std::os::windows::io::{AsRawHandle, FromRawHandle, OwnedHandle};
use std::path::{Path, PathBuf};
use windows_sys::Win32::Foundation::{ERROR_INVALID_FUNCTION, ERROR_NOT_SUPPORTED, HANDLE, INVALID_HANDLE_VALUE};
use windows_sys::Win32::Storage::FileSystem::*;
use windows_sys::Win32::System::Ioctl::*;
use windows_sys::Win32::System::IO::{DeviceIoControl, OVERLAPPED};

const SHARE_ALL: u32 = FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE;

fn wide(p: &Path) -> Vec<u16> {
    p.as_os_str().encode_wide().chain(std::iter::once(0)).collect()
}

/// Open `p` with the given access. `follow` false opens a reparse point (symlink) itself.
fn open_handle(p: &Path, access: u32, follow: bool) -> io::Result<OwnedHandle> {
    let mut flags = FILE_FLAG_BACKUP_SEMANTICS; // also lets directories be opened
    if !follow {
        flags |= FILE_FLAG_OPEN_REPARSE_POINT;
    }
    let w = wide(p);
    let h = unsafe { CreateFileW(w.as_ptr(), access, SHARE_ALL, std::ptr::null(), OPEN_EXISTING, flags, std::ptr::null_mut()) };
    if h == INVALID_HANDLE_VALUE {
        Err(io::Error::last_os_error())
    } else {
        Ok(unsafe { OwnedHandle::from_raw_handle(h as _) })
    }
}

fn ft_u64(ft: &windows_sys::Win32::Foundation::FILETIME) -> u64 {
    ((ft.dwHighDateTime as u64) << 32) | ft.dwLowDateTime as u64
}

pub fn stat_of(md: &fs::Metadata, path: &Path, follow: bool) -> io::Result<Stat> {
    let h = open_handle(path, FILE_READ_ATTRIBUTES, follow)?;
    let hh = h.as_raw_handle() as HANDLE;
    let mut info: BY_HANDLE_FILE_INFORMATION = unsafe { std::mem::zeroed() };
    if unsafe { GetFileInformationByHandle(hh, &mut info) } == 0 {
        return Err(io::Error::last_os_error());
    }
    // Prefer the 128-bit id (ReFS file ids do not fit 64 bits); fold it into 64.
    let mut idinfo = FILE_ID_INFO::default();
    let ok = unsafe { GetFileInformationByHandleEx(hh, FileIdInfo, &mut idinfo as *mut _ as *mut _, std::mem::size_of::<FILE_ID_INFO>() as u32) } != 0;
    let (dev, ino) = if ok {
        let b = idinfo.FileId.Identifier;
        let lo = u64::from_le_bytes(b[0..8].try_into().unwrap());
        let hi = u64::from_le_bytes(b[8..16].try_into().unwrap());
        (idinfo.VolumeSerialNumber, lo ^ hi.rotate_left(17))
    } else {
        (info.dwVolumeSerialNumber as u64, ((info.nFileIndexHigh as u64) << 32) | info.nFileIndexLow as u64)
    };
    let ro = info.dwFileAttributes & FILE_ATTRIBUTE_READONLY != 0;
    Ok(Stat {
        dev,
        ino,
        size: md.len(),
        mtime_ns: filetime_to_unix_ns(ft_u64(&info.ftLastWriteTime)),
        atime_ns: filetime_to_unix_ns(ft_u64(&info.ftLastAccessTime)),
        nlink: info.nNumberOfLinks as u64,
        mode: if ro { 0o444 } else { 0o666 },
        mine: true,
        is_file: md.is_file(),
        is_symlink: md.file_type().is_symlink(),
        is_dir: md.is_dir(),
    })
}

/// Bytes actually allocated (compressed and sparse files count what they occupy).
pub fn allocated(md: &fs::Metadata, path: &Path) -> u64 {
    let w = wide(path);
    let mut high = 0u32;
    let low = unsafe { GetCompressedFileSizeW(w.as_ptr(), &mut high) };
    if low == INVALID_FILE_SIZE && io::Error::last_os_error().raw_os_error().unwrap_or(0) != 0 {
        return md.len();
    }
    ((high as u64) << 32) | low as u64
}

/// OneDrive-style cloud placeholder: reading it would download it.
pub fn dataless(md: &fs::Metadata) -> bool {
    md.file_attributes() & (FILE_ATTRIBUTE_OFFLINE | FILE_ATTRIBUTE_RECALL_ON_OPEN | FILE_ATTRIBUTE_RECALL_ON_DATA_ACCESS) != 0
}

/// A file is writable unless it carries the read-only attribute (the ACL is only known at open
/// time, so a failure there is reported per file). Directories count as writable.
pub fn writable(p: &Path) -> bool {
    match fs::metadata(p) {
        Ok(m) => m.is_dir() || !m.permissions().readonly(),
        Err(_) => false,
    }
}

/// Windows has no immutable flag; the read-only attribute is what `writable` already checks.
pub fn immutable(_p: &Path) -> bool {
    false
}

/// Windows cannot fsync a directory; see the module notes.
pub fn fsync_dir(_dir: &Path) -> io::Result<()> {
    Ok(())
}

/// Replace `to` with `from` and flush the move to disk before returning.
pub fn replace_file(from: &Path, to: &Path) -> io::Result<()> {
    let (f, t) = (wide(from), wide(to));
    if unsafe { MoveFileExW(f.as_ptr(), t.as_ptr(), MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH) } != 0 {
        Ok(())
    } else {
        Err(io::Error::last_os_error())
    }
}

/// A human reason for a failed `replace_file`: the usual cause is another program holding the file.
pub fn explain_replace_error(e: &io::Error) -> String {
    match e.raw_os_error() {
        // ERROR_ACCESS_DENIED, ERROR_SHARING_VIOLATION, ERROR_LOCK_VIOLATION, ERROR_USER_MAPPED_FILE
        Some(5) | Some(32) | Some(33) | Some(1224) => {
            format!("in use by another program; close Ollama (or whatever has the model open) and retry ({e})")
        }
        _ => format!("rename failed: {e}"),
    }
}

/// `fs::canonicalize` without the `\\?\` verbatim prefix, so paths compare equal to the ones
/// users and apps write.
pub fn canonicalize(p: &Path) -> io::Result<PathBuf> {
    let c = fs::canonicalize(p)?;
    Ok(strip_verbatim(&c))
}


/// Exclusive, non-blocking byte-range lock (LockFileEx) on the first byte. `WouldBlock` when held.
pub fn lock_exclusive(f: &fs::File) -> io::Result<()> {
    let mut ov: OVERLAPPED = unsafe { std::mem::zeroed() };
    let ok = unsafe { LockFileEx(f.as_raw_handle() as HANDLE, LOCKFILE_EXCLUSIVE_LOCK | LOCKFILE_FAIL_IMMEDIATELY, 0, 1, 0, &mut ov) };
    if ok != 0 {
        return Ok(());
    }
    let e = io::Error::last_os_error();
    // ERROR_LOCK_VIOLATION (33): another process holds the lock
    if e.raw_os_error() == Some(33) {
        Err(io::Error::new(io::ErrorKind::WouldBlock, e))
    } else {
        Err(e)
    }
}

/// Bytes available to the current user on the volume holding `path`.
pub fn free_space(path: &Path) -> io::Result<u64> {
    let w = wide(path);
    let mut avail = 0u64;
    if unsafe { GetDiskFreeSpaceExW(w.as_ptr(), &mut avail, std::ptr::null_mut(), std::ptr::null_mut()) } == 0 {
        return Err(io::Error::last_os_error());
    }
    Ok(avail)
}

// ---- permissions and times ---------------------------------------------------------------

fn set_readonly_attr(p: &Path, readonly: bool) -> io::Result<()> {
    let mut perm = fs::metadata(p)?.permissions();
    if perm.readonly() != readonly {
        perm.set_readonly(readonly);
        fs::set_permissions(p, perm)?;
    }
    Ok(())
}

/// Faithful mapping used to restore a recorded mode: no write bits means the read-only attribute.
pub fn set_mode(p: &Path, mode: u32) -> io::Result<()> {
    set_readonly_attr(p, mode & 0o222 == 0)
}

/// On Windows this never sets the read-only attribute: it would block deleting or renaming
/// every name of a hard-linked file. A request to write-protect only clears nothing and succeeds.
pub fn protect(_p: &Path, _mode: u32) -> io::Result<()> {
    Ok(())
}

pub fn set_times(p: &Path, atime: (i64, i64), mtime: (i64, i64)) -> io::Result<()> {
    let h = open_handle(p, FILE_WRITE_ATTRIBUTES, true)?;
    let to_ft = |(s, ns): (i64, i64)| {
        let t = unix_ns_to_filetime(s.saturating_mul(1_000_000_000).saturating_add(ns));
        windows_sys::Win32::Foundation::FILETIME { dwLowDateTime: t as u32, dwHighDateTime: (t >> 32) as u32 }
    };
    let (a, m) = (to_ft(atime), to_ft(mtime));
    if unsafe { SetFileTime(h.as_raw_handle() as HANDLE, std::ptr::null(), &a, &m) } == 0 {
        Err(io::Error::last_os_error())
    } else {
        Ok(())
    }
}

/// Copy the read-only attribute and the timestamps onto `tmp`. (Extended attributes have no
/// Windows equivalent worth copying; alternate data streams are not touched.)
pub fn copy_metadata(st: &Stat, _xattr_src: &Path, tmp: &Path) -> io::Result<()> {
    set_mode(tmp, st.mode)?;
    let split = |ns: i64| (ns.div_euclid(1_000_000_000), ns.rem_euclid(1_000_000_000));
    set_times(tmp, split(st.atime_ns), split(st.mtime_ns))
}

// ---- block cloning (ReFS, Dev Drive) -----------------------------------------------------

/// Block-clone `src` to the NEW file `dst` with `FSCTL_DUPLICATE_EXTENTS_TO_FILE`.
///
/// What this relies on (Microsoft documentation of DUPLICATE_EXTENTS_DATA and of ReFS block
/// cloning; not verified on a real ReFS volume here):
///
/// * Source and destination are on the same ReFS volume (Dev Drive is ReFS). NTFS answers
///   `ERROR_INVALID_FUNCTION` / `ERROR_NOT_SUPPORTED`, which becomes `ErrorKind::Unsupported`.
/// * The destination must already have its final size, so it is created, set to the source
///   length rounded UP to the cluster size, cloned, then truncated to the true length.
/// * `SourceFileOffset`, `TargetFileOffset` and `ByteCount` must be multiples of the cluster
///   size. The cluster size comes from `FSCTL_GET_INTEGRITY_INFORMATION` (ReFS only, so it is
///   also the capability check). A final partial cluster is cloned whole.
/// * ReFS refuses to clone between files with different integrity-stream settings, so the
///   destination is given the source's integrity settings first.
/// * One call per at most 1 GiB (the limit is below 4 GiB), which is a cluster multiple.
pub fn clone_file(src: &Path, dst: &Path) -> io::Result<()> {
    let s = fs::OpenOptions::new().read(true).open(src)?;
    let len = s.metadata()?.len();
    let d = fs::OpenOptions::new().read(true).write(true).create_new(true).open(dst)?;
    let result = clone_into(&s, &d, len);
    if result.is_err() {
        drop(d);
        let _ = fs::remove_file(dst);
    }
    result
}

fn unsupported_or(e: io::Error) -> io::Error {
    match e.raw_os_error().map(|c| c as u32) {
        Some(ERROR_INVALID_FUNCTION) | Some(ERROR_NOT_SUPPORTED) => io::Error::new(io::ErrorKind::Unsupported, format!("block cloning is not supported on this volume ({e})")),
        _ => e,
    }
}

fn clone_into(s: &fs::File, d: &fs::File, len: u64) -> io::Result<()> {
    let (hs, hd) = (s.as_raw_handle() as HANDLE, d.as_raw_handle() as HANDLE);
    // cluster size and integrity settings of the source (ReFS only)
    let mut gi = FSCTL_GET_INTEGRITY_INFORMATION_BUFFER::default();
    let mut ret = 0u32;
    let ok = unsafe {
        DeviceIoControl(hs, FSCTL_GET_INTEGRITY_INFORMATION, std::ptr::null(), 0, &mut gi as *mut _ as *mut _, std::mem::size_of::<FSCTL_GET_INTEGRITY_INFORMATION_BUFFER>() as u32, &mut ret, std::ptr::null_mut())
    };
    if ok == 0 {
        return Err(unsupported_or(io::Error::last_os_error()));
    }
    let cluster = gi.ClusterSizeInBytes as u64;
    if cluster == 0 || !cluster.is_power_of_two() {
        return Err(io::Error::new(io::ErrorKind::Unsupported, "volume reported no usable cluster size"));
    }
    let si = FSCTL_SET_INTEGRITY_INFORMATION_BUFFER { ChecksumAlgorithm: gi.ChecksumAlgorithm, Reserved: 0, Flags: gi.Flags };
    let ok = unsafe { DeviceIoControl(hd, FSCTL_SET_INTEGRITY_INFORMATION, &si as *const _ as *const _, std::mem::size_of::<FSCTL_SET_INTEGRITY_INFORMATION_BUFFER>() as u32, std::ptr::null_mut(), 0, &mut ret, std::ptr::null_mut()) };
    if ok == 0 {
        return Err(unsupported_or(io::Error::last_os_error()));
    }
    if len == 0 {
        return Ok(());
    }
    let aligned = len.div_ceil(cluster) * cluster;
    d.set_len(aligned)?;
    const CHUNK: u64 = 1 << 30;
    let mut off = 0u64;
    while off < aligned {
        let n = CHUNK.min(aligned - off);
        let data = DUPLICATE_EXTENTS_DATA { FileHandle: hs, SourceFileOffset: off as i64, TargetFileOffset: off as i64, ByteCount: n as i64 };
        let ok = unsafe { DeviceIoControl(hd, FSCTL_DUPLICATE_EXTENTS_TO_FILE, &data as *const _ as *const _, std::mem::size_of::<DUPLICATE_EXTENTS_DATA>() as u32, std::ptr::null_mut(), 0, &mut ret, std::ptr::null_mut()) };
        if ok == 0 {
            return Err(unsupported_or(io::Error::last_os_error()));
        }
        off += n;
    }
    d.set_len(len)?;
    d.sync_all()
}

// ---- filesystem facts --------------------------------------------------------------------

/// Volume root (`C:\`) and filesystem name of the volume holding `p`.
pub fn fs_info(p: &Path) -> FsInfo {
    let mut out = FsInfo { name: "unknown".into(), remote: false, mount: p.to_path_buf() };
    let w = wide(p);
    let mut root = vec![0u16; 1024];
    if unsafe { GetVolumePathNameW(w.as_ptr(), root.as_mut_ptr(), root.len() as u32) } == 0 {
        // UNC paths that GetVolumePathNameW rejects are network paths all the same
        out.remote = p.to_str().is_some_and(|s| s.starts_with(r"\\") && !s.starts_with(r"\\?\"));
        return out;
    }
    let n = root.iter().position(|c| *c == 0).unwrap_or(root.len());
    root.truncate(n);
    out.mount = PathBuf::from(String::from_utf16_lossy(&root));
    let mut rootz = root.clone();
    rootz.push(0);
    let mut name = vec![0u16; 64];
    let ok = unsafe { GetVolumeInformationW(rootz.as_ptr(), std::ptr::null_mut(), 0, std::ptr::null_mut(), std::ptr::null_mut(), std::ptr::null_mut(), name.as_mut_ptr(), name.len() as u32) };
    if ok != 0 {
        let n = name.iter().position(|c| *c == 0).unwrap_or(name.len());
        out.name = String::from_utf16_lossy(&name[..n]);
    }
    const DRIVE_REMOTE: u32 = 4;
    out.remote = unsafe { GetDriveTypeW(rootz.as_ptr()) } == DRIVE_REMOTE || out.mount.to_str().is_some_and(|s| s.starts_with(r"\\"));
    out
}

/// Move to the Recycle Bin (never a hard delete).
pub fn trash(path: &Path) -> Result<(), String> {
    trash::delete(path).map_err(|e| e.to_string())
}

/// Windows system and noise locations: the system directories named by the environment,
/// per-user temp, the recycle bin and the volume information folder.
pub fn system_prune_patterns() -> Vec<String> {
    let mut v: Vec<String> = ["SystemRoot", "ProgramFiles", "ProgramFiles(x86)", "ProgramW6432"]
        .iter()
        .filter_map(|k| std::env::var(k).ok())
        .filter(|s| !s.is_empty())
        .collect();
    v.extend(["AppData/Local/Temp", "$Recycle.Bin", "System Volume Information"].map(String::from));
    v.sort();
    v.dedup();
    v
}
