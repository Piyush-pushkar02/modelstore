//! Does a file already share storage with another (a clone or reflink)?
//!
//! Two clones have different inodes, so the `(device, inode)` identity check cannot tell that
//! they hold the same blocks. The filesystem can, in one syscall per file:
//!
//! * macOS / APFS: `getattrlist(2)` with `FSOPT_ATTR_CMN_EXTENDED` and the extended common
//!   attributes `ATTR_CMNEXT_PRIVATESIZE` (bytes only this file uses) and
//!   `ATTR_CMNEXT_CLONEID` (equal for every file of one clone family).
//! * Linux: `FS_IOC_FIEMAP`; extents flagged `FIEMAP_EXTENT_SHARED` are shared with another
//!   file. FIEMAP says how much is shared but not with whom, so there is no clone id.
//! * anything else: unknown.
//!
//! Unknown is a first-class answer: callers then assume nothing is shared and say "up to".
use serde::Serialize;
use std::path::Path;

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize)]
pub struct ShareInfo {
    /// Identifier of the clone family (equal for clones of each other). macOS only.
    pub clone_id: Option<u64>,
    /// Bytes allocated to this file alone: what deleting it would actually free.
    pub private_bytes: Option<u64>,
}

#[cfg(target_os = "macos")]
pub fn probe(path: &Path) -> ShareInfo {
    use std::ffi::CString;
    use std::os::unix::ffi::OsStrExt;

    #[repr(C)]
    struct AttrList {
        bitmapcount: u16,
        reserved: u16,
        commonattr: u32,
        volattr: u32,
        dirattr: u32,
        fileattr: u32,
        forkattr: u32,
    }
    extern "C" {
        fn getattrlist(path: *const libc::c_char, al: *mut AttrList, buf: *mut libc::c_void, size: libc::size_t, opts: libc::c_ulong) -> libc::c_int;
    }
    // <sys/attr.h>
    const ATTR_BIT_MAP_COUNT: u16 = 5;
    const ATTR_CMN_RETURNED_ATTRS: u32 = 0x8000_0000;
    const FSOPT_NOFOLLOW: libc::c_ulong = 0x0000_0001;
    const FSOPT_ATTR_CMN_EXTENDED: libc::c_ulong = 0x0000_0020;
    const ATTR_CMNEXT_PRIVATESIZE: u32 = 0x0000_0008;
    const ATTR_CMNEXT_CLONEID: u32 = 0x0000_0100;
    const ATTR_CMNEXT_CLONE_REFCNT: u32 = 0x0000_1000;

    let Ok(c) = CString::new(path.as_os_str().as_bytes()) else { return ShareInfo::default() };
    let mut al = AttrList {
        bitmapcount: ATTR_BIT_MAP_COUNT,
        reserved: 0,
        commonattr: ATTR_CMN_RETURNED_ATTRS,
        volattr: 0,
        dirattr: 0,
        fileattr: 0,
        forkattr: ATTR_CMNEXT_PRIVATESIZE | ATTR_CMNEXT_CLONEID,
    };
    // Reply: u32 length, attribute_set_t (5 x u32) of what was returned, then the values packed
    // in bit order: off_t private size, u64 clone id.
    let mut buf = [0u8; 64];
    let rc = unsafe { getattrlist(c.as_ptr(), &mut al, buf.as_mut_ptr() as *mut libc::c_void, buf.len(), FSOPT_NOFOLLOW | FSOPT_ATTR_CMN_EXTENDED) };
    if rc != 0 {
        return ShareInfo::default();
    }
    let rd32 = |o: usize| u32::from_ne_bytes(buf[o..o + 4].try_into().unwrap());
    let rd64 = |o: usize| u64::from_ne_bytes(buf[o..o + 8].try_into().unwrap());
    let len = rd32(0) as usize;
    let returned_fork = rd32(4 + 16);
    let mut off = 24;
    let mut info = ShareInfo::default();
    if returned_fork & ATTR_CMNEXT_PRIVATESIZE != 0 && off + 8 <= len.min(buf.len()) {
        info.private_bytes = Some(rd64(off));
        off += 8;
    }
    if returned_fork & ATTR_CMNEXT_CLONEID != 0 && off + 8 <= len.min(buf.len()) {
        info.clone_id = Some(rd64(off));
    }
    let _ = ATTR_CMNEXT_CLONE_REFCNT; // declared by the SDK; the clone id is enough here
    info
}

#[cfg(target_os = "linux")]
pub fn probe(path: &Path) -> ShareInfo {
    use std::os::unix::io::AsRawFd;
    const FS_IOC_FIEMAP: libc::c_ulong = 0xC020_660B;
    const FIEMAP_EXTENT_LAST: u32 = 0x1;
    const FIEMAP_EXTENT_SHARED: u32 = 0x2000;
    const HEADER: usize = 32; // struct fiemap without the extent array
    const EXTENT: usize = 56; // struct fiemap_extent
    const BATCH: usize = 256;

    let Ok(f) = std::fs::File::open(path) else { return ShareInfo::default() };
    let size = f.metadata().map(|m| m.len()).unwrap_or(0);
    let mut buf = vec![0u8; HEADER + BATCH * EXTENT];
    let (mut start, mut private) = (0u64, 0u64);
    loop {
        buf[..HEADER].fill(0);
        buf[0..8].copy_from_slice(&start.to_ne_bytes()); // fm_start
        buf[8..16].copy_from_slice(&u64::MAX.to_ne_bytes()); // fm_length
        buf[24..28].copy_from_slice(&(BATCH as u32).to_ne_bytes()); // fm_extent_count
        if unsafe { libc::ioctl(f.as_raw_fd(), FS_IOC_FIEMAP as _, buf.as_mut_ptr()) } != 0 {
            return ShareInfo::default();
        }
        let mapped = u32::from_ne_bytes(buf[20..24].try_into().unwrap()) as usize;
        if mapped == 0 {
            break;
        }
        let (before, mut last) = (start, false);
        for i in 0..mapped.min(BATCH) {
            let e = &buf[HEADER + i * EXTENT..HEADER + (i + 1) * EXTENT];
            let logical = u64::from_ne_bytes(e[0..8].try_into().unwrap());
            let length = u64::from_ne_bytes(e[16..24].try_into().unwrap());
            let flags = u32::from_ne_bytes(e[40..44].try_into().unwrap());
            if flags & FIEMAP_EXTENT_SHARED == 0 {
                private += length;
            }
            start = logical.saturating_add(length);
            last = flags & FIEMAP_EXTENT_LAST != 0;
        }
        if last || start == before {
            break;
        }
    }
    ShareInfo { clone_id: None, private_bytes: Some(private.min(size)) }
}

#[cfg(not(any(target_os = "macos", target_os = "linux")))]
pub fn probe(_path: &Path) -> ShareInfo {
    ShareInfo::default()
}

#[cfg(test)]
mod tests {
    use super::*;
    #[cfg(target_os = "macos")]
    use std::fs;

    /// 8 MiB of non-repeating bytes (so no filesystem can compress or dedup them).
    #[cfg(target_os = "macos")]
    fn payload() -> Vec<u8> {
        (0..8u32 * 1024 * 1024 / 4).flat_map(|i| i.wrapping_mul(2_654_435_761).to_le_bytes()).collect()
    }

    #[cfg(target_os = "macos")]
    #[test]
    fn apfs_clone_is_detected_as_shared_and_an_independent_copy_is_not() {
        use crate::ops::{Ops, RealOps};
        let d = tempfile::tempdir().unwrap();
        let (a, b, c) = (d.path().join("a"), d.path().join("b"), d.path().join("c"));
        fs::write(&a, payload()).unwrap();
        if !RealOps.clone_supported(d.path()) {
            eprintln!("skipping: temp dir is not on APFS");
            return;
        }
        RealOps.clone_file(&a, &b).unwrap();
        fs::write(&c, payload()).unwrap(); // same bytes, own blocks
        let (ia, ib, ic) = (probe(&a), probe(&b), probe(&c));
        assert!(ia.private_bytes.is_some() && ib.private_bytes.is_some() && ic.private_bytes.is_some(), "{ia:?} {ib:?} {ic:?}");
        assert_eq!(ia.clone_id, ib.clone_id, "clones share a clone id");
        assert_ne!(ia.clone_id, ic.clone_id, "an independent copy is its own family");
        assert_eq!(ia.private_bytes, Some(0));
        assert_eq!(ib.private_bytes, Some(0));
        assert!(ic.private_bytes.unwrap() >= 8 * 1024 * 1024, "{ic:?}");
        // once one side is rewritten, it owns its blocks again
        fs::write(&b, payload().iter().map(|x| x ^ 0xff).collect::<Vec<u8>>()).unwrap();
        assert!(probe(&b).private_bytes.unwrap() >= 8 * 1024 * 1024);
    }

    #[test]
    fn missing_file_is_unknown_not_an_error() {
        assert_eq!(probe(Path::new("/definitely/not/here")), ShareInfo::default());
    }
}
