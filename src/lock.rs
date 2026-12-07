//! Global lock: an exclusive advisory lock (`flock` on Unix, `LockFileEx` on Windows) on
//! ~/.cache/modelstore/lock, held for the whole run by every mutating command. The kernel
//! releases it when the process exits, however it exits.
use anyhow::{bail, Result};
use std::fs::{File, OpenOptions};
use std::path::Path;

pub struct Lock {
    _file: File,
}

impl Lock {
    pub fn acquire(path: &Path) -> Result<Lock> {
        if let Some(d) = path.parent() {
            std::fs::create_dir_all(d)?;
        }
        let f = OpenOptions::new().create(true).truncate(false).write(true).open(path)?;
        if let Err(e) = crate::plat::lock_exclusive(&f) {
            if e.kind() == std::io::ErrorKind::WouldBlock {
                bail!("another modelstore run holds the lock {} (refusing to run two mutating commands at once)", path.display());
            }
            bail!("could not lock {}: {e}", path.display());
        }
        Ok(Lock { _file: f })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn second_acquire_fails_until_first_is_dropped() {
        let d = tempfile::tempdir().unwrap();
        let p = d.path().join("sub/lock");
        let a = Lock::acquire(&p).unwrap();
        let e = Lock::acquire(&p).err().expect("second lock must fail").to_string();
        assert!(e.contains("another modelstore run"), "{e}");
        drop(a);
        Lock::acquire(&p).unwrap();
    }
}
