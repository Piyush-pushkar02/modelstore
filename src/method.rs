//! How a duplicate is replaced: the method ladder and the hard-link safety policy.
//!
//! Ladder, per volume (capabilities are probed in `ops`, never guessed from names):
//!
//! 1. copy-on-write clone (APFS, Btrfs, XFS with reflink, OpenZFS 2.2+, bcachefs, ReFS),
//! 2. hard link (ext4, NTFS, HFS+, most others),
//! 3. skip with a reason (FAT/exFAT, network filesystems, another volume, anything that fails).
//!
//! A hard link makes two paths ONE file, so a write through either changes both. In `auto`
//! mode it is therefore used by itself only when every file of the pair is write-once
//! content-addressed data that no app rewrites in place; everything else needs an explicit
//! opt-in (`--allow-hardlink`, or `--method hardlink`).
use crate::ops::Capability;
use clap::ValueEnum;
use serde::Serialize;
use std::path::Path;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "lowercase")]
pub enum Method {
    Clone,
    Hardlink,
}

impl Method {
    pub fn name(self) -> &'static str {
        match self {
            Method::Clone => "clone",
            Method::Hardlink => "hardlink",
        }
    }
}

/// `--method`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, ValueEnum)]
#[serde(rename_all = "lowercase")]
pub enum MethodChoice {
    /// Clone where the volume can, else a hard link where that is safe (see the policy), else skip.
    Auto,
    /// Clones only; skip where the volume cannot clone.
    Clone,
    /// Hard links only, even where clones work and even for files that are not content-addressed.
    Hardlink,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
pub struct Policy {
    pub method: MethodChoice,
    /// Widens `auto`: hard links are also allowed for files that are not content-addressed.
    pub allow_hardlink: bool,
}

impl Policy {
    pub fn new(method: MethodChoice, allow_hardlink: bool) -> Policy {
        Policy { method, allow_hardlink }
    }
    /// `auto`, hard links only for content-addressed files.
    pub fn auto() -> Policy {
        Policy::new(MethodChoice::Auto, false)
    }
    /// Clones only (what the store needs for objects).
    pub fn clone_only() -> Policy {
        Policy::new(MethodChoice::Clone, false)
    }
    /// May a clone that fails at apply time fall back to a hard link for this pair?
    pub fn fallback_to_hardlink(&self, write_once: bool) -> bool {
        self.method == MethodChoice::Auto && (write_once || self.allow_hardlink)
    }
}

/// Kinds of write-once, content-addressed files, best first as a keeper.
#[derive(Debug, Clone, Copy, PartialEq, Eq, PartialOrd, Ord)]
pub enum Cas {
    /// An object of the modelstore store.
    StoreObject,
    /// An Ollama blob (`blobs/sha256-<digest>`) or a Hugging Face cache blob (`models--*/blobs/<digest>`).
    Blob,
    /// A regular-file copy in a Hugging Face snapshot (what Windows without Developer Mode
    /// stores instead of a symlink to the blob). `huggingface_hub` replaces these, never rewrites them.
    HfSnapshot,
}

fn is_hex(s: &str, n: usize) -> bool {
    s.len() == n && s.bytes().all(|b| b.is_ascii_hexdigit())
}

/// Classify a path by where it lives. The checks are on the path shape only.
pub fn cas_kind(p: &Path) -> Option<Cas> {
    let c: Vec<String> = p.components().map(|c| c.as_os_str().to_string_lossy().to_ascii_lowercase()).collect();
    let n = c.len();
    let name = c.last()?;
    if name.ends_with(".incomplete") || name.contains("-partial") {
        return None;
    }
    if n >= 4 && c[n - 4] == "objects" && c[n - 3] == "blake3" && is_hex(&c[n - 2], 2) && is_hex(name, 64) {
        return Some(Cas::StoreObject);
    }
    if n >= 2 && c[n - 2] == "blobs" {
        if name.starts_with("sha256-") {
            return Some(Cas::Blob);
        }
        if n >= 3 && c[n - 3].starts_with("models--") {
            return Some(Cas::Blob);
        }
    }
    // models--<org>--<name>/snapshots/<rev>/<file...>
    if (1..n.saturating_sub(1)).any(|i| c[i] == "snapshots" && c[i - 1].starts_with("models--")) {
        return Some(Cas::HfSnapshot);
    }
    None
}

/// Is every file of the pair write-once content-addressed data?
pub fn pair_is_write_once(keeper: &Path, target: &Path) -> bool {
    cas_kind(keeper).is_some() && cas_kind(target).is_some()
}

/// The method for one pair on one volume, or the reason it is skipped.
pub fn choose(cap: &Capability, policy: &Policy, write_once: bool) -> Result<Method, String> {
    let fsname = if cap.fs.is_empty() { String::new() } else { format!(" ({})", cap.fs) };
    let neither = || match &cap.note {
        Some(n) => format!("this volume can neither clone nor hard link{fsname}: {n}"),
        None => format!("this volume can neither clone nor hard link{fsname}"),
    };
    match policy.method {
        MethodChoice::Clone => {
            if cap.clone {
                Ok(Method::Clone)
            } else if !cap.hardlink {
                Err(neither())
            } else {
                Err("filesystem does not support clones (--method clone)".into())
            }
        }
        MethodChoice::Hardlink => {
            if cap.hardlink {
                Ok(Method::Hardlink)
            } else if !cap.clone {
                Err(neither())
            } else {
                Err("filesystem does not support hard links (--method hardlink)".into())
            }
        }
        MethodChoice::Auto => {
            if cap.clone {
                Ok(Method::Clone)
            } else if !cap.hardlink {
                Err(neither())
            } else if write_once || policy.allow_hardlink {
                Ok(Method::Hardlink)
            } else {
                Err("filesystem cannot clone; hard link needs --allow-hardlink".into())
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    fn cap(clone: bool, hardlink: bool) -> Capability {
        Capability { clone, hardlink, fs: "ext4".into(), note: None }
    }

    #[test]
    fn auto_prefers_clone_everywhere() {
        for wo in [true, false] {
            assert_eq!(choose(&cap(true, true), &Policy::auto(), wo), Ok(Method::Clone));
            assert_eq!(choose(&cap(true, false), &Policy::auto(), wo), Ok(Method::Clone));
        }
    }

    #[test]
    fn auto_hardlinks_by_itself_only_for_write_once_pairs() {
        let c = cap(false, true);
        assert_eq!(choose(&c, &Policy::auto(), true), Ok(Method::Hardlink));
        let why = choose(&c, &Policy::auto(), false).unwrap_err();
        assert_eq!(why, "filesystem cannot clone; hard link needs --allow-hardlink");
        assert_eq!(choose(&c, &Policy::new(MethodChoice::Auto, true), false), Ok(Method::Hardlink));
    }

    #[test]
    fn explicit_methods_are_not_widened_or_narrowed() {
        assert_eq!(choose(&cap(false, true), &Policy::new(MethodChoice::Hardlink, false), false), Ok(Method::Hardlink));
        assert_eq!(choose(&cap(true, true), &Policy::new(MethodChoice::Hardlink, false), false), Ok(Method::Hardlink));
        assert!(choose(&cap(false, true), &Policy::clone_only(), true).unwrap_err().contains("--method clone"));
        assert!(choose(&cap(true, false), &Policy::new(MethodChoice::Hardlink, false), true).unwrap_err().contains("--method hardlink"));
    }

    #[test]
    fn neither_names_the_volume() {
        let mut c = cap(false, false);
        c.fs = "exFAT".into();
        for m in [MethodChoice::Auto, MethodChoice::Clone, MethodChoice::Hardlink] {
            let e = choose(&c, &Policy::new(m, true), true).unwrap_err();
            assert!(e.contains("neither clone nor hard link") && e.contains("exFAT"), "{e}");
        }
    }

    #[test]
    fn fallback_follows_the_same_policy() {
        assert!(Policy::auto().fallback_to_hardlink(true));
        assert!(!Policy::auto().fallback_to_hardlink(false));
        assert!(Policy::new(MethodChoice::Auto, true).fallback_to_hardlink(false));
        assert!(!Policy::clone_only().fallback_to_hardlink(true));
        assert!(!Policy::new(MethodChoice::Hardlink, true).fallback_to_hardlink(true));
    }

    #[test]
    fn classifies_content_addressed_paths() {
        let p = |s: &str| cas_kind(&PathBuf::from(s));
        let h64 = "a".repeat(64);
        assert_eq!(p(&format!("/home/u/.modelstore/objects/blake3/ab/{h64}")), Some(Cas::StoreObject));
        assert_eq!(p("/home/u/.ollama/models/blobs/sha256-abc123"), Some(Cas::Blob));
        assert_eq!(p("/home/u/.ollama/models/blobs/sha256-abc123-partial"), None);
        assert_eq!(p("/c/hub/models--org--name/blobs/0123abcd"), Some(Cas::Blob));
        assert_eq!(p("/c/hub/models--org--name/blobs/0123abcd.incomplete"), None);
        assert_eq!(p("/c/hub/models--org--name/snapshots/rev1/model.safetensors"), Some(Cas::HfSnapshot));
        // loose files, LM Studio files and look-alikes are not content-addressed
        assert_eq!(p("/home/u/.lmstudio/models/pub/repo/model.gguf"), None);
        assert_eq!(p("/home/u/blobs/model.gguf"), None);
        assert_eq!(p("/home/u/stuff/blobs/0123abcd"), None);
        assert_eq!(p("/home/u/objects/blake3/ab/notahash"), None);
        assert_eq!(p("/home/u/snapshots/rev1/model.gguf"), None);
    }

    #[test]
    fn a_pair_needs_both_sides_content_addressed() {
        let blob = Path::new("/h/.ollama/models/blobs/sha256-aa");
        let obj = PathBuf::from(format!("/s/objects/blake3/ab/{}", "b".repeat(64)));
        let loose = Path::new("/h/Downloads/m.gguf");
        assert!(pair_is_write_once(&obj, blob));
        assert!(!pair_is_write_once(&obj, loose));
        assert!(!pair_is_write_once(loose, blob));
    }
}
