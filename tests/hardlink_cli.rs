//! End to end through the real binary, on the real filesystem of the temp dir: `--method
//! hardlink` replaces a duplicate with a hard link (one inode, read-only), `undo` makes an
//! independent copy again and restores the original mode. HOME points at a temp dir, so the
//! journal, lock and hash cache never touch the user's real state.
#![cfg(unix)]
use std::fs;
use std::os::unix::fs::{MetadataExt, PermissionsExt};
use std::path::Path;
use std::process::{Command, Output};

fn run(home: &Path, args: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_modelstore")).env("HOME", home).env_remove("NO_COLOR").args(args).output().unwrap()
}

fn gguf(tag: u8) -> Vec<u8> {
    let mut v = b"GGUF\x03\0\0\0".to_vec();
    v.extend(vec![tag; 20000]);
    v
}

fn mode(p: &Path) -> u32 {
    fs::metadata(p).unwrap().mode() & 0o7777
}

#[test]
fn dedup_method_hardlink_apply_then_undo() {
    let d = tempfile::tempdir().unwrap();
    let home = d.path().join("home");
    let tree = d.path().join("tree");
    fs::create_dir_all(&home).unwrap();
    fs::create_dir_all(tree.join("a")).unwrap();
    fs::create_dir_all(tree.join("b")).unwrap();
    let (keep, dup) = (tree.join("a/m.gguf"), tree.join("b/m.gguf"));
    fs::write(&keep, gguf(1)).unwrap();
    std::thread::sleep(std::time::Duration::from_millis(30));
    fs::write(&dup, gguf(1)).unwrap();
    fs::set_permissions(&keep, fs::Permissions::from_mode(0o644)).unwrap();
    fs::set_permissions(&dup, fs::Permissions::from_mode(0o640)).unwrap();
    let t = tree.to_str().unwrap();
    let common = ["--root-only", "--path", t, "--min-size", "0", "--no-progress"];

    // dry run: shows the method, changes nothing
    let mut args = vec!["dedup", "--method", "hardlink"];
    args.extend(common);
    let out = run(&home, &args);
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(out.status.success(), "{text}\n{}", String::from_utf8_lossy(&out.stderr));
    assert!(text.contains("DRY RUN") && text.contains("hardlink"), "{text}");
    assert_ne!(fs::metadata(&keep).unwrap().ino(), fs::metadata(&dup).unwrap().ino());

    // scan shows the volume capability and the planned method per file
    let mut sargs = vec!["scan"];
    sargs.extend(common);
    let scan = String::from_utf8_lossy(&run(&home, &sargs).stdout).to_string();
    assert!(scan.contains("Volumes") && scan.contains("hard links available"), "{scan}");

    // apply
    args.push("--apply");
    let out = run(&home, &args);
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(out.status.success(), "{text}\n{}", String::from_utf8_lossy(&out.stderr));
    let run_id = text.lines().find_map(|l| l.strip_prefix("Run id: ")).unwrap().trim().to_string();
    assert_eq!(fs::metadata(&keep).unwrap().ino(), fs::metadata(&dup).unwrap().ino(), "hard link shares the inode");
    assert_eq!(fs::metadata(&keep).unwrap().nlink(), 2);
    assert_eq!(mode(&keep) & 0o222, 0, "shared inode is read-only");
    assert_eq!(mode(&dup) & 0o222, 0);
    assert_eq!(fs::read(&dup).unwrap(), gguf(1));

    // undo
    let out = run(&home, &["undo", "--run", &run_id, "--apply"]);
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(out.status.success(), "{text}\n{}", String::from_utf8_lossy(&out.stderr));
    assert_ne!(fs::metadata(&keep).unwrap().ino(), fs::metadata(&dup).unwrap().ino(), "independent copies again");
    assert_eq!(fs::metadata(&keep).unwrap().nlink(), 1);
    assert_eq!((mode(&keep), mode(&dup)), (0o644, 0o640), "original modes restored");
    assert_eq!((fs::read(&keep).unwrap(), fs::read(&dup).unwrap()), (gguf(1), gguf(1)));
}

#[test]
fn auto_on_a_cloning_volume_still_prefers_clones() {
    // APFS clones; on a filesystem without clones this test only checks the hard-link policy text.
    let d = tempfile::tempdir().unwrap();
    let home = d.path().join("home");
    let tree = d.path().join("tree");
    fs::create_dir_all(&home).unwrap();
    fs::create_dir_all(&tree).unwrap();
    fs::write(tree.join("x.gguf"), gguf(2)).unwrap();
    fs::write(tree.join("y.gguf"), gguf(2)).unwrap();
    let out = run(&home, &["dedup", "--root-only", "--path", tree.to_str().unwrap(), "--min-size", "0", "--no-progress"]);
    let text = String::from_utf8_lossy(&out.stdout).to_string();
    assert!(out.status.success(), "{text}");
    assert!(text.contains("clone") || text.contains("--allow-hardlink"), "{text}");
}
