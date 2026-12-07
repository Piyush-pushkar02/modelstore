//! Progress must never change stdout, and must stay silent when stderr is not a terminal.
use std::process::{Command, Output};

fn run(home: &std::path::Path, tree: &std::path::Path, extra: &[&str]) -> Output {
    Command::new(env!("CARGO_BIN_EXE_modelstore"))
        .env("HOME", home)
        .env_remove("NO_COLOR")
        .args(["scan", "--root-only", "--path"])
        .arg(tree)
        .args(["--min-size", "0", "--hash-all"])
        .args(extra)
        .output()
        .unwrap()
}

/// Drop run-to-run noise (timings) so two runs of the same scan compare equal.
fn normalise(out: &[u8]) -> String {
    String::from_utf8_lossy(out)
        .lines()
        .filter(|l| !l.contains("\"seconds\""))
        .map(|l| {
            // "0.0s" / "12.8s" -> "Ns"
            let mut r = String::new();
            let cs: Vec<char> = l.chars().collect();
            let mut i = 0;
            while i < cs.len() {
                if cs[i].is_ascii_digit() {
                    let mut j = i;
                    while j < cs.len() && (cs[j].is_ascii_digit() || cs[j] == '.') {
                        j += 1;
                    }
                    if j < cs.len() && cs[j] == 's' && (j + 1 == cs.len() || !cs[j + 1].is_alphanumeric()) {
                        r.push_str("N");
                        i = j;
                        continue;
                    }
                    r.extend(&cs[i..j]);
                    i = j;
                } else {
                    r.push(cs[i]);
                    i += 1;
                }
            }
            r
        })
        .collect::<Vec<_>>()
        .join("\n")
}

fn fixture() -> tempfile::TempDir {
    let d = tempfile::tempdir().unwrap();
    let tree = d.path().join("tree");
    std::fs::create_dir_all(tree.join("a")).unwrap();
    let mut gguf = b"GGUF\x03\0\0\0".to_vec();
    gguf.extend([7u8; 64]);
    std::fs::write(tree.join("a/m1"), &gguf).unwrap();
    std::fs::write(tree.join("m2"), &gguf).unwrap();
    d
}

#[test]
fn piped_scan_prints_no_progress_and_same_stdout_with_or_without_flag() {
    let d = fixture();
    let tree = d.path().join("tree");
    for json in [false, true] {
        let extra: Vec<&str> = if json { vec!["--json"] } else { vec![] };
        // A fresh HOME per run keeps the hash cache cold, so the report is comparable.
        let (h1, h2) = (tempfile::tempdir().unwrap(), tempfile::tempdir().unwrap());
        let plain = run(h1.path(), &tree, &extra);
        let mut with_flag = extra.clone();
        with_flag.push("--no-progress");
        let flagged = run(h2.path(), &tree, &with_flag);
        assert!(plain.status.success() && flagged.status.success());
        assert_eq!(normalise(&plain.stdout), normalise(&flagged.stdout), "stdout differs (json={json})");
        assert!(!plain.stdout.contains(&0x1b), "escape code on stdout");
        assert!(plain.stderr.is_empty(), "stderr not empty when piped: {}", String::from_utf8_lossy(&plain.stderr));
        assert!(flagged.stderr.is_empty());
    }
}
