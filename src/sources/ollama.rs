use super::*;
use serde_json::Value;
use std::collections::HashSet;

const WEIGHT_TYPES: [(&str, &str); 2] = [
    ("application/vnd.ollama.image.model", ""),
    ("application/vnd.ollama.image.projector", "+projector"),
];

/// `root` is the Ollama models dir (contains `manifests/` and `blobs/`).
pub struct Ollama {
    pub root: PathBuf,
}

impl Source for Ollama {
    fn name(&self) -> &'static str {
        "ollama"
    }

    fn annotate(&self, inv: &mut Inventory) {
        let manifests = self.root.join("manifests");
        let blobs = self.root.join("blobs");
        if !blobs.is_dir() {
            return;
        }
        let mut referenced: HashSet<String> = HashSet::new();

        for e in WalkDir::new(&manifests).into_iter().filter_map(Result::ok) {
            if !e.file_type().is_file() {
                continue;
            }
            let rel = e.path().strip_prefix(&manifests).unwrap_or(e.path());
            let comps: Vec<String> = rel.components().map(|c| c.as_os_str().to_string_lossy().into_owned()).collect();
            if comps.len() < 2 {
                continue;
            }
            let tag = comps[comps.len() - 1].clone();
            let name_parts = &comps[..comps.len() - 1];
            let model = if name_parts.len() >= 3 && name_parts[0] == "registry.ollama.ai" && name_parts[1] == "library" {
                name_parts[2..].join("/")
            } else {
                name_parts.join("/")
            };
            let Some(json) = std::fs::read(e.path()).ok().and_then(|b| serde_json::from_slice::<Value>(&b).ok()) else {
                inv.warnings.push(format!("unreadable Ollama manifest {}", e.path().display()));
                continue;
            };
            let mut layers: Vec<&Value> =
                json.get("layers").and_then(|l| l.as_array()).map(|a| a.iter().collect()).unwrap_or_default();
            if let Some(c) = json.get("config") {
                layers.push(c);
            }
            for l in layers {
                let (Some(mt), Some(digest)) =
                    (l.get("mediaType").and_then(|v| v.as_str()), l.get("digest").and_then(|v| v.as_str()))
                else {
                    continue;
                };
                let bn = digest.replace(':', "-");
                referenced.insert(bn.clone());
                if let Some((_, suffix)) = WEIGHT_TYPES.iter().find(|(t, _)| *t == mt) {
                    let bp = blobs.join(&bn);
                    if !bp.exists() {
                        inv.warnings.push(format!("manifest {model}:{tag} references missing blob {bn}"));
                    } else if let Some(idx) = inv.lookup(&bp) {
                        inv.add_ref(idx, Reference { app: "ollama".into(), model: model.clone(), tag: format!("{tag}{suffix}"), path: bp });
                    }
                }
            }
        }

        // Blobs: unreferenced weights are orphans; `-partial` files are interrupted pulls.
        let Ok(rd) = std::fs::read_dir(&blobs) else { return };
        let mut names: Vec<_> = rd.filter_map(Result::ok).collect();
        names.sort_by_key(|e| e.file_name());
        for e in names {
            let name = e.file_name().to_string_lossy().into_owned();
            let p = e.path();
            if name.contains("-partial") {
                if let Some(pa) = partial_for_file("ollama", name, p) {
                    inv.partials.push(pa);
                }
            } else if !referenced.contains(&name) {
                if let Some(idx) = inv.lookup(&p) {
                    inv.flag(idx, "ollama", "orphan");
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::walker::{walk, WalkConfig};
    use std::fs;

    pub fn gguf(tag: u8) -> Vec<u8> {
        let mut v = b"GGUF\x03\0\0\0".to_vec();
        v.extend([tag; 40]);
        v
    }

    #[test]
    fn manifest_maps_blobs_and_flags_orphans() {
        let d = tempfile::tempdir().unwrap();
        let root = d.path().join("models");
        let m = root.join("manifests/registry.ollama.ai/library/qwen3");
        fs::create_dir_all(&m).unwrap();
        fs::create_dir_all(root.join("blobs")).unwrap();
        let manifest = |w: &str| {
            format!(
                r#"{{"config":{{"mediaType":"application/vnd.docker.container.image.v1+json","digest":"sha256:cfg"}},
                "layers":[{{"mediaType":"application/vnd.ollama.image.model","digest":"sha256:{w}"}},
                {{"mediaType":"application/vnd.ollama.image.template","digest":"sha256:tpl"}}]}}"#
            )
        };
        fs::write(m.join("14b"), manifest("aaaa")).unwrap();
        fs::write(m.join("14b-16k"), manifest("aaaa")).unwrap();
        fs::write(m.join("32b"), manifest("bbbb")).unwrap();
        fs::write(root.join("blobs/sha256-aaaa"), gguf(1)).unwrap();
        fs::write(root.join("blobs/sha256-bbbb"), gguf(2)).unwrap();
        fs::write(root.join("blobs/sha256-dead"), gguf(3)).unwrap();
        fs::write(root.join("blobs/sha256-beef-partial"), b"xx").unwrap();

        let w = walk(&WalkConfig { roots: vec![root.clone()], min_size: 20, prune: vec![], keep_unknown: false });
        let mut inv = Inventory::from_walk(w);
        Ollama { root }.annotate(&mut inv);
        let by = |n: &str| inv.files.iter().find(|f| f.canonical.ends_with(n)).unwrap();
        let a: Vec<_> = by("sha256-aaaa").refs.iter().map(|r| (r.model.as_str(), r.tag.as_str())).collect();
        assert_eq!(a, vec![("qwen3", "14b"), ("qwen3", "14b-16k")]);
        assert_eq!(by("sha256-bbbb").refs.len(), 1);
        assert!(by("sha256-dead").flags.contains("orphan"));
        assert!(by("sha256-bbbb").flags.is_empty());
        assert_eq!(inv.partials.len(), 1);
    }
}
