//! Best-effort header parsing. Only header bytes are ever read.
pub mod gguf;
pub mod safetensors;

use serde::Serialize;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};

#[derive(Debug, Clone, Default, Serialize)]
pub struct ModelInfo {
    pub architecture: Option<String>,
    pub name: Option<String>,
    pub quant: Option<String>,
    pub params: Option<u64>,
    pub context_length: Option<u64>,
    pub tensors: Option<u64>,
    pub model_type: Option<String>,
}

/// Parse whatever header we can. Never fails: problems yield a sparse `ModelInfo`.
pub fn inspect(canonical: &Path, format: &str, ref_paths: &[PathBuf]) -> ModelInfo {
    let mut info = ModelInfo::default();
    let Ok(f) = File::open(canonical) else { return info };
    let mut r = BufReader::with_capacity(1 << 20, f);
    match format {
        "gguf" => {
            if let Ok(h) = gguf::parse(&mut r) {
                info.quant = h.file_type.map(gguf::file_type_name);
                info.params = h.parameter_count.or(h.tensor_params);
                info.architecture = h.architecture;
                info.name = h.name;
                info.context_length = h.context_length;
                info.tensors = Some(h.tensor_count);
            }
        }
        "safetensors" => {
            if let Ok(h) = safetensors::parse(&mut r) {
                info.tensors = Some(h.tensor_count);
                info.params = Some(h.params);
                info.quant = h.dominant_dtype();
                // sibling config.json (HF snapshot dir) refines the picture
                if let Some(cfg) = ref_paths.iter().filter_map(|p| p.parent()).find_map(safetensors::read_hf_config) {
                    {
                        info.model_type = cfg.model_type;
                        if let Some(bits) = cfg.bits {
                            info.params = None; // packed integer tensors: element count is not the parameter count
                            info.quant = Some(match cfg.group_size {
                                Some(g) => format!("{bits}bit g{g}"),
                                None => format!("{bits}bit"),
                            });
                        }
                    }
                }
            }
        }
        _ => {}
    }
    info
}
