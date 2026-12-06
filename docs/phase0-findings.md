# Phase 0 findings

Survey date: 2026-12-06. Machine: Apple Silicon Mac, ~5 GB free on `/` at the time.

## What is on this machine

- **Ollama** `~/.ollama/models` (29 GB). Manifests under
  `manifests/registry.ollama.ai/library/<model>/<tag>`: qwen3 (14b, 14b-16k, 14b-32k, 32b),
  llama3.2 (latest, 3b-16k). Blobs at `blobs/sha256-<hex>`; the weights layer
  (`application/vnd.ollama.image.model`) is a GGUF. Three large blobs (1.9G, 8.6G, 19G), so
  several tags already share one blob.
- **Hugging Face hub** `~/.cache/huggingface/hub` (6.3 GB): `mlx-community/Qwen2.5-7B-Instruct-4bit`,
  `mlx-community/Qwen3-32B-4bit`, `amazon/chronos-bolt-base`, `Salesforce/moirai-1.0-R-small`.
- **LM Studio, llama.cpp**: not installed; default locations are supported anyway.

## Qwen3-32B-4bit is an incomplete download

`models--mlx-community--Qwen3-32B-4bit` contains only metadata (config, tokenizer, index) in its
snapshot. All four weight shards (`model-0000{1..4}-of-00004.safetensors`) are absent from the
snapshot. `blobs/` holds four `*.incomplete` files, each a sparse file with 1 GiB apparent size
but only ~1.44 GiB actually allocated in total. `model.safetensors.index.json` expects 17.16 GiB
of weights. So the folder is dead weight: ~1.44 GiB on disk that no app can use.

## Design note: why the scanner is generic

The first cut found files through per-app directory knowledge. That misses what matters for
dedup: extension-less blobs, models copied into `~/Downloads`, and apps not yet supported. The
scanner is therefore generic: it walks `$HOME`, stat-qualifies by size, and identifies weights
by magic bytes (GGUF, GGML, safetensors, PyTorch zip/pickle, npy, TFLite, ONNX, Core ML). App
plugins (Ollama, HF, LM Studio, llama.cpp) only annotate what the core found with names, tags,
owner app and app statuses such as orphan or partial-download.

## Scan output (`modelstore scan`, whole `$HOME`, default 50 MB threshold)

```
┌───────────────────────────────────────┬──────────────────────────────────────┬───────────────────────┬──────────┬────────────┬────────────┬────────────────────────────┐
│ model                                 ┆ app / refs                           ┆ format                ┆ quant    ┆ size       ┆ modified   ┆ status                     │
╞═══════════════════════════════════════╪══════════════════════════════════════╪═══════════════════════╪══════════╪════════════╪════════════╪════════════════════════════╡
│ qwen3                                 ┆ ollama:32b                           ┆ gguf                  ┆ Q4_K_M   ┆ 18.81 GiB  ┆ 2025-12-17 ┆ same-model-different-bytes │
│ [qwen3] 32.8B                         ┆                                      ┆                       ┆          ┆            ┆            ┆ (heuristic)                │
│ qwen3                                 ┆ ollama:14b                           ┆ gguf                  ┆ Q4_K_M   ┆ 8.64 GiB   ┆ 2025-12-17 ┆ shared                     │
│ [qwen3] 14.8B                         ┆ ollama:14b-16k                       ┆                       ┆          ┆            ┆            ┆                            │
│                                       ┆ ollama:14b-32k                       ┆                       ┆          ┆            ┆            ┆                            │
│ mlx-community/Qwen2.5-7B-Instruct-4bi ┆ hf:model.safetensors                 ┆ safetensors           ┆ 4bit g64 ┆ 3.99 GiB   ┆ 2026-01-05 ┆ ok                         │
│ t                                     ┆                                      ┆                       ┆          ┆            ┆            ┆                            │
│ [qwen2]                               ┆                                      ┆                       ┆          ┆            ┆            ┆                            │
│ llama3.2                              ┆ ollama:3b-16k                        ┆ gguf                  ┆ Q4_K_M   ┆ 1.88 GiB   ┆ 2025-12-17 ┆ shared                     │
│ [llama] 3.2B                          ┆ ollama:latest                        ┆                       ┆          ┆            ┆            ┆                            │
│ mlx-community/Qwen3-32B-4bit          ┆ hf                                   ┆ safetensors           ┆ -        ┆ 1.44 GiB   ┆ 2025-12-21 ┆ partial-download           │
│                                       ┆                                      ┆                       ┆          ┆            ┆            ┆ same-model-different-bytes │
│                                       ┆                                      ┆                       ┆          ┆            ┆            ┆ (heuristic)                │
│ amazon/chronos-bolt-base              ┆ hf:model.safetensors                 ┆ safetensors           ┆ F32      ┆ 783.16 MiB ┆ 2026-06-22 ┆ ok                         │
│ [t5] 205M                             ┆                                      ┆                       ┆          ┆            ┆            ┆                            │
│ encode_chunks.quant.onnx              ┆ unknown                              ┆ onnx (low confidence) ┆ -        ┆ 150.07 MiB ┆ 2026-09-10 ┆ ok                         │
│                                       ┆ ~/Library/Application Support/zoom.u ┆                       ┆          ┆            ┆            ┆                            │
│                                       ┆ s/asr/asr_model/embedded_asr_model_e ┆                       ┆          ┆            ┆            ┆                            │
│                                       ┆ n.bundle/Contents/Resources/encode_c ┆                       ┆          ┆            ┆            ┆                            │
│                                       ┆ hunks.quant.onnx                     ┆                       ┆          ┆            ┆            ┆                            │
│ model.onnx                            ┆ unknown                              ┆ onnx (low confidence) ┆ -        ┆ 86.20 MiB  ┆ 2023-03-30 ┆ ok                         │
│                                       ┆ ~/.cache/chroma/onnx_models/all-Mini ┆                       ┆          ┆            ┆            ┆                            │
│                                       ┆ LM-L6-v2/onnx/model.onnx             ┆                       ┆          ┆            ┆            ┆                            │
│ Pytorch_Model.Bin                     ┆ unknown                              ┆ gguf                  ┆ Q4_K_M   ┆ 65.46 MiB  ┆ 2026-01-20 ┆ ok                         │
│ [llama] 111M                          ┆ ~/Library/Caches/JetBrains/IntelliJI ┆                       ┆          ┆            ┆            ┆                            │
│                                       ┆ dea2025.3/full-line/models/0905e9b0- ┆                       ┆          ┆            ┆            ┆                            │
│                                       ┆ 0606-368a-b34d-122e77024c3a/flcc.mod ┆                       ┆          ┆            ┆            ┆                            │
│                                       ┆ el                                   ┆                       ┆          ┆            ┆            ┆                            │
│ Pytorch_Model.Bin                     ┆ unknown                              ┆ gguf                  ┆ Q4_K_M   ┆ 65.46 MiB  ┆ 2026-01-20 ┆ ok                         │
│ [llama] 111M                          ┆ ~/Library/Caches/JetBrains/IntelliJI ┆                       ┆          ┆            ┆            ┆                            │
│                                       ┆ dea2025.3/full-line/models/f360ae9c- ┆                       ┆          ┆            ┆            ┆                            │
│                                       ┆ 236b-3451-a2ff-a2545e1a3ba1/flcc.mod ┆                       ┆          ┆            ┆            ┆                            │
│                                       ┆ el                                   ┆                       ┆          ┆            ┆            ┆                            │
│ Pytorch_Model.Bin                     ┆ unknown                              ┆ gguf                  ┆ Q4_K_M   ┆ 65.46 MiB  ┆ 2026-09-09 ┆ ok                         │
│ [llama] 111M                          ┆ ~/Library/Caches/JetBrains/PyCharm20 ┆                       ┆          ┆            ┆            ┆                            │
│                                       ┆ 26.2/full-line/models/baa3b306-cd6c- ┆                       ┆          ┆            ┆            ┆                            │
│                                       ┆ 3e90-9dc3-a8d38bd594ed/flcc.model    ┆                       ┆          ┆            ┆            ┆                            │
│ Salesforce/moirai-1.0-R-small 14M     ┆ hf:model.safetensors                 ┆ safetensors           ┆ F32      ┆ 52.76 MiB  ┆ 2026-06-10 ┆ ok                         │
│ large-rank_candidates.tflite          ┆ unknown                              ┆ tflite                ┆ -        ┆ 47.98 MiB  ┆ 2026-11-23 ┆ ok                         │
│                                       ┆ ~/Library/Application Support/Google ┆                       ┆          ┆            ┆            ┆                            │
│                                       ┆ /Chrome/SODALanguagePacks/en-US/1.50 ┆                       ┆          ┆            ┆            ┆                            │
│                                       ┆ 75.0/SODAModels/endtoendmodel/large- ┆                       ┆          ┆            ┆            ┆                            │
│                                       ┆ rank_candidates.tflite               ┆                       ┆          ┆            ┆            ┆                            │
└───────────────────────────────────────┴──────────────────────────────────────┴───────────────────────┴──────────┴────────────┴────────────┴────────────────────────────┘

Same model, different bytes (heuristic, name-based; not proof of equivalence):
  family "qwen3 32b"
    - ollama:32b qwen3 gguf (18.81 GiB)
    - hf mlx-community/Qwen3-32B-4bit safetensors (1.44 GiB) [incomplete]

Partial downloads:
  hf:mlx-community/Qwen3-32B-4bit  4 incomplete file(s), 1.44 GiB on disk (4.00 GiB apparent)
    snapshot is missing 4 shard(s): model-00001-of-00004.safetensors, model-00002-of-00004.safetensors, model-00003-of-00004.safetensors, model-00004-of-00004.safetensors
    index.json expects 17.16 GiB of weights

Totals (12 physical weight files):
  total on disk                 36.05 GiB
  already shared (saved)        19.16 GiB  (2 shared file(s))
  exact-duplicate reclaimable   0 B
  partial-download waste        1.44 GiB
  orphans                       0 B
walk: 2562375 entries, 469 pruned dirs, 582 files >= min-size, 566 opened, 14 identified, 552 unknown large, 47 errors in 61.2s
hashed 0 files / 0 B in 0.0s, 3 cache hits
```

Timings on this Mac: the full `$HOME` walk is about 61 s cold (2.56 M entries, 469 pruned
directories, 47 unreadable entries, 582 files at or above 50 MB, 566 sniffed). Hashing was only
needed for three same-size 65 MB GGUFs (JetBrains full-line completion models): 0.1 s, not
duplicates. No exact duplicates exist today. A `--hash-all` run on the original app-only file
set hashed 6 files / 34.14 GiB in 42.8 s, and the repeat run was all cache hits.

## Observations

- Beyond the app stores, the generic core found small models nobody manages: Chroma's MiniLM
  ONNX, Zoom's ASR ONNX, Chrome's SODA tflite, and three JetBrains `flcc.model` GGUFs (file name
  `flcc.model`, so only content sniffing finds them).
- Ollama tag sharing is already deduplicated: `qwen3:14b/14b-16k/14b-32k` share one 8.64 GiB
  blob, `llama3.2:latest/3b-16k` one 1.88 GiB blob (19.16 GiB saved).
- `mlx-community/Qwen3-32B-4bit` is an incomplete download: its snapshot has only metadata; all
  four shards are absent, `blobs/` has four sparse `*.incomplete` files (1 GiB apparent, ~1.44 GiB
  allocated in total), and `index.json` expects 17.16 GiB. The plugin flags them directly; they
  also fail format sniffing, which is why plugins handle partial downloads.
- For quantized MLX safetensors the element count is packed integers, so params are omitted.
- GGUF `general.file_type` names follow llama.cpp's `llama_ftype`; unknown values print `ftype#N`.
