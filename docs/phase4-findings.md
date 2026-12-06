# Phase 4 findings: would a chunk-level store pay off?

Question: if models were stored as shared chunks (or shared tensors) instead of whole files, how much
disk would that save beyond whole-file dedup? Phase 4 builds the **measuring tool** (`modelstore
analyze`), not a chunk store. Everything it does is read-only; the only files it writes are its caches
(`~/.cache/modelstore/chunks/<blake3>.bin`, `~/.cache/modelstore/tensors/<blake3>.json`).

## What `analyze` measures

For every model file the scanner finds (or for `--pairs A B`), per pair and in a global summary:

1. **Whole-file**: BLAKE3 equality (the existing check).
2. **Content-defined chunks**: FastCDC (`fastcdc` 3.x, `v2020`) with min / avg / max 256 KiB / 1 MiB /
   4 MiB (`--chunk-min/--chunk-avg/--chunk-max`, binary units), BLAKE3 per chunk. Shared bytes are
   the bytes of one file covered by chunks that also occur in the other, reported as a percentage of
   each file. Chunk lists are cached by whole-file hash; parameters are in the cache header, so a
   different parameter set is a miss. Files are memory-mapped and processed in parallel (rayon).
3. **Tensors**: full tensor tables, hashed per tensor and matched across files by hash, regardless of
   name.
   - safetensors: `data_offsets` from the header (exact, relative to the end of the header).
   - GGUF: tensor infos after the KV section; data section starts at the end of the infos rounded up
     to `general.alignment` (default 32). A tensor's length is the distance to the next distinct
     offset, the last one runs to EOF. **This length can include alignment padding**, which is hashed
     with the tensor. That is conservative for identical-tensor matching only when the padding is
     also identical (it is zero-filled in practice).
   - Reported: identical tensors (count, bytes, % of each file) and tensors with the same
     name/shape/dtype but different bytes.

Global summary: total bytes, estimated bytes after whole-file dedup, chunk dedup and tensor dedup
(tensor dedup keeps every file's non-tensor bytes: headers, padding), and a one-line verdict.
Chunk-list metadata (about 44 bytes per chunk) is ignored; it is about 0.004% of the data at 1 MiB.

### Expected cross-format behaviour

Matches between GGUF and Hugging Face/safetensors files are expected to be rare, and that is a
finding, not a bug: llama.cpp's conversion permutes some Q/K weights, tensor names differ, and
quantization changes the bytes of every quantized tensor. Only two copies in the same format and
precision (for example a fine-tune that froze most layers, or the same weights re-sharded) share
tensor bytes.

## Real run on this Mac (`modelstore analyze`, whole `$HOME`)

Release build, cold chunk and tensor caches, `~/.cache/modelstore/hashes.json` already warm.

| | |
|---|---|
| Model files found | 12 (66 pairs, all compared because there are fewer than 20 files) |
| Total model bytes | 37,161,636,746 B (34.61 GiB) |
| Timing | scan + hash 13.8 s, chunking + tensor hashing 101.4 s, wall 1 m 55 s (user 56 s, sys 125 s) |
| After whole-file dedup | 34.61 GiB, saving **0 B** |
| After chunk dedup | 34.61 GiB, saving **3.61 MiB** (0.01%) |
| After tensor dedup | 34.61 GiB, saving **0 B** |
| Verdict | chunk store would save 3.61 MiB more than whole-file dedup |

The second (cached) run was not timed on the real `$HOME`: free disk fell under the 2 GiB guard
after the first run and the build directory was cleaned. The cache-hit path is covered by a unit test
(`chunk_and_tensor_caches_are_hit_on_the_second_run`).

### Pairs called out

| Pair | Whole-file | Chunks shared | Tensors |
|---|---|---|---|
| JetBrains `flcc.model` x3 (IntelliJ 2025.3 `0905e9b0`, IntelliJ `f360ae9c`, PyCharm 2026.2 `baa3b306`), 68,636,608 B each, GGUF | all different | **0 B** in every pair | 0 identical; 57 of 57 tensors have the same name, shape and dtype but different bytes (68,632,576 B) |
| qwen3:14b (9.28 GB) vs qwen3:32b (20.20 GB), Ollama GGUF | different | 4 chunks, 3,785,439 B = 0.019% of the 32b, 0.041% of the 14b | 0 identical; 243 tensors with the same name/shape/dtype but different bytes (1.61 GB of the 32b) |
| llama3.2:3b-16k vs every other file | different | 0 | 0 identical (and no same-key matches against the qwen GGUFs) |
| every other pair (HF safetensors, ONNX, TFLite, MLX) | different | 0 | 0 identical |

Reading: the three JetBrains models have an identical architecture (same tensor table) and were
trained or fine-tuned separately, so not one byte of weights is shared. The only shared content
between qwen3 14b and 32b is about 3.6 MiB; given its size and that nothing in the tensor
tables matches, it is most likely the tokenizer and metadata section of the GGUF header (vocabulary),
not weights. That was inferred from sizes and the tensor results, not inspected byte by byte.

## Recommendation

**Do not build a chunk-level store on the evidence from this machine.** Whole-file dedup (Phases 2 and
3) already captures everything that can be captured here: the 12 files are 34.61 GiB of mutually
unrelated weights, and chunking finds 3.61 MiB more. Tensor-level matching finds nothing, because
the closest relatives (the JetBrains trio, qwen3 14b/32b) are different trainings or sizes, not edits
of one another. A chunk store would add a content-addressed chunk database, reassembly on every read
(apps mmap whole files, so a store must still materialise or clone them), garbage collection of
shared chunks and more crash-safety surface, for a measured saving of 0.01%.

Caveats, so this is not over-read: one machine, 12 files. The situation that would change the answer
is a disk holding many near-copies of one base model in the same precision (several fine-tunes of a
base in bf16 safetensors, or one model in two shard layouts). If that shows up, re-run
`modelstore analyze` first: tensor-level matches in that case are cheaper to exploit than chunk
sharing (a tensor is a natural unit and clonefile can share whole files only), and `analyze` will say
which of the two levels would pay. Quantized GGUF variants of one model (Q4_K_M vs Q8_0) should not be
expected to share anything at either level.

## Walk speed (Task B, same session)

`$HOME` walk, about 2.57 M entries, same counters from both walkers (469 pruned dirs, 582
candidates, 566 opened, 14 identified, 47 errors; `entries` differs by 1 to 3 between runs because
files change while the walk runs):

| Run | Walk seconds |
|---|---|
| sequential (old) #1 | 65.3 |
| sequential (old) #2 | 64.5 |
| parallel (new) #1 | 13.6 |
| parallel (new) #2 | 12.8 |

All four runs happened back to back, old walker first. The OS file cache effect: the second run of
each walker benefits from directory metadata the first one already pulled in; since the old walker
ran first, any warm-up help went to the new walker, so the speed-up (about 5x) is somewhat flattered.
Even the first old run (65 s) matches the earlier 61 to 65 s measurements, which suggests the
metadata was already mostly cached and the gain is mainly parallel `stat` throughput.
