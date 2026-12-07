# modelstore

Find, deduplicate and share local AI model weight files across apps (Ollama, Hugging Face, LM Studio, llama.cpp).

`modelstore` is a command-line tool written in Rust. It recognises model files by their content, reports where the same bytes are stored more than once, and can replace the extra copies with copy-on-write clones so the disk space comes back. Every command that changes files is a dry run unless you pass `--apply`, and nothing is ever hard-deleted.

## Why

Model weights are large, and every inference app keeps its own copy. Pull the same model with Ollama, download it again through the Hugging Face cache, and drop a GGUF into LM Studio, and you have paid for it three times. The files rarely look alike from the outside: Ollama and Hugging Face blobs have no file extension, and apps move their layouts around between versions.

A survey of one real machine (see [docs/phase0-findings.md](docs/phase0-findings.md)) found 12 model files totalling 36 GiB. Ollama tags were already sharing 19 GiB between them, but the machine also held a Hugging Face download that had stalled with only metadata and sparse partial files in it, and several small models that no model manager knew about (an ONNX embedding model, a speech model, three GGUF files kept by an IDE). A tool that only knows each app's directory would have missed most of that.

## Features

- **Detection by file content, not by app.** The scanner walks your home directory and any extra roots you give it, and identifies files from their first bytes. Names and locations do not matter.
- **Formats:** GGUF, legacy GGML, safetensors, PyTorch zip checkpoints and legacy pickles (detected, never unpickled), NumPy `.npy`, TFLite, ONNX (extension plus a protobuf check, reported as low confidence) and Core ML `.mlpackage` / `.mlmodelc` directories (treated as one model, size summed). GGUF and safetensors headers are also parsed, best effort, for architecture, parameter count and quantization.
- **App awareness.** Thin plugins for Ollama, Hugging Face, LM Studio and llama.cpp annotate what the scanner found with model names, tags, owning app and statuses such as `orphan` and `partial-download`. A file no plugin claims is reported under `unknown` with its path.
- **Exact deduplication with copy-on-write clones.** Duplicates are found by size, then BLAKE3 hash, and replaced with APFS clones (or Linux reflinks). Each path stays an ordinary, independent-looking file; the data blocks are shared until one side is written to.
- **Content-addressed store.** An optional shared store keyed by BLAKE3 hash. Import your existing models into it, then link them into other apps or pull new ones straight into it.
- **Link into apps.** Expose a stored model to LM Studio, Ollama or any directory by cloning it into place.
- **Pull.** Download from Hugging Face directly into the store with resume and SHA-256 verification.
- **Clean partial downloads.** Find stalled downloads (Hugging Face `.incomplete` blobs, broken snapshots, `.part` files) and move them to the Trash.
- **Analyze.** A read-only measurement of how much a chunk-level or tensor-level store would save beyond whole-file dedup.
- **Live progress** on stderr for the walk, sniff and hash phases. It turns itself off when stderr is not a terminal, and never touches stdout or `--json` output.

## Install

You need a Rust toolchain. Install it with [rustup](https://rustup.rs) if you do not have one.

```sh
cargo install --git https://github.com/Piyush-pushkar02/modelstore
```

Or from a clone:

```sh
git clone https://github.com/Piyush-pushkar02/modelstore
cd modelstore
cargo install --path .
```

### Platforms

| Platform | Status |
|---|---|
| macOS on APFS | Developed and tested here. Clones use `clonefile(2)`. |
| Linux on Btrfs or XFS (reflink enabled) | Written (`FICLONE` ioctl) but never run on real hardware. |
| Linux on a filesystem without reflinks (ext4, for example) | `scan`, `analyze` and `journal` work. `dedup` skips files with "filesystem does not support clones" unless you pass `--allow-hardlink`. |
| Windows | Not supported. The code uses Unix-only APIs and will not build. |

The unit and integration tests run against temporary directories and fake the clone, free-space, Trash and Ollama calls where needed, so `cargo test` does not need a particular filesystem. See [Limitations](#limitations-and-roadmap) for what has not been exercised on real systems.

## Quick start

Scan for model files. This is read-only (it only writes a hash cache):

```sh
modelstore scan
```

```
┌────────────────────────────────────────┬──────────────────────┬─────────────┬──────────┬────────────┬────────────┬────────┐
│ model                                  ┆ app / refs           ┆ format      ┆ quant    ┆ size       ┆ modified   ┆ status │
╞════════════════════════════════════════╪══════════════════════╪═════════════╪══════════╪════════════╪════════════╪════════╡
│ qwen3                                  ┆ ollama:32b           ┆ gguf        ┆ Q4_K_M   ┆ 18.81 GiB  ┆ 2025-12-17 ┆ ok     │
│ [qwen3] 32.8B                          ┆                      ┆             ┆          ┆            ┆            ┆        │
│ qwen3                                  ┆ ollama:14b           ┆ gguf        ┆ Q4_K_M   ┆ 8.64 GiB   ┆ 2025-12-17 ┆ shared │
│ [qwen3] 14.8B                          ┆ ollama:14b-16k       ┆             ┆          ┆            ┆            ┆        │
│                                        ┆ ollama:14b-32k       ┆             ┆          ┆            ┆            ┆        │
│ mlx-community/Qwen2.5-7B-Instruct-4bit ┆ hf:model.safetensors ┆ safetensors ┆ 4bit g64 ┆ 3.99 GiB   ┆ 2026-01-05 ┆ ok     │
│ [qwen2]                                ┆                      ┆             ┆          ┆            ┆            ┆        │
│ llama3.2                               ┆ ollama:3b-16k        ┆ gguf        ┆ Q4_K_M   ┆ 1.88 GiB   ┆ 2025-12-17 ┆ shared │
│ [llama] 3.2B                           ┆ ollama:latest        ┆             ┆          ┆            ┆            ┆        │
│ amazon/chronos-bolt-base               ┆ hf:model.safetensors ┆ safetensors ┆ F32      ┆ 783.16 MiB ┆ 2026-06-22 ┆ ok     │
│ [t5] 205M                              ┆                      ┆             ┆          ┆            ┆            ┆        │
│ Salesforce/moirai-1.0-R-small 14M      ┆ hf:model.safetensors ┆ safetensors ┆ F32      ┆ 52.76 MiB  ┆ 2026-06-10 ┆ ok     │
└────────────────────────────────────────┴──────────────────────┴─────────────┴──────────┴────────────┴────────────┴────────┘

Totals (6 physical weight files):
  total on disk                 34.14 GiB
  already shared (saved)        19.16 GiB  (2 shared file(s))
  exact-duplicate reclaimable   0 B
  partial-download waste        0 B
  orphans                       0 B
```

Preview what deduplication would do. Nothing changes:

```sh
modelstore dedup
```

Perform it:

```sh
modelstore dedup --apply
```

Changed your mind? Make the replaced files independent byte copies again:

```sh
modelstore undo --last --apply
```

Other things worth trying: `modelstore clean --partial` to list stalled downloads, `modelstore store import` to move your models into a shared store, and `modelstore analyze` to see whether finer-grained sharing would help on your disk.

By default the scan covers your whole home directory, which can take a while on a large one (about 13 s for 2.5 million entries on the development machine). Use `--root-only --path DIR` to restrict it.

## Commands

Global options, valid on every command:

| Option | Meaning |
|---|---|
| `--store DIR` | Store directory used by `store`, `link` and `pull`. Default: `$MODELSTORE_HOME`, else `~/.modelstore`. One store serves one filesystem. |
| `--no-progress` | Do not draw live progress on stderr. Progress is also off when stderr is not a terminal or `TERM=dumb`. `NO_COLOR` keeps it but drops the colors. |

### Scan flags

`scan`, `dedup`, `analyze` and `store import` share these.

| Flag | Meaning |
|---|---|
| `--path DIR` | Extra root to scan (repeatable). The default root is `$HOME`. |
| `--root-only` | Do not scan `$HOME`; scan only the `--path` roots. |
| `--min-size SIZE` | Only files at least this large are opened. Default `50MB`. Decimal units (`50MB`, `1G`, `4096`). |
| `--prune PATTERN` | Extra directory pattern to skip (repeatable). A pattern without `/` matches a directory name; otherwise it matches trailing path components. `*` is a wildcard. |
| `--no-default-prune` | Drop the built-in prune list: `.git`, `node_modules`, `target`, `.Trash`, `Library/Caches/com.apple.*`, `Library/Containers`, `Library/Group Containers`, `*.photoslibrary`, and the iCloud locations `Library/Mobile Documents` and `Library/CloudStorage`. |
| `--hash-all` | Hash every file instead of only files whose size collides. |
| `--json` | Emit structured JSON instead of a table. |
| `-v`, `--verbose` | List large files that were not recognised as models. |

Symlinked directories are never followed. Symlinked files resolve to their physical file, and a physical file is identified by `(device, inode)`, so symlinks and hard links count once. Cloud placeholder ("dataless") files are skipped.

### Commands

| Command | What it does | Changes files? |
|---|---|---|
| `scan` | Walk, identify model files by content, and report totals, duplicates, partial downloads and orphans. Statuses: `exact-duplicate`, `shared`, `partial-download`, `orphan`, and `same-model-different-bytes` (a name-based heuristic, not proof). | No |
| `dedup [--apply] [--allow-hardlink] [--trust-cache]` | Replace exact duplicates with clones. Without `--apply` it prints the plan: keeper, files to replace, method, reclaimable bytes and every skip reason. `--allow-hardlink` permits hard links on filesystems without clones (linked paths then share writes). `--trust-cache` skips the pre-swap re-hash. | With `--apply` |
| `undo (--last \| --run ID) [--apply]` | Turn files replaced by a run back into independent byte copies. `--run` takes a run id or a unique prefix. Checks free space first and refuses if there is not enough. | With `--apply` |
| `journal list` / `journal show ID` | Inspect past runs. Read-only. | No |
| `clean --partial [--apply] [--min-age-secs N]` | List partial downloads with their allocated size; `--apply` moves them to the OS Trash. Entries modified within `--min-age-secs` (default 3600) are skipped because a download may still be running. | With `--apply` |
| `store import [PATH...] [--apply] [--trust-cache]` | Clone model files into the store and replace the originals with clones of the stored objects. With no `PATH`, imports every model file the scanner finds. | With `--apply` |
| `store ls` | List objects with size, format, quantization and refs, plus stored versus as-independent-copies totals. | No |
| `store verify` | Re-hash every object and check every ref still holds the same bytes. Exits 1 on problems. | No |
| `store gc [--apply]` | Find objects with no live refs. `--apply` moves them to the Trash and prunes dead refs. | With `--apply` |
| `link QUERY --to TARGET [--publisher P] [--repo R] [--name N] [--apply]` | Clone a stored model into another app. `QUERY` is a hash prefix (4 or more hex characters) or a model name. `TARGET` is `lmstudio`, `ollama` or `path:<dir>`. | With `--apply` |
| `pull hf:<org>/<repo>[/<file>] [--revision R] [--include GLOB]... [--yes] [--endpoint URL]` | List, and with `--yes` download, files from Hugging Face into the store. Default revision `main`. | With `--yes` |
| `analyze [--pairs A B]... [--chunk-min] [--chunk-avg] [--chunk-max] [--top N]` | Measure chunk-level and tensor-level sharing. Read-only apart from its caches. | No |

Details worth knowing:

- **Keeper rule.** For each duplicate group the keeper is, in order: a file owned by a content-addressed app store (an Ollama blob or a Hugging Face blob), otherwise the oldest by modification time, otherwise the lexicographically smallest path. The keeper is never modified.
- **`dedup` skips, and says why,** targets that are on another filesystem than the keeper, dataless, Hugging Face `.incomplete` files, not owned or writable by you, Core ML directories, under `--min-size`, changed since the scan, hard-linked elsewhere (replacing one name would free nothing), or already deduplicated by an earlier run.
- **`undo` restores independence, not identity.** Each path gets its own bytes back; the original inode number is not restored. A file modified after dedup is left alone and reported. Undo of a `link` moves the file the link created to the Trash.
- **`link --to lmstudio`** writes `~/.lmstudio/models/<publisher>/<repo>/<file>.gguf`. Publisher and repo come from the object's refs, else `modelstore/<name>`; `--publisher`, `--repo` and `--name` override. GGUF only.
- **`link --to path:<dir>`** writes `<dir>/<file>`, for llama.cpp or anything else.
- **`link --to ollama`** never writes Ollama's own blob or manifest formats. It writes a Modelfile with `FROM <store object>`, runs `ollama create`, then replaces the resulting blob with a clone of the store object. Ollama copies the file first, so you briefly need the model's size in free space. GGUF only. Undo does not remove the Ollama model; use `ollama rm`.
- **`link --to hf` is refused.** The Hugging Face cache layout is internal to `huggingface_hub`. Link to a `path:` instead and point your code at the file.
- **`pull`** checks the SHA-256 against the published value (`lfs.sha256`, else the `x-linked-etag` header), resumes partial downloads with HTTP `Range`, checks free space first, and aborts and discards on a mismatch. Files with no published checksum are stored with a warning. The token is read only from `$HF_TOKEN`, sent only to the API host (never to a redirect target on another host) and never printed. `--endpoint` or `$MODELSTORE_HF_ENDPOINT` changes the base URL.
- **`analyze`** takes the scan flags. With no `--pairs` it compares every model file pairwise (all pairs under 20 files, else within one format). `--pairs A B` compares just those two files and does not scan.

### Locations of app data

| App | Where it looks |
|---|---|
| Ollama | `$OLLAMA_MODELS`, else `~/.ollama/models` |
| Hugging Face | `$HF_HUB_CACHE`, else `$HF_HOME/hub`, else `~/.cache/huggingface/hub` |
| LM Studio | `~/.lmstudio/models`, `~/.cache/lm-studio/models` |
| llama.cpp | `~/Library/Caches/llama.cpp`, `~/.cache/llama.cpp` |

These only affect annotation. The scanner finds model files anywhere under the scan roots regardless.

## Safety model

This is the part to read before you run `--apply`.

**Defaults.** Every command that changes files is a dry run unless you pass `--apply` (`pull` needs `--yes`). A dry run prints the full plan, takes no lock and writes no journal. `scan` is strictly read-only; the only thing it writes is its hash cache.

**Nothing is hard-deleted.** Anything removed (`clean --partial`, `store gc`, and the file a `link` created when you undo it) goes to the OS Trash, never a permanent delete. The one exception is temporary files modelstore itself created and did not finish using, which crash recovery removes. Disk space from trashed files comes back when you empty the Trash.

**Journaled, atomic replacement.** Replacing a duplicate with a clone happens per file, under a global exclusive `flock` held for the whole run (a second mutating run fails immediately):

1. Re-stat the keeper and the target. Size, mtime and inode must match what the scan saw. Unless you passed `--trust-cache`, re-hash both now, so a stale cache cannot cause a wrong replacement. Any mismatch skips the file as "changed since scan".
2. Create the clone at `.<name>.modelstore-tmp-<runid>` in the target's own directory.
3. Copy the target's permissions, timestamps and (best effort) extended attributes onto it.
4. Append a `pending` record to the journal and fsync it.
5. Re-stat once more, then atomically `rename` the temp file over the target and fsync the directory.
6. Append a `committed` record and fsync.

**The invariant: the target path always exists with identical content, at every step.** The only step that changes what the name points to is the atomic rename, and it swaps between two files holding the same bytes. This is also safe if an app has the old file memory-mapped, because the old inode lives until it is closed.

**Crash recovery.** At the start of every mutating command, after taking the lock, modelstore reconciles any `pending` record that has no matching `committed` record. The leftover temp file is removed. If the target already holds the new inode and its hash matches, the record is marked `committed`; otherwise `aborted`. A torn last journal line from a power cut is ignored and never glued to a new record.

**Same filesystem only.** Clones cannot cross filesystems and modelstore never falls back to a byte copy. A file on another filesystem than its keeper is skipped. `store import` and `link` refuse to cross onto another volume than the store and name `--store` in the message. One store serves one volume; for a second drive, make another store there (`--store /Volumes/Data/.modelstore`, or set `MODELSTORE_HOME`).

**Hard links are opt-in.** A hard link makes two paths share one inode, so a write through either changes both. That is why it needs `--allow-hardlink` and why the plan prints a warning. Clones are copy-on-write and have no such problem.

**Store objects are protected.** Objects in the store are mode `0444` and are themselves clones of the files they came from, so a write through an app's path cannot reach the object.

**Undo.** Every replacement is in the journal, and `undo` reverses it by writing a real byte copy (never a clone) to a temp file, verifying its hash, restoring metadata and renaming it over the target. It refuses if free space is below what the copies need (the dry run shows this too), and leaves any file you modified since.

**Known limits of the safety net.** These are real, and small:

- `--trust-cache` skips the pre-swap re-hash, so an edit that keeps the same size, mtime and inode would go unnoticed.
- The final re-stat compares only size, mtime and inode, so a write landing between it and the rename with an unchanged mtime is not detectable.
- The "destination does not exist" guard used by `link` and `store import`, and the final rename, are not one atomic step: a file created in that instant would be overwritten.
- `store gc` is not journaled; the Trash is its undo.
- Apps that rewrite model files in place can un-share a clone by writing to it. That is harmless for a clone, but changes both paths for a hard link.
- Clones made by other tools are not recognised as already shared (APFS has no cheap way to ask), so they get re-cloned. This is harmless. Pairs made by modelstore itself are remembered through the journal.

## How it works

```
walk  ->  sniff  ->  hash (cached)  ->  group  ->  clone swap
```

1. **Walk.** A parallel directory walk (`jwalk`) prunes noisy directories and stat-qualifies each file by size. Files under `--min-size` are never opened. Results are sorted by path so output is deterministic.
2. **Sniff.** The first bytes of each candidate identify the format. Headers of GGUF and safetensors files are parsed for names, architecture and quantization.
3. **Annotate.** Source plugins (`src/sources/`, one file per app) attach names, tags and statuses to files the core already found. Supporting another app means adding one file there.
4. **Hash with a cache.** Only files whose size collides with another are hashed (BLAKE3), unless `--hash-all`. Results are cached by `(device, inode, size, mtime)`, so a repeat run on unchanged files is all cache hits.
5. **Group.** Same size and same hash, with distinct `(device, inode)`, is an exact duplicate group. A keeper is chosen by the rule above.
6. **Clone swap.** The journaled transaction described in the safety model replaces each target with a clone of the keeper.

The store (`store import`, `link`, `pull`) reuses the same transaction: importing clones the file into the store, then swaps the original path for a clone of the stored object.

### Where things live

| What | Where |
|---|---|
| Hash cache | `~/.cache/modelstore/hashes.json` |
| Operation journal | `~/.cache/modelstore/journal/<run-id>.jsonl` |
| Global lock | `~/.cache/modelstore/lock` |
| `analyze` caches | `~/.cache/modelstore/chunks/`, `~/.cache/modelstore/tensors/` |
| Store objects | `<store>/objects/blake3/<first 2 hex>/<64 hex>` (read-only) |
| Store registry | `<store>/registry.json` (object hash to size, format, header info, SHA-256 when known, and refs) |
| Store temp files | `<store>/tmp/` (`.part` files from `pull`, generated Modelfiles) |

`registry.json` is written atomically (temp file, fsync, rename, fsync of the directory). A crash leaves the old registry, and a corrupt one is reported as an error, never silently replaced by an empty one.

## Findings and design notes

These documents record measurements and decisions made during development. Some are dated to the machine they were run on.

- [docs/phase0-findings.md](docs/phase0-findings.md): the survey that motivated the tool, including why detection is generic rather than per app, and an incomplete Hugging Face download holding space no app could use.
- [docs/phase2-notes.md](docs/phase2-notes.md): real dry-run and apply output for `dedup`, `undo` and `clean --partial`, and which paths were not exercised for real.
- [docs/phase3-notes.md](docs/phase3-notes.md): the store, `link` and `pull` design decisions, a worked demo, and the assumptions about the Hugging Face API and Ollama that were not verified against the real services.
- [docs/phase4-findings.md](docs/phase4-findings.md): why there is no chunk store. On a 34.6 GiB set of 12 files, chunk-level dedup would have saved 3.61 MiB (0.01%) and tensor-level dedup nothing, so whole-file dedup already captures everything. It also records the walk speed-up from a parallel walker (about 65 s to 13 s on 2.5 million entries). The caveat is one machine and 12 files; a disk with many near-copies of one base model in the same precision could change the answer, and `analyze` will tell you.

## Limitations and roadmap

Not done or not verified:

- **Linux reflinks on real hardware.** The `FICLONE` path is written but has never run on a real Btrfs or XFS volume.
- **Hard-link mode on a real second filesystem** has not been exercised.
- **`pull` against the real Hugging Face service.** It was tested only against a local fake server. The API field names it relies on (`siblings`, `rfilename`, `lfs.sha256`, the `x-linked-etag` header) come from the public API as understood, not from a live check. Gated and private repositories (`HF_TOKEN`) have not been tried.
- **`link --to ollama` against a real Ollama.** The real `ollama` binary was never run. That `ollama create` accepts `FROM` with an extension-less GGUF path, and that the resulting blob is named `blobs/sha256-<sha256 of the file>`, is assumed.
- **`clean --partial --apply`** has been tested with a mocked Trash only.
- **LM Studio and llama.cpp** were not installed on the development machine, so those plugins are tested against synthetic layouts.
- **Directory models (Core ML)** are reported but never touched by `dedup`.
- **One keeper per group.** Copies on a different filesystem than the keeper are skipped rather than given their own keeper.
- **No chunk-level or tensor-level store**, by decision (see the Phase 4 findings).
- **Reclaimed bytes are the logical size** of each replaced file; `df` shows the real gain once the old blocks are freed.
- **Windows** is not supported.
- Quantized GGUF variants of one model (Q4_K_M against Q8_0) share no bytes, so they are not duplicates and are not deduplicated. The `same-model-different-bytes` status is a name-based hint only.

Possible future work: more app plugins (Jan, GPT4All, ComfyUI), a Hugging Face cache link target if a stable layout contract appears, and re-running `analyze` on disks with many fine-tunes of one base model.

## Development

```sh
cargo build --release
cargo test --release
```

The tests are hermetic: temporary directories and tiny synthetic files, no real models and no network. Clone support, device ids, free space and the Trash go through a small `Ops` trait so tests can fake them, `txn::CrashPoint` simulates a crash before or after the swap, `OllamaCli` and `HfClient` are mocked, and `pull` is tested against a local in-process HTTP server (happy path, `Range` resume, SHA-256 mismatch, free-space refusal, token handling).

Project layout:

```
src/main.rs        clap CLI and command dispatch
src/walker.rs      parallel walk, pruning, dataless/iCloud skip
src/sniff.rs       format detection by magic bytes
src/formats/       GGUF and safetensors header parsing
src/sources/       app plugins: ollama, huggingface, lmstudio, llamacpp
src/hashing.rs     BLAKE3 hashing and the hash cache
src/inventory.rs   walk + sniff + annotate + hash into one inventory
src/dedup.rs       grouping, keeper rule, per-target plan and apply
src/txn.rs         journaled atomic swap and crash recovery
src/journal.rs     operation journal (jsonl, fsynced)
src/lock.rs        global flock
src/ops.rs         clone, device id, free space, Trash behind a trait
src/undo.rs        undo of dedup, import and link runs
src/clean.rs       partial-download cleanup
src/store/         content-addressed store: import, ls/verify/gc, link, pull, registry
src/ollama.rs      OllamaCli trait (wraps `ollama create`)
src/analyze/       chunk-level (FastCDC) and tensor-level similarity analysis
src/progress.rs    live progress on stderr
docs/              findings and design notes
```

## License

MIT licensed. See [`LICENSE`](LICENSE).
