# modelstore

A small Rust CLI that finds local AI model weight files stored by different inference apps
(Ollama, Hugging Face cache, LM Studio, llama.cpp), reports where the same bytes are stored
more than once, and can deduplicate, import into a shared store, link, pull and clean them.
Commands that change files are dry runs unless `--apply` (`pull` needs `--yes`).

**Current state: Phase 4 (similarity analysis, read-only) on top of Phase 3 (shared content-addressed store).** `modelstore scan` is still strictly
read-only (it only writes its hash cache at `~/.cache/modelstore/hashes.json`). `dedup`, `undo`,
`clean --partial`, `store import`, `store gc` and `link` can modify files; all are **dry-run by
default** and only act with `--apply`. `pull` lists and needs `--yes`. See "Phase 2" and
"Phase 3" below.

## Design: a generic core plus optional app plugins

The scanner identifies model weights by **file content**, not by where an app keeps them.
Ollama blobs and Hugging Face blobs have no extension, apps change layouts, and the same
GGUF may be copied into `~/Downloads`; a core that only knows app directories misses all of
that. So:

1. **Generic core (always on, knows nothing about apps).** Walks `$HOME` (and any `--path`),
   prunes noisy directories, stat-qualifies files by size (`--min-size`, default 50 MB; smaller
   files are never opened), then sniffs the first ~16 bytes: GGUF, legacy GGML, safetensors,
   PyTorch zip checkpoints (central directory has `data.pkl`) and legacy pickles (detected,
   **never unpickled**), NumPy `.npy`, TFLite, ONNX (extension + protobuf sanity, low
   confidence) and Core ML `.mlpackage`/`.mlmodelc` directories (one model, summed size).
   Physical identity is `(device, inode)` after resolving symlinks, so symlinks and hard links
   count once. Duplicates: group by size, hash only colliding sizes with BLAKE3 (cached by
   `(dev, inode, size, mtime_ns)`), so exact duplicates are found anywhere under the roots.
2. **Source plugins (optional, thin).** `trait Source { fn annotate(&self, inv: &mut Inventory) }`.
   Ollama, Hugging Face, LM Studio and llama.cpp only annotate files the core already found:
   friendly names and tags (only Ollama manifests know a blob is `qwen3:32b`), owning app,
   reference lists, and app-specific statuses (`orphan`, `partial-download`). A file no plugin
   claims is reported as app `unknown` with its path. A new app (Jan, GPT4All, ComfyUI, Docker)
   is one new file in `src/sources/`.

Header parsing is best effort and reads only header bytes: GGUF (architecture, name, file type
/ quantization, context length, parameters) and safetensors (tensors, dtypes, params, sibling
`config.json` for model type and quantization bits).

## Usage

```
cargo build --release
modelstore scan [--path DIR]... [--root-only] [--min-size 50MB] [--prune PAT]...
                [--no-default-prune] [--hash-all] [--json] [--verbose]
```

- Default root is `$HOME`; `--path` adds roots; `--root-only` skips `$HOME`.
- Default prune list: `.git`, `node_modules`, `target`, `.Trash`, `Library/Caches/com.apple.*`,
  `Library/Containers`, `Library/Group Containers`, `*.photoslibrary`, plus iCloud
  placeholders (`Library/Mobile Documents`, `Library/CloudStorage`; opening them can trigger a
  download). Patterns without `/` match a directory name, otherwise trailing path components;
  `*` is a wildcard. Add with `--prune`, drop the defaults with `--no-default-prune`.
- Symlinked directories are never followed; symlinked files resolve to their physical file.
  Cloud "dataless" files are skipped.
- `--verbose` lists large files that were not recognised as models.
- Statuses: `exact-duplicate`, `shared`, `partial-download`, `orphan`, and
  `same-model-different-bytes` (a name-based heuristic, not proof of equivalence).
- Read-only: the only thing written is `~/.cache/modelstore/hashes.json`.

## Phase 2: safe deduplication

```
modelstore dedup [scan flags...] [--apply] [--allow-hardlink] [--trust-cache] [--json]
modelstore undo  (--last | --run ID) [--apply] [--json]
modelstore journal list [--json]
modelstore journal show ID [--json]
modelstore clean --partial [--apply] [--min-age-secs 3600] [--json]
```

`dedup` takes every `scan` flag (`--path`, `--root-only`, `--min-size`, `--prune`, ...). Without
`--apply` it prints the plan and changes nothing: per exact-duplicate group the keeper, the files
to replace, the method, the reclaimable bytes and every skip reason, then a summary (groups,
files replaced/skipped, bytes, method counts, run id). Dry runs take no lock and write no journal.

### What counts as a duplicate, and what is skipped

Same size + same BLAKE3 and distinct `(dev, inode)`. Files that already share an inode are one
physical file, never a duplicate. A target is **skipped, with the reason printed**, when it is:
on a different filesystem than the keeper; a dataless/iCloud file; an HF `.incomplete` file; not
owned or not writable by you, or in a directory you cannot write; a Core ML directory (directory
models are out of scope); under `--min-size` (never examined); changed since the scan; has other
hard links (replacing one name would free nothing); already deduplicated by an earlier run (the
journal remembers which inode pairs share storage, so a second run does not re-clone them or swap
keeper and target roles); or on a filesystem without clones (unless `--allow-hardlink`).

### Keeper rule

1. A file owned by a **content-addressed store**: an Ollama blob or an HF blob (in a `blobs/` dir
   and referenced by that plugin). Those apps verify digests and never rewrite a blob in place.
2. Otherwise the **oldest mtime**.
3. Tie-break: **lexicographic path**.

The keeper is never modified: not its bytes, not its metadata.

### Method per target

1. **Clone**: macOS `clonefile(2)` on APFS, Linux `FICLONE` ioctl on btrfs/XFS (the Linux path is
   written but untested here). It errors if a clone is impossible; it never falls back to a byte copy.
2. **Hard link**, only with `--allow-hardlink`. The two paths then share ONE inode, so a write
   through either changes both (the plan prints a warning). Hard-linked targets keep the keeper's
   metadata, because touching it would modify the keeper.
3. Otherwise skip: "filesystem does not support clones".

### Safety model

Per target, under a global exclusive `flock` on `~/.cache/modelstore/lock` held for the whole run
(a second mutating run fails immediately):

1. Re-stat keeper and target: size, mtime and inode must match the scan. Unless `--trust-cache`,
   re-hash both now (the cache is only a hint). Any mismatch: skip as "changed since scan".
2. Create the clone/link at `.<name>.modelstore-tmp-<runid>` in the target's own directory.
3. Copy the target's permissions, mtime/atime and (best effort) xattrs onto the temp file.
4. Append a `pending` record to `~/.cache/modelstore/journal/<run-id>.jsonl` and fsync it (run id,
   timestamp, target, keeper, hash, size, original inode/mtime/mode, method, new inode, temp path).
5. Re-stat both once more, then `rename(tmp, target)` (atomic) and fsync the directory.
6. Append a `committed` record and fsync.

**Invariant: the target path always exists with identical content at every step.** The only step
that changes what the name points at is the atomic rename, between two files holding the same
bytes. Rename-over is safe even if an app (a running Ollama server) has the old file mmapped: the
old inode lives until it is closed.

**Crash recovery.** At the start of every mutating command (`dedup --apply`, `undo --apply`,
`clean --partial --apply`), after taking the lock, pending records with no matching committed
record are reconciled: the leftover temp file is removed; if the target already has the new inode
and its hash matches, the record is marked `committed`, otherwise `aborted`. A torn last journal
line from a power cut is ignored (and never glued to a new record).

Known limits of the safety net: `--trust-cache` skips the pre-swap re-hash, so a same-size,
same-mtime, same-inode edit would go unnoticed; the final re-stat only compares size, mtime and
inode, so a write that lands between the last re-stat and the rename, with an unchanged mtime, is
not detectable. Apps that rewrite model files in place (not Ollama or HF blobs) can later
"un-share" a clone by writing to it, which is harmless for a clone (copy-on-write) but changes both
paths for a hard link.

### Undo semantics

`undo --last` (the latest dedup run that still has replacements) or `--run <id or prefix>`. It is
a dry run unless `--apply`. For each committed replacement, newest first: check the target is still
the file we created (inode) and unmodified (hash), make a **real byte copy** (never a clone) into a
temp file in the same directory, verify its hash, restore metadata, journal it, and rename it
over the target. Before starting it checks that free space is at least the bytes needed per volume,
and **refuses** otherwise (also shown in the dry run).

Undo restores **independence, not identity**: each path owns its own bytes again, and since the
original bytes were identical to the keeper's, nothing is lost. The original inode number is not
restored. A file modified after dedup is left alone and reported. Undo runs are journaled the same
way (`journal list` shows them as kind `undo`).

### clean --partial

Lists partial downloads found by the app plugins (HF `.incomplete` blobs, snapshot dirs whose
weight shards are missing, `.part` files) with the **allocated** bytes (sparse files count only
what is on disk). `--apply` moves them to the OS Trash (`trash` crate; macOS uses
NSFileManager), never a hard delete. Entries modified within `--min-age-secs` (default one hour)
are skipped since a download may still be running. A useless snapshot dir holds only symlinks and
frees nothing by itself; the small metadata blobs it pointed to stay behind. Disk space comes
back when the Trash is emptied.

### Limitations

- Directory models (Core ML) are never touched.
- One keeper per group: copies on another filesystem than the keeper are skipped, not given their
  own keeper.
- APFS gives no cheap way to ask "do these two files share blocks?", so already-shared pairs are
  recognised from the journal only; clones made by other tools are re-cloned (harmless).
- Reclaimed bytes are the logical size of each replaced file; `df` shows the real gain only
  after the old blocks are freed.
- Linux reflink support is untested here (no Linux or btrfs/XFS at hand).

## Phase 3: shared content-addressed store

```
modelstore store import [scan flags] [PATH...] [--apply] [--trust-cache] [--json]
modelstore store ls     [--json]
modelstore store verify [--json]
modelstore store gc     [--apply] [--json]
modelstore link <hash-prefix | model name> --to lmstudio|ollama|path:<dir>
                [--publisher P] [--repo R] [--name N] [--apply] [--json]
modelstore pull hf:<org>/<repo>[/<file>] [--revision R] [--include GLOB]... [--yes] [--endpoint URL]
global:  --store <dir>      (default: $MODELSTORE_HOME, else ~/.modelstore)
```

### Store layout

```
<store>/objects/blake3/<first 2 hex>/<64 hex>   read-only (0444) model files, named by BLAKE3
<store>/registry.json                           object hash -> {size, format, header {arch,name,quant},
                                                sha256 (lazy), refs [{path, app, label, linked_at}]}
<store>/tmp/                                    .part files of `pull`, Modelfiles
```

`registry.json` is written atomically (temp file + fsync + rename, then fsync of the directory). A
crash leaves the old registry; a leftover `registry.json.tmp` is ignored and replaced by the next
save. A corrupt `registry.json` is an error, never silently replaced by an empty one.

### Commands

- **`store import`** takes every `scan` flag. With PATH arguments (files or directories) only those
  are scanned; with none it imports every model file the scanner finds (default root `$HOME`).
  Per file: (1) clone it into `objects/` (temp file + journaled atomic rename; skipped if the object
  already exists with the same hash), (2) replace the original path with a clone of the object using
  the Phase 2 transaction (`dedup::apply_one`: re-stat, re-hash, temp clone, metadata copied, journal
  `pending`, atomic rename, `committed`), (3) add a ref. The app's path keeps existing with identical
  bytes at every step, so apps keep working, and duplicates across apps collapse onto one object.
  Re-importing is a no-op. Because the replacement is an ordinary dedup journal record, **`undo`
  restores independent copies of imported files** (the object stays in the store).
- **`store ls`**: objects with size, format, quant, refs and totals (stored vs. as independent copies).
- **`store verify`** (read-only): re-hash every object, report corruption, missing and unregistered
  objects, and check every ref path still exists with the same hash. Exit code 1 on problems.
- **`store gc`**: an object with no live refs (every ref path gone or holding different bytes, or the
  object is not in the registry) is listed; dry-run by default. `--apply` moves them to the Trash
  through the same `trash` abstraction as `clean` (never a hard delete) and prunes dead refs of the
  objects that stay. Objects made by `pull` carry a store-owned ref (their own path) and are never
  collected.
- **`link`** exposes a stored model to another app by cloning it into place (never overwriting an
  existing path). The query is a 4+ char hash prefix or a name (header name, ref label or file name).
  - `lmstudio`: `~/.lmstudio/models/<publisher>/<repo>/<file>.gguf`; publisher and repo come from the
    object's refs (an LM Studio path, or a pulled `org/repo`), else `modelstore/<header name>`;
    `--publisher/--repo/--name` override. GGUF only.
  - `path:<dir>`: `<dir>/<file>` for llama.cpp or anything else.
  - `ollama`: **modelstore never writes Ollama's blob or manifest formats.** It writes a Modelfile
    containing `FROM <store object path>`, runs `ollama create <name> -f <Modelfile>` through the
    mockable `OllamaCli` trait, then replaces the resulting `blobs/sha256-<sha256>` file with a clone
    of the store object through the Phase 2 transaction. **Ollama copies the file into its own store
    first, so it briefly needs the model's size in extra free space** until the dedup step. GGUF only.
    `undo` makes the blob an independent copy again but does not remove the Ollama model: use
    `ollama rm <name>`.
  - **Hugging Face cache is not supported as a target** (`--to hf` is refused). Its layout
    (`blobs/` + `snapshots/` symlinks, `refs/`) is internal to `huggingface_hub`. Load from a path
    instead: `link ... --to path:<dir>` and point your code at that file.
  - Every link is journaled (kind `link`) and recorded as a ref. **`undo` of a link moves the file the
    link created to the Trash** and nothing else: it checks that the path still holds the inode and
    bytes we created and leaves anything the user changed or made alone. The ref stays in
    `registry.json` until `store gc --apply` prunes it (`store verify` reports it as dangling).
- **`pull hf:<org>/<repo>[/<file>]`** resolves the file list from `GET /api/models/<repo>/revision/<rev>?blobs=true`
  (`siblings`), prints the files and total size, and downloads only with `--yes`. `--include GLOB`
  (repeatable, `*` and `?`) filters; with no file and no `--include` every file of the repo is
  listed. Downloads go through `GET /<repo>/resolve/<rev>/<file>` following redirects, into a
  `.part` file in `<store>/tmp/`; a partial file is resumed with an HTTP `Range` request (a server that
  ignores Range restarts the file). The SHA-256 is checked against `siblings[].lfs.sha256`, else the
  `x-linked-etag` header of the resolve URL; a mismatch aborts, deletes the `.part` and keeps
  nothing; files with no published checksum (non-LFS) are stored with a warning. Then the BLAKE3 is
  computed and the file is atomically renamed into `objects/` with a ref (app `modelstore`, label
  `<repo>/<file>`). Free space is checked against the total size before anything is downloaded. The
  token is read **only** from `HF_TOKEN`, sent as a Bearer header only to the API host (never to a
  redirect target on another host) and never printed. `--endpoint` or `$MODELSTORE_HF_ENDPOINT`
  changes the base URL (used by the tests, which run a local in-process server).

### Safety model

- Every mutating command is dry-run by default (`--apply`; `pull` needs `--yes`), takes the global
  lock and runs crash recovery first.
- Every replacement of an existing path goes through the journaled Phase 2 transaction. New files
  (store objects, link targets) are written to a temp name in their own directory and renamed in
  with a guard that refuses to overwrite; a crash leaves at most a temp file that recovery removes.
- Every external side effect sits behind a trait (`Ops`: clone, device id, free space, Trash;
  `OllamaCli`; `HfClient`), so tests fake them.
- Objects are 0444 and are clones of the files they came from, so a write through an app path
  (copy-on-write) can never reach the object.
- Known limits: the destination-exists guard and the final rename are not one atomic step (a
  file created in that instant would be overwritten); `store gc` is not journaled (the Trash is its
  undo); interrupted `pull`s leave a resumable `.part` file.

### Cross-volume rule

Clones cannot cross filesystems, and modelstore never falls back to a byte copy. If a file's device
differs from the store's, `store import` refuses it with a message naming `--store`; `link` refuses a
destination on another volume the same way. **One store serves one volume**: for a second drive, make
another store there (`--store /Volumes/Data/.modelstore`; or set `MODELSTORE_HOME`). The default store
needs a clone-capable filesystem (APFS, btrfs, XFS).

## Phase 4: similarity analysis (read-only)

```
modelstore analyze [scan flags] [--pairs A B]... [--chunk-min 256KiB] [--chunk-avg 1MiB]
                   [--chunk-max 4MiB] [--top 40] [--json]
```

Measures, without changing anything, how much a chunk-level or tensor-level store would save over
whole-file dedup. With no `--pairs` it analyzes every model file the scanner finds, pairwise (all pairs
when there are fewer than 20 files, else within one format). `--pairs A B` (repeatable) compares only
those files and does not scan. Per pair it reports three levels:

1. **Whole file**: BLAKE3 equality.
2. **Content-defined chunks**: FastCDC (`fastcdc` v2020) at 256 KiB / 1 MiB / 4 MiB by default,
   BLAKE3 per chunk; shared bytes and % of each file. Chunk lists are cached in
   `~/.cache/modelstore/chunks/<file blake3>.bin` (parameters are in the header; other parameters
   are a miss). Files are memory-mapped and processed in parallel.
3. **Tensors**: safetensors `data_offsets` and the full GGUF tensor table (length = distance to the
   next tensor, so it may include alignment padding), BLAKE3 per tensor, matched across files by hash
   regardless of name; also tensors with the same name/shape/dtype but different bytes. Cached in
   `~/.cache/modelstore/tensors/<file blake3>.json`. Cross-format matches (GGUF vs HF) are expected to
   be rare: llama.cpp's conversion permutes some Q/K weights and quantization changes the bytes.

The summary gives total model bytes, the estimated size after whole-file, chunk and tensor dedup, and
a one-line verdict. Real numbers for this Mac and the recommendation are in
`docs/phase4-findings.md` (short version: whole-file dedup already gets all of it; chunking found 3.61
MiB of 34.6 GiB).

### Faster walk

The scanner's walk is parallel (`jwalk`): directory reads, prune checks and the per-file `stat` run on a
thread pool, and the candidates are sorted by path before sniffing, so output is deterministic. Prune
list, no symlinked-dir following, the dataless/iCloud skip, `--min-size` before opening and the stats
counters are unchanged. On this Mac's `$HOME` (about 2.57 M entries) the walk went from about 65 s to
about 13 s. The original single-threaded walker is kept (`walker::walk_sequential`) as the test oracle
and behind the hidden `--sequential-walk` flag for comparisons.

## Roadmap

- **Phase 0, measure** (done): survey what is on the machine, see `docs/phase0-findings.md`.
- **Phase 1, report** (done): read-only content-sniffing scanner and report.
- **Phase 2, safe dedup** (done): dry-run by default, an operation journal and undo.
  Replace duplicates with APFS clones (`clonefile`) or Linux reflinks (`FICLONE`), optionally
  hard links. Never across filesystems. See below and `docs/phase2-notes.md`.
- **Phase 3, shared content-addressed store + `pull`** (done): one store keyed by content
  hash that apps point into (`store import/ls/verify/gc`), `link` to LM Studio, Ollama and any path,
  and `pull hf:...` to fetch a model once for all apps. See above and `docs/phase3-notes.md`.
- **Phase 4, similarity analysis** (this milestone): `analyze` measures chunk-level and tensor-level
  sharing without building a chunk store. Finding: not worth building on this machine, see
  `docs/phase4-findings.md`.

## Tests

`cargo test` is hermetic (tempdirs and tiny synthetic files, no real models). Phase 2 tests run real
clones on the temp dir (APFS); clone support, device ids, free space and the Trash go through a small
`Ops` trait so tests can fake them, and `txn::CrashPoint` simulates a crash before or after the swap.
Phase 3 tests (`src/store/tests.rs`) add a mocked `OllamaCli`, a faked device id, and `pull` against a
local `tiny_http` server (no real network): happy path, Range resume, SHA-256 mismatch, free-space
refusal, token handling, and the registry's crash-safe write.
