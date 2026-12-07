# modelstore

Find, deduplicate and share local AI model weight files across apps (Ollama, Hugging Face, LM Studio, llama.cpp).

`modelstore` is a command-line tool written in Rust for macOS, Linux and Windows. It recognises model files by their content, reports where the same bytes are stored more than once, and can replace the extra copies with copy-on-write clones (or, where a volume cannot clone, hard links under a strict safety policy) so the disk space comes back. Every command that changes files is a dry run unless you pass `--apply`, and nothing is ever hard-deleted.

## Why

Model weights are large, and every inference app keeps its own copy. Pull the same model with Ollama, download it again through the Hugging Face cache, and drop a GGUF into LM Studio, and you have paid for it three times. The files rarely look alike from the outside: Ollama and Hugging Face blobs have no file extension, and apps move their layouts around between versions.

A survey of one real machine (see [docs/phase0-findings.md](docs/phase0-findings.md)) found 12 model files totalling 36 GiB. Ollama tags were already sharing 19 GiB between them, but the machine also held a Hugging Face download that had stalled with only metadata and sparse partial files in it, and several small models that no model manager knew about (an ONNX embedding model, a speech model, three GGUF files kept by an IDE). A tool that only knows each app's directory would have missed most of that.

## Features

- **Detection by file content, not by app.** The scanner walks your home directory and any extra roots you give it, and identifies files from their first bytes. Names and locations do not matter.
- **Formats:** GGUF, legacy GGML, safetensors, PyTorch zip checkpoints and legacy pickles (detected, never unpickled), NumPy `.npy`, TFLite, ONNX (extension plus a protobuf check, reported as low confidence) and Core ML `.mlpackage` / `.mlmodelc` directories (treated as one model, size summed). GGUF and safetensors headers are also parsed, best effort, for architecture, parameter count and quantization.
- **App awareness.** Thin plugins for Ollama, Hugging Face, LM Studio and llama.cpp annotate what the scanner found with model names, tags, owning app and statuses such as `orphan` and `partial-download`. A file no plugin claims is reported under `unknown` with its path.
- **Exact deduplication that picks the best safe method per volume.** Duplicates are found by size, then BLAKE3 hash, and replaced with a copy-on-write clone (APFS, Btrfs, XFS, ZFS, bcachefs, ReFS), else a hard link where that is safe (ext4, NTFS, HFS+), else skipped with a reason (FAT/exFAT, network shares, other volumes). What a volume can do is found by trying on that volume, never guessed from its name. A clone stays an ordinary, independent-looking file; the data blocks are shared until one side is written to.
- **Content-addressed store.** An optional shared store keyed by BLAKE3 hash. Import your existing models into it, then link them into other apps or pull new ones straight into it.
- **Link into apps.** Expose a stored model to LM Studio, Ollama or any directory by cloning it into place (or hard-linking it, where clones are unavailable and the policy allows).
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

**Windows.** `cargo install --git ...` compiles a C dependency (`ring`, used by the TLS stack of `ureq`), so you need a C toolchain: install the [Visual Studio Build Tools](https://visualstudio.microsoft.com/downloads/) (the "Desktop development with C++" workload, MSVC) and use rustup's default `x86_64-pc-windows-msvc` toolchain, then run the same `cargo install` command in a normal terminal. The code also cross-compiles for `x86_64-pc-windows-gnu`. Run modelstore from PowerShell or a command prompt; `ollama.exe` only has to be on `PATH` for `link --to ollama`. The only Windows-specific crate is `windows-sys` (a few Win32 feature flags); on Unix `libc` is used instead.

### Platforms and what `dedup` does on each

The method is chosen per volume by a probe: in the target's directory modelstore creates a tiny temp file, tries a clone, then a hard link, and removes everything again (one probe per volume per run). The filesystem name is shown for information only. `auto` is the default method; see [Hard links](#hard-links-policy-and-risks) for when it may use one.

| OS | Filesystem | `auto` does | Tested |
|---|---|---|---|
| macOS | APFS | clone (`clonefile`) | Yes, on the development Mac |
| macOS | HFS+ | hard link for content-addressed files; other files need `--allow-hardlink` | No |
| macOS | exFAT, FAT | skip: the volume cannot hard link | No |
| Linux | Btrfs, XFS (reflink), OpenZFS 2.2+, bcachefs | clone (`FICLONE`) | No (compiled only) |
| Linux | ext4, f2fs, tmpfs, ... | hard link for content-addressed files; other files need `--allow-hardlink` | No (compiled only) |
| Linux | FAT / exFAT / vfat | skip: the volume cannot hard link | No |
| Linux | NFS, SMB/CIFS, 9p (WSL `/mnt/c`), Ceph, ... | skip: network filesystems are never touched | No |
| Windows | ReFS, Dev Drive | clone (`FSCTL_DUPLICATE_EXTENTS_TO_FILE`, block cloning) | No (compiled only) |
| Windows | NTFS | hard link for content-addressed files; other files need `--allow-hardlink` | No (compiled only) |
| Windows | FAT32, exFAT | skip: no hard links | No |
| Windows | network drives, UNC paths | skip | No |
| any | a different volume than the keeper | skip: never across volumes | Yes (mocked device ids) |

`scan` prints each volume's result, for example `/ (ext4): no clones, hard links available`, and `scan` and `dedup` show the method per file (`clone` or `hardlink`) or the reason a file is skipped.

**Windows block cloning, what it relies on.** `FSCTL_DUPLICATE_EXTENTS_TO_FILE` needs both files on one ReFS volume, the destination already at its final size, and source offset, destination offset and byte count all multiples of the cluster size. modelstore reads the cluster size from `FSCTL_GET_INTEGRITY_INFORMATION` (ReFS only, so it doubles as the capability check), gives the destination the source's integrity settings first (ReFS refuses to clone between files with different integrity streams), sizes the destination to the source length rounded up to the cluster, clones in chunks of at most 1 GiB (a final partial cluster is cloned whole), then truncates to the true length. This follows the Microsoft documentation of `DUPLICATE_EXTENTS_DATA` and ReFS block cloning as understood; it has never run against a real ReFS volume. If a ReFS call fails, the file is skipped (or, under the hard-link policy, hard-linked), never byte-copied.

The unit and integration tests run against temporary directories and fake the clone, hard-link, free-space, Trash and Ollama calls where needed, so `cargo test` does not need a particular filesystem. See [Limitations](#limitations-and-roadmap) for what has not been exercised on real systems.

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
| `--no-default-prune` | Drop the built-in prune list: `.git`, `node_modules`, `target`, `.Trash`, `Library/Caches/com.apple.*`, `Library/Containers`, `Library/Group Containers`, `*.photoslibrary`, and the iCloud locations `Library/Mobile Documents` and `Library/CloudStorage`. On Windows the list also has `AppData\Local\Temp`, `$Recycle.Bin`, `System Volume Information`, and the directories named by `%SystemRoot%`, `%ProgramFiles%` and `%ProgramFiles(x86)%`; patterns compare without regard to case there. |
| `--hash-all` | Hash every file instead of only files whose size collides. |
| `--json` | Emit structured JSON instead of a table. |
| `-v`, `--verbose` | List large files that were not recognised as models. |

Symlinked directories are never followed; on Windows neither are junctions and other reparse points. Symlinked files resolve to their physical file, and a physical file is identified by `(device, inode)` (on Windows the volume serial number plus the 128-bit file id, folded to 64 bits), so symlinks and hard links count once. Cloud placeholder files (macOS "dataless", Windows OneDrive recall-on-access) are skipped.

### Commands

| Command | What it does | Changes files? |
|---|---|---|
| `scan` | Walk, identify model files by content, and report totals, duplicates (reclaimable counts only bytes that are not already shared; each member shows the method `dedup` would use or why it is skipped), the capability of each volume holding models (this briefly creates and removes a tiny probe file per volume), partial downloads and orphans. Objects of the store are labelled `modelstore`. Statuses: `exact-duplicate`, `shared`, `partial-download`, `orphan`, and `same-model-different-bytes` (a name-based heuristic, not proof). | No |
| `dedup [--apply] [--method auto\|clone\|hardlink] [--allow-hardlink] [--trust-cache]` | Replace exact duplicates with clones or, where allowed, hard links. Without `--apply` it prints the plan: keeper, files to replace, method, reclaimable bytes and every skip reason. `--method` picks the method (default `auto`, see [Hard links](#hard-links-policy-and-risks)). `--allow-hardlink` is kept as an alias that widens `auto` to files that are not content-addressed. `--trust-cache` skips the pre-swap re-hash. | With `--apply` |
| `undo (--last \| --run ID) [--apply]` | Turn files replaced by a run back into independent byte copies (a hard link is broken by writing a copy, and the original mode is restored). `--run` takes a run id or a unique prefix. Checks free space first and refuses if there is not enough. | With `--apply` |
| `journal list` / `journal show ID` | Inspect past runs. Read-only. | No |
| `clean --partial [--apply] [--min-age-secs N]` | List partial downloads with their allocated size; `--apply` moves them to the OS Trash. Entries modified within `--min-age-secs` (default 3600) are skipped because a download may still be running. | With `--apply` |
| `store import [PATH...] [--apply] [--trust-cache]` | Clone model files into the store and replace the originals with clones of the stored objects. Needs a volume that can clone: on ext4 or NTFS use `pull` (it downloads straight into the store) and `link`, or plain `dedup`. With no `PATH`, imports every model file the scanner finds. | With `--apply` |
| `store ls` | List objects with size, format, quantization, name (where it came from: `<org>/<repo>/<file>` for pulls, the original name for imports), the model name inside the file's header, and refs, plus stored versus as-independent-copies totals. | No |
| `store verify` | Re-hash every object and check every ref still holds the same bytes. Exits 1 on problems. | No |
| `store gc [--apply]` | Find objects with no live refs. `--apply` moves them to the Trash and prunes dead refs. | With `--apply` |
| `link QUERY --to TARGET [--publisher P] [--repo R] [--name N] [--method auto\|clone\|hardlink] [--allow-hardlink] [--apply]` | Clone (or hard-link) a stored model into another app. `QUERY` is a hash prefix (4 or more hex characters) or a model name. `TARGET` is `lmstudio`, `ollama` or `path:<dir>`. | With `--apply` |
| `pull hf:<org>/<repo>[/<file>] [--revision R] [--include GLOB]... [--yes] [--endpoint URL]` | List, and with `--yes` download, files from Hugging Face into the store. Default revision `main`. | With `--yes` |
| `analyze [--pairs A B]... [--chunk-min] [--chunk-avg] [--chunk-max] [--top N]` | Measure chunk-level and tensor-level sharing. Read-only apart from its caches. | No |

Details worth knowing:

- **Keeper rule.** For each duplicate group the keeper is, in order: an object of the modelstore store in use (always preferred, and never a replacement target, so app copies are cloned from it even though store objects are read-only); otherwise a read-only or not-yours file (dedup could never replace it, so it is kept rather than skipped); otherwise a file owned by a content-addressed app store (an Ollama blob or a Hugging Face blob); otherwise the oldest by modification time; otherwise the lexicographically smallest path. The keeper is never modified.
- **`dedup` skips, and says why,** targets that are on another filesystem than the keeper, cloud placeholders, Hugging Face `.incomplete` files, not owned or writable by you, Core ML directories, under `--min-size`, changed since the scan, hard-linked elsewhere (replacing one name would free nothing), already deduplicated by an earlier run, already a clone of the keeper (`already shared (clone)`), or on a volume where the policy allows no method (`filesystem cannot clone; hard link needs --allow-hardlink`, or `this volume can neither clone nor hard link (exFAT)`). Members that already share one inode count as one file and reclaim nothing.
- **`undo` restores independence, not identity.** Each path gets its own bytes back; the original inode number is not restored. For a hard link it writes an independent copy (never a link), restores the target's recorded mode and mtime, and, once no hard link of that run is left on the keeper, puts the keeper's mode back too. A file modified after dedup is left alone and reported. Undo of a `link` moves the file the link created to the Trash, then removes the folders the link created (recorded in the journal) if they are empty. Folders that existed before the link, the app's models root (`~/.lmstudio/models`) and a `path:<dir>` you gave are never removed.
- **`link --to lmstudio`** writes `~/.lmstudio/models/<publisher>/<repo>/<file>.gguf`. Publisher and repo come from the object's refs, else `modelstore/<name>`; `--publisher`, `--repo` and `--name` override. GGUF only. LM Studio files are not content-addressed, so on a volume without clones this needs `--allow-hardlink` (or `--method hardlink`); the new name is then the store object's own inode, which stays read-only.
- **`link --to path:<dir>`** writes `<dir>/<file>`, for llama.cpp or anything else (a hard link here also needs `--allow-hardlink` or `--method hardlink`).
- **`link --to ollama`** never writes Ollama's own blob or manifest formats. It writes a Modelfile with `FROM <store object>`, runs `ollama create` (`ollama.exe` on Windows), then replaces the resulting blob with a clone of the store object, or, on ext4 or NTFS, with a hard link to it (Ollama blobs are content-addressed, so `auto` allows that without a flag; if neither is possible the plan says so and `ollama create` is not run). Ollama copies the file first, so you briefly need the model's size in free space. GGUF only. Undo does not remove the Ollama model; use `ollama rm`.
- **`link --to hf` is refused.** The Hugging Face cache layout is internal to `huggingface_hub`. Link to a `path:` instead and point your code at the file.
- **`pull`** checks the SHA-256 against the published value (`lfs.sha256`, else the `x-linked-etag` header), resumes partial downloads with HTTP `Range`, checks free space first, and aborts and discards on a mismatch. Files with no published checksum are stored with a warning. The token is read only from `$HF_TOKEN`, sent only to the API host (never to a redirect target on another host) and never printed. `--endpoint` or `$MODELSTORE_HF_ENDPOINT` changes the base URL.
- **`analyze`** takes the scan flags. With no `--pairs` it compares every model file pairwise (all pairs under 20 files, else within one format). `--pairs A B` compares just those two files and does not scan.

### Locations of app data

| App | Where it looks (home is `%USERPROFILE%` on Windows) |
|---|---|
| Ollama | `$OLLAMA_MODELS`, else `~/.ollama/models` |
| Hugging Face | `$HF_HUB_CACHE`, else `$HUGGINGFACE_HUB_CACHE`, else `$HF_HOME/hub`, else `$XDG_CACHE_HOME/huggingface/hub`, else `~/.cache/huggingface/hub` |
| LM Studio | `~/.lmstudio/models`, `~/.cache/lm-studio/models` |
| llama.cpp | `$LLAMA_CACHE`, `~/Library/Caches/llama.cpp`, `~/.cache/llama.cpp`, `%LOCALAPPDATA%\llama.cpp` |

On Windows without Developer Mode (or administrator rights) `huggingface_hub` cannot create symlinks, so it stores each snapshot file as a full **copy** of its blob. The Hugging Face plugin treats such a copy as an exact duplicate of its blob, not as something to skip, and does not call the blob an orphan: `dedup` keeps the blob (it ranks above a snapshot copy) and replaces the copy.

These only affect annotation. The scanner finds model files anywhere under the scan roots regardless.

## Safety model

This is the part to read before you run `--apply`.

**Defaults.** Every command that changes files is a dry run unless you pass `--apply` (`pull` needs `--yes`). A dry run prints the full plan, takes no lock and writes no journal. `scan` is read-only; the only things it writes are its hash cache and, once per volume, the tiny capability probe file that is removed again at once (which needs a writable directory on that volume).

**Read-only means read-only, for root too.** A store object is never a replacement target: that is decided by where it lives (`<store>/objects/blake3/..`, labelled by the store source) and never by permissions or uid. A file whose mode has no write bit for anyone, or that carries an immutable flag (`chattr +i`, `chflags uchg`), is treated as read-only intent: it is preferred as the keeper and skipped as a target, even when you run as root (root passes the OS write check on any file, so `dedup` does not rely on it alone). Behaviour for a normal user is unchanged.

**Nothing is hard-deleted.** Anything removed (`clean --partial`, `store gc`, and the file a `link` created when you undo it) goes to the OS Trash (the Recycle Bin on Windows), never a permanent delete. The one exception is temporary files modelstore itself created and did not finish using, which crash recovery removes. Disk space from trashed files comes back when you empty the Trash.

**Journaled, atomic replacement.** Replacing a duplicate with a clone happens per file, under a global exclusive lock (`flock` on Unix, `LockFileEx` on Windows) held for the whole run (a second mutating run fails immediately):

1. Re-stat the keeper and the target. Size, mtime and inode must match what the scan saw. Unless you passed `--trust-cache`, re-hash both now, so a stale cache cannot cause a wrong replacement. Any mismatch skips the file as "changed since scan".
2. Create the clone (or hard link) at `.<name>.modelstore-tmp-<runid>` in the target's own directory.
3. Copy the target's permissions, timestamps and (best effort) extended attributes onto a clone. (A hard link IS the keeper's inode, so nothing is copied onto it.)
4. Append a `pending` record to the journal and fsync it.
5. Re-stat once more, then atomically `rename` the temp file over the target and fsync the directory. For a hard link the shared inode is made read-only just before the rename (see below).
6. Append a `committed` record and fsync.

**The invariant: the target path always exists with identical content, at every step.** The only step that changes what the name points to is the atomic rename, and it swaps between two files holding the same bytes. This is also safe if an app has the old file memory-mapped, because the old inode lives until it is closed.

**Windows.** A directory cannot be fsynced there, so the replace is `MoveFileExW(MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH)`, which returns only after the move is flushed. If the target is open in another program (Ollama has the blob memory-mapped, say) the replace fails. That is a clean per-file failure (`in use by another program; close Ollama ... and retry`): the temp file is removed, the journal says `aborted` and the target is untouched.

**Crash recovery.** At the start of every mutating command, after taking the lock, modelstore reconciles any `pending` record that has no matching `committed` record. The leftover temp file is removed (and a keeper that was write-protected for a link that never happened gets its mode back). If the target already holds the new inode and its hash matches, the record is marked `committed`; otherwise `aborted`. A torn last journal line from a power cut is ignored and never glued to a new record.

**Same filesystem only.** Clones and hard links cannot cross filesystems and modelstore never falls back to a byte copy. A file on another filesystem than its keeper is skipped. `store import` and `link` refuse to cross onto another volume than the store and name `--store` in the message. One store serves one volume; for a second drive, make another store there (`--store /Volumes/Data/.modelstore`, or set `MODELSTORE_HOME`).

### Hard links: policy and risks

A hard link makes two paths ONE file: a write through either path changes both, and the space comes back only because there is a single copy. A clone has no such problem. So the method ladder is clone, then hard link, then skip, and a hard link is chosen by itself only when it cannot hurt.

`--method` (default `auto`):

- `auto`: clone wherever the volume can. Where it cannot, hard-link **only if every file of the pair is write-once content-addressed data**: a modelstore store object, an Ollama blob (`blobs/sha256-<digest>`), or a Hugging Face cache file (`models--*/blobs/<digest>`, and the full copies a Windows snapshot holds in `models--*/snapshots/`). Those apps verify digests and replace files instead of rewriting them in place. For anything else (LM Studio files, loose downloads) `auto` skips with `filesystem cannot clone; hard link needs --allow-hardlink`.
- `clone`: clones only; skip where the volume cannot clone.
- `hardlink`: hard links only, for any file, even where clones work. This is the explicit opt-in.
- `--allow-hardlink` still works. It is kept as an alias that widens `auto` to non-content-addressed files, rather than deprecated, because existing scripts use it and its meaning (permit hard links where clones are unavailable) is unchanged. With `--method clone` it has no effect.

Safety measures for a hard link:

- **Unix: the shared inode is made read-only** (write bits cleared) right before the swap, so an accidental in-place write fails instead of changing every path. Deleting and renaming still work, because they need only the directory's permission. The keeper's original mode is recorded in the journal next to the target's; `undo` restores both, the keeper's once no hard link of that run is left on it. A keeper that was already read-only is left as it was.
- **Windows: the read-only attribute is never set.** It blocks deleting and renaming, so `ollama rm` would fail on a hard-linked blob. A hard link on Windows therefore has no write protection, which is why `auto` limits it to content-addressed files.
- Hard links obey the same rules as clones: same volume only, re-stat and re-hash before the swap, temp file, journal, atomic rename. Names that already share an inode are one physical file and reclaim 0.
- `undo` of a hard link breaks the link by writing an independent byte copy (verified by hash) and restoring the target's mode and mtime.
- Residual risk of `--allow-hardlink` / `--method hardlink`: an app that rewrites a model in place through a hard link changes every path (on Unix the read-only inode makes that write fail first). That is why they are opt-in.

**Store objects are protected.** Objects in the store are mode `0444` and are themselves clones of the files they came from, so a write through an app's path cannot reach the object.

**Undo.** Every replacement is in the journal, and `undo` reverses it by writing a real byte copy (never a clone) to a temp file, verifying its hash, restoring metadata and renaming it over the target. It refuses if free space is below what the copies need (the dry run shows this too), and leaves any file you modified since.

**Known limits of the safety net.** These are real, and small:

- `--trust-cache` skips the pre-swap re-hash, so an edit that keeps the same size, mtime and inode would go unnoticed.
- The final re-stat compares only size, mtime and inode, so a write landing between it and the rename with an unchanged mtime is not detectable.
- The "destination does not exist" guard used by `link` and `store import`, and the final rename, are not one atomic step: a file created in that instant would be overwritten.
- `store gc` is not journaled; the Trash is its undo.
- Apps that rewrite model files in place can un-share a clone by writing to it. That is harmless for a clone, but changes both paths for a hard link (on Unix the read-only shared inode makes that write fail instead).
- Whether files are already clones comes from the filesystem, one query per file that is in a duplicate group. On Windows it is not queried (unknown, so reclaimable figures are an upper bound). On macOS/APFS it uses `getattrlist` (`ATTR_CMNEXT_PRIVATESIZE`, `ATTR_CMNEXT_CLONEID`): clones of each other, whoever made them, are skipped and count as 0 B reclaimable, and a file's reclaimable size is its private (unshared) bytes. On Linux it uses `FIEMAP` (`FIEMAP_EXTENT_SHARED`), which reports shared extents but not with whom; that path is written but has never run on real hardware. Where the filesystem cannot say (or the query fails) the figure is an upper bound and is printed as `up to X`. Pairs made by modelstore itself are also remembered through the journal.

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
| Store registry | `<store>/registry.json` (object hash to size, format, header info, source name, SHA-256 when known, and refs) |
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

- **Linux on real hardware.** The `FICLONE` clone path, the FIEMAP share probe and the hard-link path are written and compile for Linux (`x86_64-unknown-linux-musl`), but none of it has run on a real ext4, Btrfs or XFS volume.
- **Windows on real hardware.** The whole crate builds for `x86_64-pc-windows-gnu` (and its test binaries compile), but nothing has run on Windows: NTFS hard links, ReFS block cloning, `LockFileEx`, `MoveFileExW`, the Recycle Bin and the file-id based identity are untested. The Win32 calls follow the documentation; expect to find bugs there.
- **Hard links were exercised for real only on APFS** (which supports them): by the unit tests and by an end-to-end test of the binary (apply, check one inode and read-only, undo, check the modes restored).
- **`pull` against the real Hugging Face service.** It was tested only against a local fake server. The API field names it relies on (`siblings`, `rfilename`, `lfs.sha256`, the `x-linked-etag` header) come from the public API as understood, not from a live check. Gated and private repositories (`HF_TOKEN`) have not been tried.
- **`link --to ollama` against a real Ollama.** The real `ollama` binary was never run. That `ollama create` accepts `FROM` with an extension-less GGUF path, and that the resulting blob is named `blobs/sha256-<sha256 of the file>`, is assumed.
- **`clean --partial --apply`** has been tested with a mocked Trash only.
- **LM Studio and llama.cpp** were not installed on the development machine, so those plugins are tested against synthetic layouts.
- **Directory models (Core ML)** are reported but never touched by `dedup`.
- **One keeper per group.** Copies on a different filesystem than the keeper are skipped rather than given their own keeper.
- **No chunk-level or tensor-level store**, by decision (see the Phase 4 findings).
- **Reclaimed bytes are the logical size** of each replaced file; `df` shows the real gain once the old blocks are freed.
- **Hugging Face snapshot copies on Windows** are recognised by path shape and size (no symlink), and are tested with plain copies in a fake `models--x/snapshots` + `blobs` layout.
- **FUSE filesystems on Linux** (for example `ntfs-3g`) are probed like any other and treated as local; `sshfs` or `mergerfs` mounts are not recognised as network filesystems.
- Quantized GGUF variants of one model (Q4_K_M against Q8_0) share no bytes, so they are not duplicates and are not deduplicated. The `same-model-different-bytes` status is a name-based hint only.

Possible future work: more app plugins (Jan, GPT4All, ComfyUI), a Hugging Face cache link target if a stable layout contract appears, and re-running `analyze` on disks with many fine-tunes of one base model.

## Development

```sh
cargo build --release
cargo test --release
```

The tests are hermetic: temporary directories and tiny synthetic files, no real models and no network. The dedup and store suites use POSIX modes and symlinks and are Unix-only (`cfg(unix)`); the policy, path-classification, pruning, Windows path/time helpers and the capability probe run everywhere they can. Clone and hard-link support, device ids, free space and the Trash go through a small `Ops` trait so tests can fake them, `txn::CrashPoint` simulates a crash before or after the swap, `OllamaCli` and `HfClient` are mocked, and `pull` is tested against a local in-process HTTP server (happy path, `Range` resume, SHA-256 mismatch, free-space refusal, token handling).

Project layout:

```
src/main.rs        clap CLI and command dispatch
src/walker.rs      parallel walk, pruning, dataless/iCloud skip
src/sniff.rs       format detection by magic bytes
src/formats/       GGUF and safetensors header parsing
src/sources/       app plugins: ollama, huggingface, lmstudio, llamacpp, and the store itself
src/hashing.rs     BLAKE3 hashing and the hash cache
src/inventory.rs   walk + sniff + annotate + hash into one inventory
src/dedup.rs       grouping, keeper rule, per-target plan and apply
src/txn.rs         journaled atomic swap and crash recovery
src/journal.rs     operation journal (jsonl, fsynced)
src/lock.rs        global lock (flock, LockFileEx)
src/ops.rs         clone, hard link, per-volume capability probe, device id, free space, Trash behind a trait
src/method.rs      method ladder (clone, hard link, skip) and the hard-link safety policy
src/plat/          the OS layer: unix.rs (libc) and windows.rs (windows-sys)
src/share.rs       is a file already a clone (getattrlist on APFS, FIEMAP on Linux, unknown on Windows)
src/undo.rs        undo of dedup, import and link runs
src/clean.rs       partial-download cleanup
src/store/         content-addressed store: import, ls/verify/gc, link, pull, registry
src/ollama.rs      OllamaCli trait (wraps `ollama create`)
src/analyze/       chunk-level (FastCDC) and tensor-level similarity analysis
src/progress.rs    live progress on stderr
docs/              findings and design notes
```

### Building for other systems

`build.sh` (macOS and Linux) builds a release binary and copies it to `dist/modelstore-<os>-<arch>` (`.exe` on Windows), printing the path, size and `file` output. Run it with no argument for a menu, or pass the choice:

```sh
./build.sh                  # menu: this machine (default), macOS arm64/Intel, Linux x86_64/ARM64 (static musl), Windows x86_64, all
./build.sh native           # or: macos-arm64 | macos-x86_64 | linux-x86_64 | linux-arm64 | windows-x86_64 | all
./build.sh --help
```

Without a terminal on stdin and without an argument it builds native and never reads piped input. An unknown argument exits with status 2.

Prerequisites: Rust via rustup, plus the target's std (`rustup target add <triple>`); for any cross build, [zig](https://ziglang.org) and `cargo install --locked cargo-zigbuild` (zig is the C cross-compiler that the `ring` crate needs). The script checks these, prints the exact install command for what is missing and asks before installing (default no; it never installs without a terminal). If rustup is present it uses rustup's toolchain even when Homebrew's `cargo` comes first on `PATH`. macOS binaries can only be built on macOS (Apple SDK). It honours `CARGO_TARGET_DIR`; `dist/` is git-ignored.

On a Windows host use `build.ps1` (`.\build.ps1 [native|windows-x86_64|linux-x86_64|linux-arm64|all]`): native builds `x86_64-pc-windows-msvc` and needs the MSVC Build Tools; Linux targets use zigbuild. It has not been tested.

## License

MIT licensed. See [`LICENSE`](LICENSE).
