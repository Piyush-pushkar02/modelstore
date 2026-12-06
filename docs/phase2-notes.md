# Phase 2 notes: real outputs (2026-12-06)

Build: `cargo build --release` with no warnings; `cargo test`: 38 passed, 0 failed.

## Real $HOME, dry runs only

`modelstore dedup` (walk took 65 s; nothing changed, no journal or lock written):

```
modelstore dedup: DRY RUN (nothing was changed; pass --apply to perform it)

No exact-duplicate groups found (files under 47.68 MiB are not examined).

Summary: 0 group(s); would replace 0 file(s) (-); skipped 0; failed 0; reclaimable 0 B
Run id: (none: dry run)
```

`modelstore clean --partial` (no walk; the plugins find partials directly). Paths shortened here;
the repo is `~/.cache/huggingface/hub/models--mlx-community--Qwen3-32B-4bit`:

```
TRASH  hf:mlx-community/Qwen3-32B-4bit  incomplete file  blobs/2f8fbcca...97912867.incomplete  448.50 MiB  (1.00 GiB apparent)
TRASH  hf:mlx-community/Qwen3-32B-4bit  incomplete file  blobs/4412f7fa...fa6f0de.incomplete     1.05 MiB  (1.00 GiB apparent)
TRASH  hf:mlx-community/Qwen3-32B-4bit  incomplete file  blobs/5cdadd1a...3386eb619.incomplete 384.69 MiB  (1.00 GiB apparent)
TRASH  hf:mlx-community/Qwen3-32B-4bit  incomplete file  blobs/c37d8ac8...5765aee1.incomplete  640.42 MiB  (1.00 GiB apparent)
TRASH  hf:mlx-community/Qwen3-32B-4bit  snapshot dir     snapshots/bcaaf7f5...f66639               0 B

Summary: reclaimable: 1.44 GiB allocated on disk
```

## Live demo on files created for the demo

Two normal byte copies (`cat src > dst`) of the 52.76 MiB moirai `model.safetensors`, in
`demo/a/model-one.safetensors` and `demo/b/model-two.safetensors`.

```
$ modelstore dedup --root-only --path demo          # dry run
KEEP    demo/a/model-one.safetensors   (oldest mtime)
REPLACE demo/b/model-two.safetensors   clone   52.76 MiB
Summary: 1 group(s); would replace 1 file(s) (clone 1); skipped 0; failed 0; reclaimable 52.76 MiB

$ modelstore dedup --root-only --path demo --apply
REPLACED demo/b/model-two.safetensors  clone
Summary: ... replaced 1 file(s) (clone 1); ... reclaimed 52.76 MiB
Run id: 20261206T120229-63093-0000
```

`df -k` (Data volume, free 1K-blocks): before apply 5,210,804; after apply 5,257,676
(+46,872 KiB, about 45.8 MiB; the volume is 99% full and other processes move it by a few MiB
either way, so treat the figure as approximate against the 52.76 MiB expected).

```
$ modelstore journal list
20261206T120229-63093-0000  dedup  2026-12-06T12:02:29.345Z  committed 1  aborted 0  pending 0  52.76 MiB  undone 0

$ modelstore dedup --root-only --path demo           # run again
SKIP demo/b/model-two.safetensors: already deduplicated (shares storage with the keeper; run 20261206T120229-63093-0000)

$ modelstore undo --last                             # dry run: "extra disk needed 52.76 MiB (free 5.00 GiB)"
$ modelstore undo --last --apply
RESTORED demo/b/model-two.safetensors     (undo run 20261206T120238-63416-0000)
```

`df` free before undo 5,244,580 KiB, after 5,187,504 KiB (-57,076 KiB, about 55.7 MiB), i.e. the
clone was un-shared and the bytes are real again. After undo: inodes differ (801959019 vs
801961482), `cmp` reports identical content, a second `undo --last` says nothing is left to undo.
The demo dir was deleted afterwards, and so were the two demo journal files.

## Behaviour worth knowing

- APFS clones are tracked only through the journal: the second `dedup` run recognises the pair
  as already shared instead of re-cloning (and does not swap keeper and target).
- `clean --partial` needs no filesystem walk, so it takes under a second.
- Not exercised for real: `clean --partial --apply` (trash is mocked in tests), the Linux
  `FICLONE` path, hard-link mode on a real second filesystem.
