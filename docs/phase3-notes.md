# Phase 3 notes: shared content-addressed store

Implementation notes and the real output of the demo. See README "Phase 3" for the design.

## What was built

- `src/store/` (`mod.rs` layout and helpers, `registry.rs` atomic registry, `import.rs`, `cmds.rs`
  for ls/verify/gc, `link.rs`, `pull.rs`, `tests.rs`) and `src/ollama.rs` (`OllamaCli` trait).
- Reused from Phase 2 and unchanged in behaviour: `Ops` (clone, device id, free space, Trash),
  `txn::swap`, `journal`, `lock`, `dedup::apply_one` / `plan_target` (now `pub(crate)`), `undo`.
- Journal kinds `import` (a store object was created) and `link` (a clone of an object was placed in
  an app) were added. An import's replacement of the app path is an ordinary `dedup` record whose
  keeper is the store object, so the existing `undo` handles it. `undo` learned `link` records: it
  moves the created file to the Trash if it is still the inode and bytes we created.
- `undo::apply` now takes the `Ops` (it needs the Trash).

## Design decisions

- **Directed keeper.** `dedup`'s keeper rule would pick an Ollama blob over the store object. For
  `import` and `link --to ollama` the store object is pinned as the keeper and `apply_one` is called
  directly, so the app's file always becomes the clone.
- **Refs and liveness.** A ref is live when its path exists and hashes to the object. Pulled objects
  carry a store-owned ref (path = the object itself), which is live while the object exists, so `gc`
  never collects what you pulled.
- **Undo of a link leaves the ref behind** (dangling) until `store gc --apply` prunes it.
- **Cross-device.** The store's device is looked up through `Ops::device_id` (nearest existing
  ancestor, so a dry run needs no store dir), compared with each file's. Mismatch: refuse, never copy.
- **Pull redirects are followed by hand** (`ureq` with `redirects(0)`), so the token goes only to the
  original host and `Range` is repeated on every hop; `x-linked-etag` is read from the first hop.

## Uncertain or untested

- Hugging Face API field names are from memory of the public API and were only exercised against the
  local fake server: `GET /api/models/<repo>/revision/<rev>?blobs=true` returning `siblings[]` with
  `rfilename`, `size`, `lfs.sha256`, `lfs.size`; resolve redirect with `x-linked-etag` (quoted SHA-256).
  Gated or private repos (HF_TOKEN) were not tried.
- The real `ollama` binary was never run. That `ollama create` accepts `FROM <extensionless gguf path>`,
  and that the blob is named `blobs/sha256-<sha256 of the file>`, is assumed from Ollama's behaviour.
- Linux FICLONE and multi-volume setups are untested (no second volume here).
- The `link` destination-exists guard and the rename are not one atomic step.

## Demo (real output, run under the scratchpad with `HOME` and `--store` inside the demo dir)

Two fake app dirs each held a real byte copy of the HF cache's moirai-1.0-R-small
`model.safetensors` (55,320,200 bytes, 52.76 MiB). Paths shortened to `DEMO/`.

```
$ modelstore --store DEMO/store store import --min-size 1MB DEMO/appA/model.safetensors DEMO/appB/moirai-copy.safetensors
modelstore store import: DRY RUN (nothing was changed; pass --apply to perform it)
 IMPORT (new object)       DEMO/appA/model.safetensors        unknown  52.76 MiB  7176eab746d4
 IMPORT (existing object)  DEMO/appB/moirai-copy.safetensors  unknown  52.76 MiB  7176eab746d4
Summary: would import 2 file(s) into 1 new object(s); skipped 0; failed 0; reclaimable 52.76 MiB

$ ... store import ... --apply
Summary: imported 2 file(s) into 1 new object(s); skipped 0; failed 0; reclaimed 52.76 MiB
Run id: 20261206T124329-34713-0000

$ modelstore --store DEMO/store store ls
 7176eab746d4  52.76 MiB  safetensors  F32  model.safetensors  unknown: DEMO/appA/model.safetensors
                                                               unknown: DEMO/appB/moirai-copy.safetensors
Totals: 1 object(s), 2 ref(s); stored 52.76 MiB; the same paths as independent copies would take 105.51 MiB (sharing saves about 52.76 MiB).

$ modelstore --store DEMO/store store verify
modelstore store verify (read-only): 1 object(s) re-hashed, 2 ref(s) checked.
OK: no problems found.
```

`cmp appA/model.safetensors appB/moirai-copy.safetensors` reported the files identical, and the
object is `-r--r--r--`.

```
$ modelstore --store DEMO/store link 7176 --to path:DEMO/llamacpp --apply
Clone to: DEMO/llamacpp/model.safetensors
Result: linked. Run id: 20261206T124334-34907-0000

$ modelstore --store DEMO/store link 7176 --to hf
Error: Hugging Face cache is not a link target: its layout (blobs/ + snapshots/ symlinks) is internal to huggingface_hub. ...

$ modelstore undo --last --apply        # the link run
 TRASHED  DEMO/llamacpp/model.safetensors   52.76 MiB
$ modelstore undo --last --apply        # the import run
 RESTORED DEMO/appB/moirai-copy.safetensors 52.76 MiB
 RESTORED DEMO/appA/model.safetensors       52.76 MiB
Summary: restored 2 file(s) ...; extra disk needed 105.51 MiB (free 3.60 GiB).
```

After the undo, `store verify` reported one `dangling-ref` (the trashed link) and `store gc` (dry run)
offered to prune it; the object itself stays until gc'd (it is still referenced by the two app paths).

### df (available KiB on `/`, APFS)

| Moment | Available KiB |
|---|---|
| two real copies, before import | 3,809,756 |
| after import (expected +54,023 for one shared copy) | 3,896,116 (+86,360) |
| before link | 3,917,080 |
| after link (a clone: expected about 0) | 3,916,268 (-812) |
| after undo of link and import (expected -108,046: two copies back, plus the object) | 3,663,524 (-252,744) |

The link cost under 1 MiB, as a clone should. The import and undo figures are noisy: other processes
were using the same volume, so only the direction and the link result are reliable; the byte math
(105.51 MiB as copies versus 52.76 MiB shared) comes from the sizes above.

The one trashed link (a clone, so no extra space) sits in the real `~/.Trash` as `model.safetensors`.
The demo directory was deleted afterwards.
