# handoff.md — session checkpoint (snail annotator v3 deployed + re-seed done)

> Self-contained state so a fresh context can resume. Last updated: 2026-10-19 ~11:15.
> This session: **kernel v4 completed, v3 annotator deployed, and the re-seed of
> all unrefined frames ran with v3. A data-loss bug in `annotate_snails.py`
> (shrimp rows wiped) was found, fixed, and fully recovered. Next round = user
> refines the fresh v3 seed in /label.**

## Task (what the user asked)

> "read the handoff.md and make a plan to retrain the snail model and refine
> the snail annotations. extend the snail dataset with the image annotations i
> refined (look at the freshly generated ones). dont use the ones for training
> where only the preliminary model annotated (annotations are too sparse to
> train on). let the new model annotate on all the images i havent refined yet"

Confirmed decisions (previous session, still in force):
- Seed conf: **0.30**.
- Old v2 auto boxes on auto-only frames: **replace**.
- Scope: **annotator only** this round. The main 2-class live model
  (`shrimp_snail_416.pt`) gets retrained in a LATER round, after more
  refinement.

## What was done this session

1. **Kernel `lufre1/shrimp-snail-bootstrap` v4 COMPLETE.** Downloaded output to
   `kaggle_output/snail_v3/`. Final val: **P 0.565, R 0.464, mAP50 0.422**
   (v2 was 0.38). 48 epochs, early-stopped.
2. **Deployed v3**: old weights saved as `snail_annotator_416_v2.pt`,
   `best.pt` → `snail_annotator_416.pt` (repo root).
3. **Verified v3 offline** (read-only, 75 frames: 45 refined + 20 auto-only +
   10 no-snail, script was /tmp/opencode/verify_snail_v3.py):
   - Refined-frame recall @0.30 vs user boxes: **v3 0.390 (343/880) vs
     v2 0.405 (356/880)** — comparable.
   - v3 more selective at high conf: **36 boxes @≥0.70 vs v2's 77** (75 frames).
   - Total boxes @0.30 comparable (v3 664 / v2 684).
4. **Regenerated `shrimp_dataset/snail_refined.txt`** — **45 stems** (was 40 at
   pack time; user kept refining). Classification unchanged (see below).
5. **Re-seed ran** (sudo, ~25 min):
   ```
   sudo /home/pi/cam/bin/python annotate_snails.py --min-conf 0.30 \
       --skip-list shrimp_dataset/snail_refined.txt \
       --backup-dir shrimp_dataset/labels_bak_pre_v3 --replace
   ```
   Result: **480 frames rewritten, 465 with new snail boxes, 3365 v3 boxes
   added, 1053 old v2 rows dropped.** Backup: `shrimp_dataset/labels_bak_pre_v3/`.
6. **BUG FOUND + FIXED + RECOVERED**: `annotate_snails.py` replace-mode did
   `open(lp, "w")` (truncates) and THEN re-read the same file to preserve
   class-0 rows → **all 1197 shrimp rows in the 480 rewritten frames were
   wiped**. Fix: read the shrimp rows into a list BEFORE opening for write
   (annotate_snails.py, replace branch). Recovery: for each target frame,
   final file = class-0 rows from `labels_bak_pre_v3` + class-1 rows from the
   (bug-wiped) current file. Verified after recovery:
   - shrimp rows 1316 → 1316 (delta 0)
   - snail rows 1664 → 3976 (= 1664 − 1053 + 3365)
   - 509 frames with snail rows, 0 malformed rows
   - 45 refined + 41 eval label files byte-identical (md5) to pre-run
   - 9 target frames had no backup file: 8 were created by the re-seed itself
     (no pre-reseed label file → nothing lost), 1 (`capture_2026-10-18_22-29-29`)
     has no label file at all.
7. Stream `active`, HTTP 200.

## Frame classification (reproducible; unchanged)

A frame is USER-REFINED if ANY of:
1. it has >=1 class-1 row in `shrimp_dataset/labels_bak_snail_seed/`
   (the pre-auto backup), OR
2. it appears in `git diff --name-only -- shrimp_dataset/labels/`
   (user edits after the 14:40 commit 626d462), OR
3. it has no backup file (created after the backup).

Every other frame with snail rows = **auto-only**. **Regenerate
`shrimp_dataset/snail_refined.txt` immediately before every annotation run** —
it goes stale while the user refines in /label.

## Next step (resume here)

The ball is in the user's court: **refine the fresh v3 seed in /label**
(465 auto-only frames now carry v3 boxes @0.30; use the "with snails" review
filter). When the user says a round of refinement is done:

1. Regenerate `shrimp_dataset/snail_refined.txt` (classification above).
2. Pack dataset v4: `pack_snail_bootstrap.py --refined-list
   shrimp_dataset/snail_refined.txt` (train on refined frames only; auto-only
   frames excluded from positives AND the background pool).
3. Push dataset version + kernel, poll, download, deploy (same flow as this
   session; keep a `snail_annotator_416_v3.pt` copy before overwriting).
4. Verify offline (refined-frame recall vs user boxes + noise count), then
   re-seed the still-unrefined frames with the new weights
   (`--backup-dir shrimp_dataset/labels_bak_pre_v4 --replace`).
5. The 2-class main-model retrain (`shrimp_snail_416.pt`) waits until the user
   has refined enough of the v3 seed.

## Gotchas

- **`open(path, "w")` truncates before a subsequent read of the same path.**
  The re-seed wiped 1197 shrimp rows because of this. Fixed in
  `annotate_snails.py`; any future label-rewriting code must read before
  truncate. (Recovery was possible only because of `--backup-dir`.)
- The refined list goes stale while the user refines in /label — regenerate
  immediately before the annotation run.
- `kaggle datasets metadata <id>` OVERWRITES `dataset-metadata.json` in the CWD
  (tracked file holding the `shrimp-in-domain` metadata). Don't run it in the
  repo root, or `git checkout -- dataset-metadata.json` afterwards.
- Label files are root-owned (the /label page runs as root) — any script that
  writes labels must run with `sudo`.
- Kaggle quirks (dataset mount path, `datasets version -p <folder> -r zip -m`,
  `kernels logs` plural, T4 queue hours, CLI exits 0 on dataset errors) — see
  AGENTS.md.

## Key files

| File | Role |
|---|---|
| `shrimp_tiled.py` | Tiled inference + `MODEL_CONFIGS` + `set_config()` + `CLASS_NAMES={0:red_shrimp,1:snail}`; live path filters to class 0. Uncommitted pre-existing change: `CONF_SHRIMP=0.5` |
| `optimized_stream.py` | Live MJPEG stream + `/label` (has "with snails" review filter) + model switch |
| `pack_snail_bootstrap.py` | Pack 1-class snail dataset; `--refined-list FILE` (only listed frames produce positives; unlisted snail frames excluded from positives AND background pool) |
| `annotate_snails.py` | Merge/replace snail detections into label files; `--skip-list`, `--backup-dir`, `--replace`; **fixed: read-before-truncate in replace mode**; run with `sudo` |
| `shrimp_dataset/snail_refined.txt` | Refined frame stems (45 as of 2026-10-19; git-ignored; regenerate each round) |
| `snail_annotator_416.pt` | 1-class snail annotator, now **v3** (val mAP50 0.422) |
| `snail_annotator_416_v2.pt` | Previous annotator (val mAP50 0.38) — kept for comparison |
| `notebooks/shrimp/push_snail/` | Snail-bootstrap kernel source (git-ignored), kernel `lufre1/shrimp-snail-bootstrap` |
| `pack_dataset.py` | Main 2-class packer (helpers reused) |
| `shrimp_dataset/labels_bak_snail_seed/` | Pre-auto label backup (418 user snail boxes) — basis of the refined classification |
| `shrimp_dataset/labels_bak_pre_v3/` | Pre-v3-reseed label backup (created by the re-seed run) |

## Current state (as of 2026-10-19 ~11:15)

- `snail_annotator_416.pt` = **v3** (val mAP50 0.422); v2 kept as
  `snail_annotator_416_v2.pt`.
- Labels: **3976 snail rows / 509 frames** (v3 seed @0.30 on 465 auto-only
  frames + 45 user-refined frames); 1316 shrimp rows intact.
- **45 refined frames** (user may have refined more since — regenerate the
  list before the next run).
- Uncommitted: `annotate_snails.py` (bug fix + new flags),
  `pack_snail_bootstrap.py`, `optimized_stream.py`, `shrimp_tiled.py`,
  `handoff.md`, 474 label files (re-seed + user refinements).
- Stream `active` and healthy (HTTP 200).

## Environment

- Python env: `/home/pi/cam/bin/python` (3.11); `kaggle` CLI at
  `/home/pi/cam/bin/kaggle`. CPU-only inference (torch 2.7.0+cpu).
- Live stream runs as root under systemd `python_camera_stream.service`.
- Working dir: `/home/pi/Desktop/camera` (git branch `main`).
