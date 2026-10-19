# Snail Dataset — Summary & Update Guide

The snail dataset is a **1-class (class 0 = snail)** bootstrap dataset used to
train a dedicated snail-only annotator (`snail_annotator_416.pt`). It exists
because the main 2-class live model (`shrimp_snail_416.pt`) never learned the
snail class (snails were ~2.4% of training instances, val had zero snails).

This is a **separate dataset** from the main 2-class `shrimp-in-domain` dataset
used for the live model. It feeds the **offline annotator only** — it is never
used to train the live stream model.

---

## Current status (as of 2026-10-19)

| Item | Value |
|---|---|
| Kaggle dataset | `lufre1/shrimp-snail-bootstrap-416` |
| Latest version | **v3** (pushed 2026-10-18 15:14) |
| Kernel | `lufre1/shrimp-snail-bootstrap` (latest run **v4**, COMPLETE 2026-10-19) |
| Deployed annotator | `snail_annotator_416.pt` = **v3** (val mAP50 **0.422**; v2 was 0.38) |
| v2 kept as | `snail_annotator_416_v2.pt` |
| Label source | `shrimp_dataset/labels/*.txt` (root-owned) |
| Refined frames | **45** (`shrimp_dataset/snail_refined.txt`) |
| Snail rows in labels | **4169** across **509** frames (v3 seed @0.30) |
| Shrimp rows in labels | 1317 (intact) |
| Eval split | `shrimp_dataset/eval/` — 41 frames, **never auto-annotated** |

### Dataset v3 composition (packed 2026-10-18)
- train: **568 positive / 558 negative**
- val: **88 positive / 98 negative** (val days 10-12/16/18, 4 frames)
- v2 was 396/76.

### Annotator versions
| Version | Val mAP50 | Notes |
|---|---|---|
| v2 | 0.38 | previous annotator |
| **v3** | **0.422** | current; trained on user-refined labels only (dataset v3) |

---

## What the dataset is for

The bootstrap loop:
1. **Pack** a 1-class snail dataset from hand-labeled snail boxes.
2. **Train** a fresh `yolo11n.pt` on it (Kaggle kernel).
3. **Deploy** `best.pt` as `snail_annotator_416.pt`.
4. **Auto-annotate** all unrefined frames with the annotator (`annotate_snails.py`).
5. **User refines** the boxes in the `/label` page.
6. Repeat — each round trains on the refined labels only.

The annotator is **not** deployed to the live stream.

---

## Key files

| File | Role |
|---|---|
| `pack_snail_bootstrap.py` | Builds the dataset folder `shrimp_snail_bootstrap_416/` and pushes to Kaggle |
| `notebooks/shrimp/push_snail/train_snail_bootstrap.py` | Kernel training script (git-ignored) |
| `notebooks/shrimp/push_snail/kernel-metadata.json` | Kernel metadata (dataset_sources = the snail dataset) |
| `annotate_snails.py` | Auto-annotate snail boxes into label files (run with `sudo`) |
| `shrimp_dataset/snail_refined.txt` | Refined frame stems (git-ignored; regenerate each round) |
| `snail_annotator_416.pt` | Current annotator (v3) |
| `snail_annotator_416_v2.pt` | Previous annotator (v2) |
| `shrimp_dataset/labels_bak_snail_seed/` | Pre-auto label backup (basis of refined classification) |
| `shrimp_dataset/labels_bak_pre_v3/` | Pre-v3-reseed label backup |

---

## How to update (full round)

### 0. Prereqs
- Python: `/home/pi/cam/bin/python`; Kaggle CLI: `/home/pi/cam/bin/kaggle`.
- Label files are **root-owned** (the `/label` page runs as root) — any script
  that writes labels must run with `sudo`.

### 1. Regenerate the refined list (ALWAYS first)
The list goes stale while the user refines in `/label`. A frame is
**USER-REFINED** if ANY of:
1. it has ≥1 class-1 row in `shrimp_dataset/labels_bak_snail_seed/`, OR
2. it appears in `git diff --name-only -- shrimp_dataset/labels/`, OR
3. it has no backup file (created after the backup).

Regenerate `shrimp_dataset/snail_refined.txt` from this classification before
every pack/annotation run.

### 2. Pack the dataset
```
/home/pi/cam/bin/python pack_snail_bootstrap.py \
    --refined-list shrimp_dataset/snail_refined.txt --push
```
- Only listed frames produce positive crops; snail-labeled frames NOT listed
  (auto-only) are excluded from positives **and** the background pool.
- No-snail frames → background pool.
- Output: `shrimp_snail_bootstrap_416/`, Kaggle slug
  `shrimp-snail-bootstrap-416`.
- Val must contain both classes (asserted).

### 3. Train on Kaggle
```
/home/pi/cam/bin/kaggle kernels push -p notebooks/shrimp/push_snail
/home/pi/cam/bin/kaggle kernels status lufre1/shrimp-snail-bootstrap
```
- Poll until COMPLETE (T4 queue can take hours). On ERROR, pull
  `kaggle kernels logs` (PLURAL) before changing anything.
- No kernel code changes needed for a normal round (fresh yolo11n, nc=1,
  imgsz=416, 100 ep, patience 30).

### 4. Download & deploy
```
/home/pi/cam/bin/kaggle kernels output lufre1/shrimp-snail-bootstrap \
    -p kaggle_output/snail_vN
cp snail_annotator_416.pt snail_annotator_416_vN.pt   # keep the old one
mv kaggle_output/snail_vN/best.pt snail_annotator_416.pt
```

### 5. Verify offline (read-only, no label writes)
Run the new weights on the refined frames (detections vs user boxes → recall)
and a few auto-only frames (noise count). Compare vs the previous version.

### 6. Re-seed the unrefined frames
```
sudo /home/pi/cam/bin/python annotate_snails.py --min-conf 0.30 \
    --skip-list shrimp_dataset/snail_refined.txt \
    --backup-dir shrimp_dataset/labels_bak_pre_vN --replace
```
- `--skip-list` = refined frames (never touched).
- `--backup-dir` = backup before writing (must not exist yet).
- `--replace` = rewrite each target frame as shrimp rows + new snail rows
  (drops old auto snail rows).

### 7. Verify the re-seed
- Refined + eval label files byte-identical to before the run.
- Eval split (`shrimp_dataset/eval/`) untouched.
- Shrimp rows preserved (see bug note below).
- Report per-frame box counts.

### 8. Next round
User refines the fresh seed in `/label`, then repeat from step 1.

---

## Gotchas

- **`open(path, "w")` truncates before a subsequent read of the same path.**
  The v3 re-seed wiped 1197 shrimp rows because of this; fixed in
  `annotate_snails.py` (read shrimp rows into a list before truncating).
  Any label-rewriting code must read before truncate. Recovery was possible
  only because of `--backup-dir`.
- **The refined list goes stale while the user refines in /label.** Always
  regenerate `snail_refined.txt` immediately before the pack/annotation run.
- **Mined negatives go into TRAIN only** — never val/eval (leakage).
- `kaggle datasets metadata <id>` OVERWRITES `dataset-metadata.json` in the CWD
  (a tracked file holding the `shrimp-in-domain` metadata). Don't run it in the
  repo root, or `git checkout -- dataset-metadata.json` afterwards.
- Kaggle quirks: attached datasets mount at
  `/kaggle/input/datasets/<owner>/<slug>/` (kernel searches recursively and
  falls back to downloading with its own creds); `kaggle datasets version
  -p <folder> -r zip -m "<notes>"`; `kernels logs` is PLURAL; CLI exits 0 on
  dataset errors — check output for "Dataset creation error".

---

## Git hygiene

Never commit: `.env`, `notebooks/shrimp/push*/` (contains key fallback),
`*.pt` weights, `kaggle_output/`, `shrimp_snail_bootstrap_416/`,
`shrimp_dataset/` (incl. `snail_refined.txt`). The only hand-made
non-regenerable state is the label txt files — force-add those if versioning
the dataset here.
