---
name: kaggle-pack-push-dataset
description: Use when new labeled tank frames must become a Kaggle training dataset — packing in-domain random crops with pack_dataset.py, mining hard negatives, and pushing or versioning the Kaggle dataset (kaggle datasets create/version).
---

# Kaggle: pack + push the in-domain dataset

Working dir `/home/pi/Desktop/camera`. Python: `/home/pi/cam/bin/python`.
Kaggle CLI: `/home/pi/cam/bin/kaggle`.

## Runbook

1. (Optional) Seed pre-labels for unlabeled frames:
   `auto_annotate.py --only-missing --min-conf 0.60`
   Then review/fix boxes in the live stream's `/label` page. Frames with no
   label file are treated as negatives.

2. Pack the dataset:
   `pack_dataset.py --model <profile-key> [--mine-negatives <detector>]`
   - `--model` is a key of `shrimp_tiled.MODEL_CONFIGS` (e.g. `shrimp_snail_4tile_v2.pt`);
     it sets the tile layout + resolution so training inputs match that model's
     inference. Default output `shrimp_in_domain_<stem>/`, Kaggle slug
     `shrimp-in-domain-<stem-with-hyphens>`.
   - Refuses to pack with fewer than 20 positive frames — keep labeling first.
   - `--mine-negatives <detector>` runs `mine_hard_negatives.py --model <detector>
     --tile-config <profile>` in-process and merges the mined crops into the
     TRAIN split only.
   - No args = dry run (builds the folder, prints next steps, pushes nothing).

3. Push to Kaggle:
   - New dataset: `kaggle datasets create -p <dir> --dir-mode zip`
   - Existing dataset: `kaggle datasets version -p <dir> -r zip -m "<notes>"`
     (there is no `create` subcommand under `version`).

## Gotchas (each cost a failed run)

- The CLI **exits 0 even on failure** — grep the command output for
  "Dataset creation error" before trusting it.
- The metadata file must be named `dataset-metadata.json` (hyphen, not
  underscore) with `licenses` as a LIST of exactly one entry
  (`[{"name": "CC0-1.0"}]`). `pack_dataset.py` writes it correctly — don't
  hand-edit it into another shape.
- `--dir-mode zip` is REQUIRED for subfolders; the default `skip` mode uploads
  only top-level files and still exits 0 with an empty dataset.
- Mined negatives must NEVER reach val/eval — leakage inflates metrics.
  `pack_dataset.py` merges them into train only; don't "fix" that.
- Re-mine after every retrain (the new model's FPs are different). One mining
  pass per retrain is the agreed loop.

## Verify

- Dry run prints `labeled frames: N (P positive, N negative)` and train/val
  crop counts; the folder contains `train/{images,labels}`, `val/{images,labels}`,
  `dataset-metadata.json`.
- After push: `kaggle datasets list` shows the slug with the new version.
