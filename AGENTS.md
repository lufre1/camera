# AGENTS.md — operating notes for coding agents in this repo

Raspberry Pi 5 tank camera: Flask MJPEG stream (`optimized_stream.py`, systemd
`python_camera_stream.service`, runs as root), YOLO object detection with a
fine-tuned shrimp model, and an in-domain dataset/retrain loop via Kaggle.
The shrimp detector pipeline: `shrimp_tiled.py` (tiled inference + motion
gate + static-FP registry), dataset labeling via the dashboard at `/label`,
packaging via `pack_dataset.py`, fine-tuning via the Kaggle kernel
`lufre1/shrimp-yolo-finetune-v2` (source: `notebooks/shrimp/push_v2/`).

## Per-model tiling config + random-crop training sampler (2026-10-02)

Each shrimp model must be tiled at the layout/resolution it was TRAINED at,
or train/infer mismatch silently degrades detection (this is how the legacy
model got swept to 416 while trained at 512, and how the 8x1 model produced
confident left/right FPs when run at 8x2).

- `shrimp_tiled.MODEL_CONFIGS` maps model filename -> (TILE_COLS, TILE_ROWS,
  IMGSZ): `shrimp_red_n.pt` = 6x2 @ 512 (legacy), `shrimp_red_416.pt` =
  8x2 @ 416 (current). Models are named by their per-crop network resolution
  (416px), not the grid. `shrimp_tiled.set_config(model_name)` applies a
  profile to the module globals; unknown models fall back to the default
  (`shrimp_red_416.pt`) with a warning.
- **Training data is NOT a fixed grid.** `pack_dataset.py` samples random
  crops at the live tiler's tile scale (8x2 @416 -> 320x504 native, resized
  to 416): 90% of crops are anchored on a shrimp (positive), 10% are empty
  background (negative). `CROPS_PER_FRAME=8`, `POSITIVE_P=0.90`. Inference
  keeps the full-coverage 8x2 grid at the same crop scale so train/infer
  match. `mine_hard_negatives.py` uses the same `_sample_crops` sampler.
- `optimized_stream.py` calls `set_config()` on model switch / lazy load;
  `SHRIMP_MODELS` is derived from `MODEL_CONFIGS` keys.
- Keep every tool honest about the profile: `eval_against_labels.py
  --model-config`, `pack_dataset.py --model` (packs random crops at that
  model's layout; output folder `shrimp_in_domain_<stem>`, Kaggle slug
  `shrimp-in-domain-<stem-with-hyphens>`), `auto_deploy.py --model-out`
  (deploy new best.pt to a named file instead of overwriting the legacy).
- When adding a model: add its `MODEL_CONFIGS` entry, pack a dataset at its
  layout, train at that imgsz, deploy under its filename.

## Inference backend: CPU-only (confirmed 2026-10-01)

The shrimp YOLO runs on the **CPU** — there is no accelerator in use. Verified:
`torch 2.7.0+cpu`, `torch.cuda.is_available() == False`, no Hailo/ONNX/NCNN/
OpenVINO/TFLite packages, and **no `/dev/hailo*` device node** on this Pi 5
(`/dev/dri/renderD128` is the V3D GPU, graphics only). Models load plainly as
`YOLO("...pt")` (`optimized_stream.py`) with no device/export.

- **Do NOT batch tiles into one `model()` call.** Benchmark on the Pi 5 CPU:
  batching all 8 tiles is ~1.2x SLOWER (1464ms vs 1219ms/pass) than per-tile
  calls, so `detect_tiled()` keeps per-tile inference. (Batching helps on a GPU
  with vectorized batch, not this CPU backend.)
- NPU (Hailo-8L) bring-up would need the separate M.2 HAT + HailoRT + a HEF
  blob compiled on an x86 host — out of scope for code-only changes.

## Incremental box publishing (2026-10-01)

`detect_tiled(model, img, on_tile=cb)` and `update(..., on_tile=cb)` accept an
optional callback invoked after each tile with the filtered partial dets. The
live worker (`optimized_stream.py:_shrimp_worker`) uses it to publish boxes as
soon as the tiles that see a shrimp finish, instead of waiting for the whole
8-tile pass; the authoritative gated+tracked result replaces them at pass end.
`on_tile` is optional — all other callers (eval/sweep/auto_annotate) are
unaffected.

## Hard-negative mining (2026-09-29)

Static-tank FPs (eval `--bucket` showed them at cols 4-5, x~1600) are fought
by mining the model's own false positives as empty-label training crops.

- `mine_hard_negatives.py --model <detector> --tile-config <target profile>`:
  samples random crops from every labeled frame (same `_sample_crops` sampler
  as pack_dataset), flags detections with best GT IoU < 0.5 as FPs, dedups by
  location (IoU >= 0.5), caps at 50 locations, writes
  `shrimp_mined_neg/<model-stem>/train/{images,labels}/` + `mined_report.json`.
- `pack_dataset.py --mine-negatives <detector>` runs the miner (sampling at
  `--model`'s profile) and merges the mined crops into the TRAIN split only.
- **TRAP**: mined negatives must never reach val/eval — leakage inflates
  metrics. `build()` only merges into train; don't "fix" that.
- Re-mine after each retrain (the new model's FPs are different); one pass
  per retrain is the agreed loop.

## Kaggle quirks (learned 2026-09-25; each of these cost a failed kernel run)

- **Dataset mount path**: CLI-attached dataset sources (`dataset_sources` in
  `kernel-metadata.json`, plain `"owner/slug"` strings) mount at
  `/kaggle/input/datasets/<owner>/<slug>/...` — NOT `/kaggle/input/<slug>/`.
  A kernel script that checks the short path finds nothing (kernel v3 died
  exactly here). The shrimp v2 training script works around this by
  downloading its private datasets at runtime with the kernel's own kaggle
  credentials (works because `enable_internet: true`).
- **`kaggle datasets create`** requires the metadata file to be named
  `dataset-metadata.json` (hyphen, not underscore), `licenses` as a LIST
  (`[{"name": "CC0-1.0"}]`, exactly one), and `--dir-mode zip` to include
  subfolders — the default `skip` mode uploads only top-level files, and the
  CLI still exits 0 with an empty dataset. Always check the command output
  for "Dataset creation error" (exit code alone is not reliable).
- **Updating an existing dataset**: `kaggle datasets version -p <folder>
  -r zip -m "<notes>"` — there is no `create` subcommand under `version`.
- **`kaggle kernels push` auto-runs** the pushed version. Status:
  `kaggle kernels status owner/kernel`; logs: `kaggle kernels logs`
  (plural — singular `log` is an invalid command). Always pull a failed
  run's log before changing anything; the last three failures were three
  different root causes (missing key, dataset mount path, wiped fallback).

## Secrets

- `ROBOFLOW_API_KEY` lives in two git-ignored places only: `.env` (chmod 600,
  documented for agents) and as a code fallback in
  `notebooks/shrimp/push_v2/train_shrimp_v2.py` (private kernel). The repo
  copy `notebooks/shrimp/train_shrimp_v2.py` intentionally contains NO key.
- **TRAP**: do not `cp notebooks/shrimp/train_shrimp_v2.py
  notebooks/shrimp/push_v2/train_shrimp_v2.py` — it wipes the key fallback
  and the next kernel run fails on the missing key (this exact bug killed
  kernel v4). After any sync of the training script, re-apply the fallback in
  the push copy.
- Kaggle notebook Secrets (kernel page → Settings → Secrets) are the cleaner
  path; the CLI cannot set them.

## Git hygiene

- Never commit: `.env`, `notebooks/shrimp/push*/` (contains the key), model
  weights (`*.pt`; `yolo11*.pt` are already tracked from an old commit — do
  not add new ones), `kaggle_output/` (contains `best.pt` + a full Roboflow
  dataset copy), captured frames (`live_frame_*.jpg`, `validation_*.jpg`,
  `shrimp_dataset/raw|eval/images`), `fetch.log`, `shrimp_in_domain*/`,
  `shrimp_mined_neg/`, `shrimp_weights_v1/`.
- Dataset label files (`shrimp_dataset/labels/`, `shrimp_dataset/eval/labels/`)
  are tiny text files and the only hand-made, non-regenerable dataset state —
  commit those if the dataset is versioned here at all.
