# AGENTS.md — operating notes for coding agents in this repo

Raspberry Pi 5 tank camera: Flask MJPEG stream (`optimized_stream.py`, systemd
`python_camera_stream.service`, runs as root), YOLO object detection with a
fine-tuned shrimp model, and an in-domain dataset/retrain loop via Kaggle.
The shrimp detector pipeline: `shrimp_tiled.py` (tiled inference + motion
gate + static-FP registry), dataset labeling via the dashboard at `/label`,
packaging via `pack_dataset.py`, fine-tuning via the Kaggle kernel
`lufre1/shrimp-yolo-finetune-v2` (source: `notebooks/shrimp/push_v2/`).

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
  `shrimp_dataset/raw|eval/images`), `fetch.log`, `shrimp_in_domain/`,
  `shrimp_weights_v1/`.
- Dataset label files (`shrimp_dataset/labels/`, `shrimp_dataset/eval/labels/`)
  are tiny text files and the only hand-made, non-regenerable dataset state —
  commit those if the dataset is versioned here at all.
