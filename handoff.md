# handoff.md — session checkpoint (Kaggle training "skills" plan)

> Self-contained state so a fresh context can resume. Last updated: 2026-10-15.
> This session was **research + planning only** — no code was written or
> modified. All `git status` changes below are from PRIOR sessions, not this one.

## Task (what the user asked)

> "make a plan to create skills for agents to train a new model on kaggle.
> updating datasets and pushing them. and downloading as well as adding the
> model to the dashboard"

Deliverable = a **PLAN** for creating opencode **skills** (instruction files an
agent loads) that cover the full shrimp-model training loop:

1. **Train a new model on Kaggle** (push kernel, wait, verify)
2. **Update + push datasets** (pack in-domain crops, mine hard negatives, push to Kaggle)
3. **Download** the trained `best.pt` from Kaggle output
4. **Add the model to the dashboard / live stream** (register tiling config, deploy weights, make it selectable)

**Status: RESEARCH DONE, PLAN NOT YET WRITTEN.** Nothing created this session.
The draft plan is sketched in "Draft plan" below; finalize it, then create the
skill files.

## What "skills" means here + where they go

- opencode skills = markdown files with YAML frontmatter (`name`, `description`)
  that an agent loads via the `skill` tool when a task matches.
- No skills exist yet in this repo or in `~/.config/opencode/skills/`.
- Decide location in the plan: **project-level** `.opencode/skills/<name>/SKILL.md`
  (ships with the repo, recommended — the workflow is repo-specific) vs
  user-level `~/.config/opencode/skills/`.
- The `customize-opencode` skill is for editing opencode's own config; creating
  these workflow skills is a normal file-creation task (no special skill needed).

## The end-to-end pipeline (verified against code this session)

```
label frames (/label page + auto_annotate.py)
   -> pack_dataset.py  (random crops @ live tiler scale)
   -> mine_hard_negatives.py  (optional; model's own FPs as empty crops)
   -> kaggle datasets create/version  (push to Kaggle)
   -> kaggle kernels push  (auto-runs the training kernel)
   -> kaggle kernels output  (download best.pt + results.csv)
   -> auto_deploy.py  (copy best.pt to a named .pt)
   -> register in shrimp_tiled.MODEL_CONFIGS + optimized_stream switch list
   -> restart/switch live stream
```

### 1. Label data
- `/label` page lives in `optimized_stream.py` (route ~:1209, helpers :1117-1207).
  Reads `shrimp_dataset/raw/` + `shrimp_dataset/labels/` (YOLO txt, class 0).
  Queue shows only *unlabeled* frames; labeled ones appear in review mode.
- `auto_annotate.py` = model-assisted pre-labeling. **Stale**: `MODEL` still
  points at `shrimp_red_n.pt`; needs `set_config(MODEL)` + `--only-missing`
  + `--min-conf` (see prior handoff Phase 3 — not yet applied).

### 2. Pack dataset — `pack_dataset.py`
- `python pack_dataset.py --model <name> [--mine-negatives <detector>]
  [--input /dev/video0] [--epochs 5] [--output-dir DIR]`
- Calls `shrimp_tiled.set_config(model)` then samples **random crops** at the
  live tiler's tile scale (8x2 @416 -> 320x504 native, resized to 416):
  90% anchored on a shrimp (positive), 10% empty background (negative).
  `CROPS_PER_FRAME=8`, `POSITIVE_P=0.90`.
- Output: `shrimp_in_domain_<stem>/` with `train/{images,labels}`,
  `val/{images,labels}` + `dataset-metadata.json`.
- `--mine-negatives <detector>` runs the miner in-process, merges mined crops
  into **TRAIN only** (never val/eval — leakage trap, do not "fix").
- NOTE: the on-disk `pack_dataset.py` has a placeholder `crops_with_shrimp()`
  that hardcodes `shrimp_weights_v2/best_combined.pt` and is missing imports
  (`random`, `cv2`, `np`, `List`, `Tuple`). The real sampler is
  `shrimp_tiled._sample_crops`. Verify which path actually runs before relying
  on it.

### 3. Mine hard negatives — `mine_hard_negatives.py`
- `python mine_hard_negatives.py --model <detector> --tile-config <profile>`
- Flags dets with best GT IoU < 0.5 as FPs, dedups by location (IoU>=0.5),
  caps at 50, writes `shrimp_mined_neg/<model-stem>/train/{images,labels}/`
  + `mined_report.json`.
- **Re-mine after every retrain** (the new model's FPs differ). One pass per
  retrain is the agreed loop.

### 4. Push dataset to Kaggle
- First time: `kaggle datasets create -p <folder> --dir-mode zip`
- Update:    `kaggle datasets version -p <folder> -r zip -m "<notes>"`
- Slug convention: `shrimp-in-domain-<stem-with-hyphens>`
  (e.g. `shrimp_red_416` -> `lufre1/shrimp-in-domain-shrimp-red-416`).
- `dataset-metadata.json` (HYPHEN, not underscore) must have `licenses` as a
  LIST `[{"name":"CC0-1.0"}]` (exactly one). `--dir-mode zip` REQUIRED for
  subfolders. **CLI exits 0 even on failure — grep output for
  "Dataset creation error".**
- Existing Kaggle datasets (lufre1): `shrimp-in-domain-shrimp-red-416`,
  `shrimp-in-domain-shrimp-red-8x1`, `shrimp-in-domain` (legacy),
  `shrimp-weights-v1` (best.pt 5.47MB).

### 5. Train on Kaggle
- Kernel: `lufre1/shrimp-yolo-finetune-v2` (private, GPU T4, internet on).
  Source: `notebooks/shrimp/push_v2/` (`train_shrimp_v2.py` +
  `kernel-metadata.json`).
- `kaggle kernels push -p notebooks/shrimp/push_v2` **auto-runs** the pushed
  version.
- The kernel script: pip installs ultralytics/roboflow, downloads Roboflow
  v11 (workspace `dee-dee-b9kev`, project `dwarf-shrimp-detection-dataset`,
  version 11) + in-domain dataset + v1 weights, remaps all classes to single
  class 0 `red_shrimp`, symlinks a merged set, fine-tunes from v1 weights at
  `imgsz=416, epochs=100, batch=32, patience=30`, saves `best.pt` +
  `results.csv` to `/kaggle/working`.
- `dataset_sources` in `kernel-metadata.json` =
  `["lufre1/shrimp-in-domain-shrimp-red-416", "lufre1/shrimp-weights-v1"]`.
  **For a new model, update these to the new dataset slug + the new base
  weights dataset.**

### 6. Download output
- `kaggle kernels output lufre1/shrimp-yolo-finetune-v2 -p <dir>` ->
  `best.pt` + `results.csv`. (Prior runs downloaded to
  `/tmp/opencode/kaggle_out_latest/`.)

### 7. Deploy weights — `auto_deploy.py`
- `python auto_deploy.py --model-out <best.pt> --best-dir <dir>` copies the
  trained weights to a **named** file (e.g. `shrimp_red_416.pt`) instead of
  overwriting the legacy. Writes `manifest.json`.
- The live stream loads **bare filenames from the repo root** (see below), so
  the deployed `.pt` must land in `/home/pi/Desktop/camera/`.

### 8. Add the model to the dashboard / live stream
"Dashboard" = the `optimized_stream.py` web UI (has the model-switch dropdown
+ `/label` page). A new model must be wired in **three** places:
1. `shrimp_tiled.py` `MODEL_CONFIGS` — add an entry with the layout/resolution
   it was TRAINED at: `ROI_TL, ROI_BR, TILE_COLS, TILE_ROWS, TILE_OVERLAP,
   IMGSZ, CONF_BY_SIZE, MOTION_GATE_TINY_MAX`. `SHRIMP_MODELS` is derived from
   these keys automatically.
2. `optimized_stream.py:1661` `switch_model()` — add the filename to the
   **hardcoded** allowed list
   `["yolo11n.pt","yolo11s.pt","yolo11m.pt","shrimp_red_n.pt","shrimp_red_416.pt"]`.
3. `optimized_stream.py:463-467` — add an `<option>` to the model dropdown HTML.
- `set_config(model_name)` is called on switch/lazy-load; unknown names fall
  back to the default (`shrimp_red_416.pt`) with a warning.
- Separate `dashboard.py` (standalone Flask) loads from
  `MODEL_DIR=/home/pi/Desktop/camera/shrimp_weights_v2` via `get_shrimp_model()`
  — a different path; only touch it if that dashboard is in scope.

## Key files

| File | Role |
|---|---|
| `shrimp_tiled.py` | Tiled inference + `MODEL_CONFIGS` + `set_config()` + `_sample_crops` |
| `pack_dataset.py` | Pack labeled frames -> YOLO crop dataset |
| `mine_hard_negatives.py` | Mine model FPs as empty-crop negatives |
| `auto_annotate.py` | Model-assisted pre-labeling (stale, needs fixes) |
| `auto_deploy.py` | Copy trained `best.pt` to a named deploy file |
| `eval_against_labels.py` | Eval vs human labels (`--model-config`) |
| `optimized_stream.py` | Live MJPEG stream + `/label` + model switch (systemd `python_camera_stream.service`, runs as root) |
| `dashboard.py` | Standalone Flask dashboard (separate model path) |
| `notebooks/shrimp/push_v2/` | Kaggle training kernel source (has key fallback — git-ignored) |
| `kernel-metadata.json` | (repo-root copy, legacy) kernel metadata |

## Current model configs (`shrimp_tiled.MODEL_CONFIGS`)

- `shrimp_red_n.pt` — legacy 6x2 @ IMGSZ 512, `CONF_BY_SIZE=[(40,0.22),(inf,0.25)]`
- `shrimp_red_416.pt` — **current default**, 8x2 @ IMGSZ 416,
  `CONF_BY_SIZE=[(40,0.25),(inf,0.15)]`
- `DEFAULT_MODEL_CONFIG = "shrimp_red_416.pt"`
- `optimized_stream.py`: `current_model_name = "shrimp_red_416.pt"`,
  `NEW_MODEL_PATH = "shrimp_red_416.pt"`, `OLD_MODEL_PATH = "shrimp_red_n.pt"`.

## Kaggle gotchas (each cost a failed run — preserve in the skill)

- **Dataset mount path**: CLI-attached datasets mount at
  `/kaggle/input/datasets/<owner>/<slug>/...` — NOT `/kaggle/input/<slug>/`.
  The kernel script searches recursively + falls back to `kaggle datasets
  download` with the kernel's own creds (`enable_internet: true`).
- **`kaggle datasets create`**: metadata file must be `dataset-metadata.json`
  (hyphen), `licenses` a LIST (exactly one), `--dir-mode zip` for subfolders.
  CLI exits 0 on failure — check output text.
- **`kaggle kernels push` auto-runs.** Status: `kaggle kernels status
  owner/kernel`. Logs: `kaggle kernels logs` (PLURAL — singular `log` is
  invalid). Pull a failed run's log before changing anything.
- **Secrets**: `ROBOFLOW_API_KEY` lives in `.env` (chmod 600) AND as a code
  fallback in `notebooks/shrimp/push_v2/train_shrimp_v2.py` (private kernel).
  The repo copy `notebooks/shrimp/train_shrimp_v2.py` intentionally has NO key.
  **TRAP**: do NOT `cp notebooks/shrimp/train_shrimp_v2.py
  notebooks/shrimp/push_v2/train_shrimp_v2.py` — it wipes the key fallback and
  the next run dies (this killed kernel v4). Re-apply the fallback after any
  sync. `.env` also has `KAGGLE_KEY` + `KAGGLE_USERNAME`.

## Git hygiene (never commit)

`.env`, `notebooks/shrimp/push*/` (has key), `*.pt` weights, `kaggle_output/`,
captured frames (`live_frame_*.jpg`, `validation_*.jpg`,
`shrimp_dataset/raw|eval/images`), `fetch.log`, `shrimp_in_domain*/`,
`shrimp_mined_neg/`, `shrimp_weights_v1/`. The only hand-made non-regenerable
dataset state = the label txt files (`shrimp_dataset/labels/`,
`shrimp_dataset/eval/labels/`) — force-add with `git add -f` (dir is
gitignored).

## Draft plan (the deliverable to finalize)

Create 4 project-level skills under `.opencode/skills/`:

1. **`kaggle-pack-push-dataset`** — pack in-domain crops for a model profile,
   optionally mine hard negatives, push/version the Kaggle dataset. Inputs:
   model name, (optional) detector to mine from. Encodes the `dataset-metadata.json`
   + `--dir-mode zip` + "check output for errors" rules.
2. **`kaggle-train-model`** — update `kernel-metadata.json` dataset_sources to
   the new dataset + base weights, `kaggle kernels push`, poll
   `kaggle kernels status`, on failure pull `kaggle kernels logs` and diagnose.
   Encodes the mount-path + auto-run + plural-logs gotchas.
3. **`kaggle-download-deploy`** — `kaggle kernels output` -> `best.pt`,
   `auto_deploy.py --model-out` to a named file in the repo root, sanity-check
   size + that it loads.
4. **`add-model-to-dashboard`** — add `MODEL_CONFIGS` entry (at the trained
   layout/resolution), add filename to `switch_model` allowed list + dropdown
   `<option>`, verify `set_config` picks it up, restart/switch the live stream.

Each skill: frontmatter `name`/`description` (description must say WHEN to use
it so the agent auto-loads), then a numbered runbook with exact commands, the
relevant gotchas, and a verify step. Keep them thin — point at the scripts,
don't duplicate their logic.

## What remains (next session)

1. Finalize the plan above (confirm skill count/names + project vs user location
   with the user if unsure).
2. Create the 4 `SKILL.md` files under `.opencode/skills/`.
3. (Optional, if in scope) fix `auto_annotate.py` staleness + the
   `pack_dataset.py` placeholder sampler so the pack step is actually runnable.

## Environment

- Python env: `/home/pi/cam/bin/python` (3.11); `kaggle` CLI at
  `/home/pi/cam/bin/kaggle`. ultralytics installed there.
- Inference is **CPU-only** (torch 2.7.0+cpu, no CUDA/Hailo/ONNX). Do NOT batch
  tiles into one `model()` call (slower on this CPU).
- Live stream runs as root under systemd `python_camera_stream.service`.
- Working dir: `/home/pi/Desktop/camera` (git branch `main`, HEAD `5576499`).
