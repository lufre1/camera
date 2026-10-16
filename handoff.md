# handoff.md — session checkpoint (Shrimp+Snail dashboard error + 2-class model)

> Self-contained state so a fresh context can resume. Last updated: 2026-10-16.
> This session: **investigated + fixed the "Shrimp+Snail" dashboard load error,
> then ran the full Kaggle loop to actually produce the 2-class model.**

## Task (what the user asked)

> "loading the shrimp + snail model on the dashboard throws an error. investigate
> and make a plan to resolve" -> then "implement that plan".

## Root cause (investigated)

- The dropdown offers "Shrimp+Snail 416px" (`optimized_stream.py:548`) and
  `switch_model()` accepts it (`:1785`) then calls `YOLO("shrimp_snail_416.pt")`.
- **The file never existed on disk** -> ultralytics raised -> HTTP 500 -> the JS
  swallowed the message and showed a generic "Error loading model."
- Why it was missing: the 2-class model was **never trained**. Kaggle kernel
  `lufre1/shrimp-yolo-finetune-v2` was in ERROR: the dataset
  `lufre1/shrimp-in-domain-shrimp-snail-416` was never pushed to Kaggle (403 on
  the download fallback -> "In-domain dataset not found" -> kernel died). The
  local pack folder was never built either.
- `shrimp_snail_416.pt` was registered in `MODEL_CONFIGS` + the switch allowed
  list + the dropdown, but no weights existed anywhere.

## What was done this session

### Part A — dashboard no longer throws (code changes, committed-worthy)
- `optimized_stream.py` `switch_model()`: added `os.path.isfile(new_model_name)`
  guard before `YOLO()` -> returns clean `400 {"status":"error","message":
  "model file not found on disk: <name>"}` instead of a 500.
- `switchModel()` JS: now renders `data.message` on error instead of the generic
  "Error loading model."
- Restarted `python_camera_stream.service` to pick up the edits (service had
  started before the file mtime). Verified: missing model -> 400 with clear
  message; valid model (`shrimp_red_416.pt`) -> 200 success.
- `git status`: `optimized_stream.py` modified (the only tracked change).

### Part B — the 2-class model now actually exists (Kaggle loop)
1. **Packed** the 2-class dataset:
   `pack_dataset.py --model shrimp_snail_416.pt --mine-negatives shrimp_red_416.pt`
   - 504 frames (479 pos / 25 neg); 50 mined hard negatives merged into TRAIN only.
   - train 2584 pos / 658 neg; val 684 pos / 156 neg.
   - Output `shrimp_in_domain_shrimp_snail_416/` (gitignored).
   - NOTE: this pack step is SLOW on CPU (~20+ min) — the mining runs the
     detector over all 504 frames. Run it in the background with a log.
2. **Pushed** to Kaggle: `kaggle datasets create -p ... --dir-mode zip`
   -> `lufre1/shrimp-in-domain-shrimp-snail-416` (92MB, status `ready`).
3. **Trained**: `kaggle kernels push -p notebooks/shrimp/push_v2` (kernel v20,
   auto-runs) -> **COMPLETE** in ~0.85h.
   - 99 epochs, best at epoch 69 (early stop), `best.pt` saved (5.4MB).
   - Final val: mAP50 0.966, P 0.955, R 0.94 (2-class: red_shrimp + snail).
   - The push copy `notebooks/shrimp/push_v2/train_shrimp_v2.py` still has the
     ROBOFLOW key fallback intact (verified before pushing).
4. **Deploy gate DECLINED**: `auto_deploy.py --model-out
   /home/pi/Desktop/camera/shrimp_snail_416.pt`
   - New model class-0 F1 **0.829** vs baseline (`shrimp_red_416.pt`) **0.836**.
   - Gate requires new F1 > baseline + 0.0 -> **NOT DEPLOYED**.
   - So `shrimp_snail_416.pt` does **NOT** exist in the repo root. The dashboard
     guard now returns the clean "model file not found" message for it.
   - Diagnostics: `/home/pi/Desktop/camera/auto_deploy_diag.txt`.

## Current state (as of end of session)

- Dashboard error is **fixed** (clean 400 + clear message instead of a crash).
- **`shrimp_snail_416.pt` is DEPLOYED** (2026-10-16, manual copy of kernel v20
  `best.pt` from `/tmp/opencode/kaggle_out_latest/`). The eval gate had declined
  (class-0 F1 0.829 vs baseline 0.836); the user chose to bypass it so the
  mode is selectable for live A/B comparison against `shrimp_red_416.pt`.
- Both models coexist in the repo root and in the dropdown; the live default
  remains `shrimp_red_416.pt` (verified: switch to snail model -> 200 success,
  switch back -> 200 success, service `active`).
- Service `python_camera_stream.service` is `active`, running the updated code.

## Decision point (RESOLVED 2026-10-16)

Option 2 was chosen: **deploy manually, bypass gate**, keeping the 1-class
model as the live default so the user can compare both in the UI. Remaining
option if the 2-class model proves worse live: **retrain** to beat baseline
(more snail labels, re-mine negatives, tune CONF_BY_SIZE). Only 7 snail GTs in
eval — the class-1 eval signal is thin.

## Key files

| File | Role |
|---|---|
| `shrimp_tiled.py` | Tiled inference + `MODEL_CONFIGS` + `set_config()` + `CLASS_NAMES={0:red_shrimp,1:snail}`; live path filters to class 0 (`:378`) |
| `optimized_stream.py` | Live MJPEG stream + `/label` + model switch (systemd `python_camera_stream.service`, runs as root). **Edited this session** (switch guard + JS message) |
| `pack_dataset.py` | Pack labeled frames -> YOLO crop dataset (2-class aware) |
| `mine_hard_negatives.py` | Mine model FPs as empty-crop negatives (train only) |
| `auto_deploy.py` | Eval-gated deploy: copies trained `best.pt` to a named file ONLY if F1 beats baseline |
| `eval_against_labels.py` | Eval vs human labels (`--model-config`) |
| `notebooks/shrimp/push_v2/` | Kaggle training kernel source (has key fallback — git-ignored) |
| `auto_deploy_diag.txt` | This session's baseline-vs-new eval comparison |

## Current model configs (`shrimp_tiled.MODEL_CONFIGS`)

- `shrimp_red_n.pt` — legacy 6x2 @ IMGSZ 512
- `shrimp_red_416.pt` — **current default + live model**, 8x2 @ IMGSZ 416
- `shrimp_snail_416.pt` — 2-class (0=red_shrimp, 1=snail), 8x2 @ IMGSZ 416.
  **Trained (kernel v20 COMPLETE) and DEPLOYED 2026-10-16** (manual, eval gate
  bypassed: class-0 F1 0.829 vs baseline 0.836). File in repo root; selectable
  in the dropdown alongside the 1-class default for comparison.
- `DEFAULT_MODEL_CONFIG = "shrimp_red_416.pt"`

## Kaggle gotchas (each cost a failed run — preserve)

- **Dataset mount path**: CLI-attached datasets mount at
  `/kaggle/input/datasets/<owner>/<slug>/...` — NOT `/kaggle/input/<slug>/`.
  The kernel script searches recursively + falls back to `kaggle datasets
  download` with the kernel's own creds (`enable_internet: true`).
- **`kaggle datasets create`**: metadata file must be `dataset-metadata.json`
  (hyphen), `licenses` a LIST (exactly one), `--dir-mode zip` for subfolders.
  CLI exits 0 on failure — check output text for "Dataset creation error".
- **`kaggle kernels push` auto-runs.** Status: `kaggle kernels status
  owner/kernel`. Logs: `kaggle kernels logs` (PLURAL — singular `log` is
  invalid). Pull a failed run's log before changing anything.
- **Secrets**: `ROBOFLOW_API_KEY` lives in `.env` (chmod 600) AND as a code
  fallback in `notebooks/shrimp/push_v2/train_shrimp_v2.py` (private kernel).
  The repo copy `notebooks/shrimp/train_shrimp_v2.py` intentionally has NO key.
  **TRAP**: do NOT `cp notebooks/shrimp/train_shrimp_v2.py
  notebooks/shrimp/push_v2/train_shrimp_v2.py` — it wipes the key fallback and
  the next run dies. Re-apply the fallback after any sync. `.env` also has
  `KAGGLE_KEY` + `KAGGLE_USERNAME`.

## Git hygiene (never commit)

`.env`, `notebooks/shrimp/push*/` (has key), `*.pt` weights, `kaggle_output/`,
captured frames (`live_frame_*.jpg`, `validation_*.jpg`,
`shrimp_dataset/raw|eval/images`), `fetch.log`, `shrimp_in_domain*/`,
`shrimp_mined_neg/`, `shrimp_weights_v1/`. The only hand-made non-regenerable
dataset state = the label txt files (`shrimp_dataset/labels/`,
`shrimp_dataset/eval/labels/`) — force-add with `git add -f` (dir is
gitignored). This session's only tracked change is `optimized_stream.py`.

## Environment

- Python env: `/home/pi/cam/bin/python` (3.11); `kaggle` CLI at
  `/home/pi/cam/bin/kaggle`. ultralytics installed there.
- Inference is **CPU-only** (torch 2.7.0+cpu, no CUDA/Hailo/ONNX). Do NOT batch
  tiles into one `model()` call (slower on this CPU).
- Live stream runs as root under systemd `python_camera_stream.service`.
- Working dir: `/home/pi/Desktop/camera` (git branch `main`).
