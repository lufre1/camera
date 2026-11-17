# AGENTS.md — operating notes for coding agents in this repo

Raspberry Pi 5 tank camera: Flask MJPEG stream (systemd
`python_camera_stream.service`; entrypoint `optimized_stream.py`, app code in
`stream_app/`), YOLO shrimp detection (`shrimp_tiled.py`: tiled inference +
motion gate + static-FP registry), labeling via the `/label` page, and a Kaggle
fine-tune loop (kernel `lufre1/shrimp-yolo-finetune-v2`, source
`notebooks/shrimp/push_v2/`).
The live detection model is `shrimp_snail_4tile_v2.pt` (2-class, 2x2 @ 640 over
the 5%-trimmed frame; the only fine-tuned model left after the 2026-11-05
retirement — see model registry).

## Web app layout

`optimized_stream.py` only builds the app and starts the threads. Routes live in
`stream_app/`: `web.py` (dashboard + core API), `labels.py` (`/label` + label
API), `evalview.py` (`/eval`), with `state.py` (shared globals/paths/model
catalog), `camera.py` (lazy Picamera2 lifecycle) and `detection.py` (worker,
overlay, stats). Templates are in `templates/`, JS/CSS in `static/`. The camera
opens on the first viewer, so importing the app or tests never touches the
sensor.

## Environment

- Python: `/home/pi/cam/bin/python` (3.11, ultralytics installed). Kaggle CLI:
  `/home/pi/cam/bin/kaggle`.
- Inference is **CPU-only** (torch 2.7.0+cpu; no CUDA/Hailo/ONNX). Do NOT batch
  tiles into one `model()` call — benchmarked ~1.2x slower than per-tile calls.
- Tests: `/home/pi/cam/bin/python -m unittest discover -v` (tiling, per-model
  dispatch, label round trip, routes, overlay ETag). No camera or `.pt` weights
  needed — picamera2/ultralytics imports are lazy.

## Workflow skills

Four project skills under `.opencode/skills/` cover the model loop — load the
matching one instead of re-deriving steps: `kaggle-pack-push-dataset`,
`kaggle-train-model`, `kaggle-download-deploy`, `add-model-to-dashboard`.

## Model registry + tiling (train/infer must match)

`shrimp_tiled.MODEL_CONFIGS` maps model filename -> tiling profile
(ROI, TILE_COLS/ROWS, OVERLAP, IMGSZ, CONF_BY_SIZE, MOTION_GATE_TINY_MAX).
Running a model at a layout/resolution it wasn't trained at silently degrades
detection.

**2026-11-05 retirement — one live default model remains (v7 added 2026-11-16
alongside for A/B testing, not the default):**

- `shrimp_snail_4tile_v2.pt` — **the only fine-tuned model, live default**.
  2-class (0=red_shrimp, 1=snail), **2x2 @ 640 over the frame trimmed 5% on
  all four sides** (tiles 1152x648 native), trained from a FRESH `yolo11n.pt`
  (kernel `lufre1/shrimp-yolo-finetune-4tile-v2`, dataset
  `lufre1/shrimp-in-domain-shrimp-snail-4tile-v2`). Dedicated inference
  `detect_snail_4tile_v2()` (registered in `shrimp_tiled.DETECT_BY_MODEL`).
  Trained + deployed 2026-10-26; ~1.1s/pass on the Pi 5 CPU; the live path
  publishes both classes for 2-class models (shrimp red, snail blue).
  Class-0 F1 **0.883** (P 0.914 / R 0.855, TP159 FP15 FN27) on the 55-frame
  eval split as of 2026-11-05 (200 shrimp GT; ±0.03 noise, only >0.02 deltas
  count).
- `shrimp_snail_4tile_v7.pt` — added 2026-11-16 for A/B testing via the model
  dropdown (v2 stays the live default). Kernel v7 retrain on the
  verified-labels-only dataset (`lufre1/shrimp-in-domain-4tile-v6-verified`,
  778 proofread frames), same 2x2 @ 640 5%-trim layout. Class-0 F1 **0.902**
  (P 0.912 / R 0.892, TP166 FP16 FN20) on the frozen 55-frame eval split vs
  0.883 for v2 — below the >0.903 deploy gate, so not deployed as default.
- Retired 2026-11-05 (files deleted, registry entries removed, out of the UI
  and `switch_model()` allowed list) after re-eval on the expanded eval split —
  class-0 F1: `shrimp_red_n.pt` 0.602, `shrimp_red_8x1.pt` 0.727,
  `shrimp_snail_416.pt` 0.743, `shrimp_red_416.pt` 0.789,
  `shrimp_snail_4tile.pt` 0.765, plus unregistered variants
  `shrimp_snail_4tile_v3.pt` 0.860 / `v3b` 0.873 / `v2s` (yolo11s) 0.872 — all
  within noise of v2 or worse, none faster. `snail_annotator_416_v2.pt`
  (old /label aid) also deleted; `snail_annotator_416.pt` stays for `/label`.
  Base `yolo11*.pt` stay (training initializers + base-model UI options).
- `set_config(model_name)` applies a profile to module globals; unknown names
  fall back to the default (`DEFAULT_MODEL_CONFIG` = `shrimp_snail_4tile_v2.pt`)
  with a warning.
- Adding a model: add the registry entry, then add its display label to
  `MODEL_LABELS` in `stream_app/state.py`. `SELECTABLE_MODELS` (base models +
  registry entries with `CLASSES >= 2`) drives both the dropdown and
  `/api/switch_model` validation, so no other list needs editing (see
  `add-model-to-dashboard` skill). Every model dropdown in the UI (dashboard,
  `/label` annotate, `/eval`) is served by `GET /api/models?scope=live|annotate|eval`
  from `state.model_options()`, so they all pick up a new registered 2-class
  model automatically; `annotate` additionally requires the `.pt` on disk and
  never offers the 1-class snail annotator.

### Measured dead ends (2026-11-04, v2 profile, 55-frame eval, class-0 F1)

Baseline `shrimp_snail_4tile_v2.pt` = 0.870 (P 0.902 / R 0.840, TP157 FP17
FN30; ±0.03 on 178 GT, so only >0.02 deltas count). Three training-side
variants were run on the repacked class-balanced dataset (Kaggle v3, 4838
train crops, 84% containing a shrimp, +50 mined negatives) and **none
deployed** — do not repeat them:

- continuation from v2 weights, lr0=0.002, 60 ep -> F1 0.857. val mAP50
  PEAKED at epoch 8 (0.8807) then fell to 0.8652: 0.002 walks a converged
  model off its optimum.
- same, lr0=0.0005, 25 ep -> F1 0.871 (P 0.917 / R 0.829). Precision up,
  recall down, net wash.
- fresh yolo11s, 100 ep -> F1 0.864 at ~2x CPU cost/pass. Capacity is NOT
  the limiter (nor resolution: IMGSZ 768/896 gave 0.871/0.872).

FNs stay concentrated in small boxes (per tile column ~20 at 40-80 px,
7-16 at <40 px) with FP flat at 14-17 across all variants. The next real
gain has to come from more labeled tank frames, not from crop balance,
init, capacity, resolution, or conf.

## Dedicated inference convention (2026-10-19)

Every fine-tuned tiled model ships inference tailored to its training layout.
A model whose geometry differs from the generic path (e.g. the 4-tile model's
edge trim) gets a named detect function registered in
`shrimp_tiled.DETECT_BY_MODEL`; `detect_for(name, model, img)` dispatches to
it (eval/mining/CLI use `detect_for`). The stateful live path (`update()`,
`focus_tile_indices`) applies the same profile — including the new `TRIM`
field (fraction cut from each frame edge before ROI+tiling) — via
`set_config()`. `effective_roi_frame()` returns the detectable region as frame
fractions (trim∘ROI) for eval GT exclusion. (2026-11-05: after retirement the
only fine-tuned model is the 4-tile v2, which uses its dedicated path; models
without a DETECT_BY_MODEL entry run the generic `detect_tiled()` at their
set_config() profile, TRIM=0 unless the profile sets it.)

The live worker passes `model_name` to `update()`, which dispatches through
`detect_for()` and applies the same profile to the motion gate. `/label`
annotate and `/eval` render temporarily `set_config(model)` + `detect_for()`
under the model lock, then restore the active config in `finally` so an eval
request cannot leave the live pipeline on another model's layout.

## Dataset: 2-class random crops

- Classes: 0=red_shrimp, 1=snail (`shrimp_tiled.CLASS_NAMES`); empty label file
  = negative crop.
- `pack_dataset.py --model <profile> [--mine-negatives <detector>]
  [--carve-eval]`: random crops at the profile's tile scale (resized to
  IMGSZ), 90% anchored on a box, 10% empty background. Anchors are
  class-balanced: `SHRIMP_ANCHOR_P=0.80` (a shrimp box when the frame has one,
  else any box) because labels are ~73% snail and uniform anchoring spent 40%
  of the crop budget on shrimp-free crops. `CROPS_PER_FRAME=12`,
  `POSITIVE_P=0.90`; measured effect 60% -> 84% of crops containing a shrimp.
  Output `shrimp_in_domain_<stem>/`,
  Kaggle slug `shrimp-in-domain-<stem-hyphenated>`. Val must contain both
  classes.
- `mine_hard_negatives.py --model <detector> --tile-config <profile>`: the
  model's own FPs (best GT IoU < 0.5; a shrimp box on a snail is an FP, a snail
  box is a real object) as empty crops, deduped by location, capped at 50.
- `eval_against_labels.py --model <m> --model-config <profile>`: per-class
  P/R/F1 on the held-out eval split; headline metric is class 0.
- **TRAP**: mined negatives go into TRAIN only — never val/eval (leakage).
- Re-mine after every retrain (the new model's FPs differ); one pass per retrain.

## Live stream

- `detect_tiled(..., on_tile=cb)` / `update(..., on_tile=cb)`: optional
  per-tile callback for incremental box publishing; the gated+tracked result
  replaces partials at pass end. Optional — other callers unaffected.
- `update(..., model_name=...)` dispatches through `detect_for()` so the live
  path runs the model's dedicated inference; the worker passes the active
  name. The dedicated v2 path copies the active confidence overrides, so the
  dashboard sliders apply.
- Model switch: `/api/switch_model` validates against
  `state.SELECTABLE_MODELS`, then `set_config()` + lazy load under the model
  lock. The worker re-applies `set_config(current_model_name)` each pass.
- Overlay: boxes are drawn client-side (`static/overlay.js`) from
  `/api/shrimp_dets` on a 640x360 canvas; `/shrimp_overlay.png` remains for
  non-browser callers and supports ETag/304.

## Kaggle quirks (each cost a failed run)

- Attached datasets mount at `/kaggle/input/datasets/<owner>/<slug>/` — NOT
  `/kaggle/input/<slug>/`. The kernel script searches recursively and falls
  back to downloading with the kernel's own creds (`enable_internet: true`).
- `kaggle datasets create`: metadata file must be `dataset-metadata.json`
  (hyphen), `licenses` a LIST (exactly one), `--dir-mode zip` for subfolders.
  CLI exits 0 on failure — check output for "Dataset creation error".
- Update: `kaggle datasets version -p <folder> -r zip -m "<notes>"`.
- `kaggle kernels push` auto-runs. Status: `kaggle kernels status owner/kernel`;
  logs: `kaggle kernels logs` (plural). Pull a failed run's log before changes.

## Roboflow quirks

- Pretrained-weight download (`GET /{ws}/{proj}/{v}/ptFile`, i.e.
  `version.models()[0].download()`) is a **premium-plan** feature — this key
  gets 404 "missing permissions". Don't plan around downloading Universe model
  weights; hosted inference (`detect.roboflow.com`) works.
- Universe search endpoint: `api.roboflow.com/universe/search?api_key=...&q=...`
  — `api.roboflow.com/search` silently ignores `q`.
- Public snail models do NOT detect our tank snails (0/7 GT at conf 0.1,
  2026-10-16 test) — in-domain bootstrapping is the only viable auto-annotation
  path for snails.

## Secrets

- `ROBOFLOW_API_KEY` lives only in `.env` (chmod 600) and as a code fallback in
  `notebooks/shrimp/push_v2/train_shrimp_v2.py` (private kernel). The repo copy
  `notebooks/shrimp/train_shrimp_v2.py` has NO key.
- **TRAP**: never `cp notebooks/shrimp/train_shrimp_v2.py
  notebooks/shrimp/push_v2/train_shrimp_v2.py` — it wipes the key fallback and
  the next kernel run dies. Re-apply the fallback after any sync.
- `.env` also holds `KAGGLE_KEY` + `KAGGLE_USERNAME`.

## Git hygiene — never commit

`.env`, `notebooks/shrimp/push*/` (key), `*.pt` weights (incl. `yolo*`,
`shrimp_weights_416/`), `kaggle_output/`, captured frames
(`live_frame_*.jpg`, `validation_*.jpg`, `shrimp_dataset/raw|eval/images`),
`fetch.log`, `shrimp_in_domain*/`, `shrimp_mined_neg/`, `shrimp_weights_v1/`.
No `.pt` is tracked. The only hand-made non-regenerable state is the label txt
files (`shrimp_dataset/labels/`, `shrimp_dataset/eval/labels/`) — force-add
those if versioning the dataset here.
