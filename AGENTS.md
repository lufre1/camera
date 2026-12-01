# AGENTS.md — operating notes for coding agents in this repo

Raspberry Pi 5 tank camera: Flask MJPEG stream (systemd
`python_camera_stream.service`; entrypoint `optimized_stream.py`, app code in
`stream_app/`), YOLO shrimp detection (`shrimp_tiled.py`: tiled inference +
motion gate + static-FP registry), labeling via the `/label` page, and a Kaggle
fine-tune loop (kernel `lufre1/shrimp-yolo-finetune-v2`, source
`notebooks/shrimp/push_v2/`).
The live detection model is `shrimp_snail_4tile_v7.pt` (2-class, 2x2 @ 640 over
the 5%-trimmed frame; the only fine-tuned model left after the 2026-11-19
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

**2026-11-19 retirement — one live default model remains: v7.**

- `shrimp_snail_4tile_v7.pt` — **the only fine-tuned model, live default** (since
  2026-11-19). 2-class (0=red_shrimp, 1=snail), **2x2 @ 640 over the frame
  trimmed 5% on all four sides** (tiles 1152x648 native), trained from a FRESH
  `yolo11n.pt` (kernel `lufre1/shrimp-yolo-finetune-4tile-v2` v7, dataset
  `lufre1/shrimp-in-domain-4tile-v6-verified`, 778 proofread frames).
  Dedicated inference via `_make_4tile_trimmed_detect` (registered in
  `shrimp_tiled.DETECT_BY_MODEL`). ~1.1 s/pass on the Pi 5 CPU; the live path
  publishes both classes for 2-class models (shrimp red, snail blue).
  Class-0 F1 **0.902** (P 0.912 / R 0.892, TP166 FP16 FN20) on the frozen
  55-frame eval split (200 shrimp GT; ±0.03 noise, only >0.02 deltas count).
  On the larger eval2 split (2026-11-30): **0.904** (P 0.915 / R 0.893).
  Also the /label annotation model (`auto_annotate.py` default `--model`,
  2026-11-18 user test: faster and better boxes than the 4x2 annotator).
- Retired **2026-11-19** (files deleted to `/tmp` backup, registry entries
  removed, out of the UI and `switch_model()` allowed list):
  `shrimp_snail_4tile_v2.pt` (live default until then; class-0 F1 0.883,
  P 0.914 / R 0.855) and `shrimp_snail_annot_4x2.pt` (the 2026-11-17 4x2 @ 640
  /label aid; F1 0.897, within noise of v7 and beaten by v7 in hands-on /label
  use; built from 3 attempts — 4x2/nano 0.897, 4x2/small 0.878, 8x2/nano
  0.829 — none cleared the >0.02 gate vs 0.902). Retirement basis: v7 ≥ v2 on
  eval (delta within noise) + user-verified better annotation quality.
- 2026-11-18 all-data retrain (kernel v8, dataset v5 = ALL 1087 labels incl.
  the 249 v7-seeded unproofread frames + re-mined negatives, fresh yolo11n
  100 ep): class-0 F1 **0.891** (P 0.901 / R 0.882) — below the then-gate
  (0.883 + 0.02), NOT deployed, below v7's 0.902. Confirms: unproofread
  machine labels add noise; verified-only packing stays the default.
  (Then-gate vs v7 on the 55-frame eval: class-0 F1 > 0.902 + 0.02 = 0.922 —
  superseded 2026-11-30 by the eval2 gate **0.924**, see the 2026-11-30 entry.)
- 2026-11-29 retrain (kernel v10, dataset v7 = `lufre1/shrimp-in-domain-4tile-v7-verified`,
  ALL 1556 proofread frames + 50 negatives re-mined with v7, fresh yolo11n 100 ep,
  same recipe as v7): class-0 F1 **0.885** (P 0.900 / R 0.871, TP162 FP18 FN24) vs
  v7's 0.902 — delta −0.017, within the ±0.03 noise band, below the 0.922 gate,
  NOT deployed (v7 stays live). Snail class improved 0.679 -> 0.707. Shrimp FNs
  stay concentrated in small 40–80 px boxes (20/24), tiny <40 px nearly solved (2).
  Conclusion: doubling verified data (778 -> 1556) does not move class-0 F1 —
  plateau; the gain levers are targeted small-box labeling, conf calibration,
  and a larger frozen eval split, not more frames of the same distribution.
- 2026-11-30 eval2 + calibration prep (no retrain): carved
  `shrimp_dataset/eval2/` = legacy 55-frame `eval/` (copied, kept for
  comparability) + 120 NEW frames stratified by (capture day x right-half
  brightness x class x small-right-shrimp) -> 175 frames / 1025 shrimp GT,
  all 49 capture days, right-half dim/med/bright 56/17/47, 66 frames with a
  small (<=80 px) shrimp in the right third (the FN hot zone). `pack_dataset`
  excludes ALL `shrimp_dataset/eval*/` splits from training; `eval_against_labels`
  and `auto_deploy` default to eval2/ (`--eval-dir` overrides). **v7 baseline on
  eval2: class-0 F1 0.904** (P 0.915 / R 0.893, TP852 FP79 FN102; 175 images,
  1025 shrimp GT / 954 inside the effective ROI) — so the deploy gate is now
  class-0 F1 > **0.924** on eval2 (> 0.904 + 0.02; with ~950 GT boxes the noise
  band is ~±0.015, so the +0.02 gate is meaningful). Confidence calibration
  added to the loop (see "Calibration"): post-training, pre-eval, on the
  packed VAL split ONLY.
- 2026-11-30 kernel v11 launched: dataset v8
  (`lufre1/shrimp-in-domain-4tile-v8-verified` = all labeled frames EXCLUDING
  the 175-frame eval2 split — repacked 2026-11-30 so eval2 never leaks into
  training; negatives re-mined with live v7), fresh yolo11n 100 ep same
  recipe, PLUS the inline val-only conf calibration (section 5b ->
  `calibrated_conf.json` in the kernel output, applied by auto_deploy to the
  new model's eval; on deploy also written as `<model>.conf.json` sidecar).
  Reboot-proof deploy watcher: `/etc/cron.d/v11deploy` ->
  `/usr/local/bin/v11_deploy_watch.sh` (every 10 min, runs as user pi — the
  v9 watcher ran as root and its kaggle CLI had no creds; marker
  `/home/pi/.v11_deploy_done`, self-removing).
- 2026-12-01 kernel v11 COMPLETE + gated deploy ran unattended (cron watcher,
  auto_deploy on eval2): in-kernel val-only calibration picked
  CONF_SHRIMP=0.45 / CONF_SNAIL=0.35 (val class-0 F1 0.9162, 3432 val crops);
  new model on eval2 = **class-0 F1 0.882** with the calibrated profile
  (P 0.866 / R 0.899, TP858 FP133 FN96), **0.886** at live defaults
  (P 0.878 / R 0.893) vs v7 baseline 0.904 -> **NOT DEPLOYED** (gate 0.924;
  deltas -0.022/-0.018). v7 stays live. Calibration did NOT transfer:
  CONF_SHRIMP 0.45 raised recall 0.893->0.899 but precision fell
  0.915->0.866 (FP 79->133) — val crops are per-crop brightness-normalized,
  eval2 is full-frame, so the val-optimal threshold is too low for
  full-frame eval. Live defaults stay the eval reference.
  FN analysis on eval2 (v7, per-box records): recall by SIZE is the binding
  axis — big>80 0.957, small40-80 0.821 (62/102 FN), tiny<40 0.348; by
  x-third it is FLAT (left 0.883 / mid 0.887 / right 0.914) — the
  right-side-FN-cluster hypothesis is NOT supported as a position effect.
  Lighting drift IS real: right half of the effective ROI is on average
  -23 (median -32) vs left, >30 darker in 90/175 frames (worst 2026-08..11
  capture days, up to -70), and 64% of shrimp FNs sit in right-dark frames —
  but mostly because most frames are right-dark, not because right-side
  boxes are missed. FPs (79) also concentrate in right-dark frames (67%).
  Lever remains targeted small-box (40-80 px) labeling, esp. in dim
  right-half frames of recent capture days; v12 candidate, re-mine negatives
  with v7 first.
- 2026-12-01 v11 switched LIVE for user testing (NOT gate-passed):
  `shrimp_snail_4tile_v11.pt` (= kernel v11 `best.pt`) registered in
  `MODEL_CONFIGS` + `DETECT_BY_MODEL` at v7's exact layout (same recipe) and
  labeled "TEST ONLY" in `MODEL_LABELS`; switched via `/api/switch_model`
  after a service restart. Runs at LIVE DEFAULT conf (0.5/0.25) — the
  val-calibrated sidecar (0.45/0.35) was deliberately NOT installed because
  it cost precision on full-frame eval2 (FP 79->133); copy
  `/tmp/opencode/kaggle_out_latest/calibrated_conf.json` to
  `shrimp_snail_4tile_v11.conf.json` to try it. `DEFAULT_MODEL_CONFIG` stays
  v7, so a reboot falls back to v7; switch back with
  `POST /api/switch_model {"model":"shrimp_snail_4tile_v7.pt"}`.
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
  fall back to the default (`DEFAULT_MODEL_CONFIG` = `shrimp_snail_4tile_v7.pt`)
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
  [--carve-eval] [--carve-eval2 --eval2-target N]`: random crops at the
  profile's tile scale (resized to
  IMGSZ), 90% anchored on a box, 10% empty background. Anchors are
  class-balanced: `SHRIMP_ANCHOR_P=0.80` (a shrimp box when the frame has one,
  else any box) because labels are ~73% snail and uniform anchoring spent 40%
  of the crop budget on shrimp-free crops. `CROPS_PER_FRAME=12`,
  `POSITIVE_P=0.90`; measured effect 60% -> 84% of crops containing a shrimp.
  Output `shrimp_in_domain_<stem>/`,
  Kaggle slug `shrimp-in-domain-<stem-hyphenated>`. Val must contain both
  classes. Frames in ANY `shrimp_dataset/eval*/` split (legacy `eval/` +
  stratified `eval2/`) are excluded from training.
- `--carve-eval2` builds the canonical held-out split `shrimp_dataset/eval2/`
  (2026-11-30): a copy of legacy `eval/` + N new frames (default 120) COPIED
  from raw/labels, stratified per capture day over (right-half brightness
  bucket, positive/negative, small-shrimp-in-right-third), with a top-up
  guaranteeing >= 30 small-right-shrimp frames (the FN hot zone). Writes
  `eval2/MANIFEST.json` with every frame's strata. Idempotent: an
  already-populated eval2/ is kept as-is (delete it to rebuild).
- `mine_hard_negatives.py --model <detector> --tile-config <profile>`: the
  model's own FPs (best GT IoU < 0.5; a shrimp box on a snail is an FP, a snail
  box is a real object) as empty crops, deduped by location, capped at 50.
- `eval_against_labels.py --model <m> --model-config <profile>`: per-class
  P/R/F1 on the held-out eval split; headline metric is class 0. Defaults to
  `shrimp_dataset/eval2/` when present (legacy `eval/` otherwise);
  `--images/--labels` override. `--conf-profile <json>` applies a
  val-calibrated threshold profile for that run.
- **TRAP**: mined negatives go into TRAIN only — never val/eval (leakage).
- Re-mine after every retrain (the new model's FPs differ); one pass per retrain.

## Calibration (2026-11-30) — val split ONLY

- **HARD RULE**: calibrate on the packed dataset's VAL split — never on the
  held-out eval/test split (`shrimp_dataset/eval*/`), which stays frozen for
  unbiased scoring.
- The deployable conf knobs are exactly the two per-class thresholds
  `CONF_SHRIMP` (class 0) / `CONF_SNAIL` (class 1) — `_finalize_dets` applies
  only those (the `CONF_BY_SIZE` ladder is NOT applied in the filter path).
- `calibrate_conf.py --model <pt> --dataset <packed_root> [--max-images N]
  --out calibrated_conf.json` (crop mode = the kernel's mode; `--images/
  --labels` = full-frame tiled mode): runs detection once per val image at
  conf 0.05, sweeps the (shrimp, snail) threshold grid as a post-filter,
  picks best class-0 F1 (tiebreak class-1 F1), writes the JSON profile
  (`{"profile": {"CONF_SHRIMP": .., "CONF_SNAIL": ..}, ...}`; the on-disk
  format is defined once in `shrimp_tiled.load_conf_profile`).
- Loop wiring: the kernel (push_4tile_v2, v11+) runs this inline right after
  training (section 5b) on the mounted dataset's `val/` and emits
  `calibrated_conf.json` to `/kaggle/working`; `auto_deploy.py` auto-discovers
  it in the kernel output, evals the NEW model with `--conf-profile` (the
  baseline/live model is always measured at its live profile defaults), and on
  deploy copies it next to the model as `<model>.conf.json`, which
  `stream_app/state.py::apply_conf_sidecar` applies live (dashboard sliders
  can still override afterwards).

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
- **TRAP (2026-11-29, kernel v9)**: pushing while a freshly created dataset
  version is still processing server-side prints "not valid dataset sources and
  could not be added" (but still pushes+runs!), and the kernel's credentialed
  fallback `kaggle datasets download` then 404s -> run dies with "In-domain
  dataset not found". Fix: after `datasets create`, wait until
  `kaggle datasets files <slug>` lists content, THEN `kernels push` — the source
  attaches cleanly and the run mounts it under /kaggle/input.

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
(`live_frame_*.jpg`, `validation_*.jpg`, `shrimp_dataset/raw|eval*/images`),
`fetch.log`, `shrimp_in_domain*/`, `shrimp_mined_neg/`, `shrimp_weights_v1/`.
No `.pt` is tracked. The only hand-made non-regenerable state is the label txt
files (`shrimp_dataset/labels/`, `shrimp_dataset/eval/labels/`,
`shrimp_dataset/eval2/labels/`, `shrimp_dataset/eval2/MANIFEST.json`) — force-add
those if versioning the dataset here.
