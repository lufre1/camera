# AGENTS.md — operating notes for coding agents in this repo

Raspberry Pi 5 tank camera: Flask MJPEG stream (`optimized_stream.py`, systemd
`python_camera_stream.service`, runs as root), YOLO shrimp detection
(`shrimp_tiled.py`: tiled inference + motion gate + static-FP registry),
labeling via the `/label` page, and a Kaggle fine-tune loop (kernel
`lufre1/shrimp-yolo-finetune-v2`, source `notebooks/shrimp/push_v2/`).
The 2-class fine-tune (base weights `lufre1/shrimp-weights-416`, data
`lufre1/shrimp-in-domain-shrimp-snail-416`) is trained: dataset pushed, kernel
v20 COMPLETE 2026-10-16 (mAP50 0.966). Weights deployed as
`shrimp_snail_416.pt` (manual, eval gate bypassed — see model registry).

## Environment

- Python: `/home/pi/cam/bin/python` (3.11, ultralytics installed). Kaggle CLI:
  `/home/pi/cam/bin/kaggle`.
- Inference is **CPU-only** (torch 2.7.0+cpu; no CUDA/Hailo/ONNX). Do NOT batch
  tiles into one `model()` call — benchmarked ~1.2x slower than per-tile calls.

## Workflow skills

Four project skills under `.opencode/skills/` cover the model loop — load the
matching one instead of re-deriving steps: `kaggle-pack-push-dataset`,
`kaggle-train-model`, `kaggle-download-deploy`, `add-model-to-dashboard`.

## Model registry + tiling (train/infer must match)

`shrimp_tiled.MODEL_CONFIGS` maps model filename -> tiling profile
(ROI, TILE_COLS/ROWS, OVERLAP, IMGSZ, CONF_BY_SIZE, MOTION_GATE_TINY_MAX).
Running a model at a layout/resolution it wasn't trained at silently degrades
detection.

- `shrimp_red_n.pt` — legacy, 6x1 @ 512 (bottom-40% ROI; restored to its true
  training layout 2026-10-25 — it had drifted to 6x2/ROI-0.30 when the ROI was
  widened, without a retrain)
- `shrimp_red_8x1.pt` — superseded 8x1 @ 416 (bottom-40% ROI). Registry entry
  for eval only; not a live-UI option.
- `shrimp_red_416.pt` — **default**, 8x2 @ 416
- `shrimp_snail_416.pt` — 2-class (0=red_shrimp, 1=snail), 8x2 @ 416. Snail is
  a training-time contrast class; the live path publishes class 0 only.
  Trained 2026-10-16 (kernel v20, mAP50 0.966) and deployed manually the same
  day — the eval gate declined (class-0 F1 0.829 vs baseline 0.836) and the
  user chose to bypass it. `shrimp_weights_416/best.pt` is the 1-class BASE
  weights (copy of `shrimp_red_416.pt`), NOT 2-class output. Switching to it
  fails.
- `shrimp_snail_4tile.pt` — 2-class (0=red_shrimp, 1=snail), **2x2 @ 512 over
  the frame trimmed 10% on all four sides** (tiles 1024x576 native), trained
  from a FRESH `yolo11n.pt` (kernel `lufre1/shrimp-yolo-finetune-4tile`,
  dataset `lufre1/shrimp-in-domain-shrimp-snail-4tile`). Dedicated inference
  `detect_snail_4tile()` (registered in `shrimp_tiled.DETECT_BY_MODEL`).
   Trained + deployed 2026-10-19 (val mAP50 0.860; held-out class-0 F1 0.847,
   best 2-class; ~0.9s/pass vs ~2s for the 8x2 models). Selectable in the UI,
   not the default. The snail class fires many boxes (eval GT is sparse); the
   live path publishes class 0 only.
- `shrimp_snail_4tile_v2.pt` — 2-class (0=red_shrimp, 1=snail), **2x2 @ 640
   over the frame trimmed 5% on all four sides** (tiles 1152x648 native),
   trained from a FRESH `yolo11n.pt` (kernel
   `lufre1/shrimp-yolo-finetune-4tile-v2`, dataset
   `lufre1/shrimp-in-domain-shrimp-snail-4tile-v2`). Dedicated inference
   `detect_snail_4tile_v2()` (registered in `shrimp_tiled.DETECT_BY_MODEL`).
   Trained + deployed 2026-10-26. Supersedes `shrimp_snail_4tile.pt`: v1's
   misses were near-misses (boxes ~29% too tall, IoU 0.38-0.50 with the label)
   from low per-shrimp resolution, and the 10% trim excluded border shrimp.
   v2 cuts the trim to 5% and raises IMGSZ 512->640 so the larger tiles keep a
   HIGHER network resolution (letterbox scale 0.556 vs 0.500). Held-out
   class-0 F1 0.880 at its own profile (0.887 restricted to v1's 10%-trim
   region, vs v1's 0.847 there). ~1.1s/pass on the Pi 5 CPU. Selectable in the
   UI, not the default. Live path publishes class 0 only.
- `set_config(model_name)` applies a profile to module globals; unknown names
  fall back to the default with a warning. `SHRIMP_MODELS` = registry keys.
- Adding a model: registry entry + `switch_model()` allowed list + dropdown
  `<option>` in `optimized_stream.py` (see `add-model-to-dashboard` skill).

## Dedicated inference convention (2026-10-19)

Every fine-tuned tiled model ships inference tailored to its training layout.
A model whose geometry differs from the generic path (e.g. the 4-tile model's
edge trim) gets a named detect function registered in
`shrimp_tiled.DETECT_BY_MODEL`; `detect_for(name, model, img)` dispatches to
it (eval/mining/CLI use `detect_for`). The stateful live path (`update()`,
`focus_tile_indices`) applies the same profile — including the new `TRIM`
field (fraction cut from each frame edge before ROI+tiling) — via
`set_config()`. `effective_roi_frame()` returns the detectable region as frame
fractions (trim∘ROI) for eval GT exclusion. Legacy models keep the generic
`detect_tiled()` path (TRIM=0).

## Dataset: 2-class random crops

- Classes: 0=red_shrimp, 1=snail (`shrimp_tiled.CLASS_NAMES`); empty label file
  = negative crop.
- `pack_dataset.py --model <profile> [--mine-negatives <detector>]
  [--carve-eval]`: random crops at the profile's tile scale (resized to
  IMGSZ), 90% anchored on a box (shrimp or snail), 10% empty background.
  `CROPS_PER_FRAME=8`, `POSITIVE_P=0.90`. Output `shrimp_in_domain_<stem>/`,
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
- Model switch: `/api/switch_model` (allowed list in `switch_model()`),
  `set_config()` on switch/lazy-load.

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
