# Session Log — 2026-09-29

## Context
Raspberry Pi 5 tank camera shrimp detection. User reported undetected shrimp,
especially in the back of the tank (tiny objects). This session covered two
major workstreams: (1) per-model true-to-training inference + 8x1 retrain
prep, and (2) hard-negative mining.

## Workstream 1: Per-model tiling + 8x1 model prep (COMPLETE)

### Problem
- Live inference tiling (TILE_COLS/IMGSZ) was a single global in shrimp_tiled.py.
- The legacy model `shrimp_red_n.pt` was trained at 6x1 @ IMGSZ 512, but live
  inference had been swept down to IMGSZ 416 — a train/infer mismatch.
- Goal: train a new 8x1 @ 416 model and run it 8x1 @ 416 live, while keeping
  the legacy 6x1 @ 512 model runnable (per-model config).

### Changes made
- `shrimp_tiled.py`:
  - Added `MODEL_CONFIGS` registry keyed by model filename:
    - `shrimp_red_n.pt` -> 6x1 @ 512 (legacy, true to its training)
    - `shrimp_red_8x1.pt` -> 8x1 @ 416 (new)
  - Added `set_config(model_name)` that writes the profile onto module globals.
  - `DEFAULT_MODEL_CONFIG = "shrimp_red_8x1.pt"`; unknown models fall back to
    default with a warning.
  - Earlier in session: 8x1 tiling (TILE_COLS 6->8), tiny-box motion-gate
    exemption (MOTION_GATE_TINY_MAX=40), per-size confidence ladder
    (CONF_BY_SIZE=[(40,0.22),(inf,0.25)]).
- `optimized_stream.py`:
  - `SHRIMP_MODELS = set(shrimp_tiled.MODEL_CONFIGS.keys())` — any shrimp model
    activates the tiled pipeline.
  - `set_config(current_model_name)` called in: shrimp worker, /api/switch_model,
    and toggle_ai lazy-load.
  - Added `shrimp_red_8x1.pt` to allowed switch list + HTML dropdown.
  - NOTE: file had pre-existing uncommitted HTML/JS changes (CONF Comparison,
    setAIState, etc.) NOT made by me — left untouched.
- `eval_against_labels.py`: added `--model-config` (defaults to model filename)
  so each model is validated at its own true tiling.
- `auto_deploy.py`: added `--model-out` so new best.pt deploys to a chosen file
  (e.g. shrimp_red_8x1.pt) instead of overwriting legacy.
- `pack_dataset.py`: added `--model`/`--out` flags -> set_config before tiling;
  dataset id sanitized for Kaggle slugs (underscores -> hyphens).
- `.gitignore`: added `shrimp_in_domain_*/`.

### Dataset
- Packed + pushed 8x1@416 dataset: `lufre1/shrimp-in-domain-shrimp-red-8x1`
  (8 tiles/frame @ 400x576, 466 pos / 1542 neg train, 126 pos / 386 neg val).

### Training script updates (repo + push_v2, edited in place)
- `imgsz` 512 -> 416 (match live IMGSZ).
- Augmentations: mosaic=0.5, close_mosaic=10, copy_paste=0.4, degrees=5;
  kept hsv/fliplr/scale/translate conservative, perspective=0.
- lr0=0.005, cos_lr=True.
- Dataset pointer -> shrimp-in-domain-shrimp-red-8x1; kernel-metadata.json updated.
- CRITICAL: push_v2 copy retains ROBOFLOW_API_KEY fallback (verified intact).
  Only diff vs repo copy is the key section. Never `cp` repo over push_v2.

### Validation
- All modules compile.
- Legacy model evals at true config (6x1@512): F1=0.757 (P 0.709 R 0.812).
- Live update() path runs for both configs (6x1@512 and 8x1@416).
- New model `shrimp_red_8x1.pt` NOT yet trained (requires kernel push + run).

## Workstream 2: Hard-negative mining (IN PROGRESS)

### Problem
- Model false-positives on static tank background (eval --bucket showed FPs at
  cols 4-5, x~1600). Existing negatives are arbitrary empty tiles, not targeted.

### Decisions (user)
- Source: existing labeled frames' negative tiles + fully-negative frames only.
- Loop: one-pass now (mine -> retrain -> eval; re-mine manually later).
- Cap: conservative, 50 distinct FP locations per run.

### Changes made
- `mine_hard_negatives.py` (NEW): per-tile FP mining.
  - Tiles via pack_dataset._tile_frame (matches training layout).
  - Runs model per tile; a detection is an FP if best GT IoU < match_iou (0.5).
  - Dedup FPs by location (IoU >= loc_iou 0.5), keep highest-conf per location,
    cap at max_locations (50).
  - `--model` = detection model (default shrimp_red_n.pt, the current deployed).
  - `--tile-config` = tiling profile (defaults to --model); use the TARGET
    model's profile (shrimp_red_8x1.pt) so mined tiles match training layout
    even when mining with a different detection model.
  - Output: <out>/<model_stem>/train/{images,labels}/mined_XXXX.{jpg,txt} (empty
    label = negative) + mined_report.json.
- `pack_dataset.py` `build()`: added `mined_dir` param; merges mined negatives
  into TRAIN split only (never val/eval), counts as negatives, appends to desc.

### Tested
- Ran: `python mine_hard_negatives.py --model shrimp_red_n.pt --tile-config
  shrimp_red_8x1.pt` -> found 203 FP tiles across 69 locations, kept 50.
- Verified mined tiles are 320x576 (8x1@416 layout), labels empty, report sane.

### REMAINING (not yet done)
- Add `--mine-negatives <model>` CLI flag to pack_dataset.py main() that runs
  the miner then passes mined_dir to build().
- Pack + push updated 8x1 dataset with mined negatives.
- Retrain + deploy (requires kernel run).
- Validate before/after with eval --bucket.

## Open items / next steps
1. Finish pack_dataset.py --mine-negatives integration.
2. Push updated dataset with mined negatives.
3. Push training kernel, poll, download best.pt -> shrimp_red_8x1.pt.
4. Eval new vs legacy at their true configs; confirm FP drop.
5. Consider updating AGENTS.md with per-model config + mining notes.

## Notes / traps
- push_v2 has ROBOFLOW_API_KEY fallback — edit in place, never cp over it.
- Mined negatives must stay train-only (val/eval leakage would inflate metrics).
- shrimp_mined_neg/ and shrimp_in_domain_*/ are generated artifacts (git-ignored).
- js.txt is pre-existing untracked, not mine.

## Session 2 (resume, 2026-09-29)

Resumed from the REMAINING list above.

### Done
- `pack_dataset.py`: added `--mine-negatives <detector>` flag — runs
  `mine_hard_negatives.main(["--model", <detector>, "--tile-config", <--model>])`
  then passes `shrimp_mined_neg/<model-stem>` as `mined_dir` to `build()`.
  Also fixed a latent bug: `build()` used `glob.glob` without importing glob.
- `mine_hard_negatives.py`: `main(argv=None)` so pack_dataset can call it
  in-process.
- `.gitignore`: added `shrimp_mined_neg/` (was claimed ignored but wasn't).
- `AGENTS.md`: added "Per-model tiling config" + "Hard-negative mining"
  sections; git-hygiene list updated.

### Dataset v2 pushed (done)
- `pack_dataset.py --model shrimp_red_8x1.pt --mine-negatives shrimp_red_n.pt
  --push` completed: mined 203 FP tiles / 69 locs, kept 50 (deterministic);
  merged 50 into train. train 466 pos / 1592 neg, val 126 / 386 (unchanged —
  mined are train-only). Pushed as new version of
  `lufre1/shrimp-in-domain-shrimp-red-8x1` ("PUSHED to Kaggle", no error).

### Training (done)
- `kaggle kernels push -p notebooks/shrimp/push_v2` -> kernel v14, auto-ran,
  status COMPLETE. 100 epochs in 0.516 h, no errors. best.pt 5.44 MB, imgsz=416.
- Downloaded output to /tmp/opencode/kaggle_out_latest/, deployed as
  `shrimp_red_8x1.pt` (separate file; legacy shrimp_red_n.pt untouched; no
  service restart).

### Eval new vs legacy (done, held-out eval set)
- Legacy `shrimp_red_n.pt` @ 6x1@512: P 0.709 R 0.812 F1 0.757 (TP39 FP16 FN9)
- New `shrimp_red_8x1.pt` @ 8x1@416: P 0.765 R 0.812 F1 0.788 (TP39 FP12 FN9)
- F1 +0.031, precision +0.056, recall flat, FP 16 -> 12. Hard-negative mining
  cut the static-background FPs as intended. New model strictly better.

### Re-mine with new model (done)
- `mine_hard_negatives.py --model shrimp_red_8x1.pt --tile-config
  shrimp_red_8x1.pt`: FP tiles 203 -> 127, locations 69 -> 65, kept 50.
  New model's FPs spread across x-buckets 0-3 (left/mid of tile), none at the
  legacy cols 4-5 / x~1600 cluster — the static-FP hotspot is gone.
  Output staged at shrimp_mined_neg/shrimp_red_8x1/ for the next training pass.

### Deployed live (done, option 1 chosen)
- Accepted shrimp_red_8x1.pt (F1 0.788, FP 12). Switched the live stream's
  active model to it and updated /eval:
  - optimized_stream.py: `current_model_name` default -> shrimp_red_8x1.pt;
    `SHRIMP_MODEL` -> shrimp_red_8x1.pt; HTML dropdown `selected` moved to the
    8x1 option.
  - /eval: `NEW_MODEL_PATH` -> shrimp_red_8x1.pt, `OLD_MODEL_PATH` ->
    shrimp_red_n.pt (legacy, now 2nd-most-recent). The /eval/annotated route
    now calls `set_config(os.path.basename(model_path))` per layer so old
    tiles at 6x1@512 and new at 8x1@416 (fair before/after).
  - Service restarted, active; log confirms "Loading initial YOLO model:
    shrimp_red_8x1.pt". Live worker calls set_config(current_model_name) each
    pass -> 8 tiles @ 416 confirmed (TILE_COLS=8, IMGSZ=416).

### Next (optional)
- One more training pass with the freshly mined negatives
  (pack --mine-negatives shrimp_red_8x1.pt -> push -> kernel) if a further FP
  cut is wanted; otherwise the current model is accepted.

# Session — 2026-10-16

## Workstream 1: "How does the new (snail) model compare?" (analysis only)

User asked how the 2-class snail model performs vs the older 1-class models.
Finding: **the snail model was never trained — no comparison exists.**

- Kernel `lufre1/shrimp-yolo-finetune-v2` (v5, pushed 2026-10-15) is in
  **ERROR** state. Log: `KAGGLE_INPUT: ['shrimp-weights-416']` (only base
  weights mounted), then `403 Forbidden` on the download fallback, then
  `SystemExit: In-domain dataset not found`.
- Root cause: `lufre1/shrimp-in-domain-shrimp-snail-416` **does not exist on
  Kaggle** (403 via `kaggle datasets files`; the weights dataset resolves
  fine). It was never pushed, and the local pack folder
  `shrimp_in_domain_shrimp_snail_416/` is absent.
- `shrimp_snail_416.pt` is registered in MODEL_CONFIGS + UI dropdown but has
  NO weights — switching to it in the UI fails.
- TRAP: `shrimp_weights_416/best.pt` (cited in AGENTS.md as the snail model's
  weights) is byte-identical to `shrimp_red_416.pt` — it is the 1-class BASE
  weights uploaded for the fine-tune, not 2-class output.
- Measured data on record (41-image held-out eval, 8x2@416 profile), from
  `auto_deploy_diag.txt` (Oct 1):
  - `shrimp_red_8x1.pt`: P 0.667 R 0.774 F1 0.716
  - 416px 1-class (then-new): P 0.649 R 0.774 F1 0.706 (not deployed then)
  - Deployed default is `shrimp_red_416.pt` (Oct 2).
  - 416 1-class training-time val: mAP50 0.843 / mAP50-95 0.354.
- User chose "just the analysis" — no retrain was run.
- To actually answer "do snails help": pack the 2-class dataset (eval split
  already exists: 41 frames, 109 shrimp + 7 snail GT boxes), create the Kaggle
  dataset, push the v5 kernel, download best.pt, then
  `eval_against_labels.py` per-class on both models (headline = class-0 P/R/F1;
  "snails help" = class-0 precision up). Caveat: only 7 snail GTs in eval.

## Workstream 2: Public snail model for auto-annotation (BLOCKED)

Goal: use a public pretrained snail detector to auto-generate class-1 boxes on
tank frames; user refines in the existing /label UI.

- User rules: only touch label files that do NOT already contain a class-1
  line; user had already hand-labeled 68 snail boxes in 5 files
  (capture_2026-09-24_12-47-35, _12-51-40, _12-53-43, _12-55-43,
  capture_2026-10-16_09-45-14).
- /label UI already fully supports class 1 (T toggle, per-box class on save,
  review mode) — no UI work needed.
- Search (Roboflow Universe): correct endpoint is
  `api.roboflow.com/universe/search?api_key=...&q=...` — the plan's
  `api.roboflow.com/search` silently ignores `q` (returns football projects).
  6 queries (snail/ramshorn/nerite/pond snail/mystery snail/aquarium snail)
  -> 45 unique projects, 5 with deployed pretrained models (all CC BY 4.0):
  - `michael-px3on/snail-eggs` v5 — 135 imgs, yolov8n,
    [eggs, golden_apple_snail, snail_egg], 640 stretch — best domain match
  - `xiaobo/snail-bj1ab` v2 — 666 imgs, [stop, snail]
  - `cao-group-1/smart-snail` v1 — 621 imgs, yolov11n, [snail]
  - `b-thanakorn-saear/snail-gljvc` v2 — 45 imgs, [snail, worm]
  - `african-snail-2/african-snail-2` v1 — 7484 imgs, land snail (Achatina),
    rejected on domain
- BLOCKER A — weights unobtainable: `GET /{ws}/{proj}/{v}/ptFile` (the
  `version.models()[0].download()` path) -> HTTP 404 "missing permissions" for
  every candidate. Weight download is a Roboflow PREMIUM feature; this key
  (workspace `luca-freckmann`) lacks it.
- BLOCKER B — domain gap (decisive): all 4 testable candidates run via
  Roboflow hosted serverless inference on the 2 GT eval frames
  (capture_2026-09-24_13-14-04: 6 snail GTs; capture_2026-09-25_07-19-07: 1)
  -> **0/7 GT snails matched at conf 0.25 AND at conf 0.1**; only huge FP
  boxes (e.g. x 0.02->0.96). Public models are trained on close-up
  garden/freshwater snails, not ~40-60px glass snails in wide tank shots.
- Outcome: BLOCKED per plan's stop rule. No `snail_detector.pt`, no
  `snail_annotate.py`, no label files touched, nothing committed.
- Options offered to user (no choice yet):
  1. Bootstrap our own snail model via the Kaggle loop (recommended): pack
     snail-anchored crops from the user's labeled frames -> train small snail
     model -> use it as the auto-annotator -> user refines -> retrain.
     Bonus: shrimp model's mined hard-negatives are mostly snails = extra
     snail locations to label quickly.
  2. Try Hugging Face / other pretrained aquarium-snail YOLO (low odds).
  3. Skip auto-annotation; label snails by hand, go straight to the 2-class
     shrimp+snail train.

### Ready-to-use spec (written, never implemented): `snail_annotate.py`
- Args: --model (snail_detector.pt), --images-dir (shrimp_dataset/raw),
  --labels-dir (shrimp_dataset/labels), --min-conf 0.25, --imgsz 1280,
  --dry-run, --no-skip (ignore the already-has-snail rule; needed for the GT
  test since GT eval frames already contain class-1 lines).
- Per frame: skip if label file has a "1 " line (unless --no-skip); run model
  full-frame; take only the snail class (name contains "snail", or the single
  class); IoU-dedup 0.5; keep existing lines byte-identical, append class-1
  lines; atomic write; warn when creating a previously-unlabeled file (may
  also contain shrimp); preview to shrimp_dataset/annotated/ (class 0 red,
  class 1 green).
- GT gate before any real run: dry-run on the eval set must match >= 3 of the
  7 GT snails (IoU >= 0.3), else stop.

## Open items / next steps (2026-10-16)
1. User to pick: bootstrap snail model (opt 1) / HF search (opt 2) / manual
   only (opt 3).
2. 2-class shrimp+snail train still blocked on the missing Kaggle dataset
   `lufre1/shrimp-in-domain-shrimp-snail-416` (never pushed; local folder
   absent). Eval split is ready (41 frames, 109 shrimp + 7 snail GT).
3. If opt 1: snail-crop pack + Kaggle train + auto-annotate loop (spec above).

## Notes / traps (new)
- Roboflow pretrained-weight download is premium-gated (404 "missing
  permissions") on this account — do not plan around `ptFile` downloads.
- Roboflow search: use `api.roboflow.com/universe/search`, not
  `api.roboflow.com/search` (the latter ignores the query).
- Public snail models do NOT detect our tank snails (0/7 GT at conf 0.1) —
  domain gap is fundamental; in-domain bootstrapping is the only viable
  auto-annotation path.
- `shrimp_weights_416/best.pt` = base weights copy, NOT the 2-class model.
