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
