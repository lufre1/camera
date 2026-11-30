# Handsoff — session 2026-11-07 → 2026-11-09

## What was done this session

1. **Training run (plan Option A) — executed, not deployed.**
   Committed pending labels (`d9b33eb`), repacked dataset **v4** (522 frames → 5030 train crops incl. 50 re-mined hard negatives, train-only; 1284 val) and pushed as `lufre1/shrimp-in-domain-shrimp-snail-4tile-v2` v4. Edited `notebooks/shrimp/push_4tile_v2/` to a **fresh yolo11n 100-epoch cold start** (run name `shrimp_4tile_v4`, weights dataset removed from `kernel-metadata.json`, Roboflow key fallback preserved), pushed as kernel version 5 → COMPLETE in ~2h24m. Eval on the frozen 55-frame split: class-0 **F1 0.883 (P 0.939 / R 0.833)** vs live baseline 0.883 (P 0.914 / R 0.855) → delta 0.000, within noise → **not deployed**; live model stays `shrimp_snail_4tile_v2.pt`. Confirms: data volume is the lever, not retrain variants.

2. **Nightly auto-seed timer installed.**
   `/etc/systemd/system/auto_annotate.service` (oneshot, runs `/home/pi/cam/bin/python -u auto_annotate.py --only-missing --min-conf 0.30` from repo root) + `auto_annotate.timer` (daily 03:30, Persistent=true), enabled. Verified by self-test and by the real run: **Nov 09 03:30 seeded 59 new frames (559 boxes)**. Logs: `journalctl -u auto_annotate.service`.

3. **Viewer-independent periodic collector implemented** (`stream_app/detection.py`, commit `a587f8b`).
   New `_periodic_collect()` daemon thread (started in `start_background_threads`): every `COLLECT_INTERVAL_S = 600`s wakes the camera if asleep, captures, dark-gates, saves to `shrimp_dataset/raw/`, puts the camera back to sleep unless a viewer connected meanwhile. Shares `last_collect_ts` with the viewer path, so overall rate stays 1 frame/10 min. 36/36 tests pass. Verified live: unattended saves every ~10 min (Nov 8: 07:02–11:23; Nov 9: from 07:02), camera wakes/stops cleanly with zero viewers, survived a server reboot (service is enabled).

4. **Frame quality + lighting check (analysis only).**
   - Collector frames at 07:00 are good (disk rgb mean ~130, no clipping, sharpness ~90 — eval set spans 75–229).
   - **Gate calibration bug found, fix NOT applied:** the periodic path gates on raw `capture_array().mean()`, which reads ~40 points brighter than the saved JPEG (`/capture` reported 129.9 in-process, file on disk = 88.2). So dim midday frames (disk mean 57–62, sharpness ~29) passed the ≥100 gate on Nov 8 10:43–11:23. The viewer path (`maybe_collect`) is unaffected — it measures the decoded MJPEG frame.
   - "Lit" = total light at the sensor, daylight and artificial indistinguishable. Pattern over all raw frames: bright 07:00 (avg 136, morning daylight) and 18:00–21:00 (avg up to 140, max 229 — looks like tank light on an evening timer), dim 10:00–17:00 (overcast, avg ~93), night <100 → correctly skipped.

## Current state (Mon Nov 09, ~07:45)

- `shrimp_dataset/raw/`: **586 frames** (64 collected unattended since Nov 7). `labels/`: **584** (03:30 timer seeded 59). `git status` shows **uncommitted refinements** (`M` on older label txts — review edits made via `/label`); 2 raw frames still unlabeled.
- `python_camera_stream.service`: active. Live model unchanged, F1 0.883.
- Kaggle: dataset v4 live; kernel `lufre1/shrimp-yolo-finetune-4tile-v2` v5 COMPLETE; `best.pt` of the v4 run in `/tmp/opencode/kaggle_out_v4/` (not deployed).

## Open items / next steps

1. **Fix the dark-gate calibration** in `_periodic_collect`: measure the JPEG-encoded frame (e.g. `ok, buf = cv2.imencode(".jpg", bgr); cv2.imdecode(buf, cv2.IMREAD_COLOR).mean() < 100 → skip`) so the threshold matches what lands on disk, matching the viewer path. Also decide fate of the 5 dim Nov-8 frames (disk mean 57–62, below eval range): delete from `raw/` or keep (they'd become unverified negatives).
2. **Review seeded frames** in `/label`: mode `review` + the **⏳ needs proofread (auto-seeded)** checkbox lists only frames whose label was machine-seeded and not yet saved/skipped in the UI (manifest `shrimp_dataset/seeded.txt`, backfilled 2026-11-09 with 279 frames = annotated∩labels ∪ uncommitted labels; gitignored, never read by pack_dataset). Delete FPs, fix, click to add missed small shrimp, then Save/Skip — that drops the frame from the filter. Then `git add -f shrimp_dataset/labels/ && git commit` (includes the pending `M` refinements). Note: `auto_annotate.py` is now extend-only by default (`--overwrite` to opt out) and the nightly unit runs `--min-conf 0.30 --min-conf-snail 0.45` so seeds stop filling up with low-conf snail FPs.
3. **At 50–100+ verified new frames, rerun the staged loop:** `pack_dataset.py --model shrimp_snail_4tile_v2.pt --mine-negatives shrimp_snail_4tile_v2.pt` → `kaggle datasets version -p shrimp_in_domain_shrimp_snail_4tile_v2 -r zip -m "..."` → `kaggle kernels push -p notebooks/shrimp/push_4tile_v2` (already fresh-yolo11n) → poll `kaggle kernels status` → `eval_against_labels.py --model <best.pt> --model-config shrimp_snail_4tile_v2.pt` → deploy only if class-0 F1 > 0.883 + 0.02 (via `auto_deploy.py --kernel lufre1/shrimp-yolo-finetune-4tile-v2`, restart service).
4. Optional: dedup near-identical unattended frames before packing; optionally lower `COLLECT_INTERVAL_S` (600 s) for faster growth.
5. Guardrails: mined negatives train-only (never eval); eval split frozen at 55 frames; never commit `.pt`, raw images, or `notebooks/shrimp/push*/` (Roboflow key); CLI exits 0 on Kaggle failure — grep output for errors; kernel logs use `kaggle kernels logs` (plural).

## Quick reference

- Stream/collector logs: `journalctl -u python_camera_stream.service` (look for `[collector] saved ... (periodic)`)
- Seed log: `journalctl -u auto_annotate.service`; manual seed: `/home/pi/cam/bin/python auto_annotate.py --only-missing --min-conf 0.30`
- Tests: `/home/pi/cam/bin/python -m unittest discover -v` (36 tests, no camera/weights needed)
- Kernel: `lufre1/shrimp-yolo-finetune-4tile-v2` (source `notebooks/shrimp/push_4tile_v2/`); CLI `/home/pi/cam/bin/kaggle`
