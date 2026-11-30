---
name: kaggle-download-deploy
description: Use after the Kaggle kernel completes — download best.pt from kernel output and deploy it to the live stream with the eval gate (auto_deploy.py), or manually fetch kaggle kernels output.
---

# Kaggle: download best.pt + deploy to the live stream

Working dir `/home/pi/Desktop/camera`. Kaggle CLI: `/home/pi/cam/bin/kaggle`.
The live stream loads **bare filenames from the repo root**, so the deployed
`.pt` must land in `/home/pi/Desktop/camera/`.

## Runbook

1. Eval-gated deploy (preferred):
   `auto_deploy.py --model-out /home/pi/Desktop/camera/<name>.pt`
   - Defaults: `--kernel lufre1/shrimp-yolo-finetune-v2`,
     `--out-dir /tmp/opencode/kaggle_out_latest`, `--min-delta 0.0`,
     `--timeout 21600`.
   - What it does: evals the current model on the held-out split
     (`--eval-dir`, default `shrimp_dataset/eval2/`, profile
     `shrimp_snail_4tile_v7.pt`) -> polls `kaggle kernels status` ->
     `kaggle kernels output` -> locates `best.pt` + the kernel's
     `calibrated_conf.json` (conf thresholds calibrated on the packed VAL
     split only, never eval) -> evals the new model WITH that conf profile
     -> deploys ONLY if new F1 > baseline F1 + `--min-delta` (backs up the
     old weights to `<name>.pt.bak`, copies, also copies the conf profile
     to `<name>.pt.conf.json` which the live app applies as a sidecar,
     `sudo systemctl restart python_camera_stream.service`, verifies the
     service is active).
   - Log: `/tmp/opencode/auto_deploy.log`. If it skips the deploy, full eval
     output for both models goes to `auto_deploy_diag.txt`.
2. Manual fallback (if auto_deploy is not appropriate):
   `kaggle kernels output lufre1/shrimp-yolo-finetune-v2 -p <dir>`
   then copy `<dir>/best.pt` to the named file in the repo root.

## Verify

- The named `.pt` exists in the repo root (~5 MB) and loads
  (`YOLO("<name>.pt")` in `/home/pi/cam/bin/python`).
- `systemctl is-active python_camera_stream.service` -> `active`.
- The F1 delta is printed in the run output (or in the log).

## Next step

If the new model is not yet selectable in the UI, use the
`add-model-to-dashboard` skill (MODEL_CONFIGS + `MODEL_LABELS`; the switch
allowed list and dropdown are derived).
