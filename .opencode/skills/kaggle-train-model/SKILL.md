---
name: kaggle-train-model
description: Use when pushing or re-running the Kaggle fine-tune kernel lufre1/shrimp-yolo-finetune-v2 — updating kernel-metadata.json dataset_sources, kaggle kernels push, polling status, and pulling logs on failure.
---

# Kaggle: train the shrimp model (kernel push)

Kernel: `lufre1/shrimp-yolo-finetune-v2` (private, GPU T4, internet on).
Source: `notebooks/shrimp/push_v2/` (`train_shrimp_v2.py` +
`kernel-metadata.json`). Kaggle CLI: `/home/pi/cam/bin/kaggle`.

## Runbook

1. Edit `dataset_sources` in `notebooks/shrimp/push_v2/kernel-metadata.json`:
   - in-domain dataset slug = the one just pushed
     (e.g. `lufre1/shrimp-in-domain-shrimp-red-416`);
   - base-weights dataset (`lufre1/shrimp-weights-v1`) only changes if the
     init weights change.
2. Push — this **auto-runs** the pushed version:
   `kaggle kernels push -p notebooks/shrimp/push_v2`
3. Poll: `kaggle kernels status lufre1/shrimp-yolo-finetune-v2`
   (full run is ~1-2 h on a T4; poll every few minutes).
4. On ERROR/FAILED: `kaggle kernels logs lufre1/shrimp-yolo-finetune-v2`
   (**plural** — singular `log` is an invalid command). Read the log and
   diagnose BEFORE changing anything.

## Gotchas (each cost a failed run)

- CLI-attached datasets mount at `/kaggle/input/datasets/<owner>/<slug>/...` —
  NOT `/kaggle/input/<slug>/`. The training script searches recursively and
  falls back to downloading with the kernel's own credentials
  (`enable_internet: true`), so a wrong path check alone kills the run.
- **Key trap**: `notebooks/shrimp/push_v2/train_shrimp_v2.py` contains the
  `ROBOFLOW_API_KEY` code fallback (this folder is git-ignored). NEVER
  `cp notebooks/shrimp/train_shrimp_v2.py` over it — the repo copy has no key
  and the copy wipes the fallback, so the next run dies on the missing key
  (this exact bug killed kernel v4). After any sync of the training script,
  re-apply the fallback in the push copy.
- `notebooks/shrimp/push*/` must never be committed.

## Post-training calibration (kernel v11+, automatic)

- The kernel runs a conf-threshold calibration inline right after training
  (section 5b of the push script) on the packed dataset's **VAL split only**
  — never the held-out eval/test split — and emits `calibrated_conf.json`
  next to `best.pt` in `/kaggle/working`. Check the `CALIBRATE BEST` line in
  the kernel log; auto_deploy picks the file up automatically.

## Verify

- `kaggle kernels status` reaches `COMPLETE` (then use the
  `kaggle-download-deploy` skill to fetch + deploy `best.pt` +
  `calibrated_conf.json`).
- On failure, the pulled log identifies the root cause before any retry.
