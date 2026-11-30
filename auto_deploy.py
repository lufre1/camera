#!/usr/bin/env python3
"""Auto-deploy pipeline for the shrimp YOLO fine-tune kernel.

Steps:
  A. Eval the currently deployed model (shrimp_snail_4tile_v7.pt) on the held-out
     set (--eval-dir, default shrimp_dataset/eval2/) at its live conf profile
     -> baseline precision/recall/F1.
  B. Poll `kaggle kernels status <kernel>` every 60s (timeout --timeout,
     default 21600s) until
     COMPLETE; abort (with kernel logs) on ERROR/FAILED.
  C. Download kernel output to --out-dir and locate best.pt + the kernel's
     calibrated_conf.json (conf thresholds calibrated on the packed VAL split
     right after training — never on the eval split).
  D. Eval the new model (best.pt) on the held-out set, applying the
     val-calibrated conf profile if one was emitted.
  E. Deploy (backup -> copy -> service restart -> conf sidecar) only if new
     F1 is strictly greater than baseline F1 + --min-delta. Otherwise write
     full eval output for both models to auto_deploy_diag.txt.

Idempotent: safe to re-run for future kernel versions.
"""
import argparse
import glob
import os
import re
import shutil
import subprocess
import sys
import time
from datetime import datetime

REPO = os.path.dirname(os.path.abspath(__file__))
KAGGLE = "/home/pi/cam/bin/kaggle"
MODEL = os.path.join(REPO, "shrimp_snail_4tile_v7.pt")
BACKUP = MODEL + ".bak"
# Tiling profile to evaluate BOTH the baseline and the new model at. The new
# model is trained at the 4-tile v2 profile (2x2 @ 640, 5% trim), so the
# baseline must be evaluated at the same profile for an apples-to-apples
# F1 comparison.
MODEL_CONFIG = "shrimp_snail_4tile_v7.pt"
# Canonical held-out split since 2026-11-30: the larger stratified eval2/
# (legacy 55-frame eval/ stays for comparability; override with --eval-dir).
EVAL_DIR = os.path.join(REPO, "shrimp_dataset", "eval2")
DIAG = os.path.join(REPO, "auto_deploy_diag.txt")
LOG_PATH = "/tmp/opencode/auto_deploy.log"
SERVICE = "python_camera_stream.service"

SUMMARY_RE = re.compile(r"precision=(\S+)\s+recall=(\S+)\s+F1=(\S+)")


def log(msg: str) -> None:
    line = f"[{datetime.now().strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    os.makedirs(os.path.dirname(LOG_PATH), exist_ok=True)
    with open(LOG_PATH, "a") as f:
        f.write(line + "\n")


def run(cmd, timeout=1800):
    """Run a command, stream output to the log, return (rc, full_output)."""
    log("$ " + " ".join(cmd))
    proc = subprocess.run(cmd, cwd=REPO, capture_output=True, text=True,
                          timeout=timeout)
    out = (proc.stdout or "") + (("\n" + proc.stderr) if proc.stderr else "")
    for line in out.splitlines():
        log("    " + line)
    return proc.returncode, out


def eval_model(model_path: str, eval_dir: str, conf_profile: str = None) -> tuple:
    """Run eval_against_labels.py on the held-out set.
    conf_profile (optional): a val-calibrated conf profile JSON applied to
    this model's eval only (the baseline/live model is always measured at its
    live profile defaults, mirroring production). Calibration itself must
    have happened on the packed VAL split — never on this eval split.
    Returns (precision, recall, f1, full_output)."""
    cmd = [sys.executable, "eval_against_labels.py",
           "--model", model_path,
           "--model-config", MODEL_CONFIG,
           "--images", os.path.join(eval_dir, "images"),
           "--labels", os.path.join(eval_dir, "labels")]
    if conf_profile:
        cmd += ["--conf-profile", conf_profile]
    rc, out = run(cmd)
    if rc != 0:
        raise RuntimeError(f"eval failed (rc={rc}) for {model_path}")
    m = SUMMARY_RE.search(out)
    if not m:
        raise RuntimeError(f"could not parse summary line from eval of {model_path}")
    return float(m.group(1)), float(m.group(2)), float(m.group(3)), out


def wait_for_kernel(kernel: str, poll_s: int = 60, timeout_s: int = 21600) -> None:
    deadline = time.time() + timeout_s
    while True:
        rc, out = run([KAGGLE, "kernels", "status", kernel], timeout=120)
        if rc == 0 and "COMPLETE" in out:
            log(f"kernel {kernel} is COMPLETE")
            return
        if "ERROR" in out or "FAILED" in out:
            log(f"kernel {kernel} in error state; pulling logs")
            _, logs = run([KAGGLE, "kernels", "logs", kernel], timeout=120)
            log("kernel log (last 4000 chars):\n" + logs[-4000:])
            raise RuntimeError(f"kernel {kernel} failed")
        if time.time() > deadline:
            raise RuntimeError(f"timed out after {timeout_s}s waiting for {kernel}")
        log(f"kernel not complete yet; sleeping {poll_s}s")
        time.sleep(poll_s)


def find_best_pt(out_dir: str) -> str:
    cands = glob.glob(os.path.join(out_dir, "**", "best.pt"), recursive=True)
    if not cands:
        log(f"no best.pt under {out_dir}; directory contents:")
        for root, dirs, files in os.walk(out_dir):
            log(f"  {root}: {dirs + files}")
        raise RuntimeError("best.pt not found in kernel output")
    return max(cands, key=os.path.getmtime)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--kernel", default="lufre1/shrimp-yolo-finetune-v2")
    ap.add_argument("--out-dir", default="/tmp/opencode/kaggle_out_latest")
    ap.add_argument("--min-delta", type=float, default=0.0,
                    help="deploy if new F1 > baseline F1 + min_delta")
    ap.add_argument("--timeout", type=int, default=21600,
                    help="max seconds to wait for kernel completion (default 21600 = 6h)")
    ap.add_argument("--model-out", default=MODEL,
                    help="destination filename for the deployed best.pt "
                         "(default: the deployed shrimp_snail_4tile_v7.pt)")
    ap.add_argument("--eval-dir", default=EVAL_DIR,
                    help="held-out eval split dir (default: shrimp_dataset/eval2; "
                         "use shrimp_dataset/eval for the legacy 55-frame set)")
    ap.add_argument("--conf-profile", default=None,
                    help="val-calibrated conf profile JSON applied when "
                         "evaluating the NEW model (default: auto-discover "
                         "calibrated_conf.json in the kernel output dir). "
                         "The baseline is always measured at its live profile "
                         "defaults. Calibration must use the val split only.")
    args = ap.parse_args()

    model_out = args.model_out
    backup_out = model_out + ".bak"
    eval_dir = args.eval_dir
    if not os.path.isdir(os.path.join(eval_dir, "images")):
        raise RuntimeError(f"eval dir not found: {eval_dir}")
    log(f"=== auto_deploy start: kernel={args.kernel} out_dir={args.out_dir} "
        f"min_delta={args.min_delta} model_out={model_out} eval_dir={eval_dir} ===")

    # Step A: baseline eval of the currently deployed model (live profile
    # defaults — no conf profile, mirroring how it runs in production)
    log("Step A: eval current model (baseline)")
    base_p, base_r, base_f1, base_out = eval_model(MODEL, eval_dir)
    log(f"baseline: precision={base_p:.3f} recall={base_r:.3f} F1={base_f1:.3f}")

    # Step B: wait for kernel completion
    log("Step B: waiting for kernel completion")
    wait_for_kernel(args.kernel, timeout_s=args.timeout)

    # Step C: download kernel output and locate best.pt
    log("Step C: download kernel output")
    os.makedirs(args.out_dir, exist_ok=True)
    rc, _ = run([KAGGLE, "kernels", "output", args.kernel, "-p", args.out_dir],
                timeout=3600)
    if rc != 0:
        raise RuntimeError(f"kaggle kernels output failed (rc={rc})")
    best = find_best_pt(args.out_dir)
    log(f"new model: {best}")

    # Step C2: locate the val-calibrated conf profile emitted by the kernel
    # (calibrated on the packed VAL split after training, before any eval).
    conf_profile = args.conf_profile
    if conf_profile is None:
        cands = sorted(glob.glob(os.path.join(args.out_dir, "**",
                                               "calibrated_conf.json"),
                                 recursive=True))
        conf_profile = cands[0] if cands else None
    if conf_profile:
        log(f"val-calibrated conf profile for the new model: {conf_profile}")
    else:
        log("no calibrated_conf.json in kernel output; evaluating the new "
            "model at profile defaults")

    # Step D: eval the new model (with its val-calibrated conf profile)
    log("Step D: eval new model")
    new_p, new_r, new_f1, new_out = eval_model(best, eval_dir, conf_profile)
    log(f"new: precision={new_p:.3f} recall={new_r:.3f} F1={new_f1:.3f}")

    # Step E: deploy only on strict improvement
    if new_f1 > base_f1 + args.min_delta:
        log(f"Step E: new F1 {new_f1:.3f} > baseline {base_f1:.3f} + "
            f"{args.min_delta} -> DEPLOYING")
        if os.path.exists(model_out):
            shutil.copy2(model_out, backup_out)
            log(f"backed up current model to {backup_out}")
        shutil.copy2(best, model_out)
        log(f"copied {best} -> {model_out}")
        if conf_profile:
            # Ship the calibrated thresholds next to the model; the live app
            # applies them via the <model>.conf.json sidecar.
            sidecar = model_out + ".conf.json"
            shutil.copy2(conf_profile, sidecar)
            log(f"copied {conf_profile} -> {sidecar} (live conf sidecar)")
        rc, _ = run(["sudo", "systemctl", "restart", SERVICE], timeout=120)
        if rc != 0:
            raise RuntimeError(f"systemctl restart failed (rc={rc})")
        time.sleep(3)
        rc, state = run(["sudo", "systemctl", "is-active", SERVICE], timeout=60)
        state = state.strip()
        log(f"service state: {state}")
        if rc != 0 or state != "active":
            raise RuntimeError(f"service not active after restart: {state}")
        log("DEPLOYED")
    else:
        log(f"Step E: new F1 {new_f1:.3f} <= baseline {base_f1:.3f} + "
            f"{args.min_delta} -> NOT DEPLOYED")
        with open(DIAG, "w") as f:
            f.write(f"auto_deploy diagnostic\n"
                    f"kernel: {args.kernel}\n"
                    f"eval_dir: {eval_dir}\n"
                    f"baseline model: {MODEL}\n"
                    f"new model: {best}\n"
                    f"conf_profile (new model): {conf_profile}\n"
                    f"min_delta: {args.min_delta}\n\n"
                    f"=== BASELINE ({MODEL}) ===\n{base_out}\n"
                    f"=== NEW ({best}) ===\n{new_out}\n")
        log(f"diagnostics written to {DIAG}")
        log("NOT DEPLOYED")

    log("=== auto_deploy done ===")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except Exception as e:
        log(f"ABORT: {e}")
        sys.exit(1)
