#!/usr/bin/env python3
"""Auto-deploy pipeline for the shrimp YOLO fine-tune kernel.

Steps:
  A. Eval the currently deployed model (shrimp_red_n.pt) on the held-out
     set (shrimp_dataset/eval/) -> baseline precision/recall/F1.
  B. Poll `kaggle kernels status <kernel>` every 60s (timeout --timeout,
     default 21600s) until
     COMPLETE; abort (with kernel logs) on ERROR/FAILED.
  C. Download kernel output to --out-dir and locate best.pt.
  D. Eval the new model (best.pt) on the held-out set.
  E. Deploy (backup -> copy -> service restart) only if new F1 is strictly
     greater than baseline F1 + --min-delta. Otherwise write full eval
     output for both models to auto_deploy_diag.txt.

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
MODEL = os.path.join(REPO, "shrimp_red_416.pt")
BACKUP = MODEL + ".bak"
# Tiling profile to evaluate BOTH the baseline and the new model at. The new
# model is trained at the 416px profile, so the baseline must be evaluated at the
# same profile for an apples-to-apples F1 comparison (not the legacy 6x1).
MODEL_CONFIG = "shrimp_red_416.pt"
EVAL_IMAGES = os.path.join(REPO, "shrimp_dataset", "eval", "images")
EVAL_LABELS = os.path.join(REPO, "shrimp_dataset", "eval", "labels")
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


def eval_model(model_path: str) -> tuple:
    """Run eval_against_labels.py on the held-out set.
    Returns (precision, recall, f1, full_output)."""
    rc, out = run([sys.executable, "eval_against_labels.py",
                   "--model", model_path,
                   "--model-config", MODEL_CONFIG,
                   "--images", EVAL_IMAGES, "--labels", EVAL_LABELS])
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
                         "(default: shrimp_red_n.pt; use shrimp_red_416.pt to "
                         "deploy the new 416px model as a separate file)")
    args = ap.parse_args()

    model_out = args.model_out
    backup_out = model_out + ".bak"
    log(f"=== auto_deploy start: kernel={args.kernel} out_dir={args.out_dir} "
        f"min_delta={args.min_delta} model_out={model_out} ===")

    # Step A: baseline eval of the currently deployed model
    log("Step A: eval current model (baseline)")
    base_p, base_r, base_f1, base_out = eval_model(MODEL)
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

    # Step D: eval the new model
    log("Step D: eval new model")
    new_p, new_r, new_f1, new_out = eval_model(best)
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
                    f"baseline model: {MODEL}\n"
                    f"new model: {best}\n"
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
