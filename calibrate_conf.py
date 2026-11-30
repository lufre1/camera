#!/usr/bin/env python3
"""Calibrate the deployable confidence thresholds of a trained shrimp model.

RULE (hard requirement): calibration runs on the packed dataset's VAL split
ONLY — never on the held-out eval/test split (shrimp_dataset/eval*/), which
stays frozen for unbiased scoring.

The only thresholds the live/eval path actually applies are the per-class
ones (shrimp_tiled._finalize_dets: CONF_SHRIMP for class 0, CONF_SNAIL for
class 1; the CONF_BY_SIZE ladder is not applied there), so this script sweeps
exactly those two scalars.

Detection runs ONCE per val image at a very low conf (capturing every
candidate box + conf), then each (shrimp, snail) threshold combo is applied as
a cheap post-filter before IoU>=0.5 matching. The combo with the best
class-0 F1 wins (tiebreak: class-1 F1, then lower snail threshold). Emits a
JSON conf profile that eval_against_labels.py (--conf-profile), auto_deploy.py
and the live sidecar (<model>.conf.json) consume.

Two input modes:
  --dataset DIR      packed dataset root: uses DIR/val/images + DIR/val/labels,
                     single-shot inference per crop (a packed crop IS one tile
                     at the training scale). This is the mode the Kaggle
                     kernel uses right after training.
  --images/--labels  full frames (tiled inference via shrimp_tiled at the
                     --model-config profile, GT restricted to the effective
                     ROI) — e.g. the val frames reconstructed from a pack.

Usage:
    python3 calibrate_conf.py --model best.pt --dataset shrimp_in_domain_4tile_v7_verified \
        --out calibrated_conf.json
    python3 calibrate_conf.py --model shrimp_snail_4tile_v7.pt \
        --images <val frames> --labels <val labels> --max-images 300
"""
import argparse
import glob
import json
import os
import sys

import cv2
from ultralytics import YOLO

import shrimp_tiled
import eval_against_labels as E

MATCH_IOU = 0.5
LOWEST_CONF = 0.05          # collect every candidate box at this conf
GRID_SHRIMP = [round(0.20 + 0.05 * i, 2) for i in range(11)]   # 0.20..0.70
GRID_SNAIL = [round(0.10 + 0.05 * i, 2) for i in range(9)]     # 0.10..0.50


def collect_dataset_val(model, dataset, max_images=None):
    """{stem: (img, [gt (cls, box)], [dets])} for the packed dataset's val
    split. Dets are [conf, cls, x1, y1, x2, y2] in CROP pixels, collected at
    LOWEST_CONF with single-shot inference (the crop is already one tile)."""
    imgs = sorted(glob.glob(os.path.join(dataset, "val", "images", "*.jpg"))
                  + glob.glob(os.path.join(dataset, "val", "images", "*.png")))
    if max_images:
        imgs = imgs[:max_images]
    out = {}
    for p in imgs:
        img = cv2.imread(p)
        if img is None:
            continue
        H, W = img.shape[:2]
        stem = os.path.splitext(os.path.basename(p))[0]
        gts = E.load_gt(os.path.join(dataset, "val", "labels", stem + ".txt"),
                        W, H)
        r = model(img, imgsz=shrimp_tiled.IMGSZ, conf=LOWEST_CONF,
                  verbose=False)[0]
        dets = []
        if r.boxes is not None:
            for b in r.boxes:
                x1, y1, x2, y2 = (float(v) for v in b.xyxy[0].tolist())
                dets.append([float(b.conf[0]), int(b.cls[0]), x1, y1, x2, y2])
        out[stem] = (img, gts, dets)
    return out


def collect_frames(model, images, labels, model_config, max_images=None):
    """Same shape as collect_dataset_val but full-frame tiled inference at the
    model's profile, GT restricted to the effective ROI (what the live tiler
    can ever see)."""
    shrimp_tiled.set_config(model_config)
    roi = shrimp_tiled.effective_roi_frame()
    prof = shrimp_tiled._profile_from_globals()
    prof["CONF_SHRIMP"] = LOWEST_CONF
    prof["CONF_SNAIL"] = LOWEST_CONF
    files = sorted(glob.glob(os.path.join(images, "*.jpg"))
                   + glob.glob(os.path.join(images, "*.png"))
                   + glob.glob(os.path.join(images, "*.jpeg")))
    if max_images:
        files = files[:max_images]
    out = {}
    for p in files:
        img = cv2.imread(p)
        if img is None:
            continue
        H, W = img.shape[:2]
        stem = os.path.splitext(os.path.basename(p))[0]
        gts = E.load_gt(os.path.join(labels, stem + ".txt"), W, H, roi=roi)
        dets = shrimp_tiled._run_tiled(model, img, prof)
        out[stem] = (img, gts, dets)
    return out


def score(data, conf_shrimp, conf_snail):
    """Apply the per-class thresholds as a post-filter and aggregate per-class
    TP/FP/FN over all images. Returns {cls: [tp, fp, fn]}."""
    agg = {0: [0, 0, 0], 1: [0, 0, 0]}
    for _stem, (_img, gts, dets) in data.items():
        kept = [d for d in dets
                if d[0] >= (conf_shrimp if d[1] == 0 else conf_snail)]
        for cls in (0, 1):
            dcls = [d for d in kept if d[1] == cls]
            gcls = [box for (g, box) in gts if g == cls]
            tp, fp, fn, _ = E.match(dcls, gcls)
            agg[cls][0] += tp
            agg[cls][1] += fp
            agg[cls][2] += fn
    return agg


def prf(tp, fp, fn):
    p = tp / (tp + fp) if (tp + fp) else 0.0
    r = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", required=True, help="path to the .pt to calibrate")
    ap.add_argument("--dataset", default=None,
                    help="packed dataset root; calibrates on its val/ split "
                         "(crop mode). Mutually exclusive with --images.")
    ap.add_argument("--images", default=None, help="full-frame val images dir")
    ap.add_argument("--labels", default=None, help="full-frame val labels dir")
    ap.add_argument("--model-config", default="shrimp_snail_4tile_v7.pt",
                    help="tiling profile for frame mode / IMGSZ for crop mode")
    ap.add_argument("--out", default="calibrated_conf.json",
                    help="output JSON conf profile path")
    ap.add_argument("--max-images", type=int, default=None,
                    help="cap the number of val images (speed; kernel GPU can "
                         "take the full val split)")
    ap.add_argument("--grid-shrimp", default=None,
                    help="comma-separated conf grid for class 0 "
                         f"(default {GRID_SHRIMP[0]}..{GRID_SHRIMP[-1]} step 0.05)")
    ap.add_argument("--grid-snail", default=None,
                    help="comma-separated conf grid for class 1 "
                         f"(default {GRID_SNAIL[0]}..{GRID_SNAIL[-1]} step 0.05)")
    args = ap.parse_args()

    if args.dataset and args.images:
        print("use either --dataset or --images, not both")
        return 1
    if not args.dataset and not args.images:
        print("give --dataset <packed root> or --images/--labels")
        return 1

    shrimp_tiled.set_config(args.model_config)
    model = YOLO(args.model)
    if args.dataset:
        mode = f"packed-dataset val crops ({args.dataset}/val)"
        data = collect_dataset_val(model, args.dataset, args.max_images)
    else:
        mode = f"full frames tiled at profile {args.model_config}"
        data = collect_frames(model, args.images, args.labels or args.images,
                              args.model_config, args.max_images)
    if not data:
        print("no val images found")
        return 1
    n_gt = {0: sum(len([b for (g, b) in v[1] if g == 0]) for v in data.values()),
            1: sum(len([b for (g, b) in v[1] if g == 1]) for v in data.values())}
    print(f"calibrating on VAL ONLY: {len(data)} images, GT class0={n_gt[0]} "
          f"class1={n_gt[1]}  mode: {mode}", flush=True)

    grid_s = ([float(x) for x in args.grid_shrimp.split(",")]
              if args.grid_shrimp else GRID_SHRIMP)
    grid_n = ([float(x) for x in args.grid_snail.split(",")]
              if args.grid_snail else GRID_SNAIL)

    results = []
    for cs in grid_s:
        for cn in grid_n:
            agg = score(data, cs, cn)
            p0, r0, f0 = prf(*agg[0])
            p1, r1, f1 = prf(*agg[1])
            results.append({"CONF_SHRIMP": cs, "CONF_SNAIL": cn,
                            "class0": {"P": p0, "R": r0, "F1": f0,
                                       "TP": agg[0][0], "FP": agg[0][1],
                                       "FN": agg[0][2]},
                            "class1": {"P": p1, "R": r1, "F1": f1,
                                       "TP": agg[1][0], "FP": agg[1][1],
                                       "FN": agg[1][2]}})
        print(f"  swept CONF_SHRIMP={cs:.2f} ...", flush=True)

    # Objective: class-0 F1 (headline metric); tiebreak class-1 F1, then the
    # lower snail threshold (keeps snail recall when shrimp F1 ties).
    results.sort(key=lambda r: (r["class0"]["F1"], r["class1"]["F1"],
                                -r["CONF_SNAIL"]), reverse=True)
    best = results[0]
    print("\ntop 10 combos (class-0 F1 objective):")
    print(f"{'shrimp':>6} {'snail':>6} {'c0.P':>6} {'c0.R':>6} {'c0.F1':>6} "
          f"{'c1.F1':>6}  TP FP FN")
    for r in results[:10]:
        c0, c1 = r["class0"], r["class1"]
        print(f"{r['CONF_SHRIMP']:>6.2f} {r['CONF_SNAIL']:>6.2f} "
              f"{c0['P']:>6.3f} {c0['R']:>6.3f} {c0['F1']:>6.3f} {c1['F1']:>6.3f}  "
              f"{c0['TP']} {c0['FP']} {c0['FN']}")
    b = best
    print(f"\nBEST: CONF_SHRIMP={b['CONF_SHRIMP']:.2f} CONF_SNAIL={b['CONF_SNAIL']:.2f} "
          f"-> class-0 P={b['class0']['P']:.3f} R={b['class0']['R']:.3f} "
          f"F1={b['class0']['F1']:.3f} (TP={b['class0']['TP']} FP={b['class0']['FP']} "
          f"FN={b['class0']['FN']}), class-1 F1={b['class1']['F1']:.3f} on VAL")

    profile = {"CONF_SHRIMP": b["CONF_SHRIMP"], "CONF_SNAIL": b["CONF_SNAIL"]}
    out = {
        "model": os.path.basename(args.model),
        "model_config": args.model_config,
        "calibrated_on": "val split ONLY (never the held-out eval/test split)",
        "mode": mode,
        "n_val_images": len(data),
        "val_gt": {"class0": n_gt[0], "class1": n_gt[1]},
        "lowest_conf": LOWEST_CONF,
        "profile": profile,
        "best_val_metrics": {"class0": b["class0"], "class1": b["class1"]},
        "top_combos": results[:10],
    }
    with open(args.out, "w") as f:
        json.dump(out, f, indent=2)
    print(f"wrote conf profile -> {args.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
