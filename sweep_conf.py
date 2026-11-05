#!/usr/bin/env python3
"""Sweep the per-size confidence ladder (CONF_BY_SIZE) to maximize F1 on the
held-out eval set, for one or more models.

Runs detection ONCE per image at the lowest confidence (capturing every
candidate box + its conf), then applies each threshold ladder as a cheap
post-filter before matching. This makes the sweep fast (one model pass per
image instead of one per threshold combo).

Usage:
    python3 sweep_conf.py --model shrimp_snail_4tile_v2.pt
    python3 sweep_conf.py --model shrimp_snail_4tile_v2.pt /tmp/opencode/kaggle_out_latest/best.pt
"""
import argparse
import glob
import os
import sys

import cv2
from ultralytics import YOLO
import shrimp_tiled
import eval_against_labels as E

MATCH_IOU = 0.5
LOWEST_CONF = 0.05


def load_all_gt(images, labels):
    """Return {stem: (img, [gt_boxes])} for every eval image."""
    out = {}
    for p in sorted(glob.glob(os.path.join(images, "*.jpg"))
                    + glob.glob(os.path.join(images, "*.png"))
                    + glob.glob(os.path.join(images, "*.jpeg"))):
        img = cv2.imread(p)
        if img is None:
            continue
        H, W = img.shape[:2]
        stem = os.path.splitext(os.path.basename(p))[0]
        roi = (shrimp_tiled.ROI_TL[0], shrimp_tiled.ROI_TL[1],
               shrimp_tiled.ROI_BR[0], shrimp_tiled.ROI_BR[1])
        gts = E.load_gt(os.path.join(labels, stem + ".txt"), W, H, roi=roi)
        out[stem] = (img, gts)
    return out


def collect_all(model, data):
    """Run detection once per image at LOWEST_CONF; return {stem: [dets]} where
    each det is [conf, cls, x1, y1, x2, y2] (full-frame px)."""
    out = {}
    for stem, (img, _gts) in data.items():
        shrimp_tiled.CONF_BY_SIZE = [(float("inf"), LOWEST_CONF)]
        shrimp_tiled.CONF_MIN = LOWEST_CONF
        out[stem] = shrimp_tiled.detect_tiled(model, img)
    return out


def filter_and_match(all_dets, data, tiny_conf, big_conf):
    """Apply the ladder (tiny<40 -> tiny_conf, else -> big_conf) as a post-filter
    on the already-collected detections, then match and aggregate."""
    tp = fp = fn = 0
    for stem, (img, gts) in data.items():
        dets = []
        for d in all_dets[stem]:
            conf, cls, x1, y1, x2, y2 = d
            min_side = min(y2 - y1, x2 - x1)
            bar = tiny_conf if min_side < 40 else big_conf
            if conf >= bar:
                dets.append(d)
        t, f, n, _ = E.match(dets, gts)
        tp += t
        fp += f
        fn += n
    prec = tp / (tp + fp) if (tp + fp) else 0.0
    rec = tp / (tp + fn) if (tp + fn) else 0.0
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else 0.0
    return prec, rec, f1, tp, fp, fn


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", nargs="+", required=True,
                    help="model path(s) to sweep")
    ap.add_argument("--images", default="shrimp_dataset/eval/images")
    ap.add_argument("--labels", default="shrimp_dataset/eval/labels")
    ap.add_argument("--model-config", default="shrimp_snail_4tile_v2.pt",
                    help="tiling profile to evaluate at")
    args = ap.parse_args()

    shrimp_tiled.set_config(args.model_config)
    data = load_all_gt(args.images, args.labels)
    print(f"eval images: {len(data)}  (profile: {args.model_config})", flush=True)

    tiny_grid = [0.10, 0.15, 0.20, 0.22, 0.25, 0.30, 0.35, 0.40]
    big_grid = [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45, 0.50]

    for mp in args.model:
        model = YOLO(mp)
        print(f"collecting detections for {os.path.basename(mp)} ...", flush=True)
        all_dets = collect_all(model, data)
        best = None
        print(f"\n=== {os.path.basename(mp)} ===")
        print(f"{'tiny':>5} {'big':>5} {'prec':>6} {'rec':>6} {'F1':>6}  TP FP FN")
        for tc in tiny_grid:
            for bc in big_grid:
                prec, rec, f1, tp, fp, fn = filter_and_match(all_dets, data, tc, bc)
                if best is None or f1 > best[0]:
                    best = (f1, tc, bc, prec, rec, tp, fp, fn)
                print(f"{tc:>5.2f} {bc:>5.2f} {prec:>6.3f} {rec:>6.3f} {f1:>6.3f}  "
                      f"{tp} {fp} {fn}", flush=True)
        f1, tc, bc, prec, rec, tp, fp, fn = best
        print(f"BEST: tiny={tc:.2f} big={bc:.2f} -> prec={prec:.3f} rec={rec:.3f} "
              f"F1={f1:.3f} (TP={tp} FP={fp} FN={fn})", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
