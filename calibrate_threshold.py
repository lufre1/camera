#!/usr/bin/env python3
"""Calibrate the auto-annotation confidence threshold against human labels.

Runs the deployed shrimp model (tiled, via shrimp_tiled.detect_tiled) over the
human-labeled frames in shrimp_dataset/raw/, then sweeps a post-filter
confidence threshold T and reports precision / recall / frames-needing-zero-
edits per T. Also renders a handful of example frames (labeled disagreements +
unlabeled crowded/sparse/zero) at a few candidate T values for visual review.

Read-only on the dataset: it never writes to labels/. Example images go to
shrimp_dataset/label_review/ (gitignored).

Usage:
    python calibrate_threshold.py [--render 0.40 0.55 0.70] [--unlabeled-sample 20]
"""
import argparse
import glob
import os
import random

import cv2
from ultralytics import YOLO

import shrimp_tiled

ROOT = "shrimp_dataset"
MODEL = "shrimp_snail_4tile_v2.pt"
SWEEP = [0.30, 0.35, 0.40, 0.45, 0.50, 0.60, 0.70, 0.80]
IOU_MATCH = 0.5
REVIEW_DIR = f"{ROOT}/label_review"


def load_gt(label_path, W, H):
    """YOLO '0 cx cy w h' lines -> list of [x1, y1, x2, y2] pixel boxes."""
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    with open(label_path) as f:
        for line in f:
            p = line.split()
            if len(p) < 5:
                continue
            cx, cy, w, h = (float(v) for v in p[1:5])
            boxes.append([(cx - w / 2) * W, (cy - h / 2) * H,
                          (cx + w / 2) * W, (cy + h / 2) * H])
    return boxes


def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match(preds, gts):
    """Greedy IoU matching (preds sorted by conf desc).

    preds: [conf, x1, y1, x2, y2]; gts: [x1, y1, x2, y2].
    Returns (matched_preds, matched_gts).
    """
    used = set()
    matched = 0
    for i in sorted(range(len(preds)), key=lambda i: -preds[i][0]):
        px = preds[i][1:]
        best, best_v = -1, 0.0
        for j, g in enumerate(gts):
            if j in used:
                continue
            v = iou(px, g)
            if v > best_v:
                best, best_v = j, v
        if best >= 0 and best_v >= IOU_MATCH:
            used.add(best)
            matched += 1
    return matched, len(used)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--render", nargs="*", type=float, default=[0.40, 0.55, 0.70],
                    help="candidate T values to render example frames for")
    ap.add_argument("--unlabeled-sample", type=int, default=20,
                    help="how many unlabeled frames to infer over for examples")
    args = ap.parse_args()

    shrimp_tiled.set_config(MODEL)
    model = YOLO(MODEL)

    raw = sorted(glob.glob(f"{ROOT}/raw/*.jpg"))
    labeled, unlabeled = [], []
    for p in raw:
        name = os.path.splitext(os.path.basename(p))[0]
        (labeled if os.path.exists(f"{ROOT}/labels/{name}.txt") else unlabeled).append((p, name))
    print(f"model={MODEL}  labeled={len(labeled)}  unlabeled={len(unlabeled)}")

    # --- inference over labeled frames (for the metrics table) ---
    data = []  # (name, path, model_boxes, gt_boxes)
    for idx, (p, name) in enumerate(labeled):
        img = cv2.imread(p)
        if img is None:
            print(f"unreadable: {p}")
            continue
        H, W = img.shape[:2]
        dets = shrimp_tiled.detect_tiled(model, img)
        mb = [[c, x1, y1, x2, y2] for c, _cls, x1, y1, x2, y2 in dets]
        data.append((name, p, mb, load_gt(f"{ROOT}/labels/{name}.txt", W, H)))
        if (idx + 1) % 25 == 0:
            print(f"  labeled {idx + 1}/{len(labeled)}", flush=True)

    # --- inference over a sample of unlabeled frames (for examples) ---
    random.seed(0)
    unsample = random.sample(unlabeled, min(args.unlabeled_sample, len(unlabeled)))
    undata = []  # (name, path, model_boxes)
    for p, name in unsample:
        img = cv2.imread(p)
        if img is None:
            continue
        dets = shrimp_tiled.detect_tiled(model, img)
        undata.append((name, p, [[c, x1, y1, x2, y2] for c, _cls, x1, y1, x2, y2 in dets]))
    print(f"inference done: {len(data)} labeled + {len(undata)} unlabeled")

    # --- sweep ---
    print(f"\n{'T':>5} {'prec':>6} {'rec':>6} {'zero-edit':>10} {'#boxes':>8} {'frames':>7}")
    for T in SWEEP:
        tp = fp = fn = zero = nboxes = 0
        for name, p, mb, gt in data:
            preds = [b for b in mb if b[0] >= T]
            nboxes += len(preds)
            mp, mg = match(preds, gt)
            tp += mp
            fp += len(preds) - mp
            fn += len(gt) - mg
            if len(preds) == len(gt) and mp == len(preds):
                zero += 1
        prec = tp / (tp + fp) if (tp + fp) else 0.0
        rec = tp / (tp + fn) if (tp + fn) else 0.0
        print(f"{T:>5.2f} {prec:>6.3f} {rec:>6.3f} {zero:>10} {nboxes:>8} {len(data):>7}")

    # --- render examples ---
    os.makedirs(REVIEW_DIR, exist_ok=True)
    # labeled frames where the model disagrees most with the human label
    def disagree_score(item):
        name, p, mb, gt = item
        preds = [b for b in mb if b[0] >= min(args.render)]
        mp, mg = match(preds, gt)
        return (len(preds) - mp) + (len(gt) - mg)  # FPs + FNs
    dis = sorted(data, key=disagree_score, reverse=True)[:5]
    # unlabeled: 1 crowded, 1 sparse, 1 zero, rest random
    by_count = sorted(undata, key=lambda u: len(u[2]), reverse=True)
    crowded = by_count[0] if by_count and len(by_count[0][2]) > 0 else None
    zero = next((u for u in by_count if len(u[2]) == 0), None)
    sparse = next((u for u in reversed(by_count) if 0 < len(u[2]) <= 2), None)
    picks = [u for u in (crowded, sparse, zero) if u]
    for u in by_count:
        if len(picks) >= 5:
            break
        if u not in picks:
            picks.append(u)
    picks = picks[:5]

    def render(name, path, boxes_by_t, tag):
        img = cv2.imread(path)
        H, W = img.shape[:2]
        scale = 900.0 / W
        small = cv2.resize(img, (900, int(H * scale)))
        panels = []
        for T in args.render:
            dets = [[c, 0, x1 * scale, y1 * scale, x2 * scale, y2 * scale]
                    for c, x1, y1, x2, y2 in boxes_by_t[T]]
            panels.append(shrimp_tiled.annotate(small, dets))
        # stack panels vertically with a T label
        labeled_panels = []
        for T, pan in zip(args.render, panels):
            cv2.putText(pan, f"T={T:.2f}", (10, 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, (255, 255, 0), 2)
            labeled_panels.append(pan)
        sheet = cv2.vconcat(labeled_panels)
        out = f"{REVIEW_DIR}/{tag}_{name}.jpg"
        cv2.imwrite(out, sheet)
        return out

    written = []
    for name, p, mb, gt in dis:
        bbt = {T: [b for b in mb if b[0] >= T] for T in args.render}
        written.append(render(name, p, bbt, "labeled"))
    for name, p, mb in picks:
        bbt = {T: [b for b in mb if b[0] >= T] for T in args.render}
        written.append(render(name, p, bbt, "unlabeled"))
    print(f"\nrendered {len(written)} example sheets -> {REVIEW_DIR}/")
    for w in written:
        print(f"  {w}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
