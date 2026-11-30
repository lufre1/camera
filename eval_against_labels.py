#!/usr/bin/env python3
"""Evaluate a shrimp model against hand-labeled ground truth (held-out eval set).

Runs the same tiled pipeline as the live stream (shrimp_tiled.detect_tiled)
over every image in --images, matches detections to GT boxes with IoU >= 0.5
(greedy, one-to-one), and reports per-image TP/FP/FN plus aggregate
precision/recall/F1.

Usage:
    python eval_against_labels.py --model best.pt
    python eval_against_labels.py --model best.pt --conf-profile calibrated_conf.json

Defaults to the larger stratified split shrimp_dataset/eval2/ when present
(legacy shrimp_dataset/eval/ otherwise); override with --images/--labels.
--conf-profile applies a val-calibrated threshold profile (calibrate_conf.py
output) — calibration must only ever run on the val split, never on this
eval/test split.
"""
import argparse
import glob
import os

import cv2
from ultralytics import YOLO
import shrimp_tiled

MATCH_IOU = 0.5


def default_eval_dir(kind):
    """Default eval split directory for images/labels: the larger stratified
    shrimp_dataset/eval2/ when it exists (canonical since 2026-11-30), else
    the legacy 55-frame shrimp_dataset/eval/."""
    d = os.path.join("shrimp_dataset", "eval2", kind)
    if os.path.isdir(d):
        return d
    return os.path.join("shrimp_dataset", "eval", kind)


def load_gt(label_path, W, H, roi=None):
    """YOLO label file (class cx cy w h, normalized) -> list of (cls, box).

    box is (x1, y1, x2, y2) in full-frame pixels. If roi=(l, t, r, b) fractions
    of the frame is given, boxes whose CENTER falls outside the ROI are excluded.
    The live tiler (shrimp_tiled) only ever sees the ROI, so a box centered above
    it is structurally undetectable and counting it as a false negative would
    unfairly deflate recall.
    """
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    if roi is not None:
        l, t, r, b = roi
        rx0, ry0 = l * W, t * H
        rx1, ry1 = r * W, b * H
    with open(label_path) as f:
        for line in f:
            parts = line.split()
            if len(parts) < 5:
                continue
            cls, cx, cy, w, h = (float(v) for v in parts[:5])
            if roi is not None:
                px, py = cx * W, cy * H
                if not (rx0 <= px < rx1 and ry0 <= py < ry1):
                    continue
            boxes.append((int(cls),
                          ((cx - w / 2) * W, (cy - h / 2) * H,
                           (cx + w / 2) * W, (cy + h / 2) * H)))
    return boxes


def match(dets, gts):
    """Greedy one-to-one matching by IoU >= MATCH_IOU.

    Returns (tp, fp, fn, matched_gt) where matched_gt is the set of GT indices
    that were matched (used for FN bucketing)."""
    det_boxes = [(d[2], d[3], d[4], d[5]) for d in dets]
    pairs = []
    for di, db in enumerate(det_boxes):
        for gi, gb in enumerate(gts):
            iou = shrimp_tiled._iou(db, gb)
            if iou >= MATCH_IOU:
                pairs.append((iou, di, gi))
    pairs.sort(reverse=True)
    used_d, used_g = set(), set()
    tp = 0
    for iou, di, gi in pairs:
        if di in used_d or gi in used_g:
            continue
        used_d.add(di)
        used_g.add(gi)
        tp += 1
    return tp, len(dets) - tp, len(gts) - tp, used_g


def size_bucket(min_side):
    """Bucket a box's min-side (px) into tiny/small/big for FN analysis."""
    if min_side < 40:
        return "tiny<40"
    if min_side < 80:
        return "small40-80"
    return "big>80"


def tile_col_of(cx, W):
    """Which tiler column (0-based) a box center falls in, given the live ROI."""
    x0 = int(W * shrimp_tiled.ROI_TL[0])
    x1 = int(W * shrimp_tiled.ROI_BR[0])
    rw = x1 - x0
    col = int((cx - x0) / (rw / shrimp_tiled.TILE_COLS))
    return max(0, min(shrimp_tiled.TILE_COLS - 1, col))


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--model", default="shrimp_snail_4tile_v7.pt")
    ap.add_argument("--images", default=default_eval_dir("images"))
    ap.add_argument("--labels", default=default_eval_dir("labels"))
    ap.add_argument("--conf-profile", default=None,
                    help="calibrated conf profile JSON (calibrate_conf.py "
                         "output; e.g. calibrated on the packed VAL split) to "
                         "apply as the per-class conf thresholds during this "
                         "eval. Without it, the active profile's defaults are "
                         "used. NOTE: the profile itself must have been "
                         "calibrated on the VAL split only — never on this "
                         "eval/test split.")
    ap.add_argument("--roi", type=float, nargs=4,
                    metavar=("L", "T", "R", "B"), default=None,
                    help="override ROI as fractions of frame (left top right bottom)")
    ap.add_argument("--restrict-roi", type=float, nargs=4,
                    metavar=("L", "T", "R", "B"), default=None,
                    help="evaluate ONLY within this frame-fraction region: GT "
                         "boxes and detections centered outside it are ignored "
                         "(unlike --roi, it does NOT change the model's tiling). "
                         "Use the same region for every model for a fair "
                         "apples-to-apples comparison.")
    ap.add_argument("--bucket", action="store_true",
                    help="also bucket false negatives by (tile column, box size) "
                         "to show where misses concentrate")
    ap.add_argument("--model-config", default=None,
                    help="tiling profile name (a key of shrimp_tiled.MODEL_CONFIGS) "
                         "to evaluate with; defaults to the model filename so each "
                         "model is validated at its own true tiling")
    args = ap.parse_args()

    # Match the tiling layout to the model being evaluated (per-model config),
    # so inference is true to that model's training. Defaults to the model name.
    shrimp_tiled.set_config(args.model_config or args.model)

    if args.conf_profile:
        prof = shrimp_tiled.load_conf_profile(args.conf_profile)
        shrimp_tiled.apply_conf_profile(prof)
        print(f"applying calibrated conf profile {args.conf_profile}: "
              f"CONF_SHRIMP={prof['CONF_SHRIMP']} "
              f"CONF_SNAIL={prof.get('CONF_SNAIL')}", flush=True)

    if args.roi is not None:
        l, t, r, b = args.roi
        shrimp_tiled.ROI_TL = (l, t)
        shrimp_tiled.ROI_BR = (r, b)

    # The live tiler only ever sees the effective region (profile TRIM + ROI),
    # so GT boxes centered outside it are structurally undetectable and are
    # excluded from the FN count.
    roi = shrimp_tiled.effective_roi_frame()
    # --restrict-roi: judge every model on the SAME region (fair comparison).
    # It overrides the GT-exclusion region AND filters detections to it, but
    # leaves the model's tiling untouched (each model still tiles at its own
    # true layout).
    restrict = tuple(args.restrict_roi) if args.restrict_roi is not None else None
    if restrict is not None:
        roi = restrict

    model = YOLO(args.model)
    files = sorted(glob.glob(os.path.join(args.images, "*.jpg"))
                   + glob.glob(os.path.join(args.images, "*.png"))
                   + glob.glob(os.path.join(args.images, "*.jpeg")))
    if not files:
        print(f"no images found in {args.images}")
        return 1

    per_class = {0: [0, 0, 0], 1: [0, 0, 0]}  # cls -> [tp, fp, fn]
    tot_excl = 0
    fn_buckets = {}   # (tile_col, size_bucket) -> count of false negatives
    for p in files:
        img = cv2.imread(p)
        if img is None:
            print(f"cannot read {p}")
            continue
        H, W = img.shape[:2]
        stem = os.path.splitext(os.path.basename(p))[0]
        # Dispatch to the model's dedicated inference when it has one
        # (DETECT_BY_MODEL); legacy models run the generic active-profile path.
        dets = shrimp_tiled.detect_for(args.model, model, img)
        if restrict is not None:
            # Drop dets centered outside the common region so they neither
            # match GT nor count as FP (the model may still tile there).
            l, t, r, b = restrict
            rx0, ry0, rx1, ry1 = l * W, t * H, r * W, b * H
            dets = [d for d in dets
                    if rx0 <= (d[2] + d[4]) / 2 < rx1
                    and ry0 <= (d[3] + d[5]) / 2 < ry1]
        all_gts = load_gt(os.path.join(args.labels, stem + ".txt"), W, H)
        gts = load_gt(os.path.join(args.labels, stem + ".txt"), W, H, roi=roi)
        tot_excl += len(all_gts) - len(gts)
        line = f"{stem}: {len(dets)} det, {len(gts)} gt"
        for cls in (0, 1):
            dets_cls = [d for d in dets if d[1] == cls]
            gts_cls = [box for (gcls, box) in gts if gcls == cls]
            tp, fp, fn, matched_gt = match(dets_cls, gts_cls)
            per_class[cls][0] += tp
            per_class[cls][1] += fp
            per_class[cls][2] += fn
            line += (f"  [{shrimp_tiled.CLASS_NAMES.get(cls, cls)} "
                     f"TP={tp} FP={fp} FN={fn}]")
            if args.bucket:
                for gi, (bx1, by1, bx2, by2) in enumerate(gts_cls):
                    if gi in matched_gt:
                        continue
                    cx = (bx1 + bx2) / 2.0
                    ms = min(bx2 - bx1, by2 - by1)
                    key = (tile_col_of(cx, W), size_bucket(ms))
                    fn_buckets[key] = fn_buckets.get(key, 0) + 1
        print(line)

    # Headline metric = class 0 (shrimp), the primary detection target.
    tot_tp, tot_fp, tot_fn = per_class[0]
    prec = tot_tp / (tot_tp + tot_fp) if (tot_tp + tot_fp) else float("nan")
    rec = tot_tp / (tot_tp + tot_fn) if (tot_tp + tot_fn) else float("nan")
    f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else float("nan")
    print("\n=== SUMMARY (shrimp, class 0) ===")
    print(f"images: {len(files)}   TP={tot_tp} FP={tot_fp} FN={tot_fn}"
          f"  (GT excluded outside ROI: {tot_excl})")
    print(f"precision={prec:.3f}  recall={rec:.3f}  F1={f1:.3f}")
    for cls in (0, 1):
        tp, fp, fn = per_class[cls]
        p_ = tp / (tp + fp) if (tp + fp) else float("nan")
        r_ = tp / (tp + fn) if (tp + fn) else float("nan")
        f1_ = 2 * p_ * r_ / (p_ + r_) if (p_ + r_) else float("nan")
        print(f"  class {cls} ({shrimp_tiled.CLASS_NAMES.get(cls, cls)}): "
              f"TP={tp} FP={fp} FN={fn}  P={p_:.3f} R={r_:.3f} F1={f1_:.3f}")
    if args.bucket:
        print("\n=== FN by (tile col, size) ===")
        for col in range(shrimp_tiled.TILE_COLS):
            for sb in ("tiny<40", "small40-80", "big>80"):
                n = fn_buckets.get((col, sb), 0)
                if n:
                    print(f"  tile col {col}: {sb} -> {n} FN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
