#!/usr/bin/env python3
"""Evaluate the LIVE temporal shrimp pipeline on a recorded clip.

The held-out eval set (shrimp_dataset/eval/) is stills ~10 min apart, so the
stateless eval_against_labels.py cannot exercise the live temporal path: the
EMA background model in shrimp_tiled.update() and the Phase 1.4 tracker need
contiguous frames to mean anything. This script runs the FULL live pipeline
over a clip (captured by capture_clip.py) in order:

    per frame: shrimp_tiled.update(state, model, img)   # motion gate + registry
               -> shrimp_tiled.track_update(track, dets)  # temporal tracking
    final boxes per frame are matched to that frame's GT (IoU >= 0.5).

It reports per-frame TP/FP/FN and aggregate precision/recall/F1, plus the
stateless result (detect_tiled per frame, no tracker) for the same clip so the
delta from the temporal path is explicit.

Usage:
    python eval_temporal.py --model shrimp_snail_4tile_v2.pt --clip shrimp_dataset/clips/clip_X
    python eval_temporal.py --model shrimp_snail_4tile_v2.pt \
        --images <dir> --labels <dir> --model-config shrimp_snail_4tile_v2.pt
"""
import argparse
import glob
import os

import cv2
from ultralytics import YOLO

import shrimp_tiled
import eval_against_labels

MATCH_IOU = 0.5


def load_gt(label_path, W, H, roi):
    """GT pixel boxes for a frame, ROI-filtered (reuse eval_against_labels)."""
    return eval_against_labels.load_gt(label_path, W, H, roi=roi)


def run_pipeline(model, img, state, track):
    """One live pass: gated detection + temporal tracking. Returns final boxes."""
    dets = shrimp_tiled.update(state, model, img)
    return shrimp_tiled.track_update(track, dets)


def run_stateless(model, img):
    """Stateless comparison: detect_tiled per frame, no gate, no tracker."""
    return shrimp_tiled.detect_tiled(model, img)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="shrimp_snail_4tile_v2.pt")
    ap.add_argument("--clip", default=None,
                    help="clip dir with images/ + labels/ (from capture_clip.py)")
    ap.add_argument("--images", default=None, help="override images dir")
    ap.add_argument("--labels", default=None, help="override labels dir")
    ap.add_argument("--model-config", default=None,
                    help="tiling profile (a key of shrimp_tiled.MODEL_CONFIGS); "
                         "defaults to the model filename")
    ap.add_argument("--bucket", action="store_true",
                    help="bucket false negatives by (tile column, box size)")
    args = ap.parse_args()

    if args.clip:
        images = os.path.join(args.clip, "images")
        labels = os.path.join(args.clip, "labels")
    else:
        images = args.images or "shrimp_dataset/eval/images"
        labels = args.labels or "shrimp_dataset/eval/labels"
    if not os.path.isdir(images):
        print(f"images dir not found: {images}")
        return 1

    shrimp_tiled.set_config(args.model_config or args.model)
    roi = (shrimp_tiled.ROI_TL[0], shrimp_tiled.ROI_TL[1],
           shrimp_tiled.ROI_BR[0], shrimp_tiled.ROI_BR[1])

    model = YOLO(args.model)
    files = sorted(glob.glob(os.path.join(images, "*.jpg"))
                   + glob.glob(os.path.join(images, "*.png"))
                   + glob.glob(os.path.join(images, "*.jpeg")))
    if not files:
        print(f"no images found in {images}")
        return 1

    # Temporal pipeline: fresh state + tracker for the whole clip.
    state = shrimp_tiled.new_state()
    track = shrimp_tiled.new_track_state()

    tot = {"tp": 0, "fp": 0, "fn": 0}
    tot_s = {"tp": 0, "fp": 0, "fn": 0}
    fn_buckets = {}
    for p in files:
        img = cv2.imread(p)
        if img is None:
            print(f"cannot read {p}")
            continue
        H, W = img.shape[:2]
        stem = os.path.splitext(os.path.basename(p))[0]
        gts = load_gt(os.path.join(labels, stem + ".txt"), W, H, roi)

        dets = run_pipeline(model, img, state, track)
        dets_s = run_stateless(model, img)

        tp, fp, fn, matched_gt = eval_against_labels.match(dets, gts)
        tp_s, fp_s, fn_s, _ = eval_against_labels.match(dets_s, gts)
        for k, v in (("tp", tp), ("fp", fp), ("fn", fn)):
            tot[k] += v
        for k, v in (("tp", tp_s), ("fp", fp_s), ("fn", fn_s)):
            tot_s[k] += v
        print(f"{stem}: live TP={tp} FP={fp} FN={fn} | "
              f"stateless TP={tp_s} FP={fp_s} FN={fn_s}")

        if args.bucket:
            for gi, (bx1, by1, bx2, by2) in enumerate(gts):
                if gi in matched_gt:
                    continue
                cx = (bx1 + bx2) / 2.0
                ms = min(bx2 - bx1, by2 - by1)
                key = (eval_against_labels.tile_col_of(cx, W),
                       eval_against_labels.size_bucket(ms))
                fn_buckets[key] = fn_buckets.get(key, 0) + 1

    def _summ(t):
        prec = t["tp"] / (t["tp"] + t["fp"]) if (t["tp"] + t["fp"]) else float("nan")
        rec = t["tp"] / (t["tp"] + t["fn"]) if (t["tp"] + t["fn"]) else float("nan")
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) else float("nan")
        return prec, rec, f1

    print("\n=== SUMMARY (live temporal pipeline) ===")
    p, r, f1 = _summ(tot)
    print(f"frames: {len(files)}   TP={tot['tp']} FP={tot['fp']} FN={tot['fn']}")
    print(f"precision={p:.3f}  recall={r:.3f}  F1={f1:.3f}")
    print("\n=== SUMMARY (stateless, for comparison) ===")
    p, r, f1 = _summ(tot_s)
    print(f"TP={tot_s['tp']} FP={tot_s['fp']} FN={tot_s['fn']}")
    print(f"precision={p:.3f}  recall={r:.3f}  F1={f1:.3f}")
    if args.bucket:
        print("\n=== FN by (tile col, size) [live] ===")
        for col in range(shrimp_tiled.TILE_COLS):
            for sb in ("tiny<40", "small40-80", "big>80"):
                n = fn_buckets.get((col, sb), 0)
                if n:
                    print(f"  tile col {col}: {sb} -> {n} FN")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
