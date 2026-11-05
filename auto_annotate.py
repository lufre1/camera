#!/usr/bin/env python3
"""Pre-label captured frames with the current shrimp model (active-learning seed).

Phase 2 tooling. For each image in shrimp_dataset/raw/ this runs the same
tiled detection the live stream uses (shrimp_tiled.py) and writes:

  shrimp_dataset/labels/<name>.txt    YOLO-format labels (class 0, normalized)
  shrimp_dataset/annotated/<name>.jpg visual review copy

WARNING: the model produces false positives on wide tank shots. Treat the
generated labels as a STARTING POINT: review shrimp_dataset/annotated/ and
fix/delete wrong boxes in shrimp_dataset/labels/ before training.

Frames with no box above --min-conf are LEFT UNLABELED (no empty label file is
written) — the user reviews those as negatives.

Usage:
    python auto_annotate.py --only-missing --min-conf 0.60
        # --only-missing: skip frames that already have a label file
        # --min-conf: drop model boxes below this confidence (default 0.5)
"""
import argparse
import cv2
import glob
import os

from ultralytics import YOLO
import shrimp_tiled

ROOT = "shrimp_dataset"
MODEL = "shrimp_snail_4tile_v2.pt"


def xyxy_to_yolo(x1: float, y1: float, x2: float, y2: float, W: int, H: int,
                 cls: int = 0) -> str:
    cx = (x1 + x2) / 2.0 / W
    cy = (y1 + y2) / 2.0 / H
    w = (x2 - x1) / W
    h = (y2 - y1) / H
    return f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-missing", action="store_true",
                    help="skip frames that already have a label file")
    ap.add_argument("--min-conf", type=float, default=0.5,
                    help="drop model boxes below this confidence (default 0.5)")
    args = ap.parse_args()

    os.makedirs(f"{ROOT}/labels", exist_ok=True)
    os.makedirs(f"{ROOT}/annotated", exist_ok=True)
    shrimp_tiled.set_config(MODEL)
    model = YOLO(MODEL)
    files = sorted(glob.glob(f"{ROOT}/raw/*.jpg"))
    if not files:
        print(f"no images in {ROOT}/raw/ — run capture_frames.py first")
        return 1
    total_boxes = written = unlabeled = skipped = 0
    for p in files:
        name = os.path.splitext(os.path.basename(p))[0]
        label_path = f"{ROOT}/labels/{name}.txt"
        if args.only_missing and os.path.exists(label_path):
            skipped += 1
            continue
        img = cv2.imread(p)
        if img is None:
            print(f"unreadable: {p}")
            continue
        H, W = img.shape[:2]
        dets = [d for d in shrimp_tiled.detect_tiled(model, img)
                if d[0] >= args.min_conf]
        if not dets:
            # never write an empty label file — leave the frame unlabeled
            unlabeled += 1
            print(f"{name}: 0 box(es) at conf>={args.min_conf} — left unlabeled")
            continue
        total_boxes += len(dets)
        written += 1
        with open(label_path, "w") as f:
            for _c, _cls, x1, y1, x2, y2 in dets:
                f.write(xyxy_to_yolo(x1, y1, x2, y2, W, H, cls=int(_cls)) + "\n")
        cv2.imwrite(f"{ROOT}/annotated/{name}.jpg",
                    shrimp_tiled.annotate(img, dets))
        print(f"{name}: {len(dets)} box(es)")
    print(f"done: {written} labeled, {unlabeled} left unlabeled (no boxes), "
          f"{skipped} skipped (already labeled), {total_boxes} boxes "
          f"(REVIEW before training!)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
