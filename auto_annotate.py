#!/usr/bin/env python3
"""Pre-label captured frames with the current shrimp model (active-learning seed).

Phase 2 tooling. For each image in shrimp_dataset/raw/ this runs the same
tiled detection the live stream uses (shrimp_tiled.py) and writes:

  shrimp_dataset/labels/<name>.txt    YOLO-format labels (class 0, normalized)
  shrimp_dataset/annotated/<name>.jpg visual review copy

WARNING: the current model produces false positives on wide tank shots
(large corner/edge boxes). Treat the generated labels as a STARTING POINT:
review shrimp_dataset/annotated/ and fix/delete wrong boxes in
shrimp_dataset/labels/ before training. Frames without a shrimp should get an
EMPTY (or missing) label file — those negatives are what kill the FPs.

Usage:
    python auto_annotate.py            # label everything in raw/ (idempotent:
                                       # overwrites labels for files present)
"""
import cv2
import glob
import os

from ultralytics import YOLO
import shrimp_tiled

ROOT = "shrimp_dataset"
MODEL = "shrimp_red_n.pt"


def xyxy_to_yolo(x1: float, y1: float, x2: float, y2: float, W: int, H: int) -> str:
    cx = (x1 + x2) / 2.0 / W
    cy = (y1 + y2) / 2.0 / H
    w = (x2 - x1) / W
    h = (y2 - y1) / H
    return f"0 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def main() -> int:
    os.makedirs(f"{ROOT}/labels", exist_ok=True)
    os.makedirs(f"{ROOT}/annotated", exist_ok=True)
    model = YOLO(MODEL)
    files = sorted(glob.glob(f"{ROOT}/raw/*.jpg"))
    if not files:
        print(f"no images in {ROOT}/raw/ — run capture_frames.py first")
        return 1
    total_boxes = 0
    for p in files:
        img = cv2.imread(p)
        if img is None:
            print(f"unreadable: {p}")
            continue
        H, W = img.shape[:2]
        dets = shrimp_tiled.detect_tiled(model, img)
        total_boxes += len(dets)
        name = os.path.splitext(os.path.basename(p))[0]
        with open(f"{ROOT}/labels/{name}.txt", "w") as f:
            for _c, _cls, x1, y1, x2, y2 in dets:
                f.write(xyxy_to_yolo(x1, y1, x2, y2, W, H) + "\n")
        cv2.imwrite(f"{ROOT}/annotated/{name}.jpg",
                    shrimp_tiled.annotate(img, dets))
        print(f"{name}: {len(dets)} box(es)")
    print(f"done: {len(files)} images, {total_boxes} boxes "
          f"(REVIEW before training!)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
