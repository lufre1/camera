#!/usr/bin/env python3
"""Run the fine-tuned shrimp YOLO model on an image (local Pi inference).

Usage:
    python infer_local.py <image_path> [output_path]

Writes an annotated copy of the input and prints detections (class/conf/bbox).
Requires shrimp_snail_4tile_v7.pt in this directory (the deployed fine-tune).
"""
import os
import sys

MODEL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shrimp_snail_4tile_v7.pt")
IMGSZ = 320


def _default_out(src: str) -> str:
    root, ext = os.path.splitext(src)
    return root + "_annotated" + ext


def main() -> int:
    if len(sys.argv) < 2:
        print("Usage: python infer_local.py <image_path> [output_path]")
        return 2
    src = sys.argv[1]
    if not os.path.exists(src):
        print(f"Input image not found: {src}")
        return 1
    out = sys.argv[2] if len(sys.argv) > 2 else _default_out(src)
    if not os.path.exists(MODEL):
        print(f"Model not found: {MODEL} (place the deployed best.pt here as shrimp_snail_4tile_v7.pt)")
        return 1

    from ultralytics import YOLO

    model = YOLO(MODEL)
    results = model(src, imgsz=IMGSZ)
    r = results[0]
    boxes = r.boxes
    n = 0 if boxes is None else len(boxes)
    print(f"Detections: {n}")
    if boxes is not None:
        for b in boxes:
            xyxy = [round(float(v), 1) for v in b.xyxy[0].tolist()]
            cls = int(b.cls[0])
            conf = round(float(b.conf[0]), 3)
            print(f"  class={r.names[cls]} conf={conf} xyxy={xyxy}")

    import cv2

    cv2.imwrite(out, r.plot())
    print("Saved annotated:", out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
