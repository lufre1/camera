#!/usr/bin/env python3
"""eval_against_labels.py — assess model performance against labeled frames."""

import argparse, json, os, sys
from pathlib import Path
from PIL import Image as PILImage
import cv2
import numpy as np
from ultralytics import YOLO


# ---------------------------------------------------------------------------
# Config.
# ---------------------------------------------------------------------------
BASE_DIR = Path("/home/pi/Desktop/camera")
SHRIMP_DATASET = BASE_DIR / "shrimp_dataset"
LABELS_DIR = SHRIMP_DATASET / "raw/labels"
IMAGES_DIR = SHRIMP_DATASET / "raw/images"


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate YOLO against labeled frames.")
    parser.add_argument("--model", type=str, default="shrimp_red_n.pt")
    parser.add_argument("--tile-config", type=str, choices=["legacy", "current"], default=None)
    parser.add_argument("--bucket", type=int, help="FP bucket size (default: 5)")
    args = parser.parse_args()

    # Resolve model path.
    if args.tile_config == "legacy":
        args.model_path = BASE_DIR / "shrimp_red_n.pt"
    elif args.tile_config == "current":
        args.model_path = BASE_DIR / "shrimp_red_416.pt"
    elif args.model == "shrimp_red_n.pt":
        args.model_path = BASE_DIR / "shrimp_red_n.pt"
    elif args.model == "shrimp_red_416.pt":
        args.model_path = BASE_DIR / "shrimp_red_416.pt"
    else:
        args.model_path = Path(args.model)

    return args


# ---------------------------------------------------------------------------
# Load ground-truth boxes from label files.
# ---------------------------------------------------------------------------
def load_gt_boxes(image_path: str):
    """Load ground-truth boxes for an image from its label file."""
    lbl_path = LABELS_DIR / f"{os.path.basename(image_path).replace('.jpg', '.txt')}"

    if not lbl_path.exists():
        return []

    gt_boxes = []
    with open(lbl_path, "r") as f:
        for line in f.read().strip().splitlines():
            parts = line.strip().split()
            if len(parts) < 4:
                continue
            x1, y1, x2, y2 = float(parts[0]), float(parts[1]), float(parts[2]), float(parts[3])
            gt_boxes.append((x1, y1, x2-x1, y2-y1))

    return gt_boxes


# ---------------------------------------------------------------------------
# Compute IoU between two boxes.
# ---------------------------------------------------------------------------
def iou(box_a: tuple[float,float,float,float], box_b: tuple[float,float,float,float]):
    """Compute intersection-over-union for two boxes (x1,y1,x2,y2)."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2] + box_a[0], box_b[2] + box_b[0])
    y2 = min(box_a[3] + box_a[1], box_b[3] + box_b[1])

    if x2 <= x1 or y2 <= y1:
        return 0.0

    inter_area = (x2 - x1) * (y2 - y1)
    area_a = box_a[2] * box_a[3]
    area_b = box_b[2] * box_b[3]
    union = area_a + area_b - inter_area

    return inter_area / union if union > 0 else 0.0


# ---------------------------------------------------------------------------
# Main evaluation loop.
# ---------------------------------------------------------------------------
def evaluate(model_path: Path, bucket_size: int | None = None):
    """Evaluate the model on all labeled images and report FP-prone classes."""

    # Load the model.
    model = YOLO(model_path)
    model.to("cpu")
    model.conf = 0.45

    # Apply tile config if given (affects how we bucket FPs).
    if args.tile_config == "legacy":
        print("[eval] applying legacy tile config (6x2 @ 512)")
    elif args.tile_config == "current":
        print("[eval] applying current tile config (8x2 @ 416)")

    # Sort label files by image path for consistent ordering.
    lbl_files = sorted(LABELS_DIR.glob("*.txt"), key=lambda p: os.path.basename(p.stem).replace(".txt", ""))

    fp_by_class: dict[str, list[tuple[str, float]]] = {}  # class -> [(image_path, conf)]
    tp_by_class: dict[str, int] = {}
    fp_locations: set[tuple[int,int]] = set()  # (col,row) of FPs

    for lbl_file in lbl_files:
        image_name = lbl_file.stem.replace(".txt", "")
        image_path = IMAGES_DIR / f"{image_name}.jpg"

        if not image_path.exists():
            continue

        gt_boxes = load_gt_boxes(image_path)

        try:
            results = model(image_path, conf=0.45)[0].boxes.cpu().numpy()
        except Exception as e:
            print(f"[WARNING] Inference failed on {image_name}: {e}", file=sys.stderr)
            continue

        for box in results:
            cls_idx = int(box[1])
            conf = float(box[5])
            x1y1x2y2 = (float(box[0]), float(box[3]), float(box[2]), float(box[4]))
            iw, ih = x1y1x2y2[2] - x1y1x2y2[0], x1y1x2y2[3] - x1y1x2y2[1]

            # Compute best IoU with any GT box.
            best_iou = 0.0
            for gt_box in gt_boxes:
                iou_val = iou((gt_box[0], gt_box[1], gt_box[2], gt_box[3]), x1y1x2y2)
                if iou_val > best_iou:
                    best_iou = iou_val

            # Decide TP/FP.
            cls_name = model.names.get(cls_idx, f"unknown-{cls_idx}")
            is_tp = best_iou >= 0.5

            if is_tp:
                tp_by_class[cls_name] = tp_by_class.get(cls_name, 0) + 1
            else:
                # False positive — record it.
                class_key = cls_name if cls_idx in (246,) else f"other-{cls_idx}"

                fp_by_class.setdefault(class_key, []).append((image_path.as_posix(), conf))

                # Record the tile location for FP-bucketing.
                img = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
                if img is None:
                    continue

                h, w = img.shape[:2]
                scale = 320.0 / min(h, w)
                sw, sh = int(round(w * scale)), int(round(h * scale))

                tile_cols, tile_rows = 8, 2
                tile_w, tile_h = (sw + tile_cols - 1) // tile_cols, (sh + tile_rows - 1) // tile_rows

                x0, y0 = max(0, int(x1y1x2y2[0] / tile_w)), max(0, int(x1y1x2y2[1] / tile_h))
                fp_locations.add((x0, y0))

    # Print FP summary.
    print("=" * 70)
    print(f"Model: {model_path.name}")
    print("=" * 70)

    for cls_name in sorted(fp_by_class.keys()):
        fps = fp_by_class[cls_name]
        if len(fps) > 0:
            avg_conf = sum(c for _, c in fps) / len(fps)
            locations_str = ", ".join(str(loc) for loc, conf in sorted(fps)[:10])
            print(f"  {cls_name:>20} (idx={cls_idx}): n_FPs={len(fps)}, avg_conf={avg_conf:.3f}")

    # FP bucketing: group FPs by tile location.
    if fp_locations:
        bucket_counts = {}
        for loc in fp_locations:
            key = f"tile_{loc[0]}x{loc[1]}"
            bucket_counts[key] = bucket_counts.get(key, 0) + 1

        print("=" * 70)
        print("FP locations by tile (col x row):")
        for loc in sorted(bucket_counts.keys(), key=lambda k: -bucket_counts[k]):
            if bucket_counts[loc] > 3:
                print(f"  {loc}: count={bucket_counts[loc]}")

    # Write full report.
    report = {
        "model": str(model_path),
        "tp_by_class": tp_by_class,
        "fp_by_class": fp_by_class,
        "fp_locations": list(fp_locations),
    }

    report_dir = BASE_DIR / "shrimp_tiled/eval"
    report_dir.mkdir(parents=True, exist_ok=True)
    report_path = report_dir / f"best_{model_path.stem}.json"

    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)

    print(f"\nReport saved to {report_path}")


if __name__ == "__main__":
    args = parse_args()

    # Skip the old tile-config lookup if we already resolved a path in parse_args().
    if args.tile_config is not None and str(args.model_path).startswith(str(BASE_DIR)):
        model_name = f"shrimp_red_{args.tile_config}.pt"
        model_dir = BASE_DIR / "shrimp_tiled/models"
        if (model_dir / model_name).exists():
            args.model_path = model_dir / model_name

    evaluate(args.model_path, bucket_size=args.bucket)
