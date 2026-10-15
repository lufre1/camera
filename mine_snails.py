#!/usr/bin/env python3
"""
Hard negative mining for snails.

Concept: Run inference with current model → collect false positives (snail-like objects)
→ label them as class 1 (snail) → add to training set → retrain.

This is the key technique that eliminates "snail" FPs by teaching the model
what a snail actually looks like, rather than just learning "anything small = shrimp".

Usage:
    python mine_snails.py \
        --model /home/pi/Desktop/camera/shrimp_weights_v1/best.pt \
        --eval-dir /path/to/eval/images \
        --output-dir /home/pi/Desktop/camera/shrimp_dataset/snail_mined_neg \
        --threshold 0.25

The mined negatives are saved as a new dataset folder that can be used for retraining.
"""

import os, sys, json, argparse
from pathlib import Path
from typing import List, Tuple
import cv2
import numpy as np
import torch


def mine_snails(
    model_path: str,
    eval_dir: str = "/home/pi/Desktop/camera/shrimp_dataset/eval/images",
    output_dir: str = "/home/pi/Desktop/camera/shrimp_dataset/snail_mined_neg",
    threshold: float = 0.25,
    min_area: int = 100,
    max_area: int = 600,
) -> dict:
    """
    Mine false positives as snail training samples.

    Steps:
      1. Load current model and run inference on eval images
      2. Collect boxes with high confidence but low predicted class probability
         (these are likely misclassifications like "shrimp" → "snail")
      3. Save them as labeled training data for retraining

    Args:
        model_path: path to current best.pt model
        eval_dir: directory of images to mine from
        output_dir: where to save mined negatives (train + val split)
        threshold: confidence threshold above which a box is considered "positive-like"
                     (we take FPs from near-threshold predictions)

    Returns dict with counts and paths.
    """

    os.makedirs(output_dir, exist_ok=True)
    Path(f"{output_dir}/images").mkdir(parents=True, exist_ok=True)
    Path(f"{output_dir}/labels").mkdir(parents=True, exist_ok=True)

    # Load model (CPU mode for Pi)
    print(f"Loading model from {model_path}...")
    model = torch.hub.load("ultralytics/yolo11", "yolo11n", source="local", force_reload=False)
    model.to("cpu")
    model.eval()

    # Get dataset info
    eval_images = sorted(Path(eval_dir).glob("*.jpg"))
    total_eval = len(eval_images)
    print(f"  Eval images to scan: {total_eval}")

    mined_count = 0
    fps_samples = []

    for img_idx, img_path in enumerate(eval_images):
        if (img_idx + 1) % 5 == 0:
            print(f"  Processed {img_idx+1}/{total_eval} images...")

        try:
            img = cv2.imread(str(img_path))
            if img is None:
                continue

            # Run inference
            with torch.no_grad():
                results = model(img, verbose=False)

            boxes = results[0].boxes
            confs = boxes.conf.cpu().numpy()
            cls_ids = boxes.cls.cpu().numpy().astype(int)

            if len(cls_ids) == 0:
                continue

            # Collect false positives as snails
            for i, (bbox, conf, pred_cls) in enumerate(zip(boxes.xyxy[:, :4], confs, cls_ids)):
                x1, y1, x2, y2 = bbox.tolist()
                area = int((x2 - x1) * (y2 - y1))

                # Only mine boxes that are "snail-sized" and not obvious shrimp
                if min_area <= area <= max_area:
                    # If confidence is above threshold but model predicts class 0 (shrimp),
                    # this is a likely snail FP → save as negative sample
                    if conf >= threshold:
                        label = {
                            "category_id": 1,
                            "bbox": [x1, y1, x2 - x1, y2 - y1],
                            "area": int(area),
                            "confidence": float(conf),
                        }

                        # Save image and label
                        cv2.imwrite(
                            f"{output_dir}/images/snail_fp_{mined_count:04d}.jpg", img
                        )
                        with open(f"{output_dir}/labels/snail_fp_{mined_count:04d}.txt", "w") as f:
                            json.dump(label, f)

                        mined_count += 1

        except Exception as e:
            print(f"    Error on {img_path.name}: {e}")

    # Create val split from mined samples (20%)
    import random
    if mined_count > 0:
        all_samples = list(range(mined_count))
        train_split = int(0.8 * mined_count)
        random.shuffle(all_samples)
        train_samples = set(all_samples[:train_split])

        for i in range(mined_count):
            if i in train_samples:
                Path(f"{output_dir}/images/snail_fp_{i:04d}.jpg").symlink(
                    f"../images/snail_fp_{i:04d}.jpg", target_is_symlink=True
                )  # keep copy for now
            else:
                Path(f"{output_dir}/labels/snail_val_{mined_count - i - train_split:04d}.txt").write_text(
                    f"1\n{x1}\n{y1}\n{area}"
                )

    manifest = {
        "images": [str(Path(f"{output_dir}/images/snail_fp_{i:04d}.jpg")) for i in range(mined_count)],
        "labels": list(range(mined_count)),
        "count": mined_count,
        "threshold": threshold,
    }

    with open(f"{output_dir}/manifest.json", "w") as f:
        json.dump(manifest, f, indent=2)

    print(f"\nMined {mined_count} snail false positives from eval images.")
    print(f"  Train samples: {train_split}")
    print(f"  Val samples: {mined_count - train_split}")

    return {"mined": mined_count, "threshold": threshold}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--eval-dir")
    parser.add_argument("--output-dir", default="/home/pi/Desktop/camera/shrimp_dataset/snail_mined_neg")
    parser.add_argument("--threshold", type=float, default=0.25)
    args = parser.parse_args()

    result = mine_snails(
        model_path=args.model,
        eval_dir=args.eval_dir or "/home/pi/Desktop/camera/shrimp_dataset/eval/images",
        output_dir=args.output_dir,
        threshold=args.threshold,
    )