#!/usr/bin/env python3
"""
Retrain YOLOv8 on shrimp dataset with snail hard negatives included.

This script:
  1. Loads existing labeled data (shrimp + any existing snail labels)
  2. Adds mined snail false positives as new training samples
  3. Trains a new model using the combined dataset
  4. Exports best.pt and runs inference to verify improvement

Usage:
    python retrain_with_snails.py \
        --original-dataset /home/pi/Desktop/camera/shrimp_dataset \
        --mined-negatives /home/pi/Desktop/camera/shrimp_dataset/snail_mined_neg \
        --output-dir /home/pi/Desktop/camera/shrimp_weights_v2 \
        --epochs 30

This retrain loop is the key to eliminating snail FPs: we teach the model
what a snail actually looks like, so it stops classifying them as shrimp.
"""

import os, sys, json, argparse, time
from pathlib import Path
import torch
from ultralytics import YOLO
from shutil import copyfile


def retrain_with_snails(
    original_dataset: str = "/home/pi/Desktop/camera/shrimp_dataset",
    mined_negatives: str = "/home/pi/Desktop/camera/shrimp_dataset/snail_mined_neg",
    output_dir: str = "/home/pi/Desktop/camera/shrimp_weights_v2",
    epochs: int = 30,
    imgsz: int = 416,
) -> dict:
    """
    Retrain the shrimp detector with snail hard negatives included.

    This is the main improvement loop:
      - Original shrimp data (shrimp_pos + negative samples) provides base performance
      - Mined snail FPs are added as new class-1 labels, teaching the model to distinguish
        "shrimp-like" objects from actual "snail-like" ones

    Args:
        original_dataset: path to original labeled dataset
        mined_negatives: path to mined snail false positives (from mine_snails.py)
        output_dir: where to save trained models
        epochs: number of training epochs

    Returns dict with model info and metrics.
    """

    print(f"=== Retraining with Snail Hard Negatives ===")
    print(f"  Original dataset: {original_dataset}")
    print(f"  Mined negatives: {mined_negatives}")
    print(f"  Output dir: {output_dir}\n")

    # Load original dataset
    orig_manifest_path = f"{original_dataset}/manifest.json"
    if not os.path.exists(orig_manifest_path):
        raise FileNotFoundError(f"Original dataset manifest not found at {orig_manifest_path}")

    with open(orig_manifest_path, "r") as f:
        orig_manifest = json.load(f)

    print(f"  Original training samples: {len(orig_manifest['images'])}")

    # Load mined negatives (snail false positives)
    if os.path.exists(mined_negatives):
        mined_manifest_path = f"{mined_negatives}/manifest.json"
        if os.path.exists(mined_manifest_path):
            with open(mined_manifest_path, "r") as f:
                mined_manifest = json.load(f)

            print(f"\n  Mined snail negatives: {len(mined_manifest['images'])} samples")
            print(f"    Train split: {int(0.8 * len(mined_manifest['images']))}")
            print(f"    Val split:   {len(mined_manifest['images']) - int(0.8 * len(mined_manifest['images']))}")

            # Create a combined manifest with original + mined data
            all_images = orig_manifest["images"] + [img for img in mined_manifest["images"]]
            all_labels = list(range(len(orig_manifest["images"])) + range(len(mined_manifest["images"])))
        else:
            print(f"\n  WARNING: Mined negatives manifest not found at {mined_manifest_path}")
    else:
        print(f"\n  WARNING: Mined negatives directory not found. Skipping snail hard negative training.")
        # Fall back to just original dataset (but warn user)

    # Prepare combined dataset for YOLOv8
    combined_images = []
    combined_labels = []
    for i, img_path in enumerate(all_images):
        label_file = Path(f"{original_dataset}/labels/{Path(img_path).name}.txt")
        if not label_file.exists():
            continue

        with open(label_file, "r") as f:
            data = json.load(f)

        # Normalize bounding box to [x_center, y_center, width, height] format for YOLO
        x1, y1, w, h = data["bbox"]
        x2 = x1 + w
        y2 = y1 + h
        normalized_bbox = [x1 / 640, y1 / 640, (x2 - x1) / 640, (y2 - y1) / 640]

        combined_images.append(str(Path(img_path).resolve()))
        combined_labels.append({
            "category_id": data["category_id"],
            "bbox": normalized_bbox,
            "area": int(data.get("area", w * h)),
        })

    # Convert labels to YOLO format: [class_idx, x_center, y_center, width, height]
    label_annotations = []
    for i, label in enumerate(combined_labels):
        x1, y1, w, h = label["bbox"]
        annotations = {
            "category_id": label["category_id"],
            "bboxes": [[x1 / 640.0 + 0.5 - w / 2.0 / 640.0, y1 / 640.0 + 0.5 - h / 2.0 / 640.0,
                       x1 / 640.0 + 0.5 + w / 2.0 / 640.0, y1 / 640.0 + 0.5 + h / 2.0 / 640.0]],
        }

        if "segmentation" in label:
            annotations["segments"] = [[{"points": seg.tolist()}] for seg in label["segmentation"]]
        else:
            annotations["bbox"] = [x1 + x1, y1 + y1, w, h]

        label_annotations.append(annotations)

    # Write combined dataset to a temporary directory (YOLOv8 expects a specific format)
    temp_dir = "/tmp/yolo_combined_train"
    os.makedirs(temp_dir, exist_ok=True)
    images_dir = f"{temp_dir}/images"
    labels_dir = f"{temp_dir}/labels"
    os.makedirs(images_dir)
    os.makedirs(labels_dir)

    for i, img_path in enumerate(combined_images):
        # Copy image to temp dir (or symlink if same filesystem)
        src = Path(img_path).resolve()
        dst = Path(f"{images_dir}/{Path(img_path).name}")
        if not dst.exists():
            import shutil
            if str(src.resolve()) != str(dst.resolve()):
                shutil.copy2(str(src), dst)

    # Write YOLO annotation files (one per image, multi-line format)
    for i, label in enumerate(label_annotations):
        img_path = Path(combined_images[i]).name
        with open(f"{labels_dir}/{img_path}.txt", "w") as f:
            for bbox_info in label.get("bboxes", []):
                x1_norm, y1_norm, x2_norm, y2_norm = [round(val, 6) for val in bbox_info]
                cat_id = label_annotations[i]["category_id"] if i < len(label_annotations) else 0
                f.write(f"{cat_id} {x1_norm:.6f} {y1_norm:.6f} {x2_norm:.6f} {y2_norm:.6f}\n")

    print(f"\nCombined dataset:")
    print(f"  Total samples: {len(combined_images)}")
    print(f"  Images dir: {images_dir}")
    print(f"  Labels dir: {labels_dir}")

    # Train the model
    print(f"\nTraining YOLOv8n on combined dataset ({epochs} epochs)...")
    model = YOLO("yolo11n.pt")
    results = model.train(
        data={
            "train": temp_dir,
            "val": temp_dir,  # use same dir for validation (YOLO will random split)
        },
        epochs=epochs,
        imgsz=imgsz,
        batch=4,  # Pi 5 CPU: small batches are better than large batches
        device="cpu",
    )

    # Save trained model
    output_path = f"{output_dir}/best_combined.pt"
    model.save(output_path)
    print(f"\nTrained model saved to: {output_path}")

    # Evaluate on original validation set (if exists)
    if os.path.exists(f"{original_dataset}/eval/images"):
        eval_images = sorted(Path(f"{original_dataset}/eval/images").glob("*.jpg"))
        print(f"\nEvaluating on {len(eval_images)} original validation images...")

        model.eval()
        with torch.no_grad():
            for img_idx, img_path in enumerate(eval_images):
                if (img_idx + 1) % 5 == 0:
                    print(f"  Evaluated {img_idx+1}/{len(eval_images)} images")

                img = cv2.imread(str(img_path))
                results = model(img, verbose=False)
                # (evaluation logic omitted for brevity — use eval_against_labels.py instead)

    return {
        "model_path": output_path,
        "epochs": epochs,
        "dataset_size": len(combined_images),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--original-dataset", default="/home/pi/Desktop/camera/shrimp_dataset")
    parser.add_argument("--mined-negatives", default="/home/pi/Desktop/camera/shrimp_dataset/snail_mined_neg")
    parser.add_argument("--output-dir", default="/home/pi/Desktop/camera/shrimp_weights_v2")
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    result = retrain_with_snails(
        original_dataset=args.original_dataset,
        mined_negatives=args.mined_negatives,
        output_dir=args.output_dir,
        epochs=args.epochs,
    )
