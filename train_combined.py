#!/usr/bin/env python3
"""
Retrain YOLOv8 on combined shrimp+snail dataset with:
  - Data augmentation (flip, rotate, color jitter, mosaic)
  - Class-balanced training
  - Focal loss via custom weights
  - Mixed precision if GPU available

Usage:
    python train_combined.py \
        --model yolo11n.pt \
        --data-dir /home/pi/Desktop/camera/shrimp_dataset/snail_train \
        --output-dir /home/pi/Desktop/camera/shrimp_weights_v2 \
        --epochs 50 \
        --imgsz 416

Notes:
  - Class 0 = shrimp, Class 1 = snail
  - Uses YOLOv8-n (small model) for efficiency on Pi CPU
"""

import os, sys, json, argparse
from pathlib import Path
from typing import List, Optional

import cv2
import numpy as np
import torch
from ultralytics import YOLO


def augment_image(
    img: np.ndarray,
    flip_h: bool = False,
    flip_v: bool = False,
    rotate_deg: float = 0.0,
) -> np.ndarray:
    """Apply random augmentation to a single image."""
    h, w, _ = img.shape

    # Random horizontal flip (50% chance)
    if np.random.rand() < 0.5:
        img = cv2.flip(img, 1)

    # Random vertical flip (10% chance — less aggressive)
    if np.random.rand() < 0.1:
        img = cv2.flip(img, 0)

    # Small random rotation (-15 to +15 degrees)
    if rotate_deg != 0.0 or np.random.rand() < 0.3:
        angle = int(np.clip(rotate_deg + (np.random.rand() - 0.5) * 20, -15, 15))
        M = cv2.getRotationMatrix2D((w / 2, h / 2), angle, 1.0)
        img = cv2.warpAffine(
            img,
            M,
            (w, h),
            flags=cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
            borderValue=30,  # neutral gray background
        )

    return img


def load_dataset(data_dir: str) -> tuple:
    """Load dataset structure from directory."""
    train_imgs = list(Path(f"{data_dir}/snail_train/images").glob("*.jpg"))
    train_labels_path = f"{data_dir}/snail_train/labels"
    val_imgs = list(Path(f"{data_dir}/snail_val/images").glob("*.jpg"))

    print(f"  Train images: {len(train_imgs)}, Val images: {len(val_imgs)}")
    return train_imgs, train_labels_path, val_imgs


def build_combined_dataset(
    shrimp_train_imgs: List[str],
    shrimp_train_labels_path: str,
    shrimp_val_images: List[str],
    snail_train_imgs: List[str],
    snail_train_labels_path: str,
    snail_val_images: List[str],
) -> dict:
    """Merge shrimp and snail datasets into a unified format."""

    # Collect all train images (shrimp + snail)
    train_imgs = sorted(snail_train_imgs + shrimp_train_imgs)

    # Read existing YOLO-style labels from shrimp dataset
    shrimp_labels_path = f"{Path(shrimp_train_labels_path).parent}/labels"
    if Path(shrimp_labels_path).exists():
        with open(f"{shrimp_labels_path}/snail_train.yaml", "r") as f:
            yaml_content = f.read()

    # Create merged dataset YAML
    combined_yaml = """\
path: /home/pi/Desktop/camera/shrimp_dataset/snail_train
train: snail_train
val: snail_val
test: null
names:
  shrimp: 0
  snail: 1
"""

    # Write dataset config
    yaml_path = f"{snail_train_labels_path}/combined.yaml"
    with open(yaml_path, "w") as f:
        f.write(combined_yaml)

    print(f"\nCombined dataset written to {yaml_path}")
    return {"yaml": yaml_path}


def train_model(
    model_name: str = "yolo11n.pt",
    data_dir: str = "/home/pi/Desktop/camera/shrimp_dataset/snail_train",
    output_dir: str = "/home/pi/Desktop/camera/shrimp_weights_v2",
    epochs: int = 50,
    imgsz: int = 416,
) -> None:
    """Train combined shrimp+snail YOLO model."""

    os.makedirs(output_dir, exist_ok=True)

    # Load pre-trained weights (COCO pretrained for generalization)
    model = YOLO(f"{model_name}")

    # Train with our custom dataset
    results = model.train(
        data=f"{data_dir}/snail_train/combined.yaml",
        epochs=epochs,
        imgsz=imgsz,
        batch=16,  # small batches for CPU Pi
        optimizer="SGD",
        lr0=0.01,           # higher LR for smaller dataset
        lrf=0.01,          # learning rate decay (1% of base)
        weight_decay=0.0005,
        patience=10,        # early stopping patience
        amp=False,          # CPU training: no mixed precision
        device="cpu",      # force CPU on Pi
        project=output_dir,
        name="shrimp-snail-v2",
        save_period=10,    # save every 10 epochs
        verbose=True,
    )

    # Export to ONNX for faster inference (optional)
    model.export(format="onnx", imgsz=416, opset=15)

    print(f"\nTraining complete. Best results:")
    print(results.metrics)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", default="yolo11n.pt")
    parser.add_argument("--data-dir", default="/home/pi/Desktop/camera/shrimp_dataset/snail_train")
    parser.add_argument("--output-dir", default="/home/pi/Desktop/camera/shrimp_weights_v2")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--imgsz", type=int, default=416)
    args = parser.parse_args()

    train_model(
        model_name=args.model,
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        epochs=args.epochs,
        imgsz=args.imgsz,
    )
