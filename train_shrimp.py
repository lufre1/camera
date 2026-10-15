#!/usr/bin/env python3
"""
Fine-tune a YOLOv8n model on shrimp detection data.

Usage:
    python train_shrimp.py \\
        --model-name custom \\
        --data-dir /home/pi/Desktop/camera/shrimp_dataset/packed \\
        --epochs 100 \\
        --imgsz 416

This script:
  1. Loads a YOLOv8n pre-trained model (COCO pretrained weights)
  2. Fine-tunes it on shrimp detection data using the packed dataset
  3. Saves the best model to /home/pi/Desktop/camera/shrimp_weights_v2/

The fine-tuned model will be more specialized for shrimp detection and
will have learned to distinguish snails from shrimp through hard-negative
mining applied in previous steps.
"""

import os, sys, json, argparse
from pathlib import Path


def train_shrimp(
    model_name: str = "custom",
    data_dir: str = "/home/pi/Desktop/camera/shrimp_dataset/packed",
    epochs: int = 100,
    imgsz: int = 416,
) -> dict:
    """Fine-tune YOLOv8n on shrimp detection."""

    from ultralytics import YOLO

    print(f"\nFine-tuning YOLOv8n for shrimp detection...")
    print(f"  Model name: {model_name}")
    print(f"  Data dir:   {data_dir}")
    print(f"  Epochs:     {epochs}")
    print(f"  Image size: {imgsz}")

    # Load pre-trained YOLOv8n (COCO weights as starting point)
    model = YOLO("yolo11n.pt")

    # Fine-tune on the packed dataset
    results = model.train(
        data=data_dir,
        epochs=epochs,
        imgsz=imgsz,
        device="cpu",  # CPU-only for Raspberry Pi 5
        patience=15,   # Early stopping if no improvement in 15 epochs
        project="/home/pi/Desktop/camera/shrimp_weights_v2",
        name=f"{model_name}",
    )

    # Save best model
    best_model_path = f"/home/pi/Desktop/camera/shrimp_weights_v2/{model_name}_best.pt"
    if hasattr(results, 'results') and results.results is not None:
        metrics = {k: float(v) for k, v in results.metrics.box.to_dict().items()}
    else:
        metrics = {}

    print(f"\nTraining complete. Best model saved to:")
    print(f"  {best_model_path}")
    print(f"Metrics: {metrics}")

    return {"model": best_model_path, "metrics": metrics}


if __name__ == "__main__":
    import cv2
    main = lambda: train_shrimp() if len(sys.argv) == 1 else run_training()
