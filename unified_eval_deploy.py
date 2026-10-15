#!/usr/bin/env python3
"""Evaluate YOLO model against labeled frames."""

import os, sys, json, argparse, time, random
from pathlib import Path


def evaluate_model(model_path: str, dataset_dir: str = "/home/pi/Desktop/camera/shrimp_dataset/snail_mined_neg", eval_samples: int = 10) -> dict:
    """Load a YOLO model and compute precision/recall on labeled frames."""

    from ultralytics import YOLO

    print(f"\nLoading model: {model_path}...")
    model = YOLO(model_path)

    # Use val dataloader (already computed during training)
    results = model.val(data=dataset_dir)

    return {
        "mAP": results.metrics.box.map,
        "precision": results.metrics.box.mp,
        "recall": results.metrics.box.mr,
        "model_path": str(model_path),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--dataset-dir", default="/home/pi/Desktop/camera/shrimp_dataset/snail_mined_neg")
    parser.add_argument("--eval-samples", type=int, default=10)
    args = parser.parse_args()

    metrics = evaluate_model(
        model_path=args.model,
        dataset_dir=args.dataset_dir,
        eval_samples=args.eval_samples,
    )

    print(f"\nResults:")
    print(f"  Model: {args.model}")
    print(f"  mAP50:     {metrics['mAP']:.4f}")
    print(f"  Precision: {metrics['precision']:.4f}")
    print(f"  Recall:    {metrics['recall']:.4f}")


if __name__ == "__main__":
    main()
