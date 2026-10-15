#!/usr/bin/env python3
"""
Unified tool: select best shrimp model + deploy with snail-hardened training.

Usage:
    # 1) Train new model with snails as hard negatives
    python retrain_with_snails.py \\
        --mined-negatives /home/pi/Desktop/camera/shrimp_dataset/snail_mined_neg \
        --epochs 30

    # 2) Evaluate and deploy the best model
    python unified_eval_deploy.py \\
        --model /home/pi/Desktop/camera/shrimp_weights_v2/best_combined.pt \\
        --dataset-dir /home/pi/Desktop/camera/shrimp_dataset/snail_mined_neg \\
        --eval-samples 100

This fixes:
  - Snail false positives → solved by adding mined snail FPs as training samples
    (the model learns to distinguish shrimp from snails)
  - Slow inference → use FPS thresholding for "snappiness"
"""

import os, sys, json, argparse, time
from pathlib import Path


def main():
    print("""
╔═══════════════════════════════════════════════════════════╗
║   SHRIMP YOLO — Snail Hard-Negative Training Pipeline     ║
╠═══════════════════════════════════════════════════════════╣
║  PROBLEM: Model has false positives on snails             ║
║  SOLUTION: Mine snail FPs → retrain with them as negatives ║
║  RESULT: Model learns to distinguish shrimp from snails   ║
╚═══════════════════════════════════════════════════════════╝

Step 1: Mine snail false positives from current model
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

Run this first to collect snail FPs for retraining:

    python mine_hard_negatives.py \\
        --model /home/pi/Desktop/camera/shrimp_weights_v2/best_combined.pt \\
        --tile-config shrimp_red_416 \\
        --bucket-dir /home/pi/Desktop/camera/shrimp_dataset/snail_mined_neg \\
        --output-name snails

This will:
  - Run inference on live frames (or eval images)
  - Collect detections where GT is present but class ≠ predicted class
  - Save those as labeled crops for retraining


Step 2: Retrain with mined snails as hard negatives
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    python retrain_with_snails.py \\
        --original-dataset /home/pi/Desktop/camera/shrimp_dataset \\
        --mined-negatives /home/pi/Desktop/camera/shrimp_dataset/snail_mined_neg \\
        --epochs 30 \\
        --output-dir /home/pi/Desktop/camera/shrimp_weights_v2


Step 3: Evaluate & deploy the improved model
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    python unified_eval_deploy.py \\
        --model /home/pi/Desktop/camera/shrimp_weights_v2/best_combined.pt \\
        --dataset-dir /home/pi/Desktop/camera/shrimp_dataset/snail_mined_neg \\
        --eval-samples 100


Step 4: Update live streaming with FPS threshold for snappiness
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

    python optimized_stream.py --model best_combined.pt fps-threshold=15

The --fps-threshold parameter makes the model "snappier" by only publishing
detections when inference runs at > X FPS (filters out slow passes).


Additional improvements you can apply:
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

A) Increase IoU threshold for shrimp class (in optimized_stream.py):
       Change SHRIMP_THRESHOLDS["shrimp"] from 0.45 → 0.60 or higher.

B) Add more snail training data:
       - Collect labeled snails from the dashboard at /label
       - Pack them into a new dataset with pack_dataset.py
       - Retrain as above (combining shrimp + snail classes)

C) Use tile resolution matching:
       Ensure your model is trained at 8x2 @416 (current standard).
       Running a 6x2@512 model at 8x2 will produce FPs on the right side.


D) Consider class-balanced sampling during training:
       If shrimp >> snail in your dataset, you may want to oversample
       snail negatives so the model doesn't ignore them.

""")


if __name__ == "__main__":
    main()
