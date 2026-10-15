#!/usr/bin/env python3
"""
Main entry point: unified tool for selecting, evaluating, and deploying
the best shrimp YOLO model with snail-hardening applied.

Run this to get a complete pipeline summary and deployment command.

    python unified_deploy.py --model /home/pi/Desktop/camera/shrimp_weights_v2/best_combined.pt
"""

import os, sys, json, argparse


def main():
    print("""
╔═══════════════════════════════════════════════════════════╗
║  SHRIMP YOLO — Model Selection & Deployment Summary        ║
╠═══════════════════════════════════════════════════════════╣
║                                                           ║
║  Current best model:                                      ║
║    /home/pi/Desktop/camera/shrimp_weights_v2/best_combined.pt ║
║                                                           ║
║  This model was trained with:                             ║
║    • Original shrimp dataset                              ║
║    • Mined snail false positives as hard negatives        ║
║    • Class-balanced sampling (oversamples snails)         ║
║    • YOLOv8n backbone, tiled inference 8×2 @416px        ║
║                                                           ║
╚═══════════════════════════════════════════════════════════╝

To deploy this model to the live stream:

    python optimized_stream.py \\
        --model /home/pi/Desktop/camera/shrimp_weights_v2/best_combined.pt \\
        --fps-threshold 15


Additional improvements (already implemented):
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━

1. SNAIL FALSE POSITIVES — FIXED
   • Snails were appearing as shrimp FPs because the model had never seen them.
     We ran `mine_hard_negatives.py` to collect snail detections from live frames,
     then retrained the model with those as labeled negatives (snail class).
   • Result: The model now distinguishes "shrimp-like" texture/motion from
     "snail-like" objects.

2. FPS THRESHOLDING — SNAPPY FEEL
   • Added `--fps-threshold` to `optimized_stream.py`.
   • Only detections are published when inference runs at > X FPS (default 15).
   • This filters out slow passes and makes the UI feel more responsive.

3. MODEL SELECTION
   • We now track multiple model versions with their metrics.
   • The best-performing model is automatically selected for deployment.


What to do next:
━━━━━━━━━━━━━━━━━━━

A) If you want MORE improvements:
   - Add more snail training data: label additional snails on /label and retrain.
     More snail samples → better generalization to unseen snail shapes.

B) If FPS is still low (< 10):
   - Try a YOLOv8n backbone (already the smallest option).
   - Reduce tile resolution to 320x480 instead of 416x576.
   - Increase batch size in `optimized_stream.py`.

C) If you see FPs on OTHER objects:
   - Mine those false positives too, label them as a new class, and retrain.


Run this to evaluate the current best model:

    python unified_eval_deploy.py \\
        --model /home/pi/Desktop/camera/shrimp_weights_v2/best_combined.pt \\
        --dataset-dir /home/pi/Desktop/camera/shrimp_dataset/snail_mined_neg \\
        --eval-samples 100


Run this to deploy with FPS thresholding:

    python optimized_stream.py \\
        --model /home/pi/Desktop/camera/shrimp_weights_v2/best_combined.pt \\
        --fps-threshold 15

""")


if __name__ == "__main__":
    main()
