#!/usr/bin/env python3
"""Capture a short contiguous clip of the tank for temporal (live-path) eval.

The held-out eval set (shrimp_dataset/eval/) is stills captured ~10 min apart,
so the live temporal pipeline (EMA background in shrimp_tiled.update() + the
Phase 1.4 tracker) cannot be validated on them — the background model and track
association are meaningless across non-contiguous frames. This script captures
a burst of frames at the live worker cadence (~1.9 s apart, matching the ~2 s
AI pass on the Pi) so the temporal pipeline can be evaluated honestly.

Frames are written to shrimp_dataset/clips/<timestamp>/images/*.jpg. They are
kept OUT of the train/eval stills sets: pack_dataset.collect() only reads
shrimp_dataset/labels/, so clip frames never leak into training. Label them
frame-by-frame (YOLO class 0, empty file = negative) in
shrimp_dataset/clips/<timestamp>/labels/ before running eval_temporal.py.

Usage:
    python capture_clip.py --frames 60 --interval 1.9
    python capture_clip.py --frames 30 --out shrimp_dataset/clips/my_clip
"""
import argparse
import os
import time

import cv2
import numpy as np
from picamera2 import Picamera2

REPO = os.path.dirname(os.path.abspath(__file__))
DEFAULT_OUT = os.path.join(REPO, "shrimp_dataset", "clips")
STREAM_W, STREAM_H = 2560, 1440
MIN_BRIGHTNESS = 100.0   # skip frames darker than this (same as /api/label/capture)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--frames", type=int, default=60,
                    help="number of frames to capture (default 60)")
    ap.add_argument("--interval", type=float, default=1.9,
                    help="seconds between frames, matching the live worker "
                         "cadence (default 1.9)")
    ap.add_argument("--out", default=None,
                    help="output dir (default: shrimp_dataset/clips/<timestamp>)")
    args = ap.parse_args()

    if args.frames < 2:
        print("need at least 2 frames for a meaningful clip")
        return 1

    out = args.out or os.path.join(
        DEFAULT_OUT, time.strftime("clip_%Y-%m-%d_%H-%M-%S"))
    img_dir = os.path.join(out, "images")
    lbl_dir = os.path.join(out, "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)

    picam2 = Picamera2()
    video_config = picam2.create_video_configuration(
        main={'size': (STREAM_W, STREAM_H)})
    picam2.configure(video_config)
    picam2.set_controls({
        "NoiseReductionMode": 1,
        "FrameRate": 15,
        "AfMode": 2,
    })

    was_running = picam2.started
    if not was_running:
        picam2.start()
        time.sleep(2)  # let the sensor warm up

    names, skipped_dark = [], 0
    try:
        for i in range(args.frames):
            _ = picam2.capture_array()  # flush the stale/dark frame
            time.sleep(0.5)
            arr = picam2.capture_array()
            brightness = float(np.mean(arr))
            if brightness < MIN_BRIGHTNESS:
                skipped_dark += 1
                continue
            name = f"frame_{i:04d}.jpg"
            cv2.imwrite(os.path.join(img_dir, name),
                        cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
            names.append(name)
            if i < args.frames - 1:
                time.sleep(max(0.0, args.interval - 0.5))
        if not names:
            print(f"all {args.frames} frames too dark; nothing captured")
            return 1
        print(f"captured {len(names)} frames ({skipped_dark} too dark) -> {out}")
        print(f"label them in {lbl_dir} (YOLO class 0, empty file = negative), "
              f"then run eval_temporal.py --clip {out}")
        return 0
    finally:
        if not was_running:
            picam2.stop()


if __name__ == "__main__":
    raise SystemExit(main())
