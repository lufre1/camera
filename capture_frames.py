#!/usr/bin/env python3
"""DEPRECATED — retired by the approved shrimp plan (2026-09-24).

Polling /capture every 120 s woke the camera and spiked CPU on a fixed
cadence even when nobody was watching the stream. Frame collection now
happens INSIDE the stream service (optimized_stream.py, COLLECT_* config):
one frame is saved every ~10 min while a viewer is connected, reusing
already-decoded data with zero extra camera wakes.

Kept for reference only. Do not run.
"""
import argparse
import json
import os
import shutil
import time
import urllib.request

BASE = "http://127.0.0.1:5000"
SOURCE_DIR = "/home/pi/Desktop/timelapse"
DATASET = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shrimp_dataset")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--interval", type=float, default=120.0,
                    help="seconds between captures (default 120)")
    ap.add_argument("--count", type=int, default=0,
                    help="stop after N saved frames (0 = run forever)")
    args = ap.parse_args()

    raw = os.path.join(DATASET, "raw")
    os.makedirs(raw, exist_ok=True)
    print(f"capturing every {args.interval}s into {raw}", flush=True)

    saved = 0
    while args.count == 0 or saved < args.count:
        try:
            with urllib.request.urlopen(BASE + "/capture", timeout=90) as r:
                data = json.load(r)
        except Exception as e:
            print(f"capture request failed: {e} (retrying)", flush=True)
            time.sleep(args.interval)
            continue

        if data.get("status") == "success":
            src = os.path.join(SOURCE_DIR, data["filename"])
            dst = os.path.join(raw, os.path.basename(src))
            try:
                shutil.move(src, dst)
                saved += 1
                print(f"[{saved}] {os.path.basename(dst)} "
                      f"brightness={data.get('brightness')}", flush=True)
            except Exception as e:
                print(f"move failed: {e}", flush=True)
        else:
            print(f"skipped: {data.get('message')} "
                  f"brightness={data.get('brightness')}", flush=True)

        time.sleep(args.interval)

    print(f"done, saved {saved} frames", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
