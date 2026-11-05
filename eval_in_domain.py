#!/usr/bin/env python3
"""Evaluate the shrimp model on an in-domain folder (Phase 4 calibration).

Runs the same tiled pipeline as the live stream over every image in a folder
and reports detection/confidence/box-size stats, so you can pick CONF,
MAX_BOX_FRAC and ROI with real numbers instead of guesses.

Usage:
    python eval_in_domain.py <folder>                 # uses current config
    python eval_in_domain.py <folder> --conf 0.15 --max-box-frac 0.10
    python eval_in_domain.py <folder> --save out_dir  # also write annotated copies

Expected input: a folder of jpg/png images from YOUR tank (e.g.
shrimp_dataset/raw/). For honest precision you need to know which images
contain the shrimp — mark such subfolders and the script reports precision
when given --shrimp-subdirs.
"""
import argparse
import glob
import os

import cv2
from ultralytics import YOLO
import shrimp_tiled

MODEL = "shrimp_snail_4tile_v2.pt"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("folder", help="folder of jpg/png images from your tank")
    ap.add_argument("--conf", type=float, default=None,
                    help="override shrimp_tiled.CONF")
    ap.add_argument("--max-box-frac", type=float, default=None,
                    help="override shrimp_tiled.MAX_BOX_FRAC")
    ap.add_argument("--roi", type=float, nargs=4,
                    metavar=("L", "T", "R", "B"), default=None,
                    help="override ROI as fractions of frame (left top right bottom)")
    ap.add_argument("--shrimp-subdirs", type=str, default=None,
                    help="comma-separated subdir names that DO contain the shrimp; "
                         "enables precision/recall reporting")
    ap.add_argument("--save", default=None,
                    help="directory to write annotated copies into")
    args = ap.parse_args()

    if args.conf is not None:
        shrimp_tiled.CONF = args.conf
    if args.max_box_frac is not None:
        shrimp_tiled.MAX_BOX_FRAC = args.max_box_frac
    if args.roi is not None:
        l, t, r, b = args.roi
        shrimp_tiled.ROI_TL = (l, t)
        shrimp_tiled.ROI_BR = (r, b)
    if args.save:
        os.makedirs(args.save, exist_ok=True)

    model = YOLO(MODEL)
    files = sorted(glob.glob(os.path.join(args.folder, "*.jpg"))
                   + glob.glob(os.path.join(args.folder, "*.png"))
                   + glob.glob(os.path.join(args.folder, "*.jpeg")))
    if not files:
        print(f"no images found in {args.folder}")
        return 1

    n_with = n_empty = 0
    confs, box_fracs = [], []
    tp = fp = fn = tn = None
    for p in files:
        img = cv2.imread(p)
        if img is None:
            continue
        H, W = img.shape[:2]
        dets = shrimp_tiled.detect_tiled(model, img)
        has = len(dets) > 0
        n_with += has
        n_empty += not has
        confs.extend(d[0] for d in dets)
        box_fracs.extend(((d[4] - d[2]) * (d[5] - d[3])) / (W * H) for d in dets)
        name = os.path.splitext(os.path.basename(p))[0]
        if args.save:
            cv2.imwrite(os.path.join(args.save, f"{name}.jpg"),
                        shrimp_tiled.annotate(img, dets))
        print(f"{name}: {len(dets)} box(es)"
              + (f" max_conf={max(d[0] for d in dets):.3f}" if dets else ""))

        if args.shrimp_subdirs:
            subdirs = [s for s in args.shrimp_subdirs.split(",") if s]
            rel = os.path.relpath(p, args.folder)
            has_shrimp = rel.split(os.sep)[0] in subdirs
            if has and has_shrimp:
                tp = (tp or 0) + 1
            elif has and not has_shrimp:
                fp = (fp or 0) + 1
            elif not has and has_shrimp:
                fn = (fn or 0) + 1
            else:
                tn = (tn or 0) + 1

    print("\n=== SUMMARY ===")
    print(f"images: {len(files)}   with detections: {n_with}   empty: {n_empty}")
    if confs:
        import numpy as np
        c = np.array(confs)
        print(f"boxes: {len(c)}   conf min={c.min():.3f} med={np.median(c):.3f} "
              f"p90={np.percentile(c, 90):.3f} max={c.max():.3f}")
    if box_fracs:
        import numpy as np
        f = np.array(box_fracs)
        print(f"box area fraction of frame: med={np.median(f):.4f} "
              f"p90={np.percentile(f, 90):.4f} max={f.max():.4f}")
    if args.shrimp_subdirs:
        tp, fp, fn, tn = tp or 0, fp or 0, fn or 0, tn or 0
        prec = tp / (tp + fp) if (tp + fp) else float("nan")
        rec = tp / (tp + fn) if (tp + fn) else float("nan")
        print(f"precision={prec:.3f}  recall={rec:.3f}  (TP={tp} FP={fp} FN={fn} TN={tn})")
    print(f"config used: conf={shrimp_tiled.CONF} imgsz={shrimp_tiled.IMGSZ} "
          f"tiles={shrimp_tiled.TILE_COLS}x{shrimp_tiled.TILE_ROWS} "
          f"max_box_frac={shrimp_tiled.MAX_BOX_FRAC} "
          f"roi={shrimp_tiled.ROI_TL}-{shrimp_tiled.ROI_BR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
