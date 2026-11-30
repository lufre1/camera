#!/usr/bin/env python3
"""Mine hard negatives for the shrimp model.

A hard negative is a tile where the current model fires a false positive (a
detection whose box overlaps no ground-truth shrimp). Adding these (as empty-
label tiles) to training teaches the model to reject the specific background it
currently confuses with shrimp — the highest-precision lever for the live-FP
problem (eval shows FPs cluster at cols 4-5, x~1600).

Works per-tile, exactly matching the training unit: for each source frame it
reuses pack_dataset._tile_frame (which tiles identically to the live tiler at
the model's true config via shrimp_tiled.set_config), runs the model on each
tile, and emits tiles that contain a false-positive detection as empty-label
negatives.

Dedup/cap: FPs at the same location (IoU >= --loc-iou) across frames are
grouped; only the highest-confidence tile per location is kept, capped at
--max-locations total, so one static FP repeated across many frames cannot
flood the dataset.

Output (staging, git-ignored):
  <out>/<model_stem>/train/images/mined_XXXX.jpg
  <out>/<model_stem>/train/labels/mined_XXXX.txt   (empty = negative)
  <out>/<model_stem>/mined_report.json             (per-FP details for review)

Usage:
    python mine_hard_negatives.py --model shrimp_snail_4tile_v7.pt
"""
import argparse
import glob
import json
import os
import random

import cv2
from ultralytics import YOLO

import shrimp_tiled
import pack_dataset

SEED = 42

MATCH_IOU = 0.5   # a detection is an FP if its best GT IoU is below this


def _parse_gt_rows(rows, tw, th):
    """YOLO tile rows ('<cls> cx cy w h', normalized) -> list of (cls, (x1,y1,x2,y2) px)."""
    boxes = []
    for line in rows:
        p = line.split()
        if len(p) < 5:
            continue
        cls, cx, cy, w, h = (float(v) for v in p[:5])
        boxes.append((int(cls),
                      ((cx - w / 2) * tw, (cy - h / 2) * th,
                       (cx + w / 2) * tw, (cy + h / 2) * th)))
    return boxes


def _best_iou(det_box, gt_boxes, det_cls):
    """Best IoU of det_box against GT boxes of the SAME class only.

    A shrimp (class 0) box over a snail (class 1) box is a false positive, not a
    true positive — so matching is class-restricted. For a single-class model
    (all class 0) this is identical to matching all boxes."""
    best = 0.0
    for (gcls, gb) in gt_boxes:
        if gcls != det_cls:
            continue
        iou = shrimp_tiled._iou(det_box, gb)
        if iou > best:
            best = iou
    return best


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="shrimp_snail_4tile_v7.pt",
                    help="model to mine with (detects the false positives). "
                         "Defaults to the current deployed model.")
    ap.add_argument("--tile-config", default=None,
                    help="tiling profile (a key of shrimp_tiled.MODEL_CONFIGS) to "
                         "tile at; defaults to --model. Use the TARGET model's "
                         "profile (e.g. shrimp_snail_4tile_v7.pt) so mined tiles "
                         "match the training layout even when mining with a "
                         "different detection model.")
    ap.add_argument("--source", default="labels",
                    help="which frames to mine: 'labels' = all labeled frames "
                         "(their negative tiles) + fully-negative frames")
    ap.add_argument("--match-iou", type=float, default=MATCH_IOU,
                    help="a detection is an FP if its best GT IoU is below this")
    ap.add_argument("--loc-iou", type=float, default=0.5,
                    help="IoU to group FPs into the same 'location' for dedup")
    ap.add_argument("--max-locations", type=int, default=50,
                    help="cap on distinct FP locations kept per run")
    ap.add_argument("--out", default=None,
                    help="output dir (default: shrimp_mined_neg)")
    args = ap.parse_args(argv)

    # Tiling layout comes from --tile-config (the TARGET model's profile), so
    # mined tiles match the training layout even when the detection model is a
    # different (e.g. not-yet-trained) model.
    tile_config = args.tile_config or args.model
    shrimp_tiled.set_config(tile_config)
    model_stem = os.path.splitext(os.path.basename(tile_config))[0]
    out = args.out or os.path.join(pack_dataset.ROOT, "shrimp_mined_neg")
    out_dir = os.path.join(out, model_stem)
    img_dir = os.path.join(out_dir, "train", "images")
    lbl_dir = os.path.join(out_dir, "train", "labels")
    os.makedirs(img_dir, exist_ok=True)
    os.makedirs(lbl_dir, exist_ok=True)
    # Clear stale mined tiles from a previous run.
    for d in (img_dir, lbl_dir):
        for f in glob.glob(os.path.join(d, "mined_*")):
            os.remove(f)

    model = YOLO(args.model)

    # Collect source frames (reuse pack_dataset.collect: labeled frames, eval excluded).
    items = pack_dataset.collect()
    if args.source == "labels":
        frames = list(items.items())
    else:
        print(f"unknown --source '{args.source}'")
        return 1
    print(f"mining {len(frames)} frames with model {args.model} "
          f"({shrimp_tiled.TILE_COLS}x{shrimp_tiled.TILE_ROWS} @ {shrimp_tiled.IMGSZ})")

    # locations: {loc_key: [conf, tile_img, box, source_stem]}
    locations = {}
    n_fp_tiles = 0
    for stem, (img_path, label_path, _pos) in frames:
        img = cv2.imread(img_path)
        if img is None:
            print(f"unreadable: {img_path}")
            continue
        for ti, (tile, rows) in enumerate(
                pack_dataset._sample_crops(img, label_path, random.Random(SEED))):
            th, tw = tile.shape[:2]
            gt_boxes = _parse_gt_rows(rows, tw, th)
            r = model(tile, imgsz=shrimp_tiled.IMGSZ,
                      conf=shrimp_tiled.CONF_MIN, verbose=False)[0]
            if r.boxes is None:
                continue
            for b in r.boxes:
                bx1, by1, bx2, by2 = (float(v) for v in b.xyxy[0].tolist())
                c = float(b.conf[0])
                det_cls = int(b.cls[0])
                if c < shrimp_tiled.CONF_MIN:
                    continue
                if det_cls != 0:
                    # Only shrimp (class 0) false positives are mined as empty
                    # negatives. A snail (class 1) detection is a real object,
                    # not a background FP — mining it as an empty crop would
                    # contradict its class-1 label elsewhere.
                    continue
                det_box = (bx1, by1, bx2, by2)
                if _best_iou(det_box, gt_boxes, det_cls) >= args.match_iou:
                    continue  # true positive (real shrimp) — not a hard negative
                # False positive: group by location (IoU against existing locs).
                n_fp_tiles += 1
                placed = False
                for key, (lconf, _ltile, lbox, _lsrc) in locations.items():
                    if shrimp_tiled._iou(det_box, lbox) >= args.loc_iou:
                        if c > lconf:
                            locations[key] = [c, tile, det_box, stem]
                        placed = True
                        break
                if not placed:
                    locations[len(locations)] = [c, tile, det_box, stem]

    # Cap by confidence across all locations.
    ranked = sorted(locations.items(), key=lambda kv: kv[1][0], reverse=True)
    kept = ranked[:args.max_locations]

    report = []
    for i, (key, (c, tile, box, src)) in enumerate(kept):
        name = f"mined_{i:04d}"
        cv2.imwrite(os.path.join(img_dir, name + ".jpg"), tile,
                    [cv2.IMWRITE_JPEG_QUALITY, 85])
        open(os.path.join(lbl_dir, name + ".txt"), "w").close()  # empty = negative
        report.append({"file": name + ".jpg", "conf": round(c, 3),
                       "box": [round(v, 1) for v in box], "source": src})

    with open(os.path.join(out_dir, "mined_report.json"), "w") as f:
        json.dump(report, f, indent=2)

    print(f"FP tiles found: {n_fp_tiles} across {len(locations)} distinct locations; "
          f"kept {len(kept)} (cap {args.max_locations})")
    print(f"mined negatives written to {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
