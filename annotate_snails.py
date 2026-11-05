#!/usr/bin/env python3
"""Auto-annotate snails in the labeled frame set with the snail bootstrap model.

Runs the 1-class snail annotator (snail_annotator_416.pt) over every frame in
shrimp_dataset/raw/ using the same 8x2 @416 tiling as the live stream, and
MERGES the predicted snail boxes (class 1) into the existing
shrimp_dataset/labels/*.txt files WITHOUT touching the existing class-0 (shrimp)
rows. A predicted snail is skipped if it overlaps an existing class-1 (snail)
box (IoU>=0.5, already labeled) or an existing class-0 (shrimp) box (IoU>=0.5,
suspect). Label files are backed up before the first merge.

The snail model is 1-class (its class 0 = snail); detections are remapped to
class 1 in the label files. Only raw/ is touched — the held-out eval split
(shrimp_dataset/eval/) is never auto-annotated.

With --replace, each target frame's label file is REWRITTEN as its class-0
(shrimp) rows + the new snail rows: pre-existing class-1 rows (from an older
annotator pass) are dropped. Use it together with --skip-list so that only
unrefined frames are rewritten.

Usage:
    python3 annotate_snails.py                 # annotate all raw frames
    python3 annotate_snails.py --min-conf 0.25 # lower the snail conf threshold
    python3 annotate_snails.py --dry-run       # report what would be added
    sudo python3 annotate_snails.py --min-conf 0.30 \\
        --skip-list shrimp_dataset/snail_refined.txt \\
        --backup-dir shrimp_dataset/labels_bak_pre_v3 --replace
"""
import argparse
import glob
import os
import shutil

import cv2
import numpy as np

import shrimp_tiled

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "shrimp_dataset", "raw")
LABELS = os.path.join(ROOT, "shrimp_dataset", "labels")
EVAL = os.path.join(ROOT, "shrimp_dataset", "eval")
MODEL = "snail_annotator_416.pt"
BACKUP = os.path.join(ROOT, "shrimp_dataset", "labels_bak_snail_seed")
MATCH_IOU = 0.5


def _iou(a, b):
    ax1, ay1, ax2, ay2 = a
    bx1, by1, bx2, by2 = b
    iw = min(ax2, bx2) - max(ax1, bx1)
    ih = min(ay2, by2) - max(ay1, by1)
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def _snail_dets(model, img, min_conf):
    """Tiled snail detection. Returns [conf, x1, y1, x2, y2] in full-frame px."""
    H, W = img.shape[:2]
    x0, y0 = int(W * shrimp_tiled.ROI_TL[0]), int(H * shrimp_tiled.ROI_TL[1])
    x1, y1 = int(W * shrimp_tiled.ROI_BR[0]), int(H * shrimp_tiled.ROI_BR[1])
    roi = img[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]
    dets = []
    for tx0, ty0, tx1, ty1 in shrimp_tiled._tiles(rw, rh, shrimp_tiled.TILE_COLS,
                                                   shrimp_tiled.TILE_ROWS,
                                                   shrimp_tiled.TILE_OVERLAP):
        tile = roi[ty0:ty1, tx0:tx1]
        r = model(tile, imgsz=shrimp_tiled.IMGSZ, conf=min_conf, verbose=False)[0]
        if r.boxes is None:
            continue
        for b in r.boxes:
            c = float(b.conf[0])
            if c < min_conf:
                continue
            bx1, by1, bx2, by2 = (float(v) for v in b.xyxy[0].tolist())
            dets.append([c, bx1 + tx0 + x0, by1 + ty0 + y0,
                         bx2 + tx0 + x0, by2 + ty0 + y0])
    if not dets:
        return []
    boxes = [[int(d[1]), int(d[2]), int(d[3] - d[1]), int(d[4] - d[2])] for d in dets]
    scores = [d[0] for d in dets]
    keep = cv2.dnn.NMSBoxes(boxes, scores, min_conf, shrimp_tiled.IOU)
    keep = list(np.asarray(keep).reshape(-1))
    return [dets[i] for i in keep]


def _parse(label_path, W, H):
    """Parse a label file -> list of (cls, x1, y1, x2, y2) full-frame px."""
    boxes = []
    if not os.path.exists(label_path):
        return boxes
    for line in open(label_path):
        p = line.split()
        if len(p) < 5:
            continue
        cls, cx, cy, w, h = (float(v) for v in p[:5])
        boxes.append((int(cls),
                      (cx - w / 2) * W, (cy - h / 2) * H,
                      (cx + w / 2) * W, (cy + h / 2) * H))
    return boxes


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--min-conf", type=float, default=0.30,
                    help="snail confidence threshold (default 0.30)")
    ap.add_argument("--dry-run", action="store_true",
                    help="report what would be added without writing")
    ap.add_argument("--skip-list", default=None, metavar="FILE",
                    help="one frame stem per line; those frames are never "
                         "touched (e.g. user-refined frames)")
    ap.add_argument("--backup-dir", default=None, metavar="DIR",
                    help="back up LABELS to DIR before writing (DIR must not "
                         "exist yet)")
    ap.add_argument("--replace", action="store_true",
                    help="rewrite each target frame as shrimp rows + new "
                         "snail rows (drops pre-existing snail rows) instead "
                         "of appending; frames with no new detection are "
                         "rewritten without snail rows")
    args = ap.parse_args()

    skip = set()
    if args.skip_list:
        with open(args.skip_list) as f:
            skip = {l.strip() for l in f if l.strip()}

    model_path = os.path.join(ROOT, MODEL)
    if not os.path.isfile(model_path):
        print(f"model not found: {model_path} (download the kernel output first)")
        return 1
    # The snail annotator was trained at the 8x2 @416 layout (its own registry
    # entry; kept after the 2026-11-05 shrimp-model retirement).
    shrimp_tiled.set_config("snail_annotator_416.pt")
    from ultralytics import YOLO
    model = YOLO(model_path)

    # Never auto-annotate the held-out eval split (it is not in raw/, but guard
    # against a frame name collision just in case).
    eval_stems = set()
    if os.path.isdir(os.path.join(EVAL, "images")):
        for f in os.listdir(os.path.join(EVAL, "images")):
            eval_stems.add(os.path.splitext(f)[0])

    files = sorted(glob.glob(os.path.join(RAW, "*.jpg")))
    if not files:
        print(f"no images in {RAW}")
        return 1

    if not args.dry_run:
        if args.backup_dir:
            if os.path.exists(args.backup_dir):
                print(f"refusing: backup dir already exists: {args.backup_dir}")
                return 1
            shutil.copytree(LABELS, args.backup_dir)
            print(f"backed up labels -> {args.backup_dir}")
        elif not os.path.isdir(BACKUP):
            shutil.copytree(LABELS, BACKUP)
            print(f"backed up labels -> {BACKUP}")

    n_frames = n_added = n_skip_dup = n_skip_shrimp = n_dropped = 0
    touched = []
    for p in files:
        name = os.path.splitext(os.path.basename(p))[0]
        if name in eval_stems or name in skip:
            continue
        img = cv2.imread(p)
        if img is None:
            continue
        H, W = img.shape[:2]
        dets = _snail_dets(model, img, args.min_conf)
        lp = os.path.join(LABELS, name + ".txt")
        existing = _parse(lp, W, H)
        # In replace mode the pre-existing snail rows are being discarded, so
        # they must not suppress new detections.
        existing_snails = [] if args.replace else \
            [b for (c, *b) in existing if c == 1]
        existing_shrimp = [b for (c, *b) in existing if c == 0]
        new_rows = []
        for (c, bx1, by1, bx2, by2) in dets:
            box = (bx1, by1, bx2, by2)
            if any(_iou(box, s) >= MATCH_IOU for s in existing_snails):
                n_skip_dup += 1
                continue
            if any(_iou(box, s) >= MATCH_IOU for s in existing_shrimp):
                n_skip_shrimp += 1
                continue
            cx = (bx1 + bx2) / 2 / W
            cy = (by1 + by2) / 2 / H
            w = (bx2 - bx1) / W
            h = (by2 - by1) / H
            new_rows.append(f"1 {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
        if args.replace:
            n_dropped += len(existing) - len(existing_shrimp)
            n_frames += 1
            n_added += len(new_rows)
            if new_rows:
                touched.append((name, len(new_rows)))
            if not args.dry_run and (os.path.exists(lp) or new_rows):
                # Read the shrimp rows BEFORE truncating the file.
                old_shrimp = []
                if os.path.exists(lp):
                    with open(lp) as rf:
                        old_shrimp = [l for l in rf if l.startswith("0 ")]
                with open(lp, "w") as f:
                    for line in old_shrimp:
                        f.write(line if line.endswith("\n") else line + "\n")
                    for row in new_rows:
                        f.write(row + "\n")
        else:
            if not new_rows:
                continue
            n_frames += 1
            n_added += len(new_rows)
            touched.append((name, len(new_rows)))
            if not args.dry_run:
                with open(lp, "a") as f:
                    for row in new_rows:
                        f.write(row + "\n")

    if args.replace:
        print(f"frames rewritten: {n_frames}   "
              f"frames with new snail boxes: {len(touched)}   "
              f"boxes added: {n_added}   old snail rows dropped: {n_dropped}")
    else:
        print(f"frames with new snail boxes: {n_frames}   boxes added: {n_added}")
    print(f"skipped (dup snail): {n_skip_dup}   "
          f"skipped (overlaps shrimp): {n_skip_shrimp}")
    for name, n in touched:
        print(f"  {name}: +{n}")
    if args.dry_run:
        print("(dry run — no files written)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
