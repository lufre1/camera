#!/usr/bin/env python3
"""Pack a 1-class snail dataset for the bootstrap annotator.

The main 2-class model (shrimp_snail_416.pt) never learned the snail class:
snails are ~2.4% of training instances and the val split had zero snails. This
script builds a dedicated 1-class snail dataset (class 0 = snail) from the
existing hand-labeled snail boxes, to train a snail-only detector that can
auto-annotate the full frame set (see annotate_snails.py).

Sources:
  shrimp_dataset/raw/*.jpg + shrimp_dataset/labels/*.txt
  - frames with >=1 class-1 (snail) row -> snail frames (positives)
  - other frames -> background negatives

With --refined-list FILE (one frame stem per line), ONLY the listed frames are
used as positive sources. Snail-labeled frames NOT in the list (e.g. frames
whose snail rows were auto-annotated by a previous annotator version and never
user-refined) are excluded entirely — not as positives and not as background,
because their crops contain unlabeled snails.

Crops are sampled at the live tiler's tile scale (shrimp_tiled profile) so the
annotator's inference matches training. Positives are anchored on snail boxes
(jittered); negatives are random crops with no snail. Snail frames are split by
capture day so val snails come from a different day than train (no
near-duplicate leakage).

Usage:
    python3 pack_snail_bootstrap.py            # dry run: build folder, print next steps
    python3 pack_snail_bootstrap.py --push     # also push to Kaggle
    python3 pack_snail_bootstrap.py --refined-list shrimp_dataset/snail_refined.txt
"""
import argparse
import json
import os
import random
import shutil
import sys

import cv2

import shrimp_tiled
import pack_dataset as pd  # reuse _crop_size, time_bucket_of, kaggle_user, push

ROOT = pd.ROOT
RAW = pd.RAW
LABELS = pd.LABELS
EVAL = pd.EVAL
OUT = os.path.join(ROOT, "shrimp_snail_bootstrap_416")
SEED = 42

POS_CROPS_PER_SNAIL = 2        # jittered crops anchored on each snail box
NEG_CROPS_PER_SNAIL_FRAME = 4  # background crops per snail frame
NEG_TARGET_RATIO = 1.0         # aim for ~this many negatives per positive


def _parse_boxes(label_path, W, H):
    """Parse a YOLO label file -> list of (cls, x1, y1, x2, y2) full-frame px."""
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


def _snail_crops(img, snails, rng):
    """Sample crops from a snail frame. Returns a list of (crop, [rows]).

    Positives: POS_CROPS_PER_SNAIL jittered crops anchored on each snail box
    (every snail box whose center falls in the crop is labeled class 0).
    Negatives: NEG_CROPS_PER_SNAIL_FRAME random crops with no snail box center.
    """
    H, W = img.shape[:2]
    x0, y0 = int(W * shrimp_tiled.ROI_TL[0]), int(H * shrimp_tiled.ROI_TL[1])
    x1, y1 = int(W * shrimp_tiled.ROI_BR[0]), int(H * shrimp_tiled.ROI_BR[1])
    roi = img[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]
    cw, ch = pd._crop_size()
    cw, ch = min(cw, rw), min(ch, rh)

    # Only snails whose center is inside the ROI are detectable by the tiler;
    # snails above the ROI are structurally invisible and are skipped (their
    # anchored crops would just be background).
    snails_roi = [(bx1 - x0, by1 - y0, bx2 - x0, by2 - y0)
                  for (_c, bx1, by1, bx2, by2) in snails
                  if y0 <= (by1 + by2) / 2.0 < y1]

    def _rows_for(cx0, cy0):
        rows = []
        for (bx1, by1, bx2, by2) in snails_roi:
            bcx = (bx1 + bx2) / 2.0
            bcy = (by1 + by2) / 2.0
            if not (cx0 <= bcx < cx0 + cw and cy0 <= bcy < cy0 + ch):
                continue
            l = max(cx0, bx1) - cx0
            t = max(cy0, by1) - cy0
            r = min(cx0 + cw, bx2) - cx0
            b = min(cy0 + ch, by2) - cy0
            if r - l < 2 or b - t < 2:
                continue
            rows.append(f"0 {(l + r) / 2 / cw:.6f} {(t + b) / 2 / ch:.6f} "
                        f"{(r - l) / cw:.6f} {(b - t) / ch:.6f}")
        return rows

    def _overlaps_snail(cx0, cy0):
        for (bx1, by1, bx2, by2) in snails_roi:
            if not (bx2 <= cx0 or bx1 >= cx0 + cw
                    or by2 <= cy0 or by1 >= cy0 + ch):
                return True
        return False

    out = []
    # Positives: anchor on each snail box (jittered so the box stays inside).
    for (bx1, by1, bx2, by2) in snails_roi:
        bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
        for _ in range(POS_CROPS_PER_SNAIL):
            jx = cw * pd.CROP_JITTER
            jy = ch * pd.CROP_JITTER
            cx0 = min(max(bcx - cw / 2 + rng.uniform(-jx, jx), 0), rw - cw)
            cy0 = min(max(bcy - ch / 2 + rng.uniform(-jy, jy), 0), rh - ch)
            crop = roi[int(cy0):int(cy0) + ch, int(cx0):int(cx0) + cw]
            out.append((crop, _rows_for(cx0, cy0)))
    # Negatives: random crops with no snail box center.
    for _ in range(NEG_CROPS_PER_SNAIL_FRAME):
        cx0 = cy0 = 0
        for _ in range(20):
            cx0 = rng.randrange(0, rw - cw + 1)
            cy0 = rng.randrange(0, rh - ch + 1)
            if not _overlaps_snail(cx0, cy0):
                break
        crop = roi[int(cy0):int(cy0) + ch, int(cx0):int(cx0) + cw]
        out.append((crop, _rows_for(cx0, cy0)))
    return out


def _bg_crop(img, rng):
    """A single random background crop (no labels) from a frame."""
    H, W = img.shape[:2]
    x0, y0 = int(W * shrimp_tiled.ROI_TL[0]), int(H * shrimp_tiled.ROI_TL[1])
    x1, y1 = int(W * shrimp_tiled.ROI_BR[0]), int(H * shrimp_tiled.ROI_BR[1])
    roi = img[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]
    cw, ch = pd._crop_size()
    cw, ch = min(cw, rw), min(ch, rh)
    cx0 = rng.randrange(0, rw - cw + 1)
    cy0 = rng.randrange(0, rh - ch + 1)
    return roi[cy0:cy0 + ch, cx0:cx0 + cw], []


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--push", action="store_true",
                    help="push the dataset to Kaggle with the kaggle CLI")
    ap.add_argument("--model", default="shrimp_red_416.pt",
                    help="tiling profile (a key of shrimp_tiled.MODEL_CONFIGS)")
    ap.add_argument("--refined-list", default=None, metavar="FILE",
                    help="one frame stem per line; only these frames provide "
                         "positive crops (auto-annotated, unrefined snail "
                         "frames are excluded entirely)")
    args = ap.parse_args()

    refined = None
    if args.refined_list:
        with open(args.refined_list) as f:
            refined = {l.strip() for l in f if l.strip()}
        if not refined:
            print(f"REFUSING: refined list is empty: {args.refined_list}")
            return 1

    shrimp_tiled.set_config(args.model)
    dataset_id = "shrimp-snail-bootstrap-416"

    eval_stems = set()
    if os.path.isdir(os.path.join(EVAL, "images")):
        for f in os.listdir(os.path.join(EVAL, "images")):
            eval_stems.add(os.path.splitext(f)[0])

    snail_frames = []   # (stem, img_path, snail_boxes)
    other_frames = []   # (stem, img_path)
    n_excluded = 0
    for lf in sorted(os.listdir(LABELS)):
        if not lf.endswith(".txt"):
            continue
        stem = lf[:-4]
        if stem in eval_stems:
            continue
        img = None
        for ext in (".jpg", ".jpeg", ".png"):
            p = os.path.join(RAW, stem + ext)
            if os.path.isfile(p):
                img = p
                break
        if img is None:
            continue
        im = cv2.imread(img)
        if im is None:
            continue
        H, W = im.shape[:2]
        boxes = _parse_boxes(os.path.join(LABELS, lf), W, H)
        snails = [b for b in boxes if b[0] == 1]
        if snails:
            if refined is not None and stem not in refined:
                n_excluded += 1
                continue
            snail_frames.append((stem, img, snails))
        else:
            other_frames.append((stem, img))

    n_snail_boxes = sum(len(s[2]) for s in snail_frames)
    print(f"snail frames: {len(snail_frames)}  snail boxes: {n_snail_boxes}")
    if refined is not None:
        print(f"excluded unrefined snail frames: {n_excluded}")
    print(f"other frames (background pool): {len(other_frames)}")
    if not snail_frames:
        print("REFUSING: no snail-labeled frames found")
        return 1

    rng = random.Random(SEED)

    # Split snail frames by capture day: the most recent ~20% of days -> val,
    # rest -> train, so val snails are not near-duplicates of train snails.
    days = sorted({pd.time_bucket_of(s[0]) for s in snail_frames})
    n_val_days = max(1, round(0.2 * len(days)))
    val_days = set(days[-n_val_days:])
    split_of = {s[0]: ("val" if pd.time_bucket_of(s[0]) in val_days else "train")
                for s in snail_frames}
    print(f"val days: {sorted(val_days)}   "
          f"train days: {[d for d in days if d not in val_days]}")

    # Fresh output dirs.
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            d = os.path.join(OUT, split, kind)
            if os.path.isdir(d):
                shutil.rmtree(d)
            os.makedirs(d, exist_ok=True)
    if os.path.isdir(OUT):
        for name in os.listdir(OUT):
            if name in ("train", "val", "dataset-metadata.json"):
                continue
            p = os.path.join(OUT, name)
            if os.path.isdir(p):
                shutil.rmtree(p)
            else:
                os.remove(p)

    counts = {"train": [0, 0], "val": [0, 0]}  # [positive, negative]

    # Snail-frame crops (positives + their background negatives).
    for stem, img, snails in snail_frames:
        im = cv2.imread(img)
        split = split_of[stem]
        base = os.path.splitext(os.path.basename(img))[0]
        for ti, (crop, rows) in enumerate(_snail_crops(im, snails, rng)):
            name = f"{base}_t{ti}.jpg"
            cv2.imwrite(os.path.join(OUT, split, "images", name), crop,
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            with open(os.path.join(OUT, split, "labels",
                                   os.path.splitext(name)[0] + ".txt"), "w") as f:
                for row in rows:
                    f.write(row + "\n")
            counts[split][0 if rows else 1] += 1

    # Background negatives from non-snail frames to balance pos:neg.
    n_pos = counts["train"][0] + counts["val"][0]
    n_neg = counts["train"][1] + counts["val"][1]
    need = max(0, int(n_pos * NEG_TARGET_RATIO) - n_neg)
    if need:
        rng.shuffle(other_frames)
        added = 0
        for stem, img in other_frames:
            if added >= need:
                break
            im = cv2.imread(img)
            if im is None:
                continue
            split = "val" if rng.random() < 0.2 else "train"
            base = os.path.splitext(os.path.basename(img))[0]
            for ti in range(2):
                if added >= need:
                    break
                crop, _ = _bg_crop(im, rng)
                name = f"bg_{base}_t{ti}.jpg"
                cv2.imwrite(os.path.join(OUT, split, "images", name), crop,
                            [cv2.IMWRITE_JPEG_QUALITY, 85])
                open(os.path.join(OUT, split, "labels",
                                  os.path.splitext(name)[0] + ".txt"), "w").close()
                counts[split][1] += 1
                added += 1

    user = pd.kaggle_user()
    meta = {
        "title": "Snail Bootstrap (1-class, tank)",
        "id": f"{user}/{dataset_id}",
        "version": 1,
        "dataset_type": "dataset",
        "keywords": ["yolo", "detection", "snail"],
        "licenses": [{"name": "CC0-1.0"}],
        "description": ("1-class snail dataset for the bootstrap annotator. "
                        "Crops at the live tiler's tile scale; class 0 = snail; "
                        "empty label file = background (no snail). Built from "
                        "hand-labeled snail boxes."),
    }
    with open(os.path.join(OUT, "dataset-metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    t, v = counts["train"], counts["val"]
    print(f"train: {t[0]} positive / {t[1]} negative   "
          f"val: {v[0]} positive / {v[1]} negative")
    assert counts["val"][0] >= 1 and counts["val"][1] >= 1, \
        "val split must contain both snail positives and background negatives"
    print(f"dataset folder ready: {OUT}")
    if args.push:
        notes = f"{t[0] + t[1]} train / {v[0] + v[1]} val snail-bootstrap tiles"
        pd.push(OUT, meta["id"], notes=notes)
    else:
        print(f"next step:  kaggle datasets create -p {OUT}   (or rerun with --push)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
