#!/usr/bin/env python3
"""Pack the labeled in-domain shrimp dataset into a Kaggle-ready folder.

Reads shrimp_dataset/raw/*.jpg + shrimp_dataset/labels/*.txt (label with no
valid lines = negative), crops each frame to the detection ROI and samples
random crops (90% anchored on a box, class-balanced toward shrimp; 10% empty
background) at the same
native size as the live tiler's tiles (shrimp_tiled._tiles: 8x2) at the
inference resolution, re-projecting labels into crop coordinates. Splits
80/20 stratified on (illumination modality x positive/negative) so the val
split contains all lighting conditions (dim + bright) and both classes, and
writes shrimp_in_domain/{train,val}/{images,labels} + dataset_metadata.json.
Frames in shrimp_dataset/eval*/ (the held-out sets: legacy eval/ + the larger
stratified eval2/) are excluded from training.

Usage:
    python3 pack_dataset.py                 # dry run: build folder, print next steps
    python3 pack_dataset.py --carve-eval    # first hold out 10% (both classes) into shrimp_dataset/eval/
    python3 pack_dataset.py --carve-eval2   # build the larger stratified eval2/ (eval/ copy + 120 new)
    python3 pack_dataset.py --push          # also `kaggle datasets create -p shrimp_in_domain`
    python3 pack_dataset.py --weights       # also package the deployed model as best.pt dataset
                                            # (second Kaggle dataset the v2 training script needs)

Refuses to pack with fewer than 20 positive (shrimp) frames.
"""
import argparse
import glob
import json
import os
import random
import re
import shutil
import subprocess
import sys

import cv2
import numpy as np

import shrimp_tiled  # reuse the exact live tiler (_tiles / ROI) so training
                     # inputs are identical to inference

ROOT = os.path.dirname(os.path.abspath(__file__))
RAW = os.path.join(ROOT, "shrimp_dataset", "raw")
LABELS = os.path.join(ROOT, "shrimp_dataset", "labels")
EVAL = os.path.join(ROOT, "shrimp_dataset", "eval")
EVAL2 = os.path.join(ROOT, "shrimp_dataset", "eval2")
OUT = os.path.join(ROOT, "shrimp_in_domain")
WEIGHTS_OUT = os.path.join(ROOT, "shrimp_weights_v1")
# Training images are tiled ROI crops at the same resolution the live tiler
# infers at (shrimp_tiled.IMGSZ), so the model sees inputs identical to
# inference. TARGET is the per-tile inference size.
TARGET = (shrimp_tiled.IMGSZ, shrimp_tiled.IMGSZ)
SEED = 42
MIN_POSITIVES = 20
KAGGLE = "/home/pi/cam/bin/kaggle"

# Random-crop sampler (2026-10-02): instead of a fixed grid, training crops are
# sampled randomly at the same native size as the live tiler's tiles, so
# train/infer scale matches (AGENTS.md contract). Crop size is the grid tile
# dimensions for the active model config (e.g. 8x2 @416 over ROI y=[0.30,1.0]
# -> 320x504 native ROI px; 2x2 @512 over the 10%-trimmed frame -> 1024x576),
# resized to TARGET for the network.
CROPS_PER_FRAME = 12         # random crops sampled per labeled frame
POSITIVE_P = 0.90            # probability a sampled crop is anchored on a box
                             # (the remaining 0.10 are empty background crops)
SHRIMP_ANCHOR_P = 0.80       # among positive crops, probability the anchor is a
                             # SHRIMP box when the frame has one. Labels are
                             # ~73% snail and uniform anchoring spent 40% of
                             # all crops on shrimp-free tiles (2026-11-04:
                             # 1120/3192 snail-only), so most of the crop
                             # budget now trains class 0. Snail-anchored crops
                             # still supply the contrast class.
CROP_JITTER = 0.15           # fraction of crop size to jitter a positive crop
                             # around its anchor box (keeps the box fully inside)


def _crop_size():
    """Native (ROI-px) crop size = the live tiler's grid tile size for the
    active model config, so training crops match inference tile scale.
    _roi_rect applies the profile's TRIM first, then the ROI, exactly as the
    live tiler does."""
    H, W = 1440, 2560  # stream resolution (matches optimized_stream STREAM_H/W)
    x0, y0, x1, y1 = shrimp_tiled._roi_rect(W, H)
    rw, rh = x1 - x0, y1 - y0
    return rw // shrimp_tiled.TILE_COLS, rh // shrimp_tiled.TILE_ROWS

# Illumination modality buckets (mean frame brightness) used to stratify the
# val split so it contains all lighting conditions (dim + bright).
MODALITY_BUCKETS = [(0.0, 100.0, "dim"), (100.0, 120.0, "med"),
                    (120.0, 1e9, "bright")]


def modality_of(img):
    """Return the modality bucket name for an image's mean brightness."""
    b = float(img.mean())
    for lo, hi, name in MODALITY_BUCKETS:
        if lo <= b < hi:
            return name
    return "bright"


def time_bucket_of(stem):
    """Return the capture-day bucket for a frame stem (e.g. 'capture_2026-09-24_12-47-35').

    Falls back to 'unknown' if no YYYY-MM-DD date is present, so the split
    still works for oddly-named frames."""
    m = re.search(r"(\d{4}-\d{2}-\d{2})", stem)
    return m.group(1) if m else "unknown"


def kaggle_user():
    try:
        with open(os.path.expanduser("~/.kaggle/kaggle.json")) as f:
            return json.load(f).get("username") or "lufre1"
    except Exception:
        return "lufre1"


def eval_stems():
    """Stems of every held-out eval split: shrimp_dataset/eval*/images (the
    legacy 55-frame eval/ plus the larger stratified eval2/). All of them are
    excluded from training so no held-out frame ever leaks into a pack."""
    stems = set()
    for d in sorted(glob.glob(os.path.join(ROOT, "shrimp_dataset",
                                            "eval*", "images"))):
        for f in os.listdir(d):
            stems.add(os.path.splitext(f)[0])
    return stems


def collect():
    """{stem: (img_path, label_path, is_positive)} for frames with a label file.

    Frames that are part of any held-out eval set (shrimp_dataset/eval*/) are
    excluded so they never leak into training."""
    items = {}
    if not os.path.isdir(LABELS):
        return items
    held_out = eval_stems()
    for lf in sorted(os.listdir(LABELS)):
        if not lf.endswith(".txt"):
            continue
        stem = lf[:-4]
        if stem in held_out:
            continue
        img = None
        for ext in (".jpg", ".jpeg", ".png"):
            p = os.path.join(RAW, stem + ext)
            if os.path.isfile(p):
                img = p
                break
        if img is None:
            print(f"warning: label without image, skipping: {lf}")
            continue
        n_boxes = sum(1 for line in open(os.path.join(LABELS, lf))
                      if len(line.split()) >= 5)
        items[stem] = (img, os.path.join(LABELS, lf), n_boxes > 0)
    return items


def carve_eval(items, frac=0.10, force=False):
    """Move ~10% of the labeled frames (both classes) to shrimp_dataset/eval/,
    so the held-out set never enters training (Phase C eval).

    Stratified on (capture day, illumination modality, positive/negative) so the
    held-out set spans all capture days and lighting conditions (dim + bright),
    not just one dim burst. With force=True, any stale eval/ set is cleared and
    rebuilt (a previously hand-carved all-dim eval set is not representative)."""
    n_pos = sum(1 for *_, p in items.values() if p)
    if n_pos < 40:
        print(f"skipping eval carve: only {n_pos} positive frames "
              f"(a 10%% carve would leave too little training data). "
              f"Rerun with --carve-eval once >= 40 positives are labeled; "
              f"live acceptance checks cover verification for now.")
        return
    if not force and os.path.isdir(EVAL) and os.listdir(os.path.join(EVAL, "images")):
        print(f"eval/ already populated (kept as-is); continuing")
        return
    if os.path.isdir(EVAL):
        shutil.rmtree(EVAL)
    os.makedirs(os.path.join(EVAL, "images"), exist_ok=True)
    os.makedirs(os.path.join(EVAL, "labels"), exist_ok=True)
    rng = random.Random(SEED)
    moved = 0
    # Bucket by (day, modality, class) so the carve is representative of the
    # whole pool (all days + all lighting), then sample ~frac from each bucket.
    buckets = {}
    for stem, (img, lf, pos) in items.items():
        im = cv2.imread(img)
        if im is None:
            continue
        buckets.setdefault((time_bucket_of(stem), modality_of(im), pos),
                           []).append((stem, img, lf))
    for (day, mod, pos), group in buckets.items():
        if len(group) < 2:
            continue
        for stem, img, lf in rng.sample(group, max(1, round(frac * len(group)))):
            shutil.move(img, os.path.join(EVAL, "images", os.path.basename(img)))
            shutil.move(lf, os.path.join(EVAL, "labels", os.path.basename(lf)))
            del items[stem]
            moved += 1
    print(f"carved {moved} frames into {EVAL}")


# eval2 (2026-11-30): the larger, more diverse frozen eval split. The legacy
# eval/ (55 frames) stays untouched for comparability; eval2/ = a copy of it
# plus --eval2-target NEW frames stratified by (capture day x right-half
# brightness x positive/negative x small-right-shrimp), because class-0 FNs
# concentrate in small (40-80 px) boxes in the right third of the frame and
# lighting drifts over time (the right half is often the dimmer half). With
# ~175 frames the +/-0.03 noise band of the 55-frame split shrinks, making
# the +0.02 deploy gate meaningful.
EVAL2_MIN_SMALL_RIGHT = 30   # at least this many eval2 frames carry a small
                             # (<=80 px) shrimp box in the right frame third


def right_brightness_bucket(img):
    """Illumination bucket of the RIGHT half of the frame (mean brightness).

    The right half is the half the FN analysis flags (v10: right-third FNs),
    and lighting drifts over days, so eval2 stratifies on the right-half
    brightness rather than the whole-frame mean."""
    H, W = img.shape[:2]
    b = float(img[:, W // 2:].mean())
    for lo, hi, name in MODALITY_BUCKETS:
        if lo <= b < hi:
            return name
    return "bright"


def _frame_stratum(stem, img_path, label_path):
    """Stratification features of one labeled frame for the eval2 carve:
    (day, right-half brightness bucket, positive, small-right-shrimp,
    shrimp x-thirds present)."""
    im = cv2.imread(img_path)
    if im is None:
        return None
    H, W = im.shape[:2]
    rb = right_brightness_bucket(im)
    del im
    boxes = []
    for line in open(label_path):
        p = line.split()
        if len(p) >= 5:
            cls, cx, cy, w, h = (float(v) for v in p[:5])
            boxes.append((int(cls), cx, cy, w, h))
    shrimp = [b for b in boxes if b[0] == 0]
    small_right = any(min(b[3] * W, b[4] * H) <= 80 and b[1] >= 2.0 / 3.0
                      for b in shrimp)
    thirds = tuple(sorted({min(2, int(b[1] * 3)) for b in shrimp}))
    return (time_bucket_of(stem), rb, bool(boxes), small_right, thirds)


def carve_eval2(items, target_new=120, eval2=EVAL2, seed=SEED):
    """Build shrimp_dataset/eval2/ = copy of the legacy eval/ + target_new
    NEW stratified frames COPIED (not moved) from raw/ + labels/.

    Stratification: per-day quota proportional to the day's labeled frames
    (min 1 for days with candidates), and within each day a round-robin over
    the (right-brightness bucket, positive, small-right-shrimp) strata so no
    day is represented by a single lighting condition. A top-up pass then
    guarantees >= EVAL2_MIN_SMALL_RIGHT frames with a small shrimp in the
    right third (the FN hot zone). Picked stems are deleted from items so
    this pack excludes them; collect() excludes them on future packs too.
    Writes eval2/MANIFEST.json with every frame's strata."""
    if os.path.isdir(eval2) and os.path.isdir(os.path.join(eval2, "images")) \
            and os.listdir(os.path.join(eval2, "images")):
        print(f"eval2/ already populated ({len(os.listdir(os.path.join(eval2, 'images')))} "
              f"frames); kept as-is. Remove {eval2} to rebuild.")
        for stem in eval_stems():
            items.pop(stem, None)
        return
    legacy = []
    if os.path.isdir(os.path.join(EVAL, "images")):
        os.makedirs(os.path.join(eval2, "images"), exist_ok=True)
        os.makedirs(os.path.join(eval2, "labels"), exist_ok=True)
        for f in sorted(os.listdir(os.path.join(EVAL, "images"))):
            shutil.copy2(os.path.join(EVAL, "images", f),
                         os.path.join(eval2, "images", f))
            stem = os.path.splitext(f)[0]
            legacy.append(stem)
            lf = os.path.join(EVAL, "labels", stem + ".txt")
            if os.path.exists(lf):
                shutil.copy2(lf, os.path.join(eval2, "labels", stem + ".txt"))
        print(f"copied {len(legacy)} legacy eval frames into {eval2}")

    rng = random.Random(seed + 2)
    feats = {}
    for stem, (img, lf, _pos) in items.items():
        f = _frame_stratum(stem, img, lf)
        if f is not None:
            feats[stem] = (img, lf, f)
    n = len(feats)
    if n == 0:
        print("no labeled frames to carve eval2 from")
        return

    # Per-day quota, proportional, min 1 per day with candidates.
    by_day = {}
    for stem, (img, lf, f) in feats.items():
        by_day.setdefault(f[0], []).append(stem)
    quota = {day: max(1, round(target_new * len(g) / n)) for day, g in by_day.items()}

    picked = []
    manifest = []
    for day, stems in sorted(by_day.items()):
        # Round-robin over the (rb, pos, small_right) strata within the day so
        # each day's picks span lighting conditions and the FN hot zone.
        strata = {}
        for stem in stems:
            f = feats[stem][2]
            strata.setdefault((f[1], f[2], f[3]), []).append(stem)
        for g in strata.values():
            rng.shuffle(g)
        queues = [list(g) for g in strata.values()]
        q = quota[day]
        i = 0
        while len([s for s in picked if feats[s][2][0] == day]) < q and any(queues):
            queue = queues[i % len(queues)]
            if queue:
                picked.append(queue.pop(rng.randrange(len(queue))))
            i += 1
            if i > 10 * len(queues) * (q + 1):
                break

    # Top-up: guarantee the small-right-shrimp hot zone is well represented.
    have_small_right = sum(1 for s in picked if feats[s][2][3])
    if have_small_right < EVAL2_MIN_SMALL_RIGHT:
        pool = [s for s in feats if feats[s][2][3] and s not in set(picked)]
        rng.shuffle(pool)
        for s in pool[:EVAL2_MIN_SMALL_RIGHT - have_small_right]:
            picked.append(s)
    # Trim to target if quotas+top-up overshot (largest days first).
    if len(picked) > target_new:
        by_day_picked = {}
        for s in picked:
            by_day_picked.setdefault(feats[s][2][0], []).append(s)
        excess = len(picked) - target_new
        for day, g in sorted(by_day_picked.items(), key=lambda kv: -len(kv[1])):
            if excess <= 0:
                break
            drop = min(excess, max(0, len(g) - 1))  # keep >=1 per picked day
            for s in g[-drop:]:
                picked.remove(s)
                excess -= 1

    os.makedirs(os.path.join(eval2, "images"), exist_ok=True)
    os.makedirs(os.path.join(eval2, "labels"), exist_ok=True)
    for stem in picked:
        img, lf, f = feats[stem]
        shutil.copy2(img, os.path.join(eval2, "images", os.path.basename(img)))
        shutil.copy2(lf, os.path.join(eval2, "labels", os.path.basename(lf)))
        del items[stem]
        manifest.append({"stem": stem, "day": f[0], "right_brightness": f[1],
                         "positive": f[2], "small_shrimp_right": f[3],
                         "shrimp_x_thirds": list(f[4])})
    with open(os.path.join(eval2, "MANIFEST.json"), "w") as fh:
        json.dump({"created": "2026-11-30",
                   "legacy_eval_frames": sorted(legacy),
                   "new_frames": manifest,
                   "target_new": target_new}, fh, indent=2)
    # Coverage summary
    rb_cov = {}
    for m in manifest:
        rb_cov[m["right_brightness"]] = rb_cov.get(m["right_brightness"], 0) + 1
    day_cov = len({m["day"] for m in manifest})
    sr = sum(1 for m in manifest if m["small_shrimp_right"])
    print(f"carved {len(picked)} new frames into {eval2} "
          f"(+{len(legacy)} legacy = {len(picked) + len(legacy)} total)")
    print(f"  days covered: {day_cov}   right-brightness: {rb_cov}   "
          f"small-shrimp-right frames: {sr}")


def _sample_crops(img, label_path, rng):
    """Sample random training crops from a frame and re-project labels.

    Crops to the ROI (shrimp_tiled.ROI_TL/ROI_BR) and samples CROPS_PER_FRAME
    random crops of the live tiler's tile size (so train/infer scale matches).
    Each crop is, with probability POSITIVE_P, anchored on a randomly-chosen
    box (shrimp OR snail — jittered so the box stays fully inside the crop) ->
    a positive crop; otherwise it is a random position overlapping no box -> an
    empty (negative) crop. Returns a list of (crop_image, [label_rows]) where
    each label row is YOLO format ('<cls> cx cy w h', normalized to the crop)
    for boxes whose center falls inside the crop (clipped to crop bounds). The
    class id is preserved from the source label (0=shrimp, 1=snail).
    """
    H, W = img.shape[:2]
    # Same region the live tiler sees: profile TRIM first, then ROI
    # (shrimp_tiled._roi_rect), so crops match inference exactly.
    x0, y0, x1, y1 = shrimp_tiled._roi_rect(W, H)
    roi = img[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]
    cw, ch = _crop_size()
    cw, ch = min(cw, rw), min(ch, rh)

    # Parse full-frame normalized labels -> ROI-pixel boxes (cls, x1, y1, x2, y2).
    boxes = []
    if os.path.exists(label_path):
        for line in open(label_path):
            p = line.split()
            if len(p) >= 5:
                cls, cx, cy, w, h = (float(v) for v in p[:5])
                boxes.append((int(cls),
                              (cx - w / 2) * W - x0, (cy - h / 2) * H - y0,
                              (cx + w / 2) * W - x0, (cy + h / 2) * H - y0))

    def _rows_for(cx0, cy0):
        """Re-project boxes whose center falls inside the crop at (cx0, cy0)."""
        rows = []
        for (cls, bx1, by1, bx2, by2) in boxes:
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
            rows.append(f"{cls} {(l + r) / 2 / cw:.6f} {(t + b) / 2 / ch:.6f} "
                        f"{(r - l) / cw:.6f} {(b - t) / ch:.6f}")
        return rows

    def _overlaps(cx0, cy0):
        for (_cls, bx1, by1, bx2, by2) in boxes:
            if not (bx2 <= cx0 or bx1 >= cx0 + cw
                    or by2 <= cy0 or by1 >= cy0 + ch):
                return True
        return False

    out = []
    for _ in range(CROPS_PER_FRAME):
        if boxes and rng.random() < POSITIVE_P:
            # Positive: class-balanced anchor. Prefer a shrimp box (the primary
            # class) when the frame has one, otherwise any box; snail-anchored
            # crops still give the model its contrast-class positives.
            shrimp_boxes = [b for b in boxes if b[0] == 0]
            if shrimp_boxes and rng.random() < SHRIMP_ANCHOR_P:
                anchor = shrimp_boxes[rng.randrange(len(shrimp_boxes))]
            else:
                anchor = boxes[rng.randrange(len(boxes))]
            _cls, bx1, by1, bx2, by2 = anchor
            bcx, bcy = (bx1 + bx2) / 2.0, (by1 + by2) / 2.0
            jx = cw * CROP_JITTER
            jy = ch * CROP_JITTER
            cx0 = min(max(bcx - cw / 2 + rng.uniform(-jx, jx), 0), rw - cw)
            cy0 = min(max(bcy - ch / 2 + rng.uniform(-jy, jy), 0), rh - ch)
        else:
            # Negative: random position overlapping no box (retry a few times).
            cx0 = cy0 = 0
            for _ in range(20):
                cx0 = rng.randrange(0, rw - cw + 1)
                cy0 = rng.randrange(0, rh - ch + 1)
                if not _overlaps(cx0, cy0):
                    break
        crop = roi[int(cy0):int(cy0) + ch, int(cx0):int(cx0) + cw]
        out.append((crop, _rows_for(cx0, cy0)))
    return out


def build(items, out=OUT, dataset_id="shrimp-in-domain",
          title="Shrimp In-Domain (tank wide-shot, tiled)",
          desc=("In-domain frames from the tank camera, cropped to the "
                "detection ROI and sampled as random crops (90% anchored on a "
                "box, 10% empty background) at the 8x2 tile scale at the "
                "inference resolution. YOLO "
                "class 0 = red_shrimp; empty label file = negative crop "
                "(no shrimp)."),
          mined_dir=None):
    """Build the packed dataset.

    If mined_dir is given (a mine_hard_negatives.py output folder with
    train/images + train/labels), its mined negative tiles are copied into the
    TRAIN split only (never val/eval) so the model learns to reject the
    specific background it currently false-positives on.
    """
    # Clear any stale output from a previous build so the dataset contains only
    # the freshly generated tiles (old full-frame/downscaled files would
    # otherwise pollute the pushed dataset with mixed resolutions). Also remove
    # any orphaned top-level dirs build() does not produce (e.g. a stale
    # negatives/ from an older run) so the packaged folder is exactly
    # train/ + val/ + dataset-metadata.json.
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            d = os.path.join(out, split, kind)
            if os.path.isdir(d):
                shutil.rmtree(d)
            os.makedirs(d, exist_ok=True)
    if os.path.isdir(out):
        for name in os.listdir(out):
            if name in ("train", "val", "dataset-metadata.json"):
                continue
            p = os.path.join(out, name)
            if os.path.isdir(p):
                shutil.rmtree(p)
            elif os.path.isfile(p):
                os.remove(p)
    counts = {"train": [0, 0], "val": [0, 0]}  # [positive, negative]
    rng = random.Random(SEED + 1)

    # Stratify the val split by (time bucket, illumination modality,
    # positive/negative) so the held-out val set contains all capture days,
    # all lighting conditions (dim + bright) and both classes. ~20% of each
    # bucket goes to val (>=1 where possible). Bucketing by capture day keeps
    # val frames from being near-duplicates of train frames (a val split
    # stratified only by illumination can be temporally correlated with train,
    # inflating val mAP while held-out generalization stays low).
    buckets = {}
    for stem, (img, lf, pos) in items.items():
        im = cv2.imread(img)
        if im is None:
            print(f"warning: unreadable image, skipping: {img}")
            continue
        mod = modality_of(im)
        del im  # don't hold every frame in RAM (2560x1440x3 ~ 11 MB each; a
                 # ~1000-frame pack OOMs on the 8 GB Pi otherwise) — the write
                 # loop below re-reads each image.
        day = time_bucket_of(stem)
        buckets.setdefault((day, mod, pos), []).append((stem, img, lf))
    split_of = {}
    for (day, mod, pos), group in buckets.items():
        rng.shuffle(group)
        n_val = max(1, round(0.2 * len(group))) if len(group) >= 2 else 0
        for i, (stem, img, lf) in enumerate(group):
            split_of[stem] = "val" if i < n_val else "train"

    # Write crops in shuffled order so the on-disk train/val folders are not
    # chronological (consecutive frames from the same capture burst would
    # otherwise cluster together). The split assignment above is already
    # day/modality/class-stratified; this only randomizes the write order.
    order = list(items.items())
    rng.shuffle(order)
    for stem, (img, lf, pos) in order:
        split = split_of[stem]
        im = cv2.imread(img)
        if im is None:
            continue
        for ti, (crop, rows) in enumerate(_sample_crops(im, lf, rng)):
            base = os.path.splitext(os.path.basename(img))[0]
            name = f"{base}_t{ti}.jpg"
            cv2.imwrite(os.path.join(out, split, "images", name), crop,
                        [cv2.IMWRITE_JPEG_QUALITY, 85])
            with open(os.path.join(out, split, "labels",
                                   os.path.splitext(name)[0] + ".txt"), "w") as f:
                for row in rows:
                    f.write(row + "\n")
            counts[split][0 if rows else 1] += 1

    # Merge mined hard negatives into the TRAIN split only (never val/eval).
    # These are tiles where the model false-positives; adding them as empty-
    # label negatives teaches the model to reject that background.
    if mined_dir and os.path.isdir(os.path.join(mined_dir, "train", "images")):
        m_img = os.path.join(mined_dir, "train", "images")
        m_lbl = os.path.join(mined_dir, "train", "labels")
        n_mined = 0
        for mf in sorted(glob.glob(os.path.join(m_img, "*.jpg"))):
            base = os.path.splitext(os.path.basename(mf))[0]
            dst = os.path.join(out, "train", "images", f"mined_{base}.jpg")
            shutil.copy2(mf, dst)
            src_lbl = os.path.join(m_lbl, base + ".txt")
            dst_lbl = os.path.join(out, "train", "labels",
                                   f"mined_{base}.txt")
            if os.path.exists(src_lbl):
                shutil.copy2(src_lbl, dst_lbl)
            else:
                open(dst_lbl, "w").close()  # empty = negative
            counts["train"][1] += 1
            n_mined += 1
        if n_mined:
            print(f"merged {n_mined} mined hard negatives into train")
            desc = desc + (f" Includes {n_mined} mined hard-negative tiles "
                           f"(train only).")

    user = kaggle_user()
    meta = {
        "title": title,
        "id": f"{user}/{dataset_id}",
        "version": 1,
        "dataset_type": "dataset",
        "keywords": ["yolo", "detection", "shrimp"],
        "licenses": [{"name": "CC0-1.0"}],
        "description": desc,
    }
    # kaggle CLI requires the metadata file to be named dataset-metadata.json
    with open(os.path.join(out, "dataset-metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    t, v = counts["train"], counts["val"]
    print(f"train: {t[0]} positive / {t[1]} negative   val: {v[0]} positive / {v[1]} negative")
    assert counts["val"][0] >= 1 and counts["val"][1] >= 1, \
        "val split must contain both classes"
    return meta["id"], t, v


def push(folder, meta_id, notes=None):
    """Push to Kaggle. Existing dataset -> new version; otherwise create.
    -r zip / --dir-mode zip: the CLI's default skips subdirectories entirely
    (train/ and val/ are folders); Kaggle auto-extracts the zips on input.
    NOTE: the CLI exits 0 even on "Dataset creation error", so the output
    is checked explicitly."""
    kaggle = KAGGLE if os.path.exists(KAGGLE) else "kaggle"
    try:
        st = subprocess.run([kaggle, "datasets", "status", meta_id],
                            capture_output=True, text=True, timeout=120)
        exists = st.returncode == 0 and "ready" in (st.stdout or "")
    except (subprocess.SubprocessError, FileNotFoundError):
        exists = False
    if exists:
        # NB: the subcommand is `datasets version` (no "create")
        cmd = [kaggle, "datasets", "version", "-p", folder, "-r", "zip",
               "-m", notes or f"new version of {os.path.basename(folder)}"]
    else:
        cmd = [kaggle, "datasets", "create", "-p", folder, "--dir-mode", "zip"]
    print("pushing:", " ".join(cmd))
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=1800)
        out = ((r.stdout or "") + (r.stderr or "")).strip()
        print(out)
        if r.returncode == 0 and "Dataset creation error" not in out:
            print(f"PUSHED to Kaggle: {meta_id}")
        else:
            print(f"push failed. Folder stays at {folder} — upload manually: "
                  "kaggle.com -> dataset page -> Add File (or 'Create from "
                  f"directory' for a fresh dataset) and pick {folder}")
    except (subprocess.SubprocessError, FileNotFoundError) as e:
        print(f"push failed ({e}). Folder stays at {folder} — upload manually.")
    return meta_id


def package_weights():
    """Package the current deployed model as the weights dataset the v2 script
    fine-tunes from (a Kaggle dataset containing best.pt)."""
    src = os.path.join(ROOT, "shrimp_snail_4tile_v7.pt")
    if not os.path.isfile(src):
        print(f"no {src} to package")
        return
    os.makedirs(WEIGHTS_OUT, exist_ok=True)
    shutil.copy(src, os.path.join(WEIGHTS_OUT, "best.pt"))
    meta = {
        "title": "Shrimp Weights (shrimp_snail_4tile_v7)",
        "id": f"{kaggle_user()}/shrimp-weights-v1",
        "version": 1,
        "dataset_type": "dataset",
        "keywords": ["yolo", "shrimp", "weights"],
        "licenses": [{"name": "CC0-1.0"}],
        "description": "Current fine-tuned YOLO11n shrimp weights (best.pt).",
    }
    with open(os.path.join(WEIGHTS_OUT, "dataset-metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    print(f"weights packaged at {WEIGHTS_OUT}")
    if "--push" in sys.argv:
        push(WEIGHTS_OUT, meta["id"])


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--carve-eval", action="store_true",
                    help="hold out 10%% of labeled frames into shrimp_dataset/eval/ first")
    ap.add_argument("--force-eval", action="store_true",
                    help="with --carve-eval, clear and rebuild a stale eval/ set "
                         "(e.g. a hand-carved all-dim one) instead of keeping it")
    ap.add_argument("--carve-eval2", action="store_true",
                    help="build shrimp_dataset/eval2/ = copy of eval/ + "
                         "--eval2-target NEW frames stratified by (day, "
                         "right-half brightness, class, small-right-shrimp); "
                         "the larger frozen eval split used from 2026-11-30 on")
    ap.add_argument("--eval2-target", type=int, default=120,
                    help="number of NEW frames to add to eval2/ with "
                         "--carve-eval2 (default 120; eval2 total = 55 + N)")
    ap.add_argument("--push", action="store_true",
                    help="push the dataset(s) to Kaggle with the kaggle CLI")
    ap.add_argument("--weights", action="store_true",
                    help="also package the deployed model as the weights dataset")
    ap.add_argument("--model", default="shrimp_snail_4tile_v7.pt",
                    help="model whose tiling profile to pack for (a key of "
                         "shrimp_tiled.MODEL_CONFIGS); sets the tile layout + "
                         "resolution so training inputs match that model's "
                         "inference. Default: shrimp_snail_4tile_v7.pt (4-tile v2).")
    ap.add_argument("--out", default=None,
                    help="output folder for the packed dataset (default: "
                         "shrimp_in_domain_<model-stem>)")
    ap.add_argument("--dataset-id", default=None,
                    help="Kaggle dataset slug (default: derived from --model as "
                         "shrimp-in-domain-<model-stem>); used for the "
                         "dataset-metadata.json id and title")
    ap.add_argument("--mine-negatives", default=None, metavar="MODEL",
                    help="first run mine_hard_negatives.py with MODEL (the "
                         "detection model that produces the FPs), tiling at "
                         "--model's profile, and merge the mined hard "
                         "negatives into the train split")
    args = ap.parse_args()

    # Match the tiling layout to the target model so the packed tiles are
    # identical to what that model's live inference produces.
    shrimp_tiled.set_config(args.model)
    model_stem = os.path.splitext(os.path.basename(args.model))[0]
    out = args.out or os.path.join(ROOT, f"shrimp_in_domain_{model_stem}")
    # Kaggle dataset slugs allow only alphanumeric + '-', so map '_' -> '-'.
    dataset_id = args.dataset_id or f"shrimp-in-domain-{model_stem.replace('_', '-')}"
    # Dataset titles must be 6-50 chars, so derive a short one from the slug.
    title = f"Shrimp In-Domain {dataset_id.replace('shrimp-in-domain-', '')}"[:50]
    desc = (f"In-domain frames from the tank camera, cropped to the detection "
            f"ROI and sampled as random crops (90% anchored on a box, "
            f"class-balanced toward shrimp, 10% empty background) at the live "
            f"tiler's tile scale "
            f"({shrimp_tiled.TILE_COLS}x{shrimp_tiled.TILE_ROWS}, "
            f"{int(shrimp_tiled.TILE_OVERLAP * 100)}% overlap) at the inference "
            f"resolution ({shrimp_tiled.IMGSZ}). YOLO class 0 = red_shrimp, "
            f"class 1 = snail; empty label file = negative crop (no object).")

    items = collect()
    n_pos = sum(1 for *_, p in items.values() if p)
    n_neg = len(items) - n_pos
    print(f"labeled frames: {len(items)}  ({n_pos} positive, {n_neg} negative)")
    if n_pos < MIN_POSITIVES:
        print(f"REFUSING: only {n_pos} positive frames (< {MIN_POSITIVES}). "
              "Keep labeling in the dashboard (Label Shrimp) until the shrimp is "
              "visible in at least " + str(MIN_POSITIVES) + " frames — a retrain on "
              "fewer will just learn the noise.")
        return 1
    if args.carve_eval:
        carve_eval(items, force=args.force_eval)
        n_pos = sum(1 for *_, p in items.values() if p)
        if n_pos < MIN_POSITIVES:
            print(f"REFUSING: only {n_pos} positives left after carving eval. "
                  "Label more frames first.")
            return 1
    if args.carve_eval2:
        carve_eval2(items, target_new=args.eval2_target)
        n_pos = sum(1 for *_, p in items.values() if p)
        if n_pos < MIN_POSITIVES:
            print(f"REFUSING: only {n_pos} positives left after carving eval2. "
                  "Label more frames first.")
            return 1
    mined_dir = None
    if args.mine_negatives:
        import mine_hard_negatives
        rc = mine_hard_negatives.main(["--model", args.mine_negatives,
                                       "--tile-config", args.model])
        if rc != 0:
            print("mining failed; aborting (no dataset built)")
            return 1
        mined_dir = os.path.join(ROOT, "shrimp_mined_neg", model_stem)
    meta_id, t, v = build(items, out=out, dataset_id=dataset_id,
                          title=title, desc=desc, mined_dir=mined_dir)
    print(f"dataset folder ready: {out}")
    if args.push:
        notes = (f"{t[0] + t[1]} train / {v[0] + v[1]} val in-domain tiles "
                 f"({n_pos} pos, {len(items) - n_pos} neg frames)")
        if mined_dir:
            notes += " + mined hard negatives (train only)"
        push(out, meta_id, notes=notes)
    else:
        print(f"next step:  kaggle datasets create -p {out}   (or rerun with --push)")
    print(f"then in the Kaggle notebook: Add Input -> Datasets -> {dataset_id} + shrimp-weights-v1, "
          "run train_shrimp_v2.py")
    if args.weights:
        package_weights()
    return 0


if __name__ == "__main__":
    sys.exit(main())
