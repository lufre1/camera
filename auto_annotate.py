#!/usr/bin/env python3
"""Pre-label captured frames with the current shrimp model (active-learning seed).

Phase 2 tooling. For each image in shrimp_dataset/raw/ this runs the same
tiled detection the live stream uses (shrimp_tiled.py) and writes:

  shrimp_dataset/labels/<name>.txt    YOLO-format labels (class 0, normalized)
  shrimp_dataset/annotated/<name>.jpg visual review copy
  shrimp_dataset/seeded.txt           frame names seeded here, pending proofread

EXTEND-ONLY BY DEFAULT: frames that already have a label file (human-corrected
or confirmed negative) are NEVER overwritten — pass --overwrite to allow it.
Frames with no box above the conf gate are LEFT UNLABELED (no empty label file
is written) — the user reviews those as negatives in /label.

Seeded frames are recorded in shrimp_dataset/seeded.txt; saving/skipping them
in /label removes them, and the /label "needs proofread" filter lists what is
left. The manifest is derived state (gitignored) and never read by
pack_dataset.py.

WARNING: the model produces false positives on wide tank shots (especially
snails at low conf). Treat the generated labels as a STARTING POINT: use the
"⏳ needs proofread" filter in /label and fix/delete wrong boxes before
training.

Usage:
    python auto_annotate.py --min-conf 0.30 --min-conf-snail 0.45
        # --min-conf: shrimp (class 0) conf gate (default 0.5)
        # --min-conf-snail: snail (class 1) conf gate (default = --min-conf)
        # --overwrite: re-label frames that already have a label file
"""
import argparse
import cv2
import glob
import os

from ultralytics import YOLO
import shrimp_tiled

ROOT = "shrimp_dataset"
SEEDED_MANIFEST = os.path.join(ROOT, "seeded.txt")
# Seeding model (2026-11-18): v7 — user-tested in /label as faster (~1 s/pass
# at 2x2 @ 640 vs ~2.9 s for the 4x2 annotator) and better boxes than both v2
# and shrimp_snail_annot_4x2.pt; best class-0 F1 (0.902) on the eval split.
MODEL = "shrimp_snail_4tile_v7.pt"


def mark_seeded(name):
    """Record a seeded frame as pending proofreading (dedup, atomic rewrite)."""
    try:
        with open(SEEDED_MANIFEST) as f:
            names = {line.strip() for line in f if line.strip()}
    except OSError:
        names = set()
    if name in names:
        return
    names.add(name)
    tmp = SEEDED_MANIFEST + ".tmp"
    with open(tmp, "w") as f:
        for n in sorted(names):
            f.write(n + "\n")
    os.replace(tmp, SEEDED_MANIFEST)


def xyxy_to_yolo(x1: float, y1: float, x2: float, y2: float, W: int, H: int,
                 cls: int = 0) -> str:
    cx = (x1 + x2) / 2.0 / W
    cy = (y1 + y2) / 2.0 / H
    w = (x2 - x1) / W
    h = (y2 - y1) / H
    return f"{cls} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only-missing", action="store_true", default=True,
                    help="skip frames that already have a label file (DEFAULT; "
                         "--overwrite disables this)")
    ap.add_argument("--overwrite", action="store_true",
                    help="re-label frames that already have a label file "
                         "(off by default — corrected annotations are kept)")
    ap.add_argument("--min-conf", type=float, default=0.5,
                    help="drop shrimp (class 0) boxes below this confidence "
                         "(default 0.5)")
    ap.add_argument("--min-conf-snail", type=float, default=None,
                    help="drop snail (class 1) boxes below this confidence "
                         "(default: same as --min-conf)")
    ap.add_argument("--model", default=MODEL,
                    help="detection model to seed with (default: %(default)s)")
    ap.add_argument("--only-seeded", action="store_true",
                    help="process ONLY frames listed in seeded.txt (the "
                         "pending-proofread set) and re-label those, even "
                         "without --overwrite; human-verified frames are "
                         "never touched")
    args = ap.parse_args()
    skip_existing = args.only_missing and not args.overwrite
    if args.only_seeded:
        skip_existing = False
    min_conf_snail = args.min_conf if args.min_conf_snail is None \
        else args.min_conf_snail

    os.makedirs(f"{ROOT}/labels", exist_ok=True)
    os.makedirs(f"{ROOT}/annotated", exist_ok=True)
    model_name = args.model
    shrimp_tiled.set_config(model_name)
    model = YOLO(model_name)
    files = sorted(glob.glob(f"{ROOT}/raw/*.jpg"))
    if args.only_seeded:
        try:
            with open(SEEDED_MANIFEST) as f:
                seeded_names = {line.strip() for line in f if line.strip()}
        except OSError:
            seeded_names = set()
        files = [p for p in files if os.path.basename(p) in seeded_names]
        missing_raw = seeded_names - {os.path.basename(p) for p in files}
        if missing_raw:
            print(f"warning: {len(missing_raw)} seeded frames have no image in "
                  f"{ROOT}/raw/ (left as-is): {sorted(missing_raw)[:5]} ...")
    if not files:
        print(f"no images in {ROOT}/raw/ — run capture_frames.py first")
        return 1
    total_boxes = written = unlabeled = skipped = 0
    for p in files:
        name = os.path.splitext(os.path.basename(p))[0]
        label_path = f"{ROOT}/labels/{name}.txt"
        if skip_existing and os.path.exists(label_path):
            skipped += 1
            continue
        img = cv2.imread(p)
        if img is None:
            print(f"unreadable: {p}")
            continue
        H, W = img.shape[:2]
        dets = [d for d in shrimp_tiled.detect_for(model_name, model, img)
                if d[0] >= (min_conf_snail if d[1] == 1 else args.min_conf)]
        if not dets:
            # never write an empty label file — leave the frame unlabeled
            unlabeled += 1
            print(f"{name}: 0 box(es) above the conf gate — left unlabeled")
            continue
        total_boxes += len(dets)
        written += 1
        tmp = label_path + ".tmp"
        with open(tmp, "w") as f:
            for _c, _cls, x1, y1, x2, y2 in dets:
                f.write(xyxy_to_yolo(x1, y1, x2, y2, W, H, cls=int(_cls)) + "\n")
        os.replace(tmp, label_path)
        mark_seeded(os.path.basename(p))
        cv2.imwrite(f"{ROOT}/annotated/{name}.jpg",
                    shrimp_tiled.annotate(img, dets))
        print(f"{name}: {len(dets)} box(es)")
    try:
        with open(SEEDED_MANIFEST) as f:
            pending_n = sum(1 for line in f if line.strip())
    except OSError:
        pending_n = 0
    print(f"done: {written} labeled, {unlabeled} left unlabeled (no boxes), "
          f"{skipped} skipped (already labeled), {total_boxes} boxes, "
          f"{pending_n} awaiting proofread in /label (⏳ filter) "
          f"(REVIEW before training!)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
