#!/usr/bin/env python3
"""
Phase 1 inference-side fix for small-object shrimp detection on the Pi.

Instead of running the model once on the whole wide 2560x1440 frame (which only
fires a giant low-confidence box), this tiles the frame, runs YOLO per tile at a
higher resolution, merges with NMS, and discards implausibly large boxes. This
multiples effective resolution so small shrimp get a chance to be localized.

Phase 1.1 (2026-09-24): static-FP gate. The fine-tuned model latches onto
static tank textures (it was trained on 416x416 macro close-ups, not on this
wide shot), so the LIVE path uses the stateful `update()` which also rejects
boxes whose pixels show no local motion, plus lenient shape priors and an
adaptive registry of known-static locations. Offline scripts
(`eval_in_domain.py`, `auto_annotate.py`, CLI below) keep using the stateless
`detect_tiled()`.

CLI:   python shrimp_tiled.py <image> [out.jpg]
"""
import time

import cv2
import numpy as np

# ---------- Tunable config (edit these to match your tank) ----------
# The shrimp skims the tank floor (bottom of the frame, user-confirmed).
# Restricting the ROI to the bottom ~40% of the frame drops the top-half
# false positives for free AND raises effective per-tile resolution where
# the shrimp actually is (tiles are upscaled to IMGSZ).
ROI_TL = (0.0, 0.60)     # top-left of detection region, fraction of frame (x, y)
ROI_BR = (1.0, 1.0)      # bottom-right of detection region, fraction of frame (x, y)
TILE_COLS = 6            # tiles across (Phase A probe 2026-09-25: 4->6 shrinks
                         # tiles to ~427px wide, upscaled ~1.5x to fit 640,
                         # giving the small shrimp more network resolution)
TILE_ROWS = 1            # tiles down (2026-09-26: 2->1 halves the pass to ~1.6 s
                         # so the live cadence can drop to ~2 s for snappier
                         # tracking; the shrimp skims the bottom strip, so one
                         # row of full-ROI-height tiles still covers it)
TILE_OVERLAP = 0.25      # fraction of a tile size used as overlap
IMGSZ = 416              # inference resolution per tile (2026-09-28: 512 -> 416 after
                          # an empirical sweep on the held-out eval set: 6x1@416 is
                          # faster (1.36 s vs 1.63 s/pass) AND higher F1 (0.808 vs
                          # 0.757, P 0.784 R 0.833) than 6x1@512; fewer tiles all
                          # dropped recall, so 6 tiles are kept for coverage)
CONF = 0.25              # confidence threshold (stopgap 2026-09-27: 0.10 -> 0.25;
                          # conf-sweep: 0.25 best F1 0.491, P 0.722, FP 13->5;
                          # the static-FP gate + registry keeps the weaker
                          # background responses from reaching the viewer;
                          # re-tune after in-domain retrain)
IOU = 0.40               # NMS IoU threshold
MAX_BOX_FRAC = 0.10      # drop boxes whose area exceeds this fraction of the ROI
                         # (was 0.35: dwarf shrimp are small; the huge corner/edge
                         # boxes the pretrained model hallucinates on wide shots
                         # are false positives)
CLASS_NAMES = {0: "red_shrimp"}

# ---------- Phase 1.1: static-FP gate (live path only, via update()) ----------
# Measured 2026-09-24 on 20 live frames: static tank regions show a median
# abs pixel diff of 1-4 between passes (sensor/bubble noise floor), while
# regions with real change measure 8-28. The model's dominant FP is a thin
# strip (~250x44 px, aspect 5.7:1) at one fixed pixel position for hours.
MOTION_GATE = True           # reject boxes whose pixels show no local motion
MOTION_THRESH = 2.0          # median |frame - bg| below this => "static"
                             # (2026-09-26: 6.0 -> 2.0 for the fine-tuned model,
                             # whose smaller boxes have lower local motion than
                             # the old model's single large box; calibrated from
                             # live /api/shrimp_dets + captured clusters. A fully
                              # resting shrimp (~0.8-1.0) still sits below this,
                              # indistinguishable from static FPs; it shows once
                              # it moves even slightly.)
GATE_WARMUP_PASSES = 2       # (2026-09-28) skip the motion gate for the first N
                              # passes of a session so a box appears immediately on
                              # connect instead of waiting for the EMA background to
                              # settle AND the shrimp to move. The shape filter +
                              # static-FP registry stay active, so only a brief
                              # transient-FP window is introduced at session start.
EMA_ALPHA = 0.05             # bg = (1-a)*bg + a*cur per pass (~6 s cycle)
GLOBAL_RESET_DIFF = 15.0     # full-ROI median diff that re-inits bg
                             # (lighting change / camera moved) and clears the
                             # pixel-locked registry
SHAPE_FILTER = True          # reject implausible box geometry
MAX_ASPECT = 6.0             # reject if w/h above this (strip FP is 5.7:1)
MIN_BOX_PX = 18              # reject if min(w, h) below this
                             # (2026-09-26: 25 -> 18 for the fine-tuned model,
                             # whose shrimp box is smaller (~34-52px min-side)
                             # than the old model's; all 109 labeled shrimp
                             # boxes are >=22px min-side, so 18 keeps them all
                             # while still dropping the tiniest static FPs)
MAX_BOX_W_FRAC = 450 / 2560  # reject if w exceeds this fraction of frame width
BOX_SCALE = 1.8              # enlarge each box ~1.8x around its center when
                             # drawing (2026-09-26: the fine-tuned model's boxes
                             # are tighter than the hand labels; scale up the
                             # drawn box so it covers the shrimp. Display-only;
                             # detection-level scaling deferred because enlarging
                             # the box around a moving shrimp adds static
                             # background that can dilute the median motion gate.)
REGISTRY_IOU = 0.5           # IoU to merge rejections / suppress at a location
REGISTRY_AFTER = 5           # static rejections before a location is registered
REGISTRY_TTL_S = 21600       # entries expire 6 h after their last rejection
BG_DOWNSCALE = 4             # bg model grid downsample (2560x792 -> 640x198)


def _tiles(w, h, cols, rows, overlap):
    tiles = []
    th, tw = h / rows, w / cols
    sh = max(1, int(th * overlap))
    sw = max(1, int(tw * overlap))
    for r in range(rows):
        y0 = int(r * th)
        y1 = int((r + 1) * th) if r == rows - 1 else int((r + 1) * th + sh)
        for c in range(cols):
            x0 = int(c * tw)
            x1 = int((c + 1) * tw) if c == cols - 1 else int((c + 1) * tw + sw)
            tiles.append((x0, y0, min(x1, w), min(y1, h)))
    return tiles


def detect_tiled(model, img):
    """Run tiled detection; return list of [conf, cls, x1, y1, x2, y2] in full-frame pixels."""
    H, W = img.shape[:2]
    x0, y0 = int(W * ROI_TL[0]), int(H * ROI_TL[1])
    x1, y1 = int(W * ROI_BR[0]), int(H * ROI_BR[1])
    roi = img[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]
    dets = []
    for tx0, ty0, tx1, ty1 in _tiles(rw, rh, TILE_COLS, TILE_ROWS, TILE_OVERLAP):
        tile = roi[ty0:ty1, tx0:tx1]
        r = model(tile, imgsz=IMGSZ, conf=CONF, verbose=False)[0]
        if r.boxes is None:
            continue
        for b in r.boxes:
            bx1, by1, bx2, by2 = (float(v) for v in b.xyxy[0].tolist())
            c = float(b.conf[0])
            cls = int(b.cls[0])
            if c < CONF:
                continue
            dets.append([c, cls, bx1 + tx0 + x0, by1 + ty0 + y0,
                         bx2 + tx0 + x0, by2 + ty0 + y0])

    # Drop implausibly large boxes (the "covers the whole tank" false positive).
    roi_area = rw * rh
    dets = [d for d in dets if (d[5] - d[3]) * (d[4] - d[2]) <= MAX_BOX_FRAC * roi_area]
    if not dets:
        return []
    # NMS across overlapping tiles.
    boxes = np.array([[d[2], d[3], d[4], d[5]] for d in dets], dtype=float)
    scores = [d[0] for d in dets]
    keep = cv2.dnn.NMSBoxes(
        [[int(b[0]), int(b[1]), int(b[2] - b[0]), int(b[3] - b[1])] for b in boxes],
        scores, CONF, IOU)
    keep = list(np.asarray(keep).reshape(-1))
    return [dets[i] for i in keep]


# ---------- Phase 1.1: stateful gated detector (live stream only) ----------

def new_state():
    """Per-viewing-session state for update(). Owned by the stream worker
    thread only; the stream replaces it with a fresh one when the last
    viewer disconnects (no stale background model across sessions)."""
    return {"bg": None,       # float32 downsampled gray ROI (EMA background)
            "rejected": [],   # last pass: [conf, cls, x1, y1, x2, y2, motion, reason]
            "registry": [],   # entries: [x1, y1, x2, y2, count, first_seen, last_seen]
            "pass_count": 0}  # passes since session start (for GATE_WARMUP_PASSES)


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


def update(state, model, img):
    """Gated detection: tiled inference, then motion gate, shape priors and
    the static-FP registry. Returns the same box format as detect_tiled()
    ([conf, cls, x1, y1, x2, y2] in full-frame pixels); this pass's rejected
    boxes are stored in state["rejected"] for /api/shrimp_dets."""
    H, W = img.shape[:2]
    x0, y0 = int(W * ROI_TL[0]), int(H * ROI_TL[1])
    x1, y1 = int(W * ROI_BR[0]), int(H * ROI_BR[1])
    d = BG_DOWNSCALE

    # Session-start warm-up: skip the motion gate for the first few passes so a
    # box can appear immediately on connect (before the EMA bg has settled and
    # the shrimp has moved). Shape filter + registry still apply.
    state["pass_count"] += 1
    warmup = state["pass_count"] <= GATE_WARMUP_PASSES

    roi_gray = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2GRAY)
    small = cv2.resize(roi_gray,
                       (max(1, roi_gray.shape[1] // d), max(1, roi_gray.shape[0] // d)),
                       interpolation=cv2.INTER_AREA).astype(np.float32)

    # --- background model: EMA per pass; sudden global change re-inits it ---
    if state["bg"] is None:
        state["bg"] = small.copy()
    elif float(np.median(np.abs(small - state["bg"]))) > GLOBAL_RESET_DIFF:
        state["bg"] = small.copy()
        state["registry"] = []   # pixel-locked entries are meaningless now
    else:
        state["bg"] = (1.0 - EMA_ALPHA) * state["bg"] + EMA_ALPHA * small
    bg = state["bg"]

    def motion(rect):
        """Median |cur - bg| over rect (full-frame px), on the downsampled grid."""
        bx1, by1, bx2, by2 = rect
        sx0, sy0 = max(0, int((bx1 - x0) / d)), max(0, int((by1 - y0) / d))
        sx1 = min(small.shape[1], int((bx2 - x0) / d))
        sy1 = min(small.shape[0], int((by2 - y0) / d))
        if sx1 <= sx0 or sy1 <= sy0:
            return 0.0
        return float(np.median(np.abs(small[sy0:sy1, sx0:sx1]
                                      - bg[sy0:sy1, sx0:sx1])))

    dets = detect_tiled(model, img)

    # --- prune registry: expired, or the region is moving again ---
    now = time.time()
    state["registry"] = [e for e in state["registry"]
                         if now - e[6] <= REGISTRY_TTL_S
                         and motion(e[:4]) < MOTION_THRESH]

    rejected = []
    kept = []
    max_w = MAX_BOX_W_FRAC * W
    for b in dets:
        c, cls, bx1, by1, bx2, by2 = b
        w, h = bx2 - bx1, by2 - by1
        m = motion((bx1, by1, bx2, by2))

        # 1) known static location -> suppress instantly
        reg = next((e for e in state["registry"]
                    if e[4] >= REGISTRY_AFTER and _iou((bx1, by1, bx2, by2), e[:4])
                    >= REGISTRY_IOU), None)
        if reg is not None:
            reg[6] = now  # still firing here: keep the entry fresh
            rejected.append([c, cls, bx1, by1, bx2, by2, m, "registry"])
            continue

        # 2) implausible geometry
        if SHAPE_FILTER and (w / max(h, 1e-6) > MAX_ASPECT
                             or min(w, h) < MIN_BOX_PX or w > max_w):
            rejected.append([c, cls, bx1, by1, bx2, by2, m, "shape"])
            continue

        # 3) static pixels -> reject, and count toward the registry
        #    (skipped during warm-up so a box can show before the bg settles)
        if MOTION_GATE and not warmup and m < MOTION_THRESH:
            prev = next((e for e in state["registry"]
                         if _iou((bx1, by1, bx2, by2), e[:4]) >= REGISTRY_IOU), None)
            if prev is not None:
                prev[0] = min(prev[0], bx1)
                prev[1] = min(prev[1], by1)
                prev[2] = max(prev[2], bx2)
                prev[3] = max(prev[3], by2)
                prev[4] += 1
                prev[6] = now
            else:
                state["registry"].append([bx1, by1, bx2, by2, 1, now, now])
            rejected.append([c, cls, bx1, by1, bx2, by2, m, "static"])
            continue

        kept.append(b)

    state["rejected"] = rejected
    return kept


def annotate(img, dets, names=None):
    out = img.copy() if img is not None else img
    if dets is None or out is None:
        return out
    # Scale line thickness / font with frame width: at 2560px the dashboard
    # renders at 800px wide, so a fixed 2px line becomes sub-pixel and
    # effectively invisible after JPEG re-encoding.
    W = out.shape[1]
    thickness = max(2, W // 400)          # 6px at 2560 -> ~2px at 800 display
    font_scale = max(0.6, W / 2000.0)     # 1.28 at 2560
    for c, cls, x1, y1, x2, y2 in dets:
        if BOX_SCALE != 1.0:
            cx, cy = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            w, h = (x2 - x1) * BOX_SCALE, (y2 - y1) * BOX_SCALE
            x1, y1, x2, y2 = cx - w / 2.0, cy - h / 2.0, cx + w / 2.0, cy + h / 2.0
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), (0, 0, 255), thickness)
        label = (names or CLASS_NAMES).get(cls, str(cls))
        cv2.putText(out, f"{label} {c:.2f}", (int(x1), max(0, int(y1) - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, font_scale, (0, 0, 255), thickness)
    return out


def annotate_boxes(img, boxes, color, label_prefix="", transparent=False):
    """Draw a list of [x1, y1, x2, y2] pixel boxes in a given BGR color.

    Used for overlay layers (old/new model predictions, ground truth) on the
    eval viewer. If transparent=True, returns a 4-channel BGRA image with the
    boxes drawn and everything else fully transparent (for stacking over a
    base image). Otherwise draws on a copy of img.
    """
    if boxes is None:
        boxes = []
    if transparent:
        # Draw on the RGB channels of a zeros BGRA image, then set alpha=255 on
        # every drawn pixel so the boxes are visible when stacked over a base.
        out = np.zeros((img.shape[0], img.shape[1], 4), dtype=np.uint8)
        mask = np.zeros((img.shape[0], img.shape[1]), dtype=np.uint8)
    else:
        out = img.copy() if img is not None else img
        mask = None
    if out is None:
        return out
    W = out.shape[1]
    thickness = max(2, W // 400)          # 6px at 2560 -> ~2px at 800 display
    font_scale = max(0.6, W / 2000.0)     # 1.28 at 2560
    for x1, y1, x2, y2 in boxes:
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), color, thickness)
        if mask is not None:
            cv2.rectangle(mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, thickness)
        if label_prefix:
            cv2.putText(out, label_prefix, (int(x1), max(0, int(y1) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, color, thickness)
            if mask is not None:
                cv2.putText(mask, label_prefix, (int(x1), max(0, int(y1) - 8)),
                            cv2.FONT_HERSHEY_SIMPLEX, font_scale, 255, thickness)
    if mask is not None:
        out[:, :, 3] = mask
    return out


if __name__ == "__main__":
    import sys
    from ultralytics import YOLO
    if len(sys.argv) < 2:
        print("Usage: python shrimp_tiled.py <image> [out.jpg]")
        sys.exit(1)
    src = sys.argv[1]
    out = sys.argv[2] if len(sys.argv) > 2 else src.rsplit(".", 1)[0] + "_tiled.jpg"
    img = cv2.imread(src)
    if img is None:
        print("cannot read", src)
        sys.exit(1)
    model = YOLO("shrimp_red_n.pt")
    ds = detect_tiled(model, img)
    print(f"detections: {len(ds)}")
    for d in ds:
        print(f"  conf={d[0]:.3f} cls={d[1]} xyxy=({int(d[2])},{int(d[3])})-({int(d[4])},{int(d[5])}) "
              f"size={int(d[4]-d[2])}x{int(d[5]-d[3])}")
    cv2.imwrite(out, annotate(img, ds))
    print("saved", out)
