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
# The shrimp roam the lower ~70% of the frame (2026-10-01: the old "skims the
# tank floor" assumption limited the ROI to the bottom 40%, which cropped out
# shrimps that had moved up to y~0.40-0.58 and silently hid them from
# detection). ROI now covers y in [0.30, 1.0] so those shrimps are in view.
ROI_TL = (0.0, 0.30)     # top-left of detection region, fraction of frame (x, y)
ROI_BR = (1.0, 1.0)      # bottom-right of detection region, fraction of frame (x, y)
TILE_COLS = 8            # tiles across (2026-09-29: 6->8 shrinks tiles to
                         # ~320-400px wide, upscaled ~1.3x to fit 416, giving
                         # the small back-of-tank shrimp more network resolution.
                         # +2 tiles adds ~0.3s/pass (1.6->~1.9s), still within the
                         # ~2s cadence / 2.5s hold budget. pack_dataset.py tiles
                         # identically, so a retrain is needed to keep training
                         # inputs aligned with this inference tiling.)
TILE_ROWS = 2            # tiles down (2026-10-01: 1 -> 2 when the ROI was widened
                         # to y=[0.30,1.0]; the taller ROI needs a second row so
                         # per-tile resolution stays high enough for the small
                         # shrimp. 8x2 @ 416 keeps the shrimp large enough to
                         # detect (verified on live frames).)
TILE_OVERLAP = 0.0       # fraction of a tile size used as overlap
                          # (2026-10-01: 0.25 -> 0.10 to cut redundant pixels on
                          # the CPU path; 2026-10-18: 0.10 -> 0.0 — eval split
                          # shows ov=0.0 is ~4% faster AND higher F1 (0.863 vs
                          # 0.854, P 0.895 vs 0.846) since NMS already suppresses
                          # cross-tile duplicates; per-tile resolution unchanged,
                          # so no retrain is needed)
IMGSZ = 416              # inference resolution per tile (2026-09-28: 512 -> 416 after
                          # an empirical sweep on the held-out eval set: 6x1@416 is
                          # faster (1.36 s vs 1.63 s/pass) AND higher F1 (0.808 vs
                          # 0.757, P 0.784 R 0.833) than 6x1@512; fewer tiles all
                          # dropped recall, so 6 tiles are kept for coverage)
TRIM = 0.0               # fraction of the frame cut from EACH edge before ROI +
                          # tiling (2026-10-19: the 4-tile profile trims 10% per
                          # side to cut pixels; 0.0 = no trim, all legacy models)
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
CLASS_NAMES = {0: "red_shrimp", 1: "snail"}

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

# ---------- Phase 1.2: tiny-object recovery (2026-09-29) ----------
# Back-of-tank shrimp are small (min-side ~36-56px) and, when resting, have a
# median |cur-bg| (~0.8-1.0) indistinguishable from static FPs, so the motion
# gate suppresses them. The dominant static FPs are large thin strips (5.7:1,
# min-side ~44px), NOT tiny boxes — so tiny boxes can skip the motion gate
# safely (shape filter + static-FP registry still apply).
MOTION_GATE_TINY_MAX = 40    # boxes with min-side < this skip the motion gate
                             # (above MIN_BOX_PX=18, below the strip-FP min-side
                             # ~44, so it captures 36-40px shrimp without
                             # admitting the strip FPs)
# Per-size confidence ladder: tiny objects have inherently lower model conf,
# so lower the effective threshold for small boxes without admitting the
# large-box FPs. Applied as: keep box iff conf >= threshold(min_side).
# 2026-09-29 eval sweep: lowering the small40-80 tier (0.20) added FPs with no
# recall gain on the held-out set, so only the tiny<40 tier gets relief (the
# eval set has no tiny boxes, so this is neutral there but targets live
# back-of-tank shrimp). The 8x2 tiling's extra background FPs are suppressed
# live by the motion gate + static-FP registry (the stateless eval overstates
# them).
CONF_BY_SIZE = [             # (min_side_max, conf): for boxes with min-side < min_side_max
    (40, 0.22),              # tiny shrimp -> most lenient
    (float("inf"), CONF),    # everything else keeps the swept CONF
]
CONF_MIN = min(c for _, c in CONF_BY_SIZE)   # lowest threshold used at inference
CONF_SHRIMP = 0.5   # per-class minimum for shrimp (class 0); overrides the size ladder
CONF_SNAIL = 0.25   # per-class threshold for snail (class 1); single value (2026-10-26:
                    # replaces the size ladder for class 1 so the live snail slider has a
                    # single tunable value; 1-class models never emit class 1, so unused)
CLASSES = 1         # number of classes the active model emits (1=shrimp only, 2=+snail)
CONF_OVERRIDE = None        # user-set class-0 (shrimp) threshold; None = use profile CONF_SHRIMP
SNAIL_CONF_OVERRIDE = None  # user-set class-1 (snail) threshold; None = use profile CONF_SNAIL

# ---------- Phase 1.3: per-model tiling config ----------
# Each shrimp model is trained on a specific tiling layout + resolution, and
# inference must match training to behave as trained. The live stream selects
# the model by filename, so tiling params are keyed by model name. set_config()
# writes the active profile onto the module globals above, so detect_tiled /
# update / _tiles work unchanged. Every entry point (stream
# startup, eval/CLI/pack scripts) calls set_config() before inferring; the
# module-global defaults above are only the pre-set_config initial values.
#
# 2026-11-05 model retirement: all legacy/8x2/4-tile-v1 weights were retired
# after a full re-eval on the expanded eval split (class-0 F1 0.60-0.79, vs
# 0.883 for the 4-tile v2).
# 2026-11-19 retirement: shrimp_snail_4tile_v2.pt (0.883) and the 4x2 annotator
# shrimp_snail_annot_4x2.pt (0.897, within noise of v7 and beaten by v7 in
# hands-on /label use) were retired — files deleted, registry entries removed.
# shrimp_snail_4tile_v7.pt is the only fine-tuned model left and the
# default-profile fallback.
#
# Dedicated inference: a model whose geometry differs from the generic path
# gets a named detect function registered in DETECT_BY_MODEL; detect_for()
# dispatches to it. The stateful live path (update()) applies the same
# profile (incl. TRIM) via set_config().
MODEL_CONFIGS = {
    # 4-tile v7 (2026-11-16, live default since 2026-11-19): kernel v7 retrain on
    # the verified-labels-only dataset
    # (lufre1/shrimp-in-domain-4tile-v6-verified, 778 proofread frames), fresh
    # yolo11n. Layout: 2x2 @ 640 over the 5%-trimmed frame (tiles 1152x648
    # native, letterbox scale 0.556), the same grid v2 used. Class-0 F1 0.902
    # (P 0.912 / R 0.892) on the frozen 55-frame eval split vs 0.883 for v2.
    # ~1.1 s/pass on the Pi 5 CPU.
    "shrimp_snail_4tile_v7.pt": dict(
        ROI_TL=(0.0, 0.0), ROI_BR=(1.0, 1.0),
        TILE_COLS=2, TILE_ROWS=2, TILE_OVERLAP=0.0, IMGSZ=640,
        TRIM=0.05,
        CONF_BY_SIZE=[(40, 0.25), (float("inf"), 0.15)],
        CONF_SHRIMP=0.5,
        CLASSES=2, CONF_SNAIL=0.25,
        MOTION_GATE_TINY_MAX=40,
    ),
    # 4-tile v11 (2026-12-01): kernel v11 on dataset v8 (all labels EXCLUDING the
    # eval2 split), same 2x2 @ 640 / 5%-trim recipe as v7 — identical layout, so
    # it reuses v7's profile shape. NOT gate-deployed (eval2 class-0 F1 0.882
    # calibrated / 0.886 default vs v7 0.904, gate 0.924); switched live
    # 2026-12-01 for user testing only — DEFAULT_MODEL_CONFIG stays v7.
    "shrimp_snail_4tile_v11.pt": dict(
        ROI_TL=(0.0, 0.0), ROI_BR=(1.0, 1.0),
        TILE_COLS=2, TILE_ROWS=2, TILE_OVERLAP=0.0, IMGSZ=640,
        TRIM=0.05,
        CONF_BY_SIZE=[(40, 0.25), (float("inf"), 0.15)],
        CONF_SHRIMP=0.5,
        CLASSES=2, CONF_SNAIL=0.25,
        MOTION_GATE_TINY_MAX=40,
    ),
    # Snail annotator (1-class snail; the /label aid run by annotate_snails.py).
    # Trained at the legacy 8x2 @ 416 layout — kept as its own entry so the
    # annotator still runs at its true training layout. Not a shrimp model,
    # not in the live UI.
    "snail_annotator_416.pt": dict(
        ROI_TL=(0.0, 0.30), ROI_BR=(1.0, 1.0),
        TILE_COLS=8, TILE_ROWS=2, TILE_OVERLAP=0.0, IMGSZ=416,
        CONF_BY_SIZE=[(40, 0.25), (float("inf"), 0.15)],
        CONF_SHRIMP=0.25,
        MOTION_GATE_TINY_MAX=40,
    ),
}
DEFAULT_MODEL_CONFIG = "shrimp_snail_4tile_v7.pt"


def set_config(model_name):
    """Apply the tiling profile for a model filename onto the module globals.

    Unknown model names fall back to the default (416px) profile and log a
    warning, so a new model file never silently runs with a stale layout.
    """
    global ROI_TL, ROI_BR, TILE_COLS, TILE_ROWS, TILE_OVERLAP, IMGSZ
    global CONF_BY_SIZE, CONF_MIN, MOTION_GATE_TINY_MAX, TRIM, CONF_SHRIMP
    global CLASSES, CONF_SNAIL
    profile = MODEL_CONFIGS.get(model_name)
    if profile is None:
        profile = MODEL_CONFIGS[DEFAULT_MODEL_CONFIG]
        print(f"[shrimp_tiled] no config for model '{model_name}'; "
              f"using default '{DEFAULT_MODEL_CONFIG}'", flush=True)
    ROI_TL = profile["ROI_TL"]
    ROI_BR = profile["ROI_BR"]
    TILE_COLS = profile["TILE_COLS"]
    TILE_ROWS = profile["TILE_ROWS"]
    TILE_OVERLAP = profile["TILE_OVERLAP"]
    IMGSZ = profile["IMGSZ"]
    CONF_BY_SIZE = profile["CONF_BY_SIZE"]
    CONF_MIN = min(c for _, c in CONF_BY_SIZE)
    MOTION_GATE_TINY_MAX = profile["MOTION_GATE_TINY_MAX"]
    TRIM = profile.get("TRIM", 0.0)
    CONF_SHRIMP = profile.get("CONF_SHRIMP", CONF_SHRIMP)
    CLASSES = profile.get("CLASSES", 1)
    CONF_SNAIL = profile.get("CONF_SNAIL", CONF_SNAIL)


def set_conf_override(value):
    """Set the user's class-0 (shrimp) confidence threshold. None = use the
    active profile's CONF_SHRIMP. Independent of set_config(), so it survives
    the worker's per-pass set_config() call."""
    global CONF_OVERRIDE
    CONF_OVERRIDE = value


def set_snail_conf_override(value):
    """Set the user's class-1 (snail) confidence threshold. None = use the
    active profile's CONF_SNAIL."""
    global SNAIL_CONF_OVERRIDE
    SNAIL_CONF_OVERRIDE = value


def active_conf_shrimp():
    """Effective class-0 threshold: user override if set, else the active
    profile's CONF_SHRIMP."""
    return CONF_OVERRIDE if CONF_OVERRIDE is not None else CONF_SHRIMP


def active_conf_snail():
    """Effective class-1 threshold: user override if set, else the active
    profile's CONF_SNAIL."""
    return SNAIL_CONF_OVERRIDE if SNAIL_CONF_OVERRIDE is not None else CONF_SNAIL


def load_conf_profile(path):
    """Load a calibrated conf profile JSON (calibrate_conf.py output, i.e.
    {"profile": {"CONF_SHRIMP": .., "CONF_SNAIL": ..}, ...}, or a flat
    {"CONF_SHRIMP": .., "CONF_SNAIL": ..} dict) -> {"CONF_SHRIMP": float,
    "CONF_SNAIL": float}. Single definition of the on-disk format, shared by
    eval_against_labels.py, auto_deploy.py and the live sidecar loader."""
    import json
    with open(path) as f:
        prof = json.load(f)
    prof = prof.get("profile", prof)
    out = {"CONF_SHRIMP": float(prof["CONF_SHRIMP"])}
    if "CONF_SNAIL" in prof:
        out["CONF_SNAIL"] = float(prof["CONF_SNAIL"])
    return out


def apply_conf_profile(profile):
    """Apply a conf profile dict (load_conf_profile output) as the live
    per-class overrides. The dashboard sliders can still overwrite them
    afterwards (they write the same override globals)."""
    set_conf_override(profile["CONF_SHRIMP"])
    if "CONF_SNAIL" in profile:
        set_snail_conf_override(profile["CONF_SNAIL"])


def _roi_rect(W, H, roi_tl=None, roi_br=None, trim=None):
    """Full-frame pixel rect (x0, y0, x1, y1) of the detection region.

    The TRIM fraction is cut from each edge of the full frame first, then the
    ROI fractions are applied within the trimmed frame. Defaults to the module
    globals (the active profile)."""
    if roi_tl is None:
        roi_tl = ROI_TL
    if roi_br is None:
        roi_br = ROI_BR
    if trim is None:
        trim = TRIM
    tx0, ty0 = int(W * trim), int(H * trim)
    tx1, ty1 = W - tx0, H - ty0
    return (tx0 + int((tx1 - tx0) * roi_tl[0]),
            ty0 + int((ty1 - ty0) * roi_tl[1]),
            tx0 + int((tx1 - tx0) * roi_br[0]),
            ty0 + int((ty1 - ty0) * roi_br[1]))


def _effective_roi(roi_tl, roi_br, trim):
    """trim∘ROI as frame fractions (l, t, r, b): the trim is cut from each
    frame edge first, then the ROI fractions apply within the trimmed frame."""
    t = trim
    return (t + (1 - 2 * t) * roi_tl[0], t + (1 - 2 * t) * roi_tl[1],
            t + (1 - 2 * t) * roi_br[0], t + (1 - 2 * t) * roi_br[1])


def effective_roi_frame():
    """Detectable region as frame fractions (l, t, r, b) for the ACTIVE
    profile (module globals). Eval uses this to exclude GT boxes that are
    structurally undetectable (outside the region the tiler ever sees)."""
    return _effective_roi(ROI_TL, ROI_BR, TRIM)


def effective_roi_for(model_name):
    """effective_roi_frame() for a named model's registered profile, without
    touching the active module globals. Unknown names fall back to the active
    profile."""
    prof = MODEL_CONFIGS.get(model_name)
    if prof is None:
        return effective_roi_frame()
    return _effective_roi(prof["ROI_TL"], prof["ROI_BR"], prof.get("TRIM", 0.0))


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


def focus_tile_indices(W, H, track_boxes, pad_frac=0.5):
    """Tile positions (indexes into the full _tiles() list) whose rect intersects
    any track box grown by pad_frac of a tile size in each direction.

    The live worker uses this to run a FOCUSED pass while tracks are active: only
    the tiles around a confirmed shrimp are re-inferred, so the box updates
    several times per second instead of once per full 16-tile sweep. The tile
    grid (size/scale) is unchanged — a subset of the same tiles — so no retrain.
    Returns None when track_boxes is empty (caller then runs the full grid).
    """
    if not track_boxes:
        return None
    x0, y0, x1, y1 = _roi_rect(W, H)
    rw, rh = x1 - x0, y1 - y0
    tw, th = rw / TILE_COLS, rh / TILE_ROWS
    tiles = _tiles(rw, rh, TILE_COLS, TILE_ROWS, TILE_OVERLAP)
    idx = set()
    for (bx1, by1, bx2, by2) in track_boxes:
        gx1 = (bx1 - x0) - tw * pad_frac
        gy1 = (by1 - y0) - th * pad_frac
        gx2 = (bx2 - x0) + tw * pad_frac
        gy2 = (by2 - y0) + th * pad_frac
        for i, (tx0, ty0, tx1, ty1) in enumerate(tiles):
            if tx0 < gx2 and tx1 > gx1 and ty0 < gy2 and ty1 > gy1:
                idx.add(i)
    return idx or None


def _conf_for_size(min_side, conf_by_size):
    """Effective confidence threshold for a box of the given min-side (px)."""
    for max_side, conf in conf_by_size:
        if min_side < max_side:
            return conf
    return CONF


def _finalize_dets(dets, rw, rh, conf_shrimp=None, conf_snail=None):
    """Apply the post-inference filters (max-area, per-class conf, cross-tile NMS)
    to a merged detection list. Shared by detect_tiled() and its incremental
    on_tile callback so partial and final results use identical filtering.

    conf_shrimp / conf_snail are the per-class thresholds (class 0 / class 1);
    they default to the active (override-aware) globals. The dedicated
    per-model inference passes its own profile's values."""
    if conf_shrimp is None:
        conf_shrimp = active_conf_shrimp()
    if conf_snail is None:
        conf_snail = active_conf_snail()
    conf_min = min(conf_shrimp, conf_snail)
    if not dets:
        return []
    # Drop implausibly large boxes (the "covers the whole tank" false positive).
    roi_area = rw * rh
    dets = [d for d in dets if (d[5] - d[3]) * (d[4] - d[2]) <= MAX_BOX_FRAC * roi_area]
    if not dets:
        return []
    # Per-class confidence: keep a box only if its conf clears its class's
    # threshold (shrimp = conf_shrimp, snail = conf_snail).
    dets = [d for d in dets if d[0] >= (conf_shrimp if d[1] == 0 else conf_snail)]
    if not dets:
        return []
    # NMS across overlapping tiles.
    boxes = np.array([[d[2], d[3], d[4], d[5]] for d in dets], dtype=float)
    scores = [d[0] for d in dets]
    keep = cv2.dnn.NMSBoxes(
        [[int(b[0]), int(b[1]), int(b[2] - b[0]), int(b[3] - b[1])] for b in boxes],
        scores, conf_min, IOU)
    keep = list(np.asarray(keep).reshape(-1))
    return [dets[i] for i in keep]


def _profile_from_globals():
    """The active profile (module globals) as a profile dict for _run_tiled.

    CONF_SHRIMP / CONF_SNAIL are the EFFECTIVE (user-override-aware) thresholds,
    so the live path honors the dashboard sliders."""
    return dict(ROI_TL=ROI_TL, ROI_BR=ROI_BR, TILE_COLS=TILE_COLS,
                TILE_ROWS=TILE_ROWS, TILE_OVERLAP=TILE_OVERLAP, IMGSZ=IMGSZ,
                TRIM=TRIM, CONF_BY_SIZE=CONF_BY_SIZE,
                CONF_SHRIMP=active_conf_shrimp(), CONF_SNAIL=active_conf_snail(),
                CLASSES=CLASSES)


def _run_tiled(model, img, prof, on_tile=None, tile_indices=None):
    """Tiled inference core. prof is a tiling profile dict (see MODEL_CONFIGS):
    TRIM is cut from each frame edge first, then the ROI within the trimmed
    frame, then the tile grid. Returns [conf, cls, x1, y1, x2, y2] in
    full-frame pixels.

    Tiles are inferred one at a time (per-tile model() calls). Batching all
    tiles into a single call was benchmarked on the Pi 5 CPU and is ~1.2x
    SLOWER (1464ms vs 1219ms/pass), so per-tile is kept for speed.
    """
    H, W = img.shape[:2]
    x0, y0, x1, y1 = _roi_rect(W, H, prof["ROI_TL"], prof["ROI_BR"], prof["TRIM"])
    roi = img[y0:y1, x0:x1]
    rh, rw = roi.shape[:2]
    all_tiles = _tiles(rw, rh, prof["TILE_COLS"], prof["TILE_ROWS"],
                       prof["TILE_OVERLAP"])
    if tile_indices is not None:
        all_tiles = [all_tiles[i] for i in sorted(tile_indices)]
    # Pre-filter threshold for the model() call: must be <= every threshold the
    # finalize step will apply, so we never pre-drop a box we'd keep. For a
    # 2-class model that's min(shrimp, snail); a 1-class model only emits class 0.
    if prof.get("CLASSES", 1) >= 2:
        conf_min = min(prof["CONF_SHRIMP"], prof.get("CONF_SNAIL", prof["CONF_SHRIMP"]))
    else:
        conf_min = prof["CONF_SHRIMP"]
    dets = []
    for tx0, ty0, tx1, ty1 in all_tiles:
        tile = roi[ty0:ty1, tx0:tx1]
        r = model(tile, imgsz=prof["IMGSZ"], conf=conf_min, verbose=False)[0]
        if r.boxes is not None:
            for b in r.boxes:
                bx1, by1, bx2, by2 = (float(v) for v in b.xyxy[0].tolist())
                c = float(b.conf[0])
                cls = int(b.cls[0])
                if c < conf_min:
                    continue
                dets.append([c, cls, bx1 + tx0 + x0, by1 + ty0 + y0,
                             bx2 + tx0 + x0, by2 + ty0 + y0])
        if on_tile is not None:
            on_tile(_finalize_dets(dets, rw, rh, prof["CONF_SHRIMP"],
                                   prof.get("CONF_SNAIL")))
    return _finalize_dets(dets, rw, rh, prof["CONF_SHRIMP"], prof.get("CONF_SNAIL"))


def detect_tiled(model, img, on_tile=None, tile_indices=None):
    """Run tiled detection at the ACTIVE profile (module globals set by
    set_config); return list of [conf, cls, x1, y1, x2, y2] in full-frame
    pixels.

    on_tile (optional): callback invoked after each tile's detections are
    merged into the running list, with the current filtered dets (a fresh
    list). Used by the live worker to publish partial boxes before the full
    pass completes.

    tile_indices (optional): subset of tile positions (indexes into the full
    _tiles() list) to infer; None runs every tile. The live worker passes the
    tiles around active tracks (focus_tile_indices) for a faster focused pass.
    """
    return _run_tiled(model, img, _profile_from_globals(),
                      on_tile=on_tile, tile_indices=tile_indices)


def _make_4tile_trimmed_detect(model_name):
    """Dedicated inference for a trimmed 4-tile model: the frame trimmed per
    the model's own TRIM, a 2x2 grid over the trimmed frame at its IMGSZ, and
    that model's own conf ladder. Self-contained: always runs at the model's
    registry profile regardless of the active module-global profile. The
    effective (UI-override-aware) thresholds are copied in so the live
    confidence sliders still apply."""
    def fn(model, img, on_tile=None, tile_indices=None):
        profile = dict(MODEL_CONFIGS[model_name])
        profile["CONF_SHRIMP"] = active_conf_shrimp()
        profile["CONF_SNAIL"] = active_conf_snail()
        return _run_tiled(model, img, profile,
                          on_tile=on_tile, tile_indices=tile_indices)
    return fn


# Dedicated per-model inference registry: a model whose geometry differs from
# the generic path has an entry here, and detect_for() dispatches to it;
# models without one use the generic detect_tiled() at their set_config()
# profile. (2026-11-19: after the v2/annot_4x2 retirement, v7 is the only
# fine-tuned model and the only entry here.)
DETECT_BY_MODEL = {
    "shrimp_snail_4tile_v7.pt": _make_4tile_trimmed_detect("shrimp_snail_4tile_v7.pt"),
    # v11 trained at the identical trimmed 2x2 layout -> same dedicated path.
    "shrimp_snail_4tile_v11.pt": _make_4tile_trimmed_detect("shrimp_snail_4tile_v11.pt"),
}


def detect_for(model_name, model, img, on_tile=None, tile_indices=None):
    """Stateless detection dispatched to the model's dedicated inference
    (DETECT_BY_MODEL) when it has one, else the generic active-profile path."""
    fn = DETECT_BY_MODEL.get(model_name)
    if fn is None:
        return detect_tiled(model, img, on_tile=on_tile, tile_indices=tile_indices)
    return fn(model, img, on_tile=on_tile, tile_indices=tile_indices)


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


def _center_dist(a, b):
    """Distance between the centers of two (x1, y1, x2, y2) rects."""
    return (((a[0] + a[2]) - (b[0] + b[2])) ** 2
            + ((a[1] + a[3]) - (b[1] + b[3])) ** 2) ** 0.5 / 2.0


TRACK_MAX_JUMP_FRAC = 1.5  # center-distance fallback for track matching: centers
                           # within this * max(track side) count as the same
                           # object even at IoU ~0 (2026-11-07: passes are
                           # 0.3-1.1s apart and a swimming shrimp can outrun
                           # IoU-only association, leaving a stale held box at
                           # the old spot for TRACK_HOLD_S)


def _track_match(box, track_box, iou_thresh):
    """True if box matches track_box: IoU >= iou_thresh, or centers within
    TRACK_MAX_JUMP_FRAC * track max-side (fast object between passes)."""
    if _iou(box, track_box) >= iou_thresh:
        return True
    size = max(track_box[2] - track_box[0], track_box[3] - track_box[1])
    return _center_dist(box, track_box) <= TRACK_MAX_JUMP_FRAC * size


def _active_track(track_state, box):
    """True if an active (non-missed) track currently holds a real object at box.

    A track with t[4] == 0 was matched by a kept detection last pass, so it is a
    confirmed real shrimp (tracks only form from kept, i.e. moving, detections).
    Overlapping such a track means this box is a real shrimp, not a static FP.
    Requiring t[4] == 0 (not the full hold window) ensures we never re-admit a
    static FP during the stale-hold phase after a shrimp has departed.
    (2026-11-07: match is IoU >= 0.3 or center-distance via _track_match — the
    old IoU >= REGISTRY_IOU=0.5 alone was broken by normal box jitter, so a
    resting shrimp lost its exemption and flickered out of the gate.)
    """
    if not track_state:
        return False
    for t in track_state["tracks"]:
        if t[4] == 0 and _track_match(box, t[:4], 0.3):
            return True
    return False


def update(state, model, img, track_state=None, on_tile=None, tile_indices=None,
           model_name=None):
    """Gated detection: tiled inference, then motion gate, shape priors and
    the static-FP registry. Returns the same box format as detect_tiled()
    ([conf, cls, x1, y1, x2, y2] in full-frame pixels); this pass's rejected
    boxes are stored in state["rejected"] for /api/shrimp_dets.

    model_name (optional): dispatch through detect_for() so a model with
    dedicated inference always runs at its own training layout. None keeps the
    generic active-profile path (backward compatible).

    tile_indices (optional): forwarded to detect_tiled(); a subset of tiles to
    infer (the live worker's focused pass around active tracks). None = full grid.

    track_state (optional): the Phase 1.4 tracker state. A location currently
    held by an active (non-missed) track is a confirmed real shrimp, so it is
    exempt from the static-FP registry / motion gate: a resting shrimp stays
    visible instead of being latched as a static FP. Static textures never
    form tracks, so they are still registered and suppressed normally.

    on_tile (optional): forwarded to detect_tiled(); invoked with the filtered
    partial dets after each tile so the live worker can publish early boxes.
    """
    H, W = img.shape[:2]
    x0, y0, x1, y1 = _roi_rect(W, H)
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

    # The live path publishes shrimp (class 0) always, and snail (class 1) when
    # the active model is 2-class (CLASSES >= 2). detect_tiled() itself stays
    # all-class so eval/mining can still see snail detections.
    two_class = CLASSES >= 2

    # --- prune registry: expired, or the region is moving again ---
    now = time.time()
    state["registry"] = [e for e in state["registry"]
                         if now - e[6] <= REGISTRY_TTL_S
                         and motion(e[:4]) < MOTION_THRESH]
    max_w = MAX_BOX_W_FRAC * W

    def gate(b, mutate):
        """Per-box live gate, shared by the mid-pass partials and the final
        pass (2026-11-07: partials used to be published pre-gate — class
        filter only — so a box the pass end would reject flickered on screen
        for part of the pass and vanished at pass end).

        Returns (reason, motion); reason None means keep. mutate=True applies
        the registry side effects (final pass only); mutate=False only reads
        the registry, so re-gating a partial on every tile callback cannot
        inflate the rejection counts."""
        c, cls, bx1, by1, bx2, by2 = b
        is_snail = (cls == 1)
        w, h = bx2 - bx1, by2 - by1
        box = (bx1, by1, bx2, by2)
        # Snails are real (but static) objects: the motion gate + static-FP
        # registry exist to reject static tank textures, so they would wrongly
        # suppress a resting snail (and register it as an FP). Snails are
        # therefore gated only by their confidence threshold (applied in
        # _finalize_dets) + the shape filter below. Shrimp keep the full gate.
        m = 0.0 if is_snail else motion(box)

        # 1) known static location -> suppress instantly (shrimp only)
        #    (unless an active track holds a real shrimp here: a resting shrimp
        #    that was registered before it formed a track must not be suppressed)
        if not is_snail:
            reg = next((e for e in state["registry"]
                        if e[4] >= REGISTRY_AFTER and _iou(box, e[:4])
                        >= REGISTRY_IOU), None)
            if reg is not None and not _active_track(track_state, box):
                if mutate:
                    reg[6] = now  # still firing here: keep the entry fresh
                return "registry", m

        # 2) implausible geometry (both classes)
        if SHAPE_FILTER and (w / max(h, 1e-6) > MAX_ASPECT
                             or min(w, h) < MIN_BOX_PX or w > max_w):
            return "shape", m

        # 3) static pixels -> reject, and count toward the registry (shrimp only)
        #    (skipped during warm-up so a box can show before the bg settles;
        #    tiny boxes are exempt — a resting back-of-tank shrimp has median
        #    motion at the noise floor, indistinguishable from a static FP, but
        #    the dominant static FPs are large strips, not tiny boxes;
        #    an active track = confirmed real shrimp, so it is kept instead of
        #    being gated/registered as a static FP)
        if (not is_snail and MOTION_GATE and not warmup
                and min(w, h) >= MOTION_GATE_TINY_MAX and m < MOTION_THRESH
                and not _active_track(track_state, box)):
            if mutate:
                prev = next((e for e in state["registry"]
                             if _iou(box, e[:4]) >= REGISTRY_IOU), None)
                if prev is not None:
                    prev[0] = min(prev[0], bx1)
                    prev[1] = min(prev[1], by1)
                    prev[2] = max(prev[2], bx2)
                    prev[3] = max(prev[3], by2)
                    prev[4] += 1
                    prev[6] = now
                else:
                    state["registry"].append([bx1, by1, bx2, by2, 1, now, now])
            return "static", m

        return None, m

    def _on_tile(partial):
        if on_tile is None:
            return
        kept_partial = []
        for d in partial:
            if not (d[1] == 0 or (two_class and d[1] == 1)):
                continue
            reason, _ = gate(d, mutate=False)
            if reason is None:
                kept_partial.append(d)
        on_tile(kept_partial)

    if model_name is None:
        dets = detect_tiled(model, img, on_tile=_on_tile,
                            tile_indices=tile_indices)
    else:
        dets = detect_for(model_name, model, img, on_tile=_on_tile,
                          tile_indices=tile_indices)
    dets = [d for d in dets if d[1] == 0 or (two_class and d[1] == 1)]

    rejected = []
    kept = []
    for b in dets:
        reason, m = gate(b, mutate=True)
        if reason is None:
            kept.append(b)
        else:
            rejected.append([b[0], b[1], b[2], b[3], b[4], b[5], m, reason])

    state["rejected"] = rejected
    return kept


# ---------- Phase 1.4: temporal tracking (2026-09-29) ----------
# The live worker runs stateless per-pass detection: a resting/eating shrimp
# that momentarily fails the motion gate (or dips below conf for a pass)
# vanishes from the overlay until it moves again, and the box jitters between
# passes. This lightweight IoU tracker sits ON TOP of the gated output of
# update() and gives each shrimp a short-lived track: a track survives a short
# hold window without a match (re-drawing its last box) so a briefly-missed
# shrimp stays visible, then is dropped once it is genuinely gone. It does NOT
# replace the motion gate / static-FP registry — those still reject static
# background; the tracker only adds temporal persistence on top of what they
# keep.
TRACK_IOU = 0.4            # IoU to associate a detection with an existing track
TRACK_HOLD_S = 2.5         # wall-clock seconds a track survives without a
                           # matched detection (re-draws its last box).
                           # (2026-11-07: was TRACK_HOLD_PASSES=2 empty passes;
                           # the live worker alternates fast focused passes with
                           # ~1.1s full sweeps, so a pass count gave a short,
                           # variable hold. Time-based keeps it constant.)


def new_track_state():
    """Per-viewing-session tracker state. Owned by the stream worker thread
    only; replaced with a fresh one when the last viewer disconnects (no stale
    tracks across sessions)."""
    # entries: [x1, y1, x2, y2, misses, last_conf, cls, last_seen]
    # misses: consecutive unmatched passes (drives _active_track / focus
    # tiles); last_seen: time.time() of the last match (drives the hold).
    return {"tracks": []}


def track_update(state, dets, now=None):
    """Associate gated detections to tracks and return the boxes to display.

    dets is the list from update() ([conf, cls, x1, y1, x2, y2] in full-frame
    pixels). Returns the same format: the current detections plus the last box
    of any track still within its hold window (so a briefly-missed shrimp stays
    visible). A track is dropped once TRACK_HOLD_S seconds pass without a
    matching detection (wall-clock, so fast focused passes don't shorten it).

    now (optional): timestamp for this pass, time.time() by default; tests pass
    it explicitly to exercise the hold window.
    """
    if now is None:
        now = time.time()
    tracks = state["tracks"]

    # 0) Increment the miss counter for every track this pass; a matched
    #    detection resets it to 0 below. misses still drives _active_track /
    #    the focused-pass tile selection (only freshly-matched tracks count).
    for t in tracks:
        t[4] += 1

    # 1) Associate each detection to the best track (greedy, one-to-one):
    #    highest IoU >= TRACK_IOU wins; if none, fall back to the nearest
    #    center within TRACK_MAX_JUMP_FRAC of a track side (2026-11-07: a
    #    swimming shrimp can have ~0 IoU with its own track between passes —
    #    without the fallback the track stays held at the old spot while the
    #    detection spawns a second track, showing a stale duplicate box).
    used = set()
    for d in dets:
        c, cls, bx1, by1, bx2, by2 = d
        box = (bx1, by1, bx2, by2)
        best_i, best_iou = None, TRACK_IOU
        for i, t in enumerate(tracks):
            if i in used:
                continue
            iou = _iou(box, t[:4])
            if iou > best_iou:
                best_i, best_iou = i, iou
        if best_i is None:
            best_d = None
            for i, t in enumerate(tracks):
                if i in used or not _track_match(box, t[:4], TRACK_IOU):
                    continue
                dist = _center_dist(box, t[:4])
                if best_d is None or dist < best_d:
                    best_i, best_d = i, dist
        if best_i is not None:
            t = tracks[best_i]
            t[0], t[1], t[2], t[3] = box
            t[4] = 0            # reset miss counter
            t[5] = c
            t[6] = cls          # held boxes keep their own class (snail stays 1)
            t[7] = now          # refresh the hold window
            used.add(best_i)
        else:
            tracks.append([bx1, by1, bx2, by2, 0, c, cls, now])

    # 2) Age out tracks whose hold window has expired (wall-clock seconds,
    #    not pass count: focused passes are much faster than full sweeps).
    tracks[:] = [t for t in tracks if now - t[7] <= TRACK_HOLD_S]

    # 3) Build the output: current detections, plus the last box of any track
    #    currently in its hold window (misses > 0) but not already
    #    represented by a fresh detection this pass.
    out = [list(d) for d in dets]
    for t in tracks:
        if t[4] > 0:
            out.append([t[5], t[6], t[0], t[1], t[2], t[3]])
    return out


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


def annotate_boxes(img, boxes, color, label_prefix="", transparent=False, labels=None, colors=None):
    """Draw a list of [x1, y1, x2, y2] pixel boxes in a given BGR color.

    Used for overlay layers (old/new model predictions, ground truth) on the
    eval viewer. If transparent=True, returns a 4-channel BGRA image with the
    boxes drawn and everything else fully transparent (for stacking over a
    base image). Otherwise draws on a copy of img.

    labels (optional): a per-box label string (parallel to boxes) drawn above
    each box, e.g. the prediction score. When given, it takes precedence over
    the shared label_prefix for that box.

    colors (optional): a per-box BGR color (parallel to boxes). When given it
    overrides `color` for each box, so one call can draw mixed classes in
    different colors (e.g. shrimp red, snail blue).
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
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        col = colors[i] if colors is not None and i < len(colors) else color
        cv2.rectangle(out, (int(x1), int(y1)), (int(x2), int(y2)), col, thickness)
        if mask is not None:
            cv2.rectangle(mask, (int(x1), int(y1)), (int(x2), int(y2)), 255, thickness)
        label = labels[i] if labels is not None and i < len(labels) else label_prefix
        if label:
            cv2.putText(out, label, (int(x1), max(0, int(y1) - 8)),
                        cv2.FONT_HERSHEY_SIMPLEX, font_scale, col, thickness)
            if mask is not None:
                cv2.putText(mask, label, (int(x1), max(0, int(y1) - 8)),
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
    model_name = DEFAULT_MODEL_CONFIG
    set_config(model_name)
    model = YOLO(model_name)
    ds = detect_for(model_name, model, img)
    print(f"detections: {len(ds)}")
    for d in ds:
        print(f"  conf={d[0]:.3f} cls={d[1]} xyxy=({int(d[2])},{int(d[3])})-({int(d[4])},{int(d[5])}) "
              f"size={int(d[4]-d[2])}x{int(d[5]-d[3])}")
    cv2.imwrite(out, annotate(img, ds))
    print("saved", out)
