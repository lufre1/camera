"""Held-out eval viewer: two selectable models ("A" vs "B") vs ground truth.

Layers are a/b/gt; each annotated PNG is cached in-process keyed by
(split, frame, layer, model, live conf overrides) so flipping through frames
or revisiting them does not re-run inference. The per-layer box count is
returned in the X-Boxes response header for the status bar.
"""

import os
from threading import Lock

import cv2
import shrimp_tiled
from flask import Blueprint, Response, jsonify, render_template, request, send_file

from . import state

bp = Blueprint("evalview", __name__)

# In-process cache of encoded overlay PNGs: key -> (png_bytes, box_count).
# Capped FIFO; entries are small (sparse transparent PNGs) and the live conf
# overrides are part of the key, so dashboard slider changes never serve stale.
_cache = {}
_cache_lock = Lock()
_CACHE_MAX = 128


def _cache_get(key):
    with _cache_lock:
        return _cache.get(key)


def _cache_put(key, value):
    with _cache_lock:
        if len(_cache) >= _CACHE_MAX:
            _cache.pop(next(iter(_cache)))
        _cache[key] = value


def _split_dirs():
    """(split, images_dir, labels_dir) from ?split= (default split if absent).
    Returns None + an error response when the split name is unknown."""
    split = request.args.get("split") or state.default_eval_split()
    dirs = state.eval_split_dirs(split)
    if dirs is None:
        return None, (f"unknown split: {split}", 400)
    return (split, dirs[0], dirs[1]), None


def eval_frames(images_dir):
    """Sorted list of eval image basenames."""
    if not os.path.isdir(images_dir):
        return []
    return sorted(f for f in os.listdir(images_dir)
                  if f.lower().endswith((".jpg", ".jpeg", ".png")))


def eval_gt_boxes(name, W, H, labels_dir, roi):
    """Ground-truth boxes (pixel xyxy) + class ids inside the detect region
    `roi` = (l, t, r, b) frame fractions (trim∘ROI of the live model, so GT
    boxes the tiler can never see are excluded)."""
    stem = os.path.splitext(name)[0]
    label_path = os.path.join(labels_dir, stem + ".txt")
    boxes, classes = [], []
    if not os.path.isfile(label_path):
        return boxes, classes
    l, t, r, b = roi
    rx0, ry0, rx1, ry1 = l * W, t * H, r * W, b * H
    for line in open(label_path):
        parts = line.split()
        if len(parts) < 5:
            continue
        cls = int(parts[0])
        _, cx, cy, w, h = (float(v) for v in parts[:5])
        px, py = cx * W, cy * H
        if not (rx0 <= px < rx1 and ry0 <= py < ry1):
            continue
        boxes.append(((cx - w / 2) * W, (cy - h / 2) * H,
                      (cx + w / 2) * W, (cy + h / 2) * H))
        classes.append(cls)
    return boxes, classes


def _png_response(png_bytes, count):
    return Response(png_bytes, mimetype="image/png",
                    headers={"X-Boxes": str(count)})


@bp.route("/eval")
def eval_page():
    return render_template("eval.html")


@bp.route("/api/eval/frames")
def eval_frames_api():
    got, err = _split_dirs()
    if err:
        return err
    split, images_dir, _ = got
    return jsonify({"split": split, "splits": state.eval_splits(),
                    "frames": eval_frames(images_dir)})


@bp.route("/eval/frame/<name>")
def eval_frame(name):
    if "/" in name or "\\" in name or name.startswith("."):
        return "bad name", 400
    got, err = _split_dirs()
    if err:
        return err
    _, images_dir, _ = got
    path = os.path.join(images_dir, name)
    if not os.path.isfile(path):
        return "frame not found", 404
    # Static file: send_file's conditional handling gives the browser a 304,
    # so navigating back to a seen frame costs no re-download.
    return send_file(path, mimetype="image/jpeg", conditional=True)


@bp.route("/eval/annotated/<name>/<layer>.png")
def eval_annotated(name, layer):
    """Transparent PNG of one layer: a=red, b=green, gt=orange. Box labels are
    "A0 0.87" / "B1 0.31" (side, class, conf) and "GT0"/"GT1"."""
    if "/" in name or "\\" in name or name.startswith("."):
        return "bad name", 400
    if layer not in ("a", "b", "gt"):
        return "bad layer", 400
    got, err = _split_dirs()
    if err:
        return err
    split, images_dir, labels_dir = got
    path = os.path.join(images_dir, name)
    if not os.path.isfile(path):
        return "frame not found", 404

    if layer == "gt":
        # GT exclusion region follows the live model's trim∘ROI.
        key = (split, name, "gt", state.current_model_name)
        hit = _cache_get(key)
        if hit is not None:
            return _png_response(*hit)
        img = cv2.imread(path)
        if img is None:
            return "unreadable frame", 500
        H, W = img.shape[:2]
        roi = shrimp_tiled.effective_roi_for(state.current_model_name)
        boxes, classes = eval_gt_boxes(name, W, H, labels_dir, roi)
        overlay = shrimp_tiled.annotate_boxes(
            img, boxes, (255, 165, 0),
            labels=[f"GT{c}" for c in classes], transparent=True)
        ok, buf = cv2.imencode(".png", overlay)
        if not ok:
            return "encode failed", 500
        _cache_put(key, (buf.tobytes(), len(boxes)))
        return _png_response(buf.tobytes(), len(boxes))

    model_name = request.args.get("model") or (
        state.EVAL_BASELINE_MODEL if layer == "a" else state.current_model_name)
    if ("/" in model_name or "\\" in model_name
            or model_name.startswith(".") or not model_name.endswith(".pt")
            or not os.path.isfile(state.model_path(model_name))):
        return f"model not found: {model_name}", 404
    # Live conf overrides (dashboard sliders) are part of the cache key.
    conf_key = (shrimp_tiled.active_conf_shrimp(), shrimp_tiled.active_conf_snail())
    key = (split, name, layer, model_name, conf_key)
    hit = _cache_get(key)
    if hit is not None:
        return _png_response(*hit)
    img = cv2.imread(path)
    if img is None:
        return "unreadable frame", 500
    loaded = state.get_eval_model(model_name)
    # Hold model_lock across the config swap + pass so the live worker
    # never sees another model's tiling profile, then restore ours.
    with state.model_lock:
        shrimp_tiled.set_config(model_name)
        try:
            dets = shrimp_tiled.detect_for(model_name, loaded, img)
        finally:
            shrimp_tiled.set_config(state.current_model_name)
    boxes = [(d[2], d[3], d[4], d[5]) for d in dets]
    tag = "A" if layer == "a" else "B"
    labels = [f"{tag}{int(d[1])} {d[0]:.2f}" for d in dets]
    color = (0, 0, 255) if layer == "a" else (118, 230, 0)
    overlay = shrimp_tiled.annotate_boxes(img, boxes, color,
                                          labels=labels, transparent=True)
    ok, buf = cv2.imencode(".png", overlay)
    if not ok:
        return "encode failed", 500
    _cache_put(key, (buf.tobytes(), len(boxes)))
    return _png_response(buf.tobytes(), len(boxes))
