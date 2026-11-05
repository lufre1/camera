"""Held-out eval viewer: old/new model predictions vs ground truth."""

import os

import cv2
import shrimp_tiled
from flask import Blueprint, Response, jsonify, render_template, request, send_file

from . import state

bp = Blueprint("evalview", __name__)


def eval_frames():
    """Sorted list of eval image basenames."""
    if not os.path.isdir(state.EVAL_IMAGES_DIR):
        return []
    return sorted(f for f in os.listdir(state.EVAL_IMAGES_DIR)
                  if f.lower().endswith((".jpg", ".jpeg", ".png")))


def eval_gt_boxes(name, W, H):
    """Ground-truth boxes (pixel xyxy) inside the detect region."""
    stem = os.path.splitext(name)[0]
    label_path = os.path.join(state.EVAL_LABELS_DIR, stem + ".txt")
    boxes = []
    if not os.path.isfile(label_path):
        return boxes
    l, t = shrimp_tiled.ROI_TL
    r, b = shrimp_tiled.ROI_BR
    rx0, ry0, rx1, ry1 = l * W, t * H, r * W, b * H
    for line in open(label_path):
        parts = line.split()
        if len(parts) < 5:
            continue
        _, cx, cy, w, h = (float(v) for v in parts[:5])
        px, py = cx * W, cy * H
        if not (rx0 <= px < rx1 and ry0 <= py < ry1):
            continue
        boxes.append(((cx - w / 2) * W, (cy - h / 2) * H,
                      (cx + w / 2) * W, (cy + h / 2) * H))
    return boxes


@bp.route("/eval")
def eval_page():
    return render_template("eval.html")


@bp.route("/api/eval/frames")
def eval_frames_api():
    return jsonify({"frames": eval_frames()})


@bp.route("/api/eval/models")
def eval_models():
    """All .pt models in the repo root, registry models first."""
    names = sorted(f for f in os.listdir(state.REPO)
                   if f.endswith(".pt")
                   and os.path.isfile(os.path.join(state.REPO, f)))
    registered = [n for n in names if n in shrimp_tiled.MODEL_CONFIGS]
    rest = [n for n in names if n not in shrimp_tiled.MODEL_CONFIGS]
    return jsonify({"models": registered + rest})


@bp.route("/eval/frame/<name>")
def eval_frame(name):
    if "/" in name or "\\" in name or name.startswith("."):
        return "bad name", 400
    path = os.path.join(state.EVAL_IMAGES_DIR, name)
    if not os.path.isfile(path):
        return "frame not found", 404
    return send_file(path, mimetype="image/jpeg", conditional=True)


@bp.route("/eval/annotated/<name>/<layer>.png")
def eval_annotated(name, layer):
    """Transparent PNG of one layer: old=red, new=green, gt=blue."""
    if "/" in name or "\\" in name or name.startswith("."):
        return "bad name", 400
    if layer not in ("old", "new", "gt"):
        return "bad layer", 400
    path = os.path.join(state.EVAL_IMAGES_DIR, name)
    if not os.path.isfile(path):
        return "frame not found", 404
    img = cv2.imread(path)
    if img is None:
        return "unreadable frame", 500
    H, W = img.shape[:2]

    if layer == "gt":
        boxes = eval_gt_boxes(name, W, H)
        color = (255, 165, 0)
        prefix = "GT"
    else:
        model_name = request.args.get("model") or (
            state.OLD_MODEL_PATH if layer == "old" else state.NEW_MODEL_PATH)
        if ("/" in model_name or "\\" in model_name
                or model_name.startswith(".") or not model_name.endswith(".pt")
                or not os.path.isfile(state.model_path(model_name))):
            return f"model not found: {model_name}", 404
        loaded = state.get_eval_model(model_name)
        # Hold model_lock across the config swap + pass so the live worker
        # never sees another model's tiling profile, then restore ours.
        with state.model_lock:
            shrimp_tiled.set_config(model_name)
            try:
                dets = shrimp_tiled.detect_tiled(loaded, img)
            finally:
                shrimp_tiled.set_config(state.current_model_name)
        boxes = [(d[2], d[3], d[4], d[5]) for d in dets]
        color = (0, 0, 255) if layer == "old" else (118, 230, 0)
        prefix = "old" if layer == "old" else "new"

    overlay = shrimp_tiled.annotate_boxes(img, boxes, color,
                                          label_prefix=prefix,
                                          transparent=True)
    ok, buf = cv2.imencode(".png", overlay)
    if not ok:
        return "encode failed", 500
    return Response(buf.tobytes(), mimetype="image/png")
