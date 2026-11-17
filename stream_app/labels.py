"""Dataset labeling page and API (shrimp_dataset + clips + held-out eval)."""

import os
import threading
import time

import cv2
import numpy as np
import shrimp_tiled
from flask import (Blueprint, Response, jsonify, render_template, request,
                   send_file)

from . import camera, state

bp = Blueprint("labels", __name__)


def label_dirs(clip):
    """(raw_dir, labels_dir) for a clip name, or the default in-domain set.

    clip is a bare folder name under shrimp_dataset/clips/. The sentinel
    "eval" selects the held-out eval split so its GT can be refined with the
    same annotator. None/empty -> shrimp_dataset/raw + labels.
    """
    if clip == "eval":
        return state.EVAL_IMAGES_DIR, state.EVAL_LABELS_DIR
    if clip:
        if "/" in clip or "\\" in clip or clip.startswith("."):
            return None, None
        raw = os.path.join(state.CLIPS_ROOT, clip, "images")
        lbl = os.path.join(state.CLIPS_ROOT, clip, "labels")
        if not os.path.isdir(raw):
            return None, None
        return raw, lbl
    return state.LABEL_RAW_DIR, state.LABEL_LABELS_DIR


def label_paths(name, clip=None):
    """(raw_path, label_path) for a frame basename, else (None, None)."""
    if not name or "/" in name or "\\" in name or name.startswith("."):
        return None, None
    raw_dir, lbl_dir = label_dirs(clip)
    if raw_dir is None:
        return None, None
    raw_p = os.path.join(raw_dir, name)
    if not os.path.isfile(raw_p):
        return None, None
    return raw_p, os.path.join(lbl_dir, os.path.splitext(name)[0] + ".txt")


def label_counts(clip=None):
    raw_dir, lbl_dir = label_dirs(clip)
    if raw_dir is None:
        return [], 0, 0
    os.makedirs(lbl_dir, exist_ok=True)
    unlabeled, labeled, skipped = [], 0, 0
    if os.path.isdir(raw_dir):
        frames = sorted(f for f in os.listdir(raw_dir)
                        if f.lower().endswith((".jpg", ".jpeg", ".png")))
        for f in frames:
            lp = os.path.join(lbl_dir, os.path.splitext(f)[0] + ".txt")
            if not os.path.exists(lp):
                unlabeled.append(f)
            elif os.path.getsize(lp) == 0:
                skipped += 1
            else:
                labeled += 1
    return unlabeled, labeled, skipped


def labeled_frames(clip=None, snails=False):
    """Names of frames with a non-empty label file (optionally snail-only)."""
    raw_dir, lbl_dir = label_dirs(clip)
    if raw_dir is None:
        return []
    labeled = []
    if os.path.isdir(raw_dir):
        for f in sorted(x for x in os.listdir(raw_dir)
                        if x.lower().endswith((".jpg", ".jpeg", ".png"))):
            lp = os.path.join(lbl_dir, os.path.splitext(f)[0] + ".txt")
            if not (os.path.exists(lp) and os.path.getsize(lp) > 0):
                continue
            if snails:
                with open(lp) as fh:
                    if not any(line.split() and line.split()[0] == "1"
                               for line in fh):
                        continue
            labeled.append(f)
    return labeled


def list_clips():
    """Sorted clip folder names that have an images/ directory."""
    if not os.path.isdir(state.CLIPS_ROOT):
        return []
    return sorted(d for d in os.listdir(state.CLIPS_ROOT)
                  if os.path.isdir(os.path.join(state.CLIPS_ROOT, d, "images")))


def write_label(label_path, lines):
    """Atomic label-file write (tmp + rename); lines = 'cls cx cy w h' rows."""
    os.makedirs(os.path.dirname(label_path), exist_ok=True)
    tmp = label_path + ".tmp"
    with open(tmp, "w") as f:
        for line in lines:
            f.write(line + "\n")
    os.replace(tmp, label_path)


def read_seeded():
    """Frame filenames whose label was machine-seeded, not yet proofread."""
    try:
        with open(state.SEEDED_MANIFEST) as f:
            return {line.strip() for line in f if line.strip()}
    except OSError:
        return set()


def unmark_seeded(name):
    """Drop a frame from the seeded manifest (called on human save/skip)."""
    names = read_seeded()
    if name in names:
        names.discard(name)
        tmp = state.SEEDED_MANIFEST + ".tmp"
        with open(tmp, "w") as f:
            for n in sorted(names):
                f.write(n + "\n")
        os.replace(tmp, state.SEEDED_MANIFEST)


@bp.route("/label")
def label_page():
    clip = request.args.get("clip", "")
    if clip and ("/" in clip or "\\" in clip or clip.startswith(".")):
        clip = ""
    return render_template("label.html", initial_clip=clip)


# /label/frame serves a downscaled preview (frames are 2560x1440, ~1 MB each —
# shipping the full JPEG to the browser on every frame dominates page load).
# 1920 wide keeps the image sharp when displayed full-screen, at ~1/3 the
# bytes. Raw captures are immutable, so previews are cached in memory and the
# browser may cache them too. ?full=1 still serves the original file.
PREVIEW_MAX_W = 1920
_preview_cache = {}          # raw_path -> preview jpeg bytes
_preview_lock = threading.Lock()


@bp.route("/label/frame/<name>")
def label_frame(name):
    raw_p, _ = label_paths(name, request.args.get("clip"))
    if raw_p is None:
        return "frame not found", 404
    if request.args.get("full") == "1":
        return send_file(raw_p, mimetype="image/jpeg", conditional=True)
    with _preview_lock:
        buf = _preview_cache.get(raw_p)
    if buf is None:
        img = cv2.imread(raw_p)
        if img is None:
            return "unreadable frame", 500
        h, w = img.shape[:2]
        if w > PREVIEW_MAX_W:
            img = cv2.resize(img, (PREVIEW_MAX_W, round(h * PREVIEW_MAX_W / w)),
                             interpolation=cv2.INTER_AREA)
        ok, enc = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 85])
        if not ok:
            return "encode failed", 500
        buf = enc.tobytes()
        with _preview_lock:
            if len(_preview_cache) >= 16:
                _preview_cache.clear()
            _preview_cache[raw_p] = buf
    resp = Response(buf, mimetype="image/jpeg")
    resp.headers["Cache-Control"] = "public, max-age=86400"
    resp.set_etag(f"{os.path.getmtime(raw_p):.0f}-{os.path.getsize(raw_p)}")
    return resp.make_conditional(request)


@bp.route("/api/label/clips")
def label_clips():
    return jsonify({"clips": list_clips()})


@bp.route("/api/label/frames")
def label_frames():
    clip = request.args.get("clip")
    mode = request.args.get("mode", "label")
    snails = request.args.get("snails") == "1"
    # pending=1: only auto-seeded frames still awaiting proofreading. The
    # manifest only covers the default in-domain set, so it is ignored for
    # clips/eval.
    pending = request.args.get("pending") == "1" and not clip
    unlabeled, labeled, skipped = label_counts(clip)
    seeded = read_seeded() if pending else None
    if mode == "review":
        frames = labeled_frames(clip, snails=snails)
        if pending:
            frames = [f for f in frames if f in seeded]
        return jsonify({"frames": frames, "labeled": labeled,
                        "skipped": skipped, "total": len(frames),
                        "pending": len(seeded) if pending else 0})
    return jsonify({"frames": unlabeled, "labeled": labeled,
                    "skipped": skipped,
                    "total": len(unlabeled) + labeled + skipped,
                    "pending": len(seeded) if pending else 0})


@bp.route("/api/label/boxes")
def label_boxes():
    """Existing YOLO boxes for a frame, as full-frame pixel boxes."""
    clip = request.args.get("clip")
    name = request.args.get("name", "")
    raw_p, label_p = label_paths(name, clip)
    if raw_p is None:
        return jsonify({"status": "error", "message": "unknown frame"}), 404
    img = cv2.imread(raw_p)
    if img is None:
        return jsonify({"status": "error", "message": "unreadable frame"}), 500
    H, W = img.shape[:2]
    boxes = []
    if os.path.exists(label_p):
        with open(label_p) as f:
            for line in f:
                parts = line.split()
                if len(parts) < 5:
                    continue
                cls, cx, cy, w, h = (float(v) for v in parts[:5])
                boxes.append({"x1": (cx - w / 2) * W, "y1": (cy - h / 2) * H,
                              "x2": (cx + w / 2) * W, "y2": (cy + h / 2) * H,
                              "cls": int(cls)})
    # w/h = raw frame size; boxes stay in RAW pixels even though /label/frame
    # serves a downscaled preview — the UI converts via these dimensions.
    return jsonify({"boxes": boxes, "w": W, "h": H})


@bp.route("/api/label/annotate", methods=["POST"])
def label_annotate():
    """Run a registered tiled model over one frame and return editable boxes."""
    data = request.get_json(silent=True) or {}
    clip = data.get("clip")
    raw_p, _ = label_paths(data.get("name", ""), clip)
    if raw_p is None:
        return jsonify({"status": "error", "message": "unknown frame"}), 404
    model_name = data.get("model") or state.current_model_name
    if model_name not in shrimp_tiled.MODEL_CONFIGS:
        return jsonify({"status": "error",
                        "message": f"no tiling profile for model '{model_name}'"}), 400
    if not os.path.isfile(state.model_path(model_name)):
        return jsonify({"status": "error",
                        "message": f"model file not found on disk: {model_name}"}), 400
    try:
        conf_shrimp = float(data.get("conf_shrimp"))
    except (TypeError, ValueError):
        conf_shrimp = None
    try:
        conf_snail = float(data.get("conf_snail"))
    except (TypeError, ValueError):
        conf_snail = None
    img = cv2.imread(raw_p)
    if img is None:
        return jsonify({"status": "error", "message": "unreadable frame"}), 500
    try:
        loaded = state.get_eval_model(model_name)
        # Hold model_lock for the whole config swap + pass so the live worker
        # never sees another model's tiling profile, then restore ours.
        with state.model_lock:
            shrimp_tiled.set_config(model_name)
            shrimp_tiled.set_conf_override(conf_shrimp)
            shrimp_tiled.set_snail_conf_override(conf_snail)
            try:
                dets = shrimp_tiled.detect_for(model_name, loaded, img)
            finally:
                shrimp_tiled.set_conf_override(None)
                shrimp_tiled.set_snail_conf_override(None)
                shrimp_tiled.set_config(state.current_model_name)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500
    boxes = []
    for c, cls, x1, y1, x2, y2 in dets:
        if cls not in (0, 1):
            continue
        boxes.append({"x1": float(x1), "y1": float(y1),
                      "x2": float(x2), "y2": float(y2),
                      "cls": int(cls), "conf": float(c)})
    return jsonify({"status": "ok", "boxes": boxes, "model": model_name,
                    "conf_shrimp": conf_shrimp, "conf_snail": conf_snail})


@bp.route("/api/label/save", methods=["POST"])
def label_save():
    """Save boxes for a frame as a YOLO label file (atomic)."""
    data = request.get_json(silent=True) or {}
    clip = data.get("clip")
    raw_p, label_p = label_paths(data.get("name", ""), clip)
    if raw_p is None:
        return jsonify({"status": "error", "message": "unknown frame"}), 400
    boxes = data.get("boxes") or []
    if not boxes:
        return jsonify({"status": "error",
                        "message": "no boxes - use Skip for shrimp-less frames"}), 400
    img = cv2.imread(raw_p)
    if img is None:
        return jsonify({"status": "error", "message": "unreadable frame"}), 500
    H, W = img.shape[:2]
    lines = []
    for b in boxes:
        try:
            x1 = max(0.0, min(float(b["x1"]), float(W)))
            y1 = max(0.0, min(float(b["y1"]), float(H)))
            x2 = max(0.0, min(float(b["x2"]), float(W)))
            y2 = max(0.0, min(float(b["y2"]), float(H)))
            cls = int(b.get("cls", 0))
        except (TypeError, ValueError, KeyError):
            continue
        if cls not in (0, 1):
            cls = 0
        if x2 - x1 < 2 or y2 - y1 < 2:
            continue
        lines.append(f"{cls} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                     f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    if not lines:
        return jsonify({"status": "error",
                        "message": "all boxes degenerate after clamping"}), 400
    write_label(label_p, lines)
    unmark_seeded(data.get("name", ""))
    unlabeled, labeled, skipped = label_counts(clip)
    return jsonify({"status": "ok", "boxes": len(lines), "labeled": labeled,
                    "skipped": skipped, "remaining": len(unlabeled),
                    "next": unlabeled[0] if unlabeled else None})


@bp.route("/api/label/skip", methods=["POST"])
def label_skip():
    """Mark a frame as a negative sample (empty label file)."""
    data = request.get_json(silent=True) or {}
    clip = data.get("clip")
    raw_p, label_p = label_paths(data.get("name", ""), clip)
    if raw_p is None:
        return jsonify({"status": "error", "message": "unknown frame"}), 400
    write_label(label_p, [])
    unmark_seeded(data.get("name", ""))
    unlabeled, labeled, skipped = label_counts(clip)
    return jsonify({"status": "ok", "labeled": labeled, "skipped": skipped,
                    "remaining": len(unlabeled),
                    "next": unlabeled[0] if unlabeled else None})


@bp.route("/api/label/capture", methods=["POST"])
def label_capture():
    """Grab fresh frame(s) into the label queue (wakes the camera if asleep)."""
    data = request.get_json(silent=True) or {}
    try:
        count = max(1, min(10, int(data.get("count", 1))))
    except (TypeError, ValueError):
        count = 1
    was_already_running = camera.is_running()
    if not was_already_running:
        camera.start()
        time.sleep(2)  # let the sensor warm up
    names, skipped_dark = [], 0
    try:
        for i in range(count):
            camera.capture_array()  # flush the stale/dark frame
            time.sleep(0.5)
            arr = camera.capture_array()
            brightness = float(np.mean(arr))
            if brightness < 100.0:
                skipped_dark += 1
                continue
            os.makedirs(state.LABEL_RAW_DIR, exist_ok=True)
            name = time.strftime("capture_%Y-%m-%d_%H-%M-%S.jpg")
            cv2.imwrite(os.path.join(state.LABEL_RAW_DIR, name),
                        cv2.cvtColor(arr, cv2.COLOR_RGB2BGR))
            names.append(name)
            if i < count - 1:
                time.sleep(1.5)  # land in the next second -> unique filename
        if not names:
            return jsonify({"status": "skipped",
                            "message": f"all {count} frames too dark"})
        return jsonify({"status": "ok", "names": names, "name": names[0],
                        "skipped_dark": skipped_dark})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e),
                        "names": names}), 500
    finally:
        if not was_already_running:
            camera.stop()
