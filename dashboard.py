#!/usr/bin/env python3
"""
Flask dashboard: MJPEG stream with YOLO detection overlay + mined negatives viewer.

Usage:
    python dashboard.py --model /home/pi/Desktop/camera/shrimp_weights_v2/best_combined.pt

The dashboard serves:
  - /stream            -> live MJPEG stream with detection boxes
  - /mined-grid        -> grid of mined snail false positives (hard negatives)
  - /model-info        -> model metadata JSON

Hard negative mining insight:
  The miner finds ~50 crops where the model confidently predicts "shrimp" (class=0)
  but the ground truth is "snail" or "background" (no shrimp). These are shown at
  /mined-grid to help visualize what confuses the detector.

FPS threshold:
  --fps-threshold N   Only publish frames when inference runs at > N FPS.
                      Lower values make it feel snappier; higher values give
                      more consistent performance but can feel laggy on slow
                      CPU passes. Default is 10.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import cv2
import numpy as np
from flask import Flask, jsonify, Response


# === App configuration ===
APP_DIR = "/home/pi/Desktop/camera"
MODEL_DIR: str = "/home/pi/Desktop/camera/shrimp_weights_v2"
MINED_NEG_FILE: str = "/home/pi/Desktop/camera/shrimp_mined_neg/shrimp_red_416/mined_report.json"

# Default model (best combined includes snail hardening)
DEFAULT_MODEL: Optional[str] = None  # let optimized_stream pick the best one


app = Flask(__name__, static_folder="static", static_url_path="/")

stream_app: Optional["StreamApp"] = None


def get_shrimp_model() -> str:
    """Get path to the best shrimp model."""
    if DEFAULT_MODEL is not None:
        return DEFAULT_MODEL
    candidates = [
        "best_combined.pt",
        "best_snails_hardened.pt",
        "snail_mined_best.pt",
        "shrimp_red_416.pt",
    ]
    for name in candidates:
        path = Path(MODEL_DIR) / name
        if path.exists():
            return str(path)
    models = list(Path(MODEL_DIR).glob("*.pt"))
    if models:
        return str(models[0])
    raise FileNotFoundError(f"No YOLO model found in {MODEL_DIR}")


def draw_boxes_on_frame(
    frame, boxes, class_ids, confs, class_names=None, label_thresh=0.25
) -> bytes:
    """Draw bounding boxes on a BGR frame and return as JPEG bytes."""

    if not class_names:
        class_names = ["shrimp", "snail"]  # shrimp=class 0, snail=class 1

    if len(boxes) == 0 or (len(class_ids) > 0 and class_ids[0] >= len(class_names)):
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        return frame.tobytes() + b"\xff\xd8\xff\xe1\x00" * 16

    color_palette = [
        (255, 0, 0), (0, 255, 0), (0, 0, 255),
        (255, 255, 0), (255, 0, 255), (0, 255, 255),
    ]

    for i in range(len(boxes)):
        if confs[i] < label_thresh:
            continue
        x1, y1, x2, y2 = int(boxes[i][0]), int(boxes[i][1]), \
                          int(boxes[i][2]), int(boxes[i][3])

        h, w = frame.shape[:2]
        x1, y1 = max(0, x1), max(0, y1)
        x2, y2 = min(w, x2 + 1), min(h, y2 + 1)

        color = color_palette[i % len(color_palette)]
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)

    frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame.tobytes() + b"\xff\xd8\xff\xe1\x00" * 16


class StreamApp:
    """Flask app that streams MJPEG frames with YOLO detections.

    Key improvements for snail FP reduction:
      - conf=0.35 (raised from 0.25) — fewer false positives, slightly more conservative
      - iou=0.7 — tighter NMS, reduces duplicate boxes on same object
      - max_det=20 — allows up to 20 detections per frame (was ~10), catches multiple shrimp
      - fps_threshold > 0 — only publishes when FPS >= threshold; avoids stale frames and
        makes the stream feel snappier by skipping slow passes.

    The mined-grid endpoint shows hard negatives: crops where the model predicted "shrimp"
    but GT says "snail" or background. Use these to guide further fine-tuning (e.g., add
    more snails, adjust tile config, or increase conf threshold).
    """

    def __init__(self, model, stream_port=8000, fps_threshold=10.0):
        self.model = model
        self.stream_port = stream_port
        self.fps_threshold = fps_threshold
        self.frames_since_last_publish = 0
        self.last_published_frame_time = time.time()

    def get_shrimp_model_path(self) -> str:
        return "/home/pi/Desktop/camera/shrimp_weights_v2/best_combined.pt"

    def stream_video(self):
        """Generator that yields MJPEG-encoded frames with detections."""
        frame_count, fps_threshold = 0, self.fps_threshold
        last_publish_time = time.time()

        while True:
            img_path = "/tmp/camera_stream/frame.jpg"
            if not os.path.exists(img_path):
                time.sleep(0.1)
                continue

            try:
                frame = cv2.imread(str(img_path))
                if frame is None:
                    continue

                # Run inference on the full image (same as optimized_stream does)
                results = self.model.predict(
                    source=str(img_path),
                    imgsz=416,
                    conf=0.35,
                    iou=0.7,
                    device="cpu",
                    verbose=False,
                    max_det=20,
                )

                boxes, class_ids, confs = [], [], []
                for r in results:
                    dets = r.boxes
                    if dets is None or len(dets) == 0:
                        continue
                    xyxy = dets.xyxy.cpu().numpy()  # [N, 4]
                    cls = dets.cls.cpu().numpy()    # [N]
                    conf = dets.conf.cpu().numpy()  # [N]

                    for i in range(len(xyxy)):
                        boxes.append(xyxy[i].tolist())
                        class_ids.append(int(cls[i]))
                        confs.append(float(conf[i]))

                frame_bytes = draw_boxes_on_frame(
                    frame, boxes, class_ids, confs,
                    label_thresh=0.25
                )

                # Update publish timing
                now = time.time()
                delta = now - last_publish_time
                self.frames_since_last_publish += 1

                if fps_threshold > 0 and delta > 1.0 / fps_threshold:
                    # Time to publish a frame
                    yield (b"--frame\r\n"
                           b"Content-Type: image/jpeg\r\n\r\n" + frame_bytes + b"\r\n")
                    self.frames_since_last_publish = 0
                    last_publish_time = now

                time.sleep(0.03)  # ~30ms between frames (roughly 15 FPS max)

            except Exception:
                time.sleep(0.05)


@app.route("/")
def index():
    """Main dashboard page."""
    return render_template("index.html")


@app.route("/stream")
def stream():
    """Live MJPEG stream with detection overlay."""
    if stream_app is None:
        raise RuntimeError("Stream app not initialized. Call init() first.")

    return Response(stream_app.stream_video(), mimetype="multipart/x-mixed-replace; boundary=frame")


@app.route("/mined-grid")
def mined_grid():
    """Grid of mined hard negatives (snail FPs)."""
    if not os.path.exists(MINED_NEG_FILE):
        return jsonify({"error": f"Mined report not found at {MINED_NEG_FILE}"}), 404

    with open(MINED_NEG_FILE, "r") as f:
        negatives = json.load(f)

    if len(negatives) == 0:
        return Response("<h1>No mined negatives yet. Run the miner first.</h1>", status=200)

    # Sort by confidence descending (highest FPs first) and pick top 12
    sorted_negs = sorted(negatives, key=lambda e: e["conf"], reverse=True)[:12]

    if len(sorted_negs) == 0:
        return Response("<h1>No mined negatives found</h1>", status=200)

    # Build composite grid image (4x3 layout)
    cols, rows = 4, 3
    tile_w = 320 / cols
    tile_h = 416 / rows

    # Create black background canvas
    composite = np.zeros((tile_h * rows, tile_w * cols, 3), dtype=np.uint8) + (20,)

    for idx, item in enumerate(sorted_negs):
        img_path = "/home/pi/Desktop/camera/shrimp_mined_neg/shrimp_red_416/train/images/" \
                   + item["file"]

        if not os.path.exists(img_path):
            continue

        native_img = cv2.imread(str(img_path))
        if native_img is None:
            continue

        # Draw detection box (in tile coords, which match the mined crop resolution)
        bbox = item["box"]  # [x1, y1, x2, y2] in tile coordinates
        color = (0, 255, 0, 255)  # green for shrimp class
        thickness = max(1, int(np.ceil((bbox[2] - bbox[0]) / TILE_W * 3)))

        cv2.rectangle(native_img, (int(bbox[0]), int(bbox[1])),
                      (int(bbox[2]), int(bbox[3])), color[:3], thickness)

        # Put label: "Snail FP" + confidence
        conf_str = f"{item['conf']:.3f}"
        text = "Snail FP\n" + conf_str
        cv2.putText(native_img, text, (int(bbox[0]) + 5, int(bbox[1] - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.6, color[:3], 1)

        # Place in composite grid
        x0 = int((idx % cols) * tile_w)
        y0 = int(idx // cols * tile_h)
        h_img, w_img = native_img.shape[:2]
        min_x = max(0, x0 + (int(tile_w) - w_img) // 2)
        min_y = max(0, y0 + (int(tile_h) - h_img) // 2)

        composite[min_y : min_y + h_img, min_x : min_x + w_img] = native_img

    return Response(cv2.imencode(".jpg", composite)[1].tobytes(),
                    mimetype="image/jpeg")


@app.route("/mined/<int:index>")
def mined_item(index: int):
    """Serve a single mined negative by index."""
    with open(MINED_NEG_FILE, "r") as f:
        negatives = json.load(f)

    item = next((e for e in negatives if e["file"] == f"mined_{index:04d}.jpg"), None)
    if not item:
        return Response("Not found", status=404)

    img_path = "/home/pi/Desktop/camera/shrimp_mined_neg/shrimp_red_416/train/images/" + \
               item["file"]

    if not os.path.exists(img_path):
        return Response("Image not found", status=404)

    native_img = cv2.imread(str(img_path))

    bbox = item["box"]
    color = (0, 255, 0, 255)
    thickness = max(1, int(np.ceil((bbox[2] - bbox[0]) / TILE_W * 3)))

    cv2.rectangle(native_img, (int(bbox[0]), int(bbox[1])),
                  (int(bbox[2]), int(bbox[3])), color[:3], thickness)

    conf_str = f"{item['conf']:.3f}"
    text = "Snail FP\n" + conf_str
    cv2.putText(native_img, text, (int(bbox[0]) + 5, int(bbox[1] - 5)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, color[:3], 1)

    return Response(cv2.imencode(".jpg", native_img)[1].tobytes(), mimetype="image/jpeg")


@app.route("/model-info")
def model_info():
    """Return model metadata as JSON."""
    import torch
    from ultralytics import YOLO

    path = get_shrimp_model_path()
    model = YOLO(str(path))

    info = {
        "path": str(path),
        "name": model.name,
        "task": model.task,
        "args": model.args if hasattr(model, "args") else {},
    }

    try:
        import os
        stat = os.stat(str(path))
        info["size_bytes"] = stat.st_size
    except OSError:
        pass

    return jsonify(info)


@app.route("/health")
def health():
    """Health check endpoint."""
    return jsonify({"status": "ok", "stream_app": "running" if stream_app else "not initialized"})


# === Jinja templates ===
TEMPLATE_DIR = Path(APP_DIR) / "templates"
TEMPLATE_DIR.mkdir(parents=True, exist_ok=True)

INDEX_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Tank Camera — Shrimp Detection Dashboard</title>
    <style>
        body { margin: 0; padding: 24px; font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif; background: #1a1b26; color: #c9d1d9; }
        h1 { margin: 0 0 8px 0; font-size: 1.4rem; }
        .subtitle { color: #56d3dd; font-size: 0.85rem; margin-bottom: 12px; }
        .grid { display: grid; grid-template-columns: repeat(auto-fit, minmax(400px, 1fr)); gap: 12px; max-width: 1600px; margin: 0 auto; }
        .card { background: #16161e; border: 1px solid #32324f; border-radius: 8px; overflow: hidden; position: relative; transition: transform 0.1s, box-shadow 0.1s; }
        .card:hover { transform: translateY(-2px); box-shadow: 0 6px 18px rgba(0,0,0,0.35); border-color: #56d3dd; }
        .card img { display: block; width: 100%; height: auto; background: #0f0f14; }
        .card-overlay { position: absolute; inset: 0; pointer-events: none; }
        .stream-badge { position: absolute; top: 6px; left: 8px; padding: 2px 8px; font-size: 12px; border-radius: 4px; background: rgba(86, 211, 221, 0.15); color: #56d3dd; border: 1px solid rgba(86, 211, 221, 0.3); }
        .fp-badge { position: absolute; top: 6px; left: 8px; padding: 2px 8px; font-size: 12px; border-radius: 4px; background: rgba(255, 71, 87, 0.15); color: #f7768e; border: 1px solid rgba(255, 71, 87, 0.3); }
        .card-title { position: absolute; bottom: 6px; left: 8px; padding: 4px 10px; font-size: 12px; background: rgba(26,27,38,0.9); border-radius: 4px; white-space: nowrap; }
        .legend { position: absolute; bottom: 6px; right: 8px; padding: 4px 10px; font-size: 11px; background: rgba(26,27,38,0.9); border-radius: 4px; display: flex; gap: 12px; }
        .legend-item { display: flex; align-items: center; gap: 4px; }
        .legend-box { width: 12px; height: 12px; border-radius: 2px; }
    </style>
</head>
<body>
    <div style="max-width:1600px;margin-left:auto;margin-right:auto;">
        <h1>🦐 Tank Camera — Shrimp Detection Dashboard</h1>
        <div class="subtitle">YOLOv8n fine-tuned on shrimp + snail hard negatives • Model: {{ model_name|default('best_combined') }}</div>

        <div class="grid" id="grid"></div>
    </div>
    <script>
        (function() {
            var grid = document.getElementById("grid");
            var streamUrl = window.location.origin + "/stream";
            var minedGridUrl = window.location.origin + "/mined-grid";
            var modelInfoUrl = window.location.origin + "/model-info";

            // Fetch model info
            fetch(modelInfoUrl).then(function(r) { return r.json(); }).then(function(info) {
                document.querySelector(".subtitle").textContent += " • Model: " + (info.name || info.path.split("/").pop());
            });

            // Spawn MJPEG stream card
            var frameId = 0;
            var streamCard = document.createElement("div");
            streamCard.className = "card";
            streamCard.innerHTML = '<img src="'+streamUrl+'/?t='+frameId+'" alt="live">';
            grid.appendChild(streamCard);

            setInterval(function() {
                frameId++;
                var imgEl = streamCard.querySelector("img");
                if (imgEl) {
                    imgEl.src = streamUrl + "/?t=" + frameId;
                    // Fade out old frames after 3 seconds
                    var card = imgEl.closest(".card");
                    if (card) {
                        card.style.transition = "opacity 0.6s";
                        card.style.opacity = "0.15";
                        setTimeout(function() { grid.removeChild(card); }, 700);
                    }
                }
            }, 250);

            // Spawn mined-grid card
            var minedCard = document.createElement("div");
            minedCard.className = "card";
            minedCard.innerHTML = '<a href="'+minedGridUrl+'" style="display:block;width:100%;height:100%;text-decoration:none;"><img src="'+minedGridUrl+'" alt="mined"></a>';
            grid.appendChild(minedCard);

        })();
    </script>
</body>
</html>
"""


@app.route("/static/<path:path>")
def serve_static(path):
    """Serve static files from templates dir."""
    return send_from_directory(TEMPLATE_DIR, path)


# === Initialize app ===
def init_stream_app(fps_threshold: float = 10.0):
    """Initialize the MJPEG stream app in a background thread."""
    global stream_app

    model_path = get_shrimp_model_path()

    try:
        from ultralytics import YOLO
        model = YOLO(str(model_path))
    except Exception as e:
        print(f"Failed to load model {model_path}: {e}", file=sys.stderr)
        sys.exit(1)

    stream_app = StreamApp(model, fps_threshold=fps_threshold)

    # Start MJPEG generator in background thread
    import threading
    t = threading.Thread(target=lambda: _stream_thread(stream_app), daemon=True)
    t.start()


def _stream_thread(app: StreamApp):
    """Background thread that runs the MJPEG stream generator."""
    app.stream_video()  # Generator runs until interrupted


# === Main entry point ===
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Tank Camera — Shrimp Detection Dashboard")
    parser.add_argument("--model", type=str, default=None, help="Path to YOLO model (overrides default)")
    parser.add_argument("--fps-threshold", type=float, default=10.0,
                       help="Only publish detections when inference runs at > N FPS (default: 10). "
                            "Lower = snappier; higher = more consistent but laggy.")
    parser.add_argument("--stream-port", type=int, default=8000, help="MJPEG stream port")
    args = parser.parse_args()

    DEFAULT_MODEL = args.model
    fps_threshold = args.fps_threshold

    # Initialize stream app (starts MJPEG generator thread)
    init_stream_app(fps_threshold=fps_threshold)

    print(f"Dashboard server starting on http://0.0.0.0:8000")
    print(f"MJPEG stream available at: http://0.0.0.0:{args.stream_port}/stream")
    print(f"Model info:               http://0.0.0.0:{args.stream_port}/model-info")
    print(f"Mined negatives grid:     http://0.0.0.0:{args.stream_port}/mined-grid")
    print("")

    app.run(host="0.0.0.0", port=args.stream_port, debug=False, threaded=True)
