import picamera2
from picamera2 import Picamera2
from picamera2.encoders import MJPEGEncoder
from picamera2.outputs import FileOutput
import io
import inspect
import time
import os
import cv2
import re
import subprocess
import urllib.request
import psutil
from flask import Flask, Response, render_template_string, jsonify, request, send_file, send_from_directory
from flask_restful import Resource, Api
from threading import Condition, Lock
import threading
import socket
import struct
import numpy as np
from ultralytics import YOLO
import gc
import shrimp_tiled  # Phase 1: tiled small-object detection (see shrimp_tiled.py)

# Initialize Flask app
app = Flask(__name__)
api = Api(app)

# --- AI STATE VARIABLES ---
ai_enabled = False
current_model_name = "shrimp_snail_4tile_v2.pt"  # default model (2026-10-26: the
                                          # 4-tile v2 (2x2, 5% trim, 640px) is now the
                                          # live default — best held-out F1 0.880 and
                                          # the fastest tiled model, ~1.1 s/pass)
print(f"Loading initial YOLO model: {current_model_name}...")
model = None  # YOLO(current_model_name)
model_lock = Lock()  
# Initialize the tiling globals to the default model's profile so /api/ai_status
# reports the correct class count / thresholds before the worker's first pass.
shrimp_tiled.set_config(current_model_name)

# --- Phase 1: shrimp tiled-detection state (see shrimp_tiled.py) ---
SHRIMP_MODEL = "shrimp_red_416.pt"
# Any model with a tiling profile in shrimp_tiled.MODEL_CONFIGS is a shrimp
# model: the tiled worker + overlay run for it, and set_config() picks the
# matching tiling layout. Kept as a set so adding a new shrimp model (e.g.
# shrimp_red_416.pt) automatically activates the shrimp pipeline for it.
SHRIMP_MODELS = set(shrimp_tiled.MODEL_CONFIGS.keys())
SHRIMP_TILED_ENABLED = True
SHRIMP_DETECT_INTERVAL = 0.0   # no sleep between passes (continuous inference);
                                # cycle ~= pass time (~1.9 s with 8 tiles on the Pi)
                                # for the snappiest tracking. 2026-09-27: 0.5 -> 0.0
                                # (2026-09-26: 4.0 -> 0.5).
# Focused-pass cadence (2026-10-18): while tracks are active the worker re-infers
# only the tiles around the last-seen shrimp (a few tiles, ~0.6 s) instead of the
# full 16-tile sweep (~2.5 s), so the box tracks the target several times per
# second. A full sweep still runs every FULL_SWEEP_EVERY-th pass to catch shrimp
# that entered since the last sweep (and whenever no track is active).
SHRIMP_FULL_SWEEP_EVERY = 3
_shrimp_dets = []              # latest detections: [[conf, cls, x1, y1, x2, y2], ...]
_shrimp_dets_lock = Lock()
_last_frame = None             # latest encoded frame for the shrimp worker;
                               # cleared to None when the last viewer leaves, so
                               # the worker NEVER infers on a stale frame
_shrimp_last_update = None     # epoch seconds of last tiled inference
shrimp_state = shrimp_tiled.new_state()  # motion gate + static-FP registry
                                # (worker-owned; replaced with a fresh one when
                                # the last viewer disconnects)
shrimp_track = shrimp_tiled.new_track_state()  # temporal tracker (Phase 1.4);
                                # worker-owned, reset with shrimp_state on the
                                # last viewer disconnect
# --- Browser-overlay cache: the /shrimp_overlay.png route re-encodes only when
# the boxes actually change, so a fast browser poll is a cheap cache hit. ---
_shrimp_overlay_cache = {"key": None, "png": None}
_shrimp_overlay_lock = Lock()
# --- Phase 1.2: temporal hold (keep the box briefly through still/eating periods) ---
# A resting/eating shrimp can sit below MOTION_THRESH for a pass or two, so
# update() can return empty even though the shrimp is still in frame. The
# Phase 1.4 tracker (shrimp_tiled.track_update) now owns this hold per-track
# (TRACK_HOLD_PASSES). SHRIMP_HOLD_TTL_S is kept only as a reported config
# value for the /api/shrimp_dets debug endpoint.
SHRIMP_HOLD_TTL_S = 2.5   # (legacy hold window, superseded by the tracker;
                          # reported in /api/shrimp_dets config for reference)
_shrimp_last_detection = None  # epoch seconds of last non-empty detection

# --- Label shrimp dataset (Phase B: in-domain labels for the retrain) ---
# Convention (same as auto_annotate.py): labels/<stem>.txt in YOLO format,
# class 0; a MISSING label file = unlabeled, an EMPTY file = labeled negative.
LABEL_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                          "shrimp_dataset")
LABEL_RAW_DIR = os.path.join(LABEL_ROOT, "raw")
LABEL_LABELS_DIR = os.path.join(LABEL_ROOT, "labels")

# --- Eval-split viewer (old/new model predictions vs ground truth) ---
# Held-out eval set (never enters training). "new" = the latest model (the
# currently deployed one); "old" = the second-most-recent model, so the viewer
# is a before/after comparison of the two most recent fine-tunes. Both are
# loaded from their own paths (NOT the live-stream model) so the labels stay
# correct even though the live stream runs the "new" weights.
_REPO = os.path.dirname(os.path.abspath(__file__))
EVAL_IMAGES_DIR = os.path.join(LABEL_ROOT, "eval", "images")
EVAL_LABELS_DIR = os.path.join(LABEL_ROOT, "eval", "labels")
NEW_MODEL_PATH = "shrimp_red_416.pt"   # latest (deployed) model
OLD_MODEL_PATH = "shrimp_red_n.pt"     # 2nd-most-recent (legacy 6x1@512)
_eval_models = {}          # lazily loaded YOLO models for the eval layers,
                           # keyed by filename (shared by the old/new pickers)
_eval_models_lock = Lock()


def _get_eval_model(name):
    """Lazily load and cache an eval model by filename (thread-safe)."""
    with _eval_models_lock:
        m = _eval_models.get(name)
        if m is None:
            m = YOLO(name)
            _eval_models[name] = m
        return m

# --- In-service frame collection (watching-only: zero extra camera wakes) ---
COLLECT_ENABLED = True
COLLECT_INTERVAL_S = 600       # seconds between saved frames (while a viewer is active)
COLLECT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                           "shrimp_dataset", "raw")
_last_collect_ts = 0.0


def _maybe_collect(img):
    """Save one frame for the in-domain dataset. Called from the worker only
    while a viewer is active; I/O errors are logged and never kill the worker."""
    global _last_collect_ts
    now = time.time()
    if now - _last_collect_ts < COLLECT_INTERVAL_S:
        return
    try:
        # Same near-black gate as /capture and /api/label/capture: a dark tank
        # (lights off / covered lens) yields useless frames that pollute the
        # label queue and get packed as background crops.
        if float(img.mean()) < 100.0:
            return
        os.makedirs(COLLECT_DIR, exist_ok=True)
        name = time.strftime("capture_%Y-%m-%d_%H-%M-%S.jpg")
        if cv2.imwrite(os.path.join(COLLECT_DIR, name), img):
            _last_collect_ts = now
            print(f"[collector] saved {name} (viewer active)", flush=True)
    except Exception as e:
        print(f"[collector] {e}", flush=True)


def _shrimp_worker():
    """Periodically re-runs tiled shrimp detection on the latest frame and caches
    the boxes so the live feed can draw them without blocking on inference.

    Runs ONLY while a viewer is connected (viewer_count > 0): without this gate
    the worker inferred on the stale frame 24/7 and burned ~1 CPU core even
    with nobody watching."""
    global _shrimp_dets, _shrimp_last_update
    sweep_counter = 0   # counts inference passes; forces a full sweep periodically
    while True:
        time.sleep(SHRIMP_DETECT_INTERVAL)
        try:
            with lock:
                viewers = viewer_count
            if not (SHRIMP_TILED_ENABLED and ai_enabled
                    and current_model_name in SHRIMP_MODELS and viewers > 0):
                time.sleep(0.2)
                continue
            fb = _last_frame
            if fb is None:
                continue
            img = cv2.imdecode(np.frombuffer(fb, np.uint8), cv2.IMREAD_COLOR)
            if img is None:
                continue
            with model_lock:
                if model is None:
                    continue
                # Ensure the tiling matches the active model's training layout
                # (per-model config in shrimp_tiled.MODEL_CONFIGS).
                shrimp_tiled.set_config(current_model_name)
                # Publish partial boxes as each tile's results land, so the
                # overlay shows a shrimp as soon as the first tiles that see it
                # finish — instead of waiting for the whole 8-tile pass. The
                # authoritative gated+tracked result below replaces these.
                def _publish_partial(partial):
                    with _shrimp_dets_lock:
                        _shrimp_dets = partial
                        _shrimp_last_update = time.time()
                # Focused pass: while tracks are active, re-infer only the tiles
                # around the last-seen shrimp (several times faster than the full
                # sweep) so the box tracks the target snappier. A full sweep runs
                # every SHRIMP_FULL_SWEEP_EVERY-th pass to catch new shrimp, and
                # whenever no track is active (focus_tile_indices -> None).
                sweep_counter += 1
                active_boxes = [t[:4] for t in shrimp_track["tracks"] if t[4] == 0]
                if sweep_counter % SHRIMP_FULL_SWEEP_EVERY == 0:
                    tile_idx = None
                else:
                    tile_idx = shrimp_tiled.focus_tile_indices(
                        img.shape[1], img.shape[0], active_boxes)
                dets = shrimp_tiled.update(shrimp_state, model, img,
                                           track_state=shrimp_track,
                                           on_tile=_publish_partial,
                                           tile_indices=tile_idx)
                # Phase 1.4: temporal tracking on top of the gated output. The
                # tracker holds a track through a few empty passes (so a resting
                # shrimp that momentarily fails the motion gate stays visible)
                # and drops it once it is genuinely gone — replacing the old
                # crude SHRIMP_HOLD_TTL_S timer.
                dets = shrimp_tiled.track_update(shrimp_track, dets)
            with _shrimp_dets_lock:
                _shrimp_dets = dets
                _shrimp_last_update = time.time()
            # Collection happens after releasing model_lock, outside all locks.
            if COLLECT_ENABLED:
                _maybe_collect(img)
        except Exception as e:
            print(f"[shrimp worker] {e}", flush=True)

# Global variables (defined BEFORE the shrimp worker thread starts: the worker
# reads viewer_count / lock on every pass, so they must be bound at import time
# or the worker dies with NameError and detection never runs).
viewer_count = 0
lock = Lock()

_threading = threading.Thread(target=_shrimp_worker, daemon=True)
_threading.start()

# Shared buffer for streaming
class StreamingOutput(io.BufferedIOBase):
    def __init__(self):
        self.frame = None
        self.condition = Condition()

    def write(self, buf):
        with self.condition:
            self.frame = buf
            self.condition.notify_all()

output = StreamingOutput()

# Stream resolution
STREAM_W, STREAM_H = 2560, 1440

# The other Pi's (raspberrypi3) MJPEG stream, proxied to the dashboard as the
# "Pi 3" preview panel (see the /pi3_feed route).
REMOTE_PI3_STREAM = "http://raspberrypi3:5000/video_feed"

def _build_camera():
    """Create a fresh Picamera2 instance, detect the max sensor mode, and
    configure it for the 2560x1440 MJPEG stream. Used at startup and to fully
    reset a wedged sensor/ISP pipeline (a stuck pipeline is not recoverable by
    restarting the encoder on the same object — the whole instance must be
    rebuilt)."""
    cam = Picamera2()
    modes = cam.sensor_modes
    if not modes:
        raise RuntimeError("No sensor modes found! Check camera connection.")
    max_mode = max(modes, key=lambda mode: mode["size"])
    print(f"Using Max Resolution: {max_mode['size']}", flush=True)
    video_config = cam.create_video_configuration(main={'size': (STREAM_W, STREAM_H)})
    cam.configure(video_config)
    # Set Default Hardware Controls
    cam.set_controls({
        "NoiseReductionMode": 1,  # Fast
        "FrameRate": 15,          # (2026-09-29: 30 -> 15 fps) the shrimp is slow-moving;
                                  # halving the frame rate roughly halves the camera
                                  # encode CPU, freeing a core for the detection worker
                                  # so the box updates snappier. 15 fps is still smooth
                                  # enough for a tank.
        "AfMode": 2               # Continuous Autofocus
    })
    return cam

picam2 = _build_camera()
encoder = MJPEGEncoder()
encoder.output = FileOutput(output)

# Start & Stop Camera Functions
# Keep-alive grace: browsers frequently drop and immediately reconnect the
# /video_feed connection. Tearing down the full 2560x1440 sensor/ISP pipeline
# on every blip causes repeated CPU spikes, so the stop is deferred and can be
# cancelled by a returning viewer.
KEEPALIVE_S = 10
_stop_timer = None

def start_camera():
    """Start the camera stream, retrying on the transient 'Broken pipe' restart
    race. picamera2 can fail to restart right after a stop (the sensor/ISP
    pipeline needs a moment to reset); without retry the camera stays stopped
    and every viewer gets a 200 with no frames. Retry a few times, then do a
    full pipeline re-init if it still won't start."""
    global picam2, _stop_timer
    if _stop_timer is not None:
        _stop_timer.cancel()
        _stop_timer = None
    if picam2.started:
        return
    print("Starting camera stream...", flush=True)
    for attempt in range(1, 4):
        try:
            picam2.start_encoder(encoder)
            picam2.start()
            print("Camera stream started.", flush=True)
            return
        except Exception as e:
            print(f"Camera start attempt {attempt} failed: {e}", flush=True)
            # Tear down whatever partially started so the next attempt is clean.
            try:
                picam2.stop_encoder()
            except Exception:
                pass
            try:
                picam2.stop()
            except Exception:
                pass
            time.sleep(1.0)
    # Persistent failure: first re-init the pipeline (encoder + config) on the
    # existing object.
    print("Camera start failed repeatedly; re-initializing pipeline...", flush=True)
    try:
        picam2.stop_encoder()
    except Exception:
        pass
    try:
        picam2.stop()
    except Exception:
        pass
    try:
        encoder.output = FileOutput(output)
        picam2.start_encoder(encoder)
        picam2.start()
        print("Camera stream started after re-init.", flush=True)
        return
    except Exception as e:
        print(f"Camera re-init failed: {e}", flush=True)

    # Hard reset: the sensor/ISP pipeline is wedged and restarting the encoder
    # on the same object can't recover it. Rebuild the whole Picamera2 instance
    # from scratch (re-opens the sensor, re-runs the libcamera pipeline).
    print("Re-init failed; rebuilding Picamera2 instance...", flush=True)
    try:
        picam2.stop_encoder()
    except Exception:
        pass
    try:
        picam2.stop()
    except Exception:
        pass
    time.sleep(1.0)
    try:
        picam2 = _build_camera()
        encoder.output = FileOutput(output)
        picam2.start_encoder(encoder)
        picam2.start()
        print("Camera stream started after full rebuild.", flush=True)
    except Exception as e:
        print(f"Camera full rebuild failed: {e}", flush=True)
        raise

def stop_camera():
    global picam2, _stop_timer
    _stop_timer = None
    if picam2.started:
        print("Stopping camera stream (no viewers)...", flush=True)
        try:
            picam2.stop_encoder()
        except Exception as e:
            print(f"stop_encoder error: {e}", flush=True)
        try:
            picam2.stop()
        except Exception as e:
            print(f"stop error: {e}", flush=True)

def _schedule_camera_stop():
    """Defer stop_camera() by KEEPALIVE_S so brief browser reconnects are absorbed."""
    global _stop_timer
    if _stop_timer is not None:
        _stop_timer.cancel()
    _stop_timer = threading.Timer(KEEPALIVE_S, stop_camera)
    _stop_timer.daemon = True
    _stop_timer.start()
    print(f"Camera keep-alive: stopping in {KEEPALIVE_S}s unless a viewer returns...",
          flush=True)

# Generate frames for streaming
def _client_gone(sock) -> bool:
    """Detect whether the viewing client disconnected. The werkzeug dev server
    does not reliably close a streaming generator when the client goes away
    (the abandoned iterator can linger until GC, holding a viewer slot and the
    camera alive for minutes). A non-blocking PEEK read sees EOF (b'') or an
    error as soon as the client closes; a present byte or EAGAIN means the
    connection is still alive. PEEK never consumes data."""
    if sock is None:
        return False
    try:
        data = sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
        return data == b""
    except (BlockingIOError, InterruptedError):
        return False          # EAGAIN: connected, nothing pending
    except OSError:
        return True           # reset/closed: treat as gone

def genFrames(sock=None):
    global viewer_count, ai_enabled, model, _last_frame, _shrimp_dets, shrimp_state, shrimp_track

    with lock:
        viewer_count += 1  
        if viewer_count == 1:
            start_camera()  

    # --- Liveness / anti-zombie bookkeeping (NEW) ---
    last_frame_time = time.time()
    MAX_CONN_AGE = 600          # force-close viewers older than this (browsers auto-reconnect)
    IDLE_FRAME_TIMEOUT = 20    # give up if no frames arrive for this long

    def _force_close():
        try:
            print("Force-closing stale viewer connection (max age reached)", flush=True)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
            sock.close()
        except Exception:
            pass

    watchdog = None
    if sock is not None:
        watchdog = threading.Timer(MAX_CONN_AGE, _force_close)
        watchdog.daemon = True
        watchdog.start()

    try:
        timeout = 2
        while True:
            # Detect client disconnect promptly. Without this, a dead viewer
            # keeps its slot (and the camera + detection worker) alive until
            # GC finally closes the abandoned generator (~minutes).
            if _client_gone(sock):
                print("Viewer disconnected (socket EOF) — releasing slot", flush=True)
                break
            with output.condition:
                start_time = time.time()
                output.condition.wait(timeout)
                elapsed_time = time.time() - start_time

                if elapsed_time > timeout:
                    # No frame arrived. If nothing has arrived for a long time, the
                    # camera is dead or stopped: release this slot instead of spinning forever.
                    if time.time() - last_frame_time > IDLE_FRAME_TIMEOUT:
                        break
                    continue

                frame_bytes = output.frame
                last_frame_time = time.time()

            # --- AI INFERENCE LOGIC ---
            if ai_enabled:
                if SHRIMP_TILED_ENABLED and current_model_name in SHRIMP_MODELS:
                    # Shrimp model: feed the worker the latest frame and stream the
                    # RAW hardware-encoded JPEG. Boxes are drawn by the browser as a
                    # transparent PNG overlay (/shrimp_overlay.png), so the stream
                    # never decodes/re-encodes a full frame — it stays smooth and
                    # CPU-light, and the detection worker gets the CPU it needs.
                    _last_frame = frame_bytes
                    final_frame = frame_bytes
                else:
                    nparr = np.frombuffer(frame_bytes, np.uint8)
                    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    if img is not None:
                        with model_lock:
                            results = model(img, imgsz=320, verbose=False)
                        annotated_img = results[0].plot()
                        _, buffer = cv2.imencode('.jpg', annotated_img)
                        final_frame = buffer.tobytes()
                    else:
                        final_frame = frame_bytes
            else:
                final_frame = frame_bytes 

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + final_frame + b'\r\n')

    finally:
        if watchdog is not None:
            watchdog.cancel()
        with lock:
            viewer_count -= 1
            no_viewers = (viewer_count == 0)
        if no_viewers:
            # Last viewer left: stop the worker from inferring on a stale frame
            # and clear cached boxes so a reconnect doesn't draw old boxes.
            # Fresh gate state too: a background model / FP registry from hours
            # ago (possibly a different lighting) would be wrong for the next
            # session, and the registry's pixel coordinates assume the same view.
            _last_frame = None
            with _shrimp_dets_lock:
                _shrimp_dets = []
                _shrimp_last_detection = None
            shrimp_state = shrimp_tiled.new_state()
            shrimp_track = shrimp_tiled.new_track_state()
            _schedule_camera_stop()  

# --- Pi 3 preview: proxy the other Pi's (raspberrypi3) MJPEG stream ---
def gen_pi3_frames(sock=None):
    """Proxy the other Pi's (raspberrypi3) MJPEG stream through to the browser.

    Holding a viewer connection to the remote /video_feed is what keeps its
    camera running, so the remote camera only works while someone is watching
    the Pi 3 preview. Reconnects with backoff if the remote drops; closes the
    remote connection when the local viewer is gone so the remote can sleep."""
    backoff = 1.0
    while True:
        if sock is not None and _client_gone(sock):
            return
        resp = None
        try:
            resp = urllib.request.urlopen(REMOTE_PI3_STREAM, timeout=15)
            backoff = 1.0
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break                      # remote ended the stream
                if sock is not None and _client_gone(sock):
                    return
                yield chunk
        except Exception as e:
            print(f"[pi3 proxy] {e}", flush=True)
        finally:
            if resp is not None:
                try:
                    resp.close()
                except Exception:
                    pass
        time.sleep(backoff)
        backoff = min(backoff * 2, 10.0)


# --- MAIN DASHBOARD HTML ---
HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Pi Camera Dashboard</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background-color: #f4f4f9; }
        .controls { background: white; padding: 15px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px; display: inline-block; vertical-align: top; max-width: 450px;}
        button { padding: 8px 16px; cursor: pointer; border: none; border-radius: 4px; background-color: #007bff; color: white; font-weight: bold; margin-right: 5px;}
        button:hover { background-color: #0056b3; }
        select { padding: 8px; margin-right: 5px; width: 60%;}
        .full-screen-btn { background-color: #28a745; margin-top: 15px; display: block; text-align: center; text-decoration: none; padding: 10px; border-radius: 4px; color: white; font-weight: bold;}
        .full-screen-btn:hover { background-color: #218838; }
        .stat-row { margin-bottom: 12px; }
        .stat-label { font-size: 0.9em; color: #555; margin-right: 8px;}
        .stat-value { font-weight: bold; }
        .stat-sub { font-size: 0.8em; color: #777; display: block; margin-top: 2px;}
        .meter { height: 8px; background: #e2e6ea; border-radius: 4px; overflow: hidden; margin-top: 4px;}
        .meter > div { height: 100%; width: 0%; background: #007bff; transition: width 0.5s ease; }
        .meter-offline > div { background: #dc3545; }
    </style>
</head>
<body>
    <h2>Raspberry Pi 5 Live Camera Stream</h2>
    
    <div style="display: flex; gap: 20px; flex-wrap: wrap;">
        <div class="controls">
            <h3>Object Detection (YOLO)</h3>
            <div style="margin-bottom: 15px;">
                <strong>AI Detection: </strong>
                <button onclick="toggleAI()">Turn ON / OFF</button>
                <span id="ai_status" style="margin-left: 10px; font-weight: bold; color: red;">OFF</span>
            </div>
            
            <div>
                <strong>Select Model: </strong>
                <select id="model_select">
                    <option value="yolo11n.pt">Nano (Fastest, Recommended)</option>
                    <option value="yolo11s.pt">Small (Slower)</option>
                    <option value="yolo11m.pt">Medium (Very Slow)</option>
                    <option value="shrimp_red_n.pt">Shrimp (Red/Dwarf, Fine-tuned)</option>
                    <option value="shrimp_red_416.pt">Shrimp 416px (Fine-tuned, random crops)</option>
                    <option value="shrimp_snail_416.pt">Shrimp+Snail 416px (2-class, snail contrast)</option>
                    <option value="shrimp_snail_4tile.pt">Shrimp+Snail 4-tile 512px (2x2, trimmed, from nano)</option>
                    <option value="shrimp_snail_4tile_v2.pt" selected>Shrimp+Snail 4-tile v2 640px (2x2, 5% trim)</option>
                </select>
                <button onclick="switchModel()">Load Model</button>
                <span id="model_status" style="margin-left: 10px; font-style: italic;"></span>
            </div>
            <div style="margin-top:12px;">
                <strong>Shrimp confidence: </strong>
                <input type="range" id="shrimp_conf_slider" min="0.05" max="0.95" step="0.05" value="0.50" oninput="onConfInput(0)" style="width:45%; vertical-align:middle;">
                <span id="shrimp_conf_value" style="font-weight:bold; margin-left:6px;">0.50</span>
                <button onclick="resetConf(0)" title="Reset to model default" style="padding:4px 10px; margin-left:6px;">&#8634;</button>
            </div>
            <div id="snail_conf_row" style="margin-top:12px; display:none;">
                <strong>Snail confidence: </strong>
                <input type="range" id="snail_conf_slider" min="0.05" max="0.95" step="0.05" value="0.25" oninput="onConfInput(1)" style="width:45%; vertical-align:middle;">
                <span id="snail_conf_value" style="font-weight:bold; margin-left:6px;">0.25</span>
                <button onclick="resetConf(1)" title="Reset to model default" style="padding:4px 10px; margin-left:6px;">&#8634;</button>
            </div>
            <a href="/cam" class="full-screen-btn">📺 Go to Full Livestream (/cam)</a>
            <a href="/label" class="full-screen-btn" style="background-color:#6f42c1;">🦐 Label Shrimp Dataset</a>
            <a href="/eval" class="full-screen-btn" style="background-color:#17a2b8;">🧪 Eval Split (old/new/GT)</a>
            <a href="/compare" class="full-screen-btn" style="background-color:#e83e8c;">🧪 CONF Comparison</a>
            <a href="/api/shrimp_dets" target="_blank" class="full-screen-btn" style="background-color:#6c757d;">🔍 Detection Debug (JSON)</a>
            <button onclick="captureFrame()" style="margin-top:15px; display:block; width:100%;">📸 Capture Frame</button>
            <span id="capture_result" style="font-size:0.8em; color:#555; display:block; margin-top:4px;"></span>
        </div>

        <div class="controls">
            <h3>System Status</h3>
            <div class="stat-row">
                <span class="stat-label">CPU</span><span class="stat-value" id="stat_cpu">–</span>
                <div class="meter"><div id="stat_cpu_bar"></div></div>
            </div>
            <div class="stat-row">
                <span class="stat-label">RAM</span><span class="stat-value" id="stat_ram">–</span>
                <span class="stat-sub" id="stat_ram_detail"></span>
                <div class="meter"><div id="stat_ram_bar"></div></div>
            </div>
            <div class="stat-row">
                <span class="stat-label">WiFi</span><span class="stat-value" id="stat_wifi">–</span>
                <span class="stat-sub" id="stat_wifi_detail"></span>
                <div class="meter" id="stat_wifi_meter"><div id="stat_wifi_bar"></div></div>
            </div>
            <div class="stat-row" id="stat_temp_row">
                <span class="stat-label">Temp</span><span class="stat-value" id="stat_temp">–</span>
            </div>
        </div>

        <div class="controls">
            <h3>Shrimp Detection</h3>
            <div class="stat-row">
                <span class="stat-label">Active</span><span class="stat-value" id="sd_active">–</span>
            </div>
            <div class="stat-row">
                <span class="stat-label">Detections</span><span class="stat-value" id="sd_count">–</span>
            </div>
            <div class="stat-row">
                <span class="stat-label">Last update</span><span class="stat-value" id="sd_last">–</span>
            </div>
            <div class="stat-row">
                <span class="stat-label">Config</span><span class="stat-sub" id="sd_cfg"></span>
            </div>
        </div>
    </div>
    <br>
    <div id="streamStage" style="position: relative; max-width: 800px; border: 3px solid #333; border-radius: 8px; overflow: hidden;">
        <img src="/video_feed" id="streamFrame" style="display: block; width: 100%; height: auto;">
        <img id="shrimpOverlay" src="/shrimp_overlay.png" style="position: absolute; left: 0; top: 0; width: 100%; height: 100%; pointer-events: none;">
    </div>

    <div id="pi3Stage" style="position: relative; max-width: 800px; margin-top: 20px; border: 3px solid #333; border-radius: 8px; overflow: hidden;">
        <div style="position: absolute; top: 10px; left: 12px; z-index: 2; background: rgba(0,0,0,0.6); color: #fff; padding: 4px 12px; border-radius: 6px; font-family: Arial, sans-serif; font-weight: bold;">Pi 3</div>
        <img src="/pi3_feed" style="display: block; width: 100%; height: auto;">
    </div>

    <script>
        // Poll the transparent box overlay (server re-encodes only when boxes
        // change) and stack it over the raw stream. ~250 ms keeps the box snappy
        // (the overlay is a cached small PNG, so this is a cheap GET).
        (function pollOverlay() {
            const ov = document.getElementById('shrimpOverlay');
            if (!ov) return;
            setInterval(() => { ov.src = '/shrimp_overlay.png?t=' + Date.now(); }, 250);
        })();
    </script>

    <script>
        function setAIState(span, on) {
            span.dataset.on = on ? 'true' : 'false';
            span.innerText = on ? 'ON' : 'OFF';
            span.style.color = on ? 'green' : 'red';
        }

        async function syncAIState(span) {
            try {
                const r = await fetch('/api/ai_status');
                const d = await r.json();
                setAIState(span, !!d.ai_enabled);
            } catch (e) {
                // Server unreachable; leave the label as-is
            }
        }

        async function toggleAI() {
            const statusSpan = document.getElementById('ai_status');
            // Optimistic flip: respond immediately, then reconcile with the server
            setAIState(statusSpan, statusSpan.dataset.on !== 'true');
            try {
                const r = await fetch('/api/toggle_ai', { method: 'POST' });
                const d = await r.json();
                setAIState(statusSpan, !!d.ai_enabled);
            } catch (e) {
                // Request failed; reconcile back to the true server state
                await syncAIState(statusSpan);
            }
        }

        function switchModel() {
            const modelName = document.getElementById('model_select').value;
            const statusSpan = document.getElementById('model_status');
            statusSpan.innerText = "Loading " + modelName + "...";
            
            fetch('/api/switch_model', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ model: modelName })
            })
            .then(response => response.json())
            .then(data => {
                if (data.status === "success") {
                    statusSpan.innerText = "Loaded " + data.model;
                    syncConfSliders();
                } else {
                    statusSpan.innerText = "Error: " + (data.message || "unknown");
                }
            });
        }

        function setConfSlider(cls, v) {
            v = Number(v);
            const slider = document.getElementById(cls === 0 ? 'shrimp_conf_slider' : 'snail_conf_slider');
            const label = document.getElementById(cls === 0 ? 'shrimp_conf_value' : 'snail_conf_value');
            if (slider) slider.value = v;
            if (label) label.innerText = v.toFixed(2);
        }
        let _confTimers = {};
        function onConfInput(cls) {
            const slider = document.getElementById(cls === 0 ? 'shrimp_conf_slider' : 'snail_conf_slider');
            const label = document.getElementById(cls === 0 ? 'shrimp_conf_value' : 'snail_conf_value');
            const v = parseFloat(slider.value);
            label.innerText = v.toFixed(2);
            clearTimeout(_confTimers[cls]);
            _confTimers[cls] = setTimeout(() => {
                fetch('/api/det_conf', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ cls: cls, conf: v })
                }).catch(() => {});
            }, 300);
        }
        async function resetConf(cls) {
            try {
                await fetch('/api/det_conf', {
                    method: 'POST',
                    headers: { 'Content-Type': 'application/json' },
                    body: JSON.stringify({ cls: cls, conf: null })
                });
                await syncConfSliders();
            } catch (e) {}
        }
        async function syncConfSliders() {
            try {
                const a = await (await fetch('/api/ai_status')).json();
                const c = a.conf || {};
                if (c.shrimp && c.shrimp.active != null) setConfSlider(0, c.shrimp.active);
                const snailRow = document.getElementById('snail_conf_row');
                const twoClass = (a.classes || 1) >= 2;
                if (snailRow) snailRow.style.display = twoClass ? '' : 'none';
                if (twoClass && c.snail && c.snail.active != null) setConfSlider(1, c.snail.active);
            } catch (e) {}
        }

        function setBar(id, pct) {
            const el = document.getElementById(id);
            if (!el) return;
            el.style.width = Math.max(0, Math.min(100, pct || 0)) + '%';
        }

        async function refreshStats() {
            try {
                const r = await fetch('/api/stats');
                const d = await r.json();

                document.getElementById('stat_cpu').innerText = d.cpu.toFixed(1) + '%';
                setBar('stat_cpu_bar', d.cpu);

                document.getElementById('stat_ram').innerText = d.mem_percent.toFixed(1) + '%';
                document.getElementById('stat_ram_detail').innerText =
                    d.mem_used_mb + ' / ' + d.mem_total_mb + ' MB';
                setBar('stat_ram_bar', d.mem_percent);

                const wifi = d.wifi || {};
                const wifiEl = document.getElementById('stat_wifi');
                const wifiDetail = document.getElementById('stat_wifi_detail');
                const wifiMeter = document.getElementById('stat_wifi_meter');
                if (wifi.connected) {
                    wifiEl.innerText = (wifi.quality_percent != null ? wifi.quality_percent + '%' : 'connected');
                    wifiEl.style.color = 'green';
                    const detail = [];
                    if (wifi.ssid) detail.push(wifi.ssid);
                    if (wifi.signal_dbm != null) detail.push(wifi.signal_dbm + ' dBm');
                    if (wifi.rx_mbps != null || wifi.tx_mbps != null)
                        detail.push((wifi.rx_mbps || 0).toFixed(0) + ' / ' + (wifi.tx_mbps || 0).toFixed(0) + ' Mbps');
                    wifiDetail.innerText = detail.join(' · ');
                    wifiMeter.classList.remove('meter-offline');
                    setBar('stat_wifi_bar', wifi.quality_percent);
                } else {
                    wifiEl.innerText = 'Not connected';
                    wifiEl.style.color = 'red';
                    wifiDetail.innerText = wifi.error ? ('Error: ' + wifi.error) : '';
                    wifiMeter.classList.add('meter-offline');
                    setBar('stat_wifi_bar', 0);
                }

                const tempRow = document.getElementById('stat_temp_row');
                if (d.temp_c != null) {
                    tempRow.style.display = '';
                    document.getElementById('stat_temp').innerText = d.temp_c.toFixed(1) + ' \u00B0C';
                } else {
                    tempRow.style.display = 'none';
                }
            } catch (e) {
                // Server temporarily unreachable; next tick retries
                console.error('stats refresh failed:', e);
            }
        }

        async function captureFrame() {
            const el = document.getElementById('capture_result');
            el.innerText = 'Capturing...';
            try {
                const r = await fetch('/capture');
                const d = await r.json();
                if (d.status === 'success') {
                    el.innerText = 'Saved ' + d.filename + ' (brightness ' + d.brightness + ')';
                } else if (d.status === 'skipped') {
                    el.innerText = 'Skipped: ' + d.message;
                } else {
                    el.innerText = 'Error: ' + d.message;
                }
            } catch (e) {
                el.innerText = 'Capture failed';
            }
        }

        async function refreshShrimp() {
            try {
                const r = await fetch('/api/shrimp_dets');
                const d = await r.json();
                document.getElementById('sd_active').innerText = d.active ? 'ON' : 'OFF';
                document.getElementById('sd_count').innerText = d.count;
                document.getElementById('sd_last').innerText =
                    d.last_update ? new Date(d.last_update * 1000).toLocaleTimeString() : '–';
                const cfg = d.config || {};
                const snailPart = (cfg.classes >= 2)
                    ? ' / snail ' + cfg.conf_snail_active : '';
                document.getElementById('sd_cfg').innerText =
                    'shrimp ' + (cfg.conf_shrimp_active != null ? cfg.conf_shrimp_active : cfg.conf) +
                    snailPart + ' / imgsz ' + cfg.imgsz +
                    ' / tiles ' + cfg.tiles.join('x');
            } catch (e) {
                // Server temporarily unreachable; next tick retries
            }
        }

        document.addEventListener('DOMContentLoaded', function() {
            refreshStats();
            setInterval(refreshStats, 3000);
            syncAIState(document.getElementById('ai_status'));
            refreshShrimp();
            setInterval(refreshShrimp, 3000);
            syncConfSliders();
        });
    </script>
</body>
</html>
"""

# --- FULL SCREEN CAM OVERLAY HTML ---
CAM_HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Live Cam</title>
    <style>
        body { margin: 0; background-color: #111; display: flex; justify-content: center; align-items: center; height: 100vh; overflow: hidden; }
        .stream-container { position: relative; display: inline-block; }
        img { max-width: 100vw; max-height: 100vh; display: block; }
        .breadcrumbs { 
            position: absolute; 
            top: 15px; 
            left: 15px; 
            background: rgba(0, 0, 0, 0.6); 
            padding: 10px 15px; 
            border-radius: 6px; 
            font-family: Arial, sans-serif; 
            backdrop-filter: blur(4px);
            z-index: 999;
        }
        .breadcrumbs a { color: #4da6ff; text-decoration: none; font-weight: bold; }
        .breadcrumbs a:hover { color: #99ccff; text-decoration: underline; }
        .breadcrumbs span { color: #ccc; margin-left: 5px; }
    </style>
</head>
<body>
    <div class="stream-container">
        <div class="breadcrumbs">
            <a href="/">🏠 Dashboard</a> <span>/ Live Cam</span>
        </div>
        <img src="/video_feed" alt="Live Stream">
        <img id="shrimpOverlay" src="/shrimp_overlay.png" style="position: absolute; left: 0; top: 0; width: 100%; height: 100%; pointer-events: none;">
    </div>
    <script>
        (function pollOverlay() {
            const ov = document.getElementById('shrimpOverlay');
            if (!ov) return;
            setInterval(() => { ov.src = '/shrimp_overlay.png?t=' + Date.now(); }, 250);
        })();
    </script>
</body>
</html>
"""

# --- LABEL SHRIMP PAGE (Phase B dataset labeling) ---
LABEL_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Label Shrimp</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background: #1e1e24; color: #eee; }
        h2 { margin: 0 0 12px; }
        h2 a { font-size: 14px; color: #4da6ff; text-decoration: none; }
        .bar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin-bottom: 10px; }
        button { padding: 8px 14px; cursor: pointer; border: none; border-radius: 6px; font-weight: bold; font-size: 14px; }
        button:hover { filter: brightness(1.15); }
        button:disabled { opacity: .5; cursor: wait; }
        .primary { background: #28a745; color: white; }
        .warn { background: #6c757d; color: white; }
        .danger { background: #dc3545; color: white; }
        .size { background: #343a46; color: #fff; }
        .nav { background: #343a46; color: #fff; }
        .preset.active { outline: 3px solid #ffc107; }
        #stage { position: relative; display: inline-block; max-width: 100%; }
        #frame { display: block; width: 100%; height: auto; border: 2px solid #444; border-radius: 6px; }
        #overlay { position: absolute; left: 0; top: 0; width: 100%; height: 100%; cursor: crosshair; touch-action: none; }
        #progress { height: 10px; background: #343a46; border-radius: 5px; overflow: hidden; width: 320px; }
        #progress > div { height: 100%; background: #28a745; width: 0%; transition: width .3s; }
        #status { font-size: 14px; color: #9aa; }
        kbd { background: #343a46; padding: 1px 6px; border-radius: 4px; font-size: 12px; }
        #hint { font-size: 13px; color: #889; }
        code { background: #2a2a33; padding: 1px 5px; border-radius: 4px; }
    </style>
</head>
<body>
    <h2>🦐 Label Shrimp <a href="/">← Dashboard</a></h2>
    <div class="bar">
        <div id="progress"><div id="progressBar"></div></div>
        <span id="status">loading…</span>
    </div>
    <div class="bar">
        <label for="clipSel" style="font-size:13px;color:#9aa">Label set:</label>
        <select id="clipSel" style="padding:6px;border-radius:6px;background:#343a46;color:#eee;border:none">
            <option value="">Default (in-domain raw)</option>
        </select>
        <button class="size" id="btnReload">↻ Reload</button>
        <button class="size" id="btnMode" style="background:#6f42c1;color:#fff;">Review labeled</button>
        <label style="font-size:13px;color:#9aa;margin-left:8px"><input type="checkbox" id="chkSnails"> 🐌 with snails</label>
    </div>
    <div class="bar">
        <label for="annModel" style="font-size:13px;color:#9aa">Annotate model:</label>
        <select id="annModel" style="padding:6px;border-radius:6px;background:#343a46;color:#eee;border:none"></select>
        <label for="annConfShrimp" style="font-size:13px;color:#9aa">Shrimp conf:</label>
        <input id="annConfShrimp" type="number" min="0" max="1" step="0.05" style="width:64px;padding:6px;border-radius:6px;background:#343a46;color:#eee;border:none">
        <label for="annConfSnail" style="font-size:13px;color:#9aa">Snail conf:</label>
        <input id="annConfSnail" type="number" min="0" max="1" step="0.05" style="width:64px;padding:6px;border-radius:6px;background:#343a46;color:#eee;border:none">
        <button class="primary" id="btnAnnotate">🧠 Annotate</button>
    </div>
    <div class="bar">
        <button class="nav" id="btnPrev">← Prev</button>
        <button class="nav" id="btnNext">Next →</button>
        <button class="primary" id="btnSave">💾 Save (Enter)</button>
        <button class="warn" id="btnSkip">⏭ Skip — no shrimp (S)</button>
        <button class="warn" id="btnUndo">↩ Undo (U)</button>
        <button class="danger" id="btnClear">Clear (C)</button>
        <button id="btnClass" style="background:#ff3b30;color:#fff;">🦐 Shrimp (0)</button>
        <button id="btnCapture">📷 Capture new frame</button>
        <button id="btnCapture5">📷 Capture 5 (burst)</button>
        <span style="margin-left:12px">Box size:</span>
        <button class="size preset" data-w="120" data-h="70">S 120×70</button>
        <button class="size preset active" data-w="200" data-h="110">M 200×110</button>
        <button class="size preset" data-w="320" data-h="160">L 320×160</button>
        <button class="size" id="btnGrow">+10</button>
        <button class="size" id="btnShrink">−10</button>
        <span id="sizeLabel" style="font-size:13px;color:#9aa"></span>
    </div>
    <div id="stage">
        <img id="frame" alt="" crossorigin="anonymous">
        <canvas id="overlay"></canvas>
    </div>
    <p id="hint">
        Click the shrimp to drop a box of the chosen size (point mode) · click-drag to draw an exact
        rectangle · click a box's × to delete just that one · <kbd>U</kbd> undo · <kbd>C</kbd> clear ·
        <kbd>T</kbd> toggle class (shrimp/snail) · <kbd>S</kbd> skip (no shrimp) · <kbd>Enter</kbd> save ·
        <kbd>←</kbd>/<kbd>→</kbd> prev/next · "Review labeled" to correct already-labeled frames ·
        "Annotate" runs the selected model over the current frame to pre-fill boxes
    </p>
    <div id="done" style="display:none">
        <h3>Queue empty 🎉</h3>
        <p id="doneStats"></p>
        <p>Next step on the Pi: <code>python3 pack_dataset.py</code> (adds <code>--carve-eval</code>
        before the first train to hold out 10%), then <code>--push</code> to Kaggle and run the
        fine-tune (see handoff notes in the repo).</p>
    </div>
<script>
let queue = [];      // current list: unlabeled (label mode) or labeled (review mode)
let idx = 0;         // current position within queue
let mode = 'label';  // 'label' (unlabeled queue) or 'review' (labeled frames)
let current = null;  // frame name being labeled
let boxes = [];      // [{x1,y1,x2,y2,cls}] in FULL-frame pixels
let curCls = 0;      // active class for new boxes: 0=shrimp, 1=snail
let sizeW = 200, sizeH = 110;   // point-mode box size (full-frame px)
let clip = '{{ initial_clip }}';       // active clip name ('' = default in-domain set)
const DRAG_THRESH = 8;          // display px before a press becomes a drag

const img = document.getElementById('frame');
const cv = document.getElementById('overlay');
const ctx = cv.getContext('2d');

const scaleX = () => img.naturalWidth / cv.clientWidth;
const scaleY = () => img.naturalHeight / cv.clientHeight;

function syncCanvas() {
    if (!img.naturalWidth) return;
    cv.width = img.clientWidth;
    cv.height = img.clientHeight;
    draw();
}
function draw() {
    ctx.clearRect(0, 0, cv.width, cv.height);
    const sx = 1 / scaleX(), sy = 1 / scaleY();
    boxes.forEach((b, i) => {
        const x = b.x1 * sx, y = b.y1 * sy, w = (b.x2 - b.x1) * sx, h = (b.y2 - b.y1) * sy;
        const col = (b.cls === 1) ? '#4da6ff' : '#ff3b30';
        ctx.strokeStyle = col;
        ctx.lineWidth = 3;
        ctx.strokeRect(x, y, w, h);
        ctx.fillStyle = col;
        ctx.font = 'bold 16px Arial';
        ctx.fillText(String(i + 1), x + 4, Math.max(16, y - 6));
        ctx.fillStyle = '#fff';
        ctx.font = 'bold 15px Arial';
        ctx.fillText('×', x + w - 17, y + 17);   // delete marker
    });
    if (rubber) {
        ctx.strokeStyle = '#00e676';
        ctx.lineWidth = 2;
        ctx.setLineDash([6, 4]);
        ctx.strokeRect(rubber.x, rubber.y, rubber.w, rubber.h);
        ctx.setLineDash([]);
    }
}
let rubber = null, downPt = null;

cv.addEventListener('pointerdown', (e) => {
    downPt = [e.clientX, e.clientY];
    rubber = null;
    cv.setPointerCapture(e.pointerId);
});
cv.addEventListener('pointermove', (e) => {
    if (!downPt) return;
    const r = cv.getBoundingClientRect();
    const dx = e.clientX - downPt[0], dy = e.clientY - downPt[1];
    if (Math.hypot(dx, dy) > DRAG_THRESH) {
        rubber = { x: Math.min(downPt[0] - r.left, e.clientX - r.left),
                   y: Math.min(downPt[1] - r.top, e.clientY - r.top),
                   w: Math.abs(dx), h: Math.abs(dy) };
        draw();
    }
});
cv.addEventListener('pointerup', (e) => {
    if (!downPt) return;
    const r = cv.getBoundingClientRect();
    if (rubber) {
        // Box mode: exact dragged rectangle, display px -> full-frame px
        addBox(rubber.x * scaleX(), rubber.y * scaleY(),
               (rubber.x + rubber.w) * scaleX(), (rubber.y + rubber.h) * scaleY());
    } else {
        // × hit-test: click inside a box's delete marker removes just that box
        const sx = 1 / scaleX(), sy = 1 / scaleY();
        for (let i = boxes.length - 1; i >= 0; i--) {
            const b = boxes[i];
            const mx = b.x2 * sx - 11, my = b.y1 * sy + 9;
            if (Math.abs(e.clientX - r.left - mx) < 10 && Math.abs(e.clientY - r.top - my) < 10) {
                boxes.splice(i, 1);
                downPt = null; rubber = null; draw();
                return;
            }
        }
        // Point mode: centered preset box at the click (display -> full-frame)
        const fx = (e.clientX - r.left) * scaleX();
        const fy = (e.clientY - r.top) * scaleY();
        addBox(fx - sizeW / 2, fy - sizeH / 2, fx + sizeW / 2, fy + sizeH / 2);
    }
    downPt = null; rubber = null; draw();
});
function addBox(x1, y1, x2, y2) {
    const W = img.naturalWidth, H = img.naturalHeight;
    boxes.push({ x1: Math.max(0, Math.min(x1, W)), y1: Math.max(0, Math.min(y1, H)),
                 x2: Math.max(0, Math.min(x2, W)), y2: Math.max(0, Math.min(y2, H)),
                 cls: curCls });
    draw();
}

async function loadQueue() {
    const snails = (mode === 'review' && document.getElementById('chkSnails').checked) ? '1' : '0';
    let q = clip ? '?clip=' + encodeURIComponent(clip) : '';
    q += (q ? '&' : '?') + 'mode=' + mode + '&snails=' + snails;
    const d = await (await fetch('/api/label/frames' + q)).json();
    queue = d.frames;
    idx = 0;
    updateStatus(d);
    if (queue.length) loadFrameAt(0);
    else showDone(d);
}
function updateStatus(d) {
    const el = document.getElementById('status');
    const pos = queue.length ? (' — ' + (idx + 1) + ' / ' + queue.length) : '';
    if (current) el.innerText = current + pos + '  —  ' +
        d.labeled + ' labeled · ' + d.skipped + ' skipped · ' + queue.length + ' remaining';
    else el.innerText = 'loading…';
    const total = d.total || 1;
    document.getElementById('progressBar').style.width =
        (100 * (d.labeled + d.skipped) / total) + '%';
    document.getElementById('sizeLabel').innerText = sizeW + '×' + sizeH + 'px';
}
function showDone(d) {
    document.getElementById('stage').style.display = 'none';
    document.getElementById('done').style.display = 'block';
    if (mode === 'review') {
        document.getElementById('doneStats').innerText =
            'No labeled frames to review in this set.';
    } else {
        document.getElementById('doneStats').innerText =
            'Dataset complete: ' + d.labeled + ' frames with shrimp, ' + d.skipped + ' negatives.';
    }
}
function loadFrameAt(i) {
    if (!queue.length) return;
    idx = Math.max(0, Math.min(i, queue.length - 1));
    loadFrame(queue[idx]);
}
function loadFrame(name) {
    current = name;
    boxes = [];
    const q = clip ? '&clip=' + encodeURIComponent(clip) : '';
    img.src = '/label/frame/' + encodeURIComponent(name) + '?t=' + Date.now() + q;
    document.getElementById('status').innerText = 'loading… ' + name;
    if (mode === 'review') loadBoxes(name);
}
async function loadBoxes(name) {
    const q = clip ? '&clip=' + encodeURIComponent(clip) : '';
    try {
        const d = await (await fetch('/api/label/boxes?name=' +
            encodeURIComponent(name) + q)).json();
        boxes = d.boxes || [];
        draw();
    } catch (e) { boxes = []; }
}
function prev() { if (queue.length) loadFrameAt(idx - 1); }
function next() { if (queue.length) loadFrameAt(idx + 1); }
img.onload = () => { syncCanvas(); updateStatus({ labeled: 0, skipped: 0, total: 1 }); };
window.addEventListener('resize', syncCanvas);

async function save() {
    if (!current) return;
    if (!boxes.length) { alert('No boxes on this frame — add one, or use Skip.'); return; }
    const d = await (await fetch('/api/label/save', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: current, boxes, clip })
    })).json();
    if (d.status !== 'ok') { alert(d.message); return; }
    if (idx + 1 < queue.length) loadFrameAt(idx + 1);
    else loadQueue();
}
async function skip() {
    if (!current) return;
    const d = await (await fetch('/api/label/skip', {
        method: 'POST', headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify({ name: current, clip })
    })).json();
    if (d.status !== 'ok') { alert(d.message); return; }
    if (idx + 1 < queue.length) loadFrameAt(idx + 1);
    else loadQueue();
}
async function capture(count) {
    const btns = [document.getElementById('btnCapture'),
                  document.getElementById('btnCapture5')];
    btns.forEach(b => b.disabled = true);   // a 5-shot burst takes ~12 s
    try {
        const d = await (await fetch('/api/label/capture', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ count: count || 1 })
        })).json();
        const names = d.names || (d.status === 'ok' ? [d.name] : []);
        if (d.skipped_dark) alert(d.skipped_dark + ' frame(s) too dark, not saved.');
        if (d.status === 'skipped') { alert(d.message); return; }
        if (names.length) {
            mode = 'label';
            document.getElementById('btnMode').innerText = 'Review labeled';
            const q = clip ? '?clip=' + encodeURIComponent(clip) : '';
            const d2 = await (await fetch('/api/label/frames' + q + (q ? '&' : '?') + 'mode=label')).json();
            queue = d2.frames;
            idx = 0;
            document.getElementById('done').style.display = 'none';
            document.getElementById('stage').style.display = 'inline-block';
            updateStatus(d2);
            const first = names.find(n => queue.includes(n));
            if (first) loadFrameAt(queue.indexOf(first));  // label the fresh frame(s) now
            else loadQueue();
        } else if (d.status !== 'ok') {
            alert(d.message || 'capture failed');
        }
    } finally {
        btns.forEach(b => b.disabled = false);
    }
}
document.getElementById('btnSave').onclick = save;
document.getElementById('btnSkip').onclick = skip;
document.getElementById('btnUndo').onclick = () => { boxes.pop(); draw(); };
document.getElementById('btnClear').onclick = () => { boxes = []; draw(); };
document.getElementById('btnClass').onclick = () => {
    curCls = (curCls === 1) ? 0 : 1;
    const b = document.getElementById('btnClass');
    b.style.background = (curCls === 1) ? '#4da6ff' : '#ff3b30';
    b.innerText = (curCls === 1) ? '🐌 Snail (1)' : '🦐 Shrimp (0)';
};
document.getElementById('btnCapture').onclick = () => capture(1);
document.getElementById('btnCapture5').onclick = () => capture(5);
document.getElementById('btnPrev').onclick = prev;
document.getElementById('btnNext').onclick = next;
document.getElementById('btnMode').onclick = () => {
    mode = (mode === 'label') ? 'review' : 'label';
    document.getElementById('btnMode').innerText =
        (mode === 'review') ? 'Label unlabeled' : 'Review labeled';
    document.getElementById('done').style.display = 'none';
    document.getElementById('stage').style.display = 'inline-block';
    loadQueue();
};
document.getElementById('chkSnails').onchange = () => {
    if (mode === 'review') loadQueue();
};
document.getElementById('btnGrow').onclick = () => { sizeW += 10; sizeH = Math.round(sizeW * 0.55); updateSize(); };
document.getElementById('btnShrink').onclick = () => { sizeW = Math.max(40, sizeW - 10); sizeH = Math.round(sizeW * 0.55); updateSize(); };
function updateSize() {
    document.querySelectorAll('.preset').forEach(b => b.classList.remove('active'));
    document.getElementById('sizeLabel').innerText = sizeW + '×' + sizeH + 'px';
}
document.querySelectorAll('.preset').forEach(b => {
    b.onclick = () => {
        sizeW = +b.dataset.w; sizeH = +b.dataset.h;
        document.querySelectorAll('.preset').forEach(x => x.classList.remove('active'));
        b.classList.add('active');
        updateSize();
    };
});
document.addEventListener('keydown', (e) => {
    if (e.key === 'u' || e.key === 'U') { boxes.pop(); draw(); }
    else if (e.key === 'c' || e.key === 'C') { boxes = []; draw(); }
    else if (e.key === 't' || e.key === 'T') { document.getElementById('btnClass').click(); }
    else if (e.key === 's' || e.key === 'S') { skip(); }
    else if (e.key === 'ArrowLeft') { prev(); }
    else if (e.key === 'ArrowRight') { next(); }
    else if (e.key === 'Enter') { save(); }
});

// Clip selector: populate from /api/label/clips; switching reloads the queue.
const clipSel = document.getElementById('clipSel');
async function loadClips() {
    const d = await (await fetch('/api/label/clips')).json();
    const cur = clipSel.value || clip;   // honor the ?clip= pre-selection on first load
    clipSel.innerHTML = '<option value="">Default (in-domain raw)</option>' +
        '<option value="eval">Eval split (held-out)</option>' +
        (d.clips || []).map(c => '<option value="' + c + '">' + c + '</option>').join('');
    clipSel.value = cur;
    if (cur && cur !== clip) { clip = cur; }   // keep in sync if a clip was pre-selected
}
clipSel.onchange = () => {
    clip = clipSel.value;
    document.getElementById('done').style.display = 'none';
    document.getElementById('stage').style.display = 'inline-block';
    loadQueue();
};
document.getElementById('btnReload').onclick = () => { loadClips(); loadQueue(); };
loadClips();
loadQueue();

// Annotate: run a selected model over the current frame and pre-fill the boxes.
const ANN_MODELS = ['shrimp_red_416.pt', 'shrimp_snail_416.pt',
                    'shrimp_snail_4tile.pt', 'shrimp_snail_4tile_v2.pt'];
const annModel = document.getElementById('annModel');
annModel.innerHTML = ANN_MODELS.map(m =>
    '<option value="' + m + '">' + m + '</option>').join('');
annModel.value = 'shrimp_snail_4tile_v2.pt';
document.getElementById('annConfShrimp').value = 0.5;
document.getElementById('annConfSnail').value = 0.25;
document.getElementById('btnAnnotate').onclick = async () => {
    if (!current) return;
    const btn = document.getElementById('btnAnnotate');
    btn.disabled = true;
    try {
        const d = await (await fetch('/api/label/annotate', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({
                name: current, clip,
                model: annModel.value,
                conf_shrimp: parseFloat(document.getElementById('annConfShrimp').value),
                conf_snail: parseFloat(document.getElementById('annConfSnail').value)
            })
        })).json();
        if (d.status !== 'ok') { alert(d.message); return; }
        boxes = d.boxes || [];
        draw();
        document.getElementById('status').innerText =
            current + ' — ' + boxes.length + ' box(es) from ' + d.model;
    } catch (e) {
        alert('annotate failed: ' + e);
    } finally {
        btn.disabled = false;
    }
};
</script>
</body>
</html>
"""

# --- FLASK ROUTES ---
@app.route('/')
def index():
    return render_template_string(HTML_PAGE)

@app.route('/cam')
def cam_page():
    return render_template_string(CAM_HTML_PAGE)

# --- LABEL SHRIMP DATASET (Phase B) ---

# Clip labeling: the dashboard can label either the default in-domain set
# (shrimp_dataset/raw + labels) or a recorded clip (shrimp_dataset/clips/<name>/
# images + labels, from capture_clip.py) for temporal eval. A clip name is
# passed as ?clip=<name> to the label endpoints; None/empty = the default set.
CLIPS_ROOT = os.path.join(LABEL_ROOT, "clips")


def _label_dirs(clip):
    """Return (raw_dir, labels_dir) for a clip name, or the default set.

    clip is a bare clip folder name under shrimp_dataset/clips/ (basename-only,
    traversal-safe). None/empty -> the default in-domain raw/labels dirs.
    The sentinel "eval" -> the held-out eval split (shrimp_dataset/eval/), so
    its ground truth can be refined with the same annotator.
    """
    if clip == "eval":
        return EVAL_IMAGES_DIR, EVAL_LABELS_DIR
    if clip:
        if "/" in clip or "\\" in clip or clip.startswith("."):
            return None, None
        raw = os.path.join(CLIPS_ROOT, clip, "images")
        lbl = os.path.join(CLIPS_ROOT, clip, "labels")
        if not os.path.isdir(raw):
            return None, None
        return raw, lbl
    return LABEL_RAW_DIR, LABEL_LABELS_DIR


def _label_paths(name, clip=None):
    """Return (raw_path, label_path) for a raw-frame basename, else (None, None).
    Basename-only check keeps this safe against path traversal."""
    if not name or "/" in name or "\\" in name or name.startswith("."):
        return None, None
    raw_dir, lbl_dir = _label_dirs(clip)
    if raw_dir is None:
        return None, None
    raw_p = os.path.join(raw_dir, name)
    if not os.path.isfile(raw_p):
        return None, None
    return raw_p, os.path.join(lbl_dir, os.path.splitext(name)[0] + ".txt")


def _label_counts(clip=None):
    raw_dir, lbl_dir = _label_dirs(clip)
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


def _labeled_frames(clip=None, snails=False):
    """Names of frames that have a non-empty label file (shrimp boxes), else [].
    Mirrors _label_counts but collects the labeled names for review.
    If snails=True, only frames whose label file has a class-1 (snail) row."""
    raw_dir, lbl_dir = _label_dirs(clip)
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
                has_snail = False
                with open(lp) as fh:
                    for line in fh:
                        if line.split() and line.split()[0] == "1":
                            has_snail = True
                            break
                if not has_snail:
                    continue
            labeled.append(f)
    return labeled


def _list_clips():
    """Sorted clip folder names under shrimp_dataset/clips/ that have images/."""
    if not os.path.isdir(CLIPS_ROOT):
        return []
    return sorted(d for d in os.listdir(CLIPS_ROOT)
                  if os.path.isdir(os.path.join(CLIPS_ROOT, d, "images")))


def _write_label(label_path, lines):
    """Atomic label-file write (tmp + rename); lines = YOLO '0 cx cy w h' rows."""
    os.makedirs(os.path.dirname(label_path), exist_ok=True)
    tmp = label_path + ".tmp"
    with open(tmp, "w") as f:
        for line in lines:
            f.write(line + "\n")
    os.replace(tmp, label_path)


@app.route('/label')
def label_page():
    # ?clip=<name> pre-selects a clip in the label-set dropdown. The value is
    # injected into the page's JS so the queue loads for that clip on first
    # paint.
    clip = request.args.get("clip", "")
    if clip and ("/" in clip or "\\" in clip or clip.startswith(".")):
        clip = ""
    return render_template_string(LABEL_PAGE, initial_clip=clip)


@app.route('/label/frame/<name>')
def label_frame(name):
    clip = request.args.get("clip")
    raw_p, _ = _label_paths(name, clip)
    if raw_p is None:
        return "frame not found", 404
    return send_file(raw_p, mimetype="image/jpeg", conditional=True)


@app.route('/api/label/clips')
def label_clips():
    return jsonify({"clips": _list_clips()})


@app.route('/api/label/frames')
def label_frames():
    clip = request.args.get("clip")
    mode = request.args.get("mode", "label")
    snails = request.args.get("snails") == "1"
    unlabeled, labeled, skipped = _label_counts(clip)
    if mode == "review":
        frames = _labeled_frames(clip, snails=snails)
        return jsonify({"frames": frames, "labeled": labeled,
                        "skipped": skipped,
                        "total": len(frames)})
    return jsonify({"frames": unlabeled, "labeled": labeled,
                    "skipped": skipped,
                    "total": len(unlabeled) + labeled + skipped})


@app.route('/api/label/boxes')
def label_boxes():
    """Return the existing YOLO boxes for a frame as full-frame pixel boxes,
    so the review UI can display and correct them."""
    clip = request.args.get("clip")
    name = request.args.get("name", "")
    raw_p, label_p = _label_paths(name, clip)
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
    return jsonify({"boxes": boxes})


@app.route('/api/label/annotate', methods=['POST'])
def label_annotate():
    """Run a selected model over a frame and return its detections as editable
    boxes (same {x1,y1,x2,y2,cls} shape as /api/label/boxes), so the label UI
    can pre-fill the current image for correction. Stateless: uses
    shrimp_tiled.detect_for() (each model's dedicated inference), and restores
    the shared confidence overrides afterwards so the live stream is untouched.
    """
    data = request.get_json(silent=True) or {}
    clip = data.get("clip")
    name = data.get("name", "")
    raw_p, _ = _label_paths(name, clip)
    if raw_p is None:
        return jsonify({"status": "error", "message": "unknown frame"}), 404
    model_name = data.get("model") or current_model_name
    if model_name not in shrimp_tiled.MODEL_CONFIGS:
        return jsonify({"status": "error",
                        "message": f"no tiling profile for model '{model_name}'"}), 400
    if not os.path.isfile(model_name):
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
    H, W = img.shape[:2]
    try:
        m = _get_eval_model(model_name)
        with model_lock:
            shrimp_tiled.set_config(model_name)
            shrimp_tiled.set_conf_override(conf_shrimp)
            shrimp_tiled.set_snail_conf_override(conf_snail)
            try:
                dets = shrimp_tiled.detect_for(model_name, m, img)
            finally:
                shrimp_tiled.set_conf_override(None)
                shrimp_tiled.set_snail_conf_override(None)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500
    boxes = []
    for d in dets:
        c, cls, x1, y1, x2, y2 = d
        if cls not in (0, 1):
            continue
        boxes.append({"x1": float(x1), "y1": float(y1),
                      "x2": float(x2), "y2": float(y2),
                      "cls": int(cls), "conf": float(c)})
    return jsonify({"status": "ok", "boxes": boxes, "model": model_name,
                    "conf_shrimp": conf_shrimp, "conf_snail": conf_snail})


@app.route('/api/label/save', methods=['POST'])
def label_save():
    """Save boxes for a frame as a YOLO class-0 label file (atomic)."""
    data = request.get_json(silent=True) or {}
    clip = data.get("clip")
    raw_p, label_p = _label_paths(data.get("name", ""), clip)
    if raw_p is None:
        return jsonify({"status": "error", "message": "unknown frame"}), 400
    boxes = data.get("boxes") or []
    if not boxes:
        return jsonify({"status": "error",
                        "message": "no boxes — use Skip for shrimp-less frames"}), 400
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
            continue  # degenerate after clamping
        lines.append(f"{cls} {(x1 + x2) / 2 / W:.6f} {(y1 + y2) / 2 / H:.6f} "
                     f"{(x2 - x1) / W:.6f} {(y2 - y1) / H:.6f}")
    if not lines:
        return jsonify({"status": "error",
                        "message": "all boxes degenerate after clamping"}), 400
    _write_label(label_p, lines)
    unlabeled, labeled, skipped = _label_counts(clip)
    return jsonify({"status": "ok", "boxes": len(lines), "labeled": labeled,
                    "skipped": skipped, "remaining": len(unlabeled),
                    "next": unlabeled[0] if unlabeled else None})


@app.route('/api/label/skip', methods=['POST'])
def label_skip():
    """Mark a frame as a negative sample (empty label file)."""
    data = request.get_json(silent=True) or {}
    clip = data.get("clip")
    raw_p, label_p = _label_paths(data.get("name", ""), clip)
    if raw_p is None:
        return jsonify({"status": "error", "message": "unknown frame"}), 400
    _write_label(label_p, [])  # empty file = labeled negative
    unlabeled, labeled, skipped = _label_counts(clip)
    return jsonify({"status": "ok", "labeled": labeled, "skipped": skipped,
                    "remaining": len(unlabeled),
                    "next": unlabeled[0] if unlabeled else None})


@app.route('/api/label/capture', methods=['POST'])
def label_capture():
    """Grab fresh frame(s) into the label queue (wakes the camera if asleep;
    same flush-frame + brightness logic as the /capture route, but saves
    straight into shrimp_dataset/raw/). Body: {"count": N} (default 1, max 10)
    for a burst of N frames ~2 s apart — a moving shrimp needs a few shots
    to land a clean one."""
    data = request.get_json(silent=True) or {}
    try:
        count = max(1, min(10, int(data.get("count", 1))))
    except (TypeError, ValueError):
        count = 1
    was_already_running = picam2.started
    if not was_already_running:
        picam2.start()
        time.sleep(2)  # let the sensor warm up
    names, skipped_dark = [], 0
    try:
        for i in range(count):
            _ = picam2.capture_array()  # flush the stale/dark frame
            time.sleep(0.5)
            arr = picam2.capture_array()
            brightness = float(np.mean(arr))
            if brightness < 100.0:
                skipped_dark += 1
                continue
            os.makedirs(LABEL_RAW_DIR, exist_ok=True)
            name = time.strftime("capture_%Y-%m-%d_%H-%M-%S.jpg")
            cv2.imwrite(os.path.join(LABEL_RAW_DIR, name),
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
            stop_camera()


# --- EVAL-SPLIT VIEWER (old/new model predictions vs ground truth) ---
EVAL_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <meta charset="utf-8">
    <title>Eval Split</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background: #1e1e24; color: #eee; }
        h2 { margin: 0 0 12px; }
        h2 a { font-size: 14px; color: #4da6ff; text-decoration: none; }
        .bar { display: flex; gap: 14px; align-items: center; flex-wrap: wrap; margin-bottom: 12px; }
        button { padding: 8px 14px; cursor: pointer; border: none; border-radius: 6px; font-weight: bold; font-size: 14px; }
        button:hover { filter: brightness(1.15); }
        .nav { background: #343a46; color: #fff; }
        #stage { position: relative; display: inline-block; max-width: 100%; }
        #frame { display: block; width: 100%; height: auto; border: 2px solid #444; border-radius: 6px; }
        .layer { position: absolute; left: 0; top: 0; width: 100%; height: 100%; pointer-events: none; }
        .legend { display: flex; gap: 18px; align-items: center; flex-wrap: wrap; font-size: 14px; }
        .legend label { display: flex; align-items: center; gap: 6px; cursor: pointer; }
        .swatch { display: inline-block; width: 22px; height: 12px; border-radius: 3px; }
        #status { font-size: 14px; color: #9aa; }
    </style>
</head>
<body>
    <h2>🧪 Eval Split <a href="/">← Dashboard</a></h2>
    <div class="bar">
        <button class="nav" id="btnPrev">← Prev</button>
        <button class="nav" id="btnNext">Next →</button>
        <span id="status">loading…</span>
    </div>
    <div class="bar legend">
        <label><input type="checkbox" id="chkOld" checked><span class="swatch" style="background:#ff3b30"></span> Model A</label>
        <label><input type="checkbox" id="chkNew" checked><span class="swatch" style="background:#00e676"></span> Model B</label>
        <label><input type="checkbox" id="chkGt" checked><span class="swatch" style="background:#4da6ff"></span> Ground truth</label>
    </div>
    <div class="bar">
        <label>Model A: <select id="selOld"></select></label>
        <label>Model B: <select id="selNew"></select></label>
    </div>
    <div id="stage">
        <img id="frame" alt="" crossorigin="anonymous">
        <img id="layerOld" class="layer" alt="" style="display:none">
        <img id="layerNew" class="layer" alt="" style="display:none">
        <img id="layerGt" class="layer" alt="" style="display:none">
    </div>
<script>
let frames = [];
let idx = 0;
const img = document.getElementById('frame');
const layers = {
    old: document.getElementById('layerOld'),
    new: document.getElementById('layerNew'),
    gt: document.getElementById('layerGt')
};
const chk = {
    old: document.getElementById('chkOld'),
    new: document.getElementById('chkNew'),
    gt: document.getElementById('chkGt')
};
const selOld = document.getElementById('selOld');
const selNew = document.getElementById('selNew');

function syncLayers() {
    for (const k of ['old', 'new', 'gt']) {
        layers[k].style.display = chk[k].checked ? 'block' : 'none';
    }
}
let blobUrls = {};
async function loadFrame() {
    const name = frames[idx];
    document.getElementById('status').innerText =
        (idx + 1) + ' / ' + frames.length + '  —  ' + name;
    img.src = '/eval/frame/' + encodeURIComponent(name) + '?t=' + Date.now();
    const errors = [];
    for (const k of ['old', 'new', 'gt']) {
        if (blobUrls[k]) { URL.revokeObjectURL(blobUrls[k]); blobUrls[k] = null; }
        let url = '/eval/annotated/' + encodeURIComponent(name) + '/' + k + '.png';
        if (k === 'gt') {
            url += '?t=' + Date.now();
        } else {
            const sel = k === 'old' ? selOld : selNew;
            url += '?model=' + encodeURIComponent(sel.value) + '&t=' + Date.now();
        }
        try {
            const res = await fetch(url);
            if (res.ok) {
                blobUrls[k] = URL.createObjectURL(await res.blob());
                layers[k].src = blobUrls[k];
            } else {
                layers[k].removeAttribute('src');
                errors.push(k + ': ' + (await res.text()).trim());
            }
        } catch (e) {
            layers[k].removeAttribute('src');
            errors.push(k + ': ' + e);
        }
    }
    if (errors.length) {
        document.getElementById('status').innerText += '   ⚠ ' + errors.join(' | ');
    }
}
async function init() {
    const d = await (await fetch('/api/eval/frames')).json();
    frames = d.frames;
    const md = await (await fetch('/api/eval/models')).json();
    const models = md.models || [];
    for (const sel of [selOld, selNew]) {
        sel.innerHTML = '';
        for (const m of models) {
            const o = document.createElement('option');
            o.value = m;
            o.textContent = m;
            sel.appendChild(o);
        }
    }
    selOld.value = models.includes('shrimp_red_n.pt') ? 'shrimp_red_n.pt' : (models[0] || '');
    selNew.value = models.includes('shrimp_red_416.pt') ? 'shrimp_red_416.pt' : (models[0] || '');
    selOld.onchange = loadFrame;
    selNew.onchange = loadFrame;
    if (!frames.length) { document.getElementById('status').innerText = 'no eval frames'; return; }
    syncLayers();
    loadFrame();
}
document.getElementById('btnPrev').onclick = () => { if (frames.length) { idx = (idx - 1 + frames.length) % frames.length; loadFrame(); } };
document.getElementById('btnNext').onclick = () => { if (frames.length) { idx = (idx + 1) % frames.length; loadFrame(); } };
for (const k of ['old', 'new', 'gt']) chk[k].onchange = syncLayers;
init();
</script>
</body>
</html>
"""


def _eval_frames():
    """Sorted list of eval image basenames (jpg/png/jpeg)."""
    if not os.path.isdir(EVAL_IMAGES_DIR):
        return []
    return sorted(f for f in os.listdir(EVAL_IMAGES_DIR)
                  if f.lower().endswith((".jpg", ".jpeg", ".png")))


def _eval_gt_boxes(name, W, H):
    """Ground-truth boxes (pixel xyxy) for an eval frame, ROI-filtered so only
    boxes the tiler can actually see are counted (matches eval_against_labels)."""
    stem = os.path.splitext(name)[0]
    lp = os.path.join(EVAL_LABELS_DIR, stem + ".txt")
    boxes = []
    if not os.path.isfile(lp):
        return boxes
    l, t = shrimp_tiled.ROI_TL
    r, b = shrimp_tiled.ROI_BR
    rx0, ry0, rx1, ry1 = l * W, t * H, r * W, b * H
    for line in open(lp):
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


@app.route('/eval')
def eval_page():
    return render_template_string(EVAL_PAGE)


@app.route('/api/eval/frames')
def eval_frames():
    return jsonify({"frames": _eval_frames()})


@app.route('/api/eval/models')
def eval_models():
    """All .pt models in the repo root so any of them can be compared on the
    eval split. Registry models (with a true tiling profile) come first, then
    the rest (they run with the default 416 profile via set_config fallback)."""
    names = sorted(f for f in os.listdir(_REPO)
                   if f.endswith(".pt") and os.path.isfile(os.path.join(_REPO, f)))
    reg = [n for n in names if n in shrimp_tiled.MODEL_CONFIGS]
    rest = [n for n in names if n not in shrimp_tiled.MODEL_CONFIGS]
    return jsonify({"models": reg + rest})


@app.route('/eval/frame/<name>')
def eval_frame(name):
    if "/" in name or "\\" in name or name.startswith("."):
        return "bad name", 400
    p = os.path.join(EVAL_IMAGES_DIR, name)
    if not os.path.isfile(p):
        return "frame not found", 404
    return send_file(p, mimetype="image/jpeg", conditional=True)


@app.route('/eval/annotated/<name>/<layer>.png')
def eval_annotated(name, layer):
    """Return a transparent PNG overlay of boxes for one layer:
    old=red, new=green, gt=blue (labels). For old/new, ?model=<name> picks
    which shrimp model renders the layer (defaults: OLD_MODEL_PATH /
    NEW_MODEL_PATH)."""
    if "/" in name or "\\" in name or name.startswith("."):
        return "bad name", 400
    if layer not in ("old", "new", "gt"):
        return "bad layer", 400
    p = os.path.join(EVAL_IMAGES_DIR, name)
    if not os.path.isfile(p):
        return "frame not found", 404
    img = cv2.imread(p)
    if img is None:
        return "unreadable frame", 500
    H, W = img.shape[:2]

    if layer == "gt":
        boxes = _eval_gt_boxes(name, W, H)
        color = (255, 165, 0)  # BGR blue
        prefix = "GT"
    else:
        model_name = request.args.get("model") or (
            OLD_MODEL_PATH if layer == "old" else NEW_MODEL_PATH)
        if ("/" in model_name or "\\" in model_name
                or model_name.startswith(".") or not model_name.endswith(".pt")
                or not os.path.isfile(model_name)):
            return f"model not found: {model_name}", 404
        # Tile each layer at its own true training config so the comparison is
        # fair (set_config falls back to the default 416 profile for models
        # without a registry entry). Hold model_lock — the same lock the live
        # worker holds for its pass — so an eval request can't swap the shared
        # tiling globals out from under a pass in flight.
        m = _get_eval_model(model_name)
        with model_lock:
            shrimp_tiled.set_config(model_name)
            dets = shrimp_tiled.detect_tiled(m, img)
        boxes = [(d[2], d[3], d[4], d[5]) for d in dets]
        color = (0, 0, 255) if layer == "old" else (118, 230, 0)  # BGR red / green
        prefix = "old" if layer == "old" else "new"

    overlay = shrimp_tiled.annotate_boxes(img, boxes, color, label_prefix=prefix,
                                          transparent=True)
    ok, buf = cv2.imencode(".png", overlay)
    if not ok:
        return "encode failed", 500
    return Response(buf.tobytes(), mimetype="image/png")


@app.route('/video_feed')
def video_feed():
    sock = request.environ.get('werkzeug.socket')
    gen = genFrames(sock)

    # The werkzeug dev server abandons a streaming iterator when the client
    # goes away (it stops calling next() without closing it), so the
    # generator's finally block can wait for GC (minutes). This reaper polls
    # the raw socket and force-closes the generator the moment the client is
    # gone, so the viewer slot, camera and detection worker are released
    # promptly.
    def _reap():
        # Note: generator objects expose neither .closed (3.13+) nor
        # .gi_closed on this 3.11 runtime — inspect.getgeneratorstate is
        # the portable way to detect completion.
        while inspect.getgeneratorstate(gen) != "GEN_CLOSED":
            time.sleep(3)
            if (inspect.getgeneratorstate(gen) != "GEN_CLOSED"
                    and _client_gone(sock)):
                print("Reaping disconnected viewer (socket gone) — closing generator",
                      flush=True)
                try:
                    gen.close()
                except Exception:
                    pass

    reaper = threading.Thread(target=_reap, daemon=True)
    reaper.start()

    return Response(gen, mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/pi3_feed')
def pi3_feed():
    """Proxy the other Pi's (raspberrypi3) MJPEG stream to the browser as the
    "Pi 3" dashboard preview. Mirrors /video_feed's reaper so a disconnected
    viewer releases the (remote) connection promptly."""
    sock = request.environ.get('werkzeug.socket')
    gen = gen_pi3_frames(sock)

    def _reap():
        while inspect.getgeneratorstate(gen) != "GEN_CLOSED":
            time.sleep(3)
            if (inspect.getgeneratorstate(gen) != "GEN_CLOSED"
                    and _client_gone(sock)):
                try:
                    gen.close()
                except Exception:
                    pass

    reaper = threading.Thread(target=_reap, daemon=True)
    reaper.start()

    return Response(gen, mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/toggle_ai', methods=['POST'])
def toggle_ai():
    global ai_enabled, model, current_model_name
    ai_enabled = not ai_enabled
    
    with model_lock:
        if ai_enabled:
            # Load into RAM only when turned on
            if model is None:
                print(f"Lazy loading YOLO model: {current_model_name}...")
                model = YOLO(current_model_name)
                shrimp_tiled.set_config(current_model_name)
        else:
            # Destroy the model and forcefully free the RAM
            print("Unloading YOLO to free RAM...")
            model = None
            gc.collect() # Force Python to clean up memory immediately

    return jsonify({"status": "success", "ai_enabled": ai_enabled})

@app.route('/api/ai_status')
def ai_status():
    return jsonify({"ai_enabled": ai_enabled,
                    "model": current_model_name,
                    "active": (SHRIMP_TILED_ENABLED and ai_enabled
                               and current_model_name in SHRIMP_MODELS),
                    "classes": shrimp_tiled.CLASSES,
                    "conf": {
                        "shrimp": {"active": shrimp_tiled.active_conf_shrimp(),
                                   "override": shrimp_tiled.CONF_OVERRIDE},
                        "snail": {"active": shrimp_tiled.active_conf_snail(),
                                  "override": shrimp_tiled.SNAIL_CONF_OVERRIDE,
                                  "available": shrimp_tiled.CLASSES >= 2},
                    }})

@app.route('/api/det_conf', methods=['POST'])
def set_det_conf():
    """Set (or reset, with conf=null) the user's confidence threshold for a
    class: cls 0 = shrimp, cls 1 = snail. The override is process-global and
    applies to whichever model is active; it resets on service restart."""
    data = request.get_json(silent=True) or {}
    cls = data.get('cls')
    conf = data.get('conf')
    if cls not in (0, 1):
        return jsonify({"status": "error",
                        "message": "cls must be 0 (shrimp) or 1 (snail)"}), 400
    setter = (shrimp_tiled.set_conf_override if cls == 0
              else shrimp_tiled.set_snail_conf_override)
    if conf is None:
        setter(None)
    else:
        try:
            conf = float(conf)
        except (TypeError, ValueError):
            return jsonify({"status": "error",
                            "message": "conf must be a number or null"}), 400
        if not (0.05 <= conf <= 0.95):
            return jsonify({"status": "error",
                            "message": "conf out of range (0.05-0.95)"}), 400
        setter(conf)
    active = (shrimp_tiled.active_conf_shrimp() if cls == 0
              else shrimp_tiled.active_conf_snail())
    return jsonify({"status": "success", "cls": cls, "conf": conf, "active": active})

@app.route('/api/switch_model', methods=['POST'])
def switch_model():
    global model, current_model_name
    data = request.get_json()
    new_model_name = data.get('model')

    if new_model_name in ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt",
                          "shrimp_red_n.pt", "shrimp_red_416.pt",
                          "shrimp_snail_416.pt", "shrimp_snail_4tile.pt",
                          "shrimp_snail_4tile_v2.pt"]:
        if not os.path.isfile(new_model_name):
            return jsonify({"status": "error",
                            "message": f"model file not found on disk: {new_model_name}"}), 400
        try:
            with model_lock:
                print(f"Switching model to {new_model_name}...")
                model = YOLO(new_model_name)
                current_model_name = new_model_name
                # Match the tiling layout to the newly selected model's training.
                shrimp_tiled.set_config(current_model_name)
            return jsonify({"status": "success", "model": current_model_name})
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 500
    
    return jsonify({"status": "error", "message": "Invalid model name"}), 400

# --- SYSTEM STATS SAMPLER (replaces the removed VLM section) ---
_stats = {
    "cpu": 0.0,
    "cpu_per_core": [],
    "mem_percent": 0.0,
    "mem_used_mb": 0,
    "mem_total_mb": 0,
    "temp_c": None,
    "wifi": {"connected": False, "ssid": None, "signal_dbm": None,
             "quality_percent": None, "rx_mbps": None, "tx_mbps": None, "error": None},
}
_stats_lock = Lock()


def _wifi_sample():
    wifi = {"connected": False, "ssid": None, "signal_dbm": None,
            "quality_percent": None, "rx_mbps": None, "tx_mbps": None, "error": None}
    try:
        out = subprocess.run(["iw", "dev", "wlan0", "link"],
                             capture_output=True, text=True, timeout=3).stdout
        if "Inaccessible" in out or "Not connected" in out:
            wifi["connected"] = False
            return wifi
        m_ssid = re.search(r"SSID:\s*(\S+)", out)
        m_sig = re.search(r"signal:\s*(-?\d+)\s*dBm", out)
        m_rx = re.search(r"rx bitrate:\s*([\d.]+)\s*MBit/s", out)
        m_tx = re.search(r"tx bitrate:\s*([\d.]+)\s*MBit/s", out)
        if m_ssid or m_sig:
            wifi["connected"] = True
            if m_ssid:
                wifi["ssid"] = m_ssid.group(1)
            if m_sig:
                dbm = int(m_sig.group(1))
                wifi["signal_dbm"] = dbm
                # -50 dBm => 100%, -80 dBm => 0%
                wifi["quality_percent"] = int(max(0, min(100, (dbm + 80) / 30 * 100)))
            if m_rx:
                wifi["rx_mbps"] = float(m_rx.group(1))
            if m_tx:
                wifi["tx_mbps"] = float(m_tx.group(1))
            return wifi
        raise ValueError("unparseable iw output")
    except Exception as e:
        # Fallback: /proc/net/wireless (quality is reported as x/70)
        try:
            with open("/proc/net/wireless") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 4 and parts[0].rstrip(":") == "wlan0":
                        quality = float(parts[2])
                        wifi["connected"] = True
                        wifi["signal_dbm"] = int(float(parts[3]))
                        wifi["quality_percent"] = int(max(0, min(100, quality * 100 / 70)))
                        return wifi
            raise ValueError("wlan0 not found in /proc/net/wireless")
        except Exception as e2:
            wifi["error"] = f"{e} / {e2}"
    return wifi


def _temp_sample():
    try:
        out = subprocess.run(["vcgencmd", "measure_temp"],
                             capture_output=True, text=True, timeout=3).stdout
        return float(out.strip().split("=")[1].rstrip("'C"))
    except Exception:
        return None


def _stats_loop():
    psutil.cpu_percent(None)  # prime; first real value comes after the 2s wait
    while True:
        time.sleep(2)
        mem = psutil.virtual_memory()
        snapshot = {
            "cpu": psutil.cpu_percent(None),
            "cpu_per_core": psutil.cpu_percent(None, percpu=True),
            "mem_percent": mem.percent,
            "mem_used_mb": int(mem.used / 1024 / 1024),
            "mem_total_mb": int(mem.total / 1024 / 1024),
            "temp_c": _temp_sample(),
            "wifi": _wifi_sample(),
        }
        with _stats_lock:
            _stats.clear()
            _stats.update(snapshot)


threading.Thread(target=_stats_loop, daemon=True).start()


@app.route('/api/stats')
def stats():
    with _stats_lock:
        return jsonify(dict(_stats))

@app.route('/api/shrimp_dets')
def shrimp_dets():
    """Debug endpoint: report what the shrimp detection worker last saw, without
    needing to eyeball the stream. Boxes are [[conf, cls, x1, y1, x2, y2], ...]
    in full-frame (2560x1440) pixels."""
    with _shrimp_dets_lock:
        dets = list(_shrimp_dets)
    active = (SHRIMP_TILED_ENABLED and ai_enabled
              and current_model_name in SHRIMP_MODELS)
    return jsonify({
        "active": active,
        "ai_enabled": ai_enabled,
        "model": current_model_name,
        "count": len(dets),
        "detections": dets,
        "last_update": _shrimp_last_update,
        # Phase 1.1 gate diagnostics (calibrate MOTION_THRESH from these):
        "rejected": list(shrimp_state.get("rejected", [])),
        "registry": [
            {"box": [e[0], e[1], e[2], e[3]], "count": e[4],
             "first_seen": e[5], "last_seen": e[6],
             "active": e[4] >= shrimp_tiled.REGISTRY_AFTER}
            for e in shrimp_state.get("registry", [])
        ],
        "config": {
            "conf": shrimp_tiled.CONF,
            "classes": shrimp_tiled.CLASSES,
            "conf_shrimp_active": shrimp_tiled.active_conf_shrimp(),
            "conf_snail_active": shrimp_tiled.active_conf_snail(),
            "imgsz": shrimp_tiled.IMGSZ,
            "tiles": [shrimp_tiled.TILE_COLS, shrimp_tiled.TILE_ROWS],
            "overlap": shrimp_tiled.TILE_OVERLAP,
            "roi": [list(shrimp_tiled.ROI_TL), list(shrimp_tiled.ROI_BR)],
            "max_box_frac": shrimp_tiled.MAX_BOX_FRAC,
            "detect_interval_s": SHRIMP_DETECT_INTERVAL,
            "motion_gate": shrimp_tiled.MOTION_GATE,
            "motion_thresh": shrimp_tiled.MOTION_THRESH,
            "shape_filter": shrimp_tiled.SHAPE_FILTER,
            "max_aspect": shrimp_tiled.MAX_ASPECT,
            "min_box_px": shrimp_tiled.MIN_BOX_PX,
            "box_scale": shrimp_tiled.BOX_SCALE,
            "hold_ttl_s": SHRIMP_HOLD_TTL_S,
            "track_iou": shrimp_tiled.TRACK_IOU,
            "track_hold_passes": shrimp_tiled.TRACK_HOLD_PASSES,
        },
        # Phase 1.4 tracker diagnostics (live track count + hold state):
        "tracks": [
            {"box": [t[0], t[1], t[2], t[3]], "misses": t[4], "conf": t[5]}
            for t in shrimp_track.get("tracks", [])
        ],
    })

@app.route('/shrimp_overlay.png')
def shrimp_overlay():
    """Transparent PNG of the current shrimp boxes at native stream resolution.
    The dashboard stacks this over the raw /video_feed so the stream never
    re-encodes a full frame. Boxes are in full-frame (STREAM_W x STREAM_H)
    pixels, so the overlay is built at that size and the browser scales it to
    match the (same-size) video frame. Re-encoded only when the boxes change.
    Only shows boxes when the shrimp detector is actually active (matches the
    old genFrames behavior of drawing nothing when AI is off / non-shrimp model)."""
    active = (SHRIMP_TILED_ENABLED and ai_enabled
              and current_model_name in SHRIMP_MODELS)
    with _shrimp_dets_lock:
        dets = list(_shrimp_dets) if active else []
    # Key on the rounded boxes, conf AND class so a still shrimp is a cache hit
    # across polls but the drawn score stays fresh when the model's conf jitters.
    key = tuple((int(d[2]), int(d[3]), int(d[4]), int(d[5]), round(d[0], 2), int(d[1]))
                for d in dets)
    with _shrimp_overlay_lock:
        if _shrimp_overlay_cache["key"] != key:
            boxes = [(d[2], d[3], d[4], d[5]) for d in dets]
            labels = [f"{shrimp_tiled.CLASS_NAMES.get(int(d[1]), str(int(d[1])))} {d[0]:.2f}"
                      for d in dets]
            # Shrimp red, snail blue, so the two classes are distinguishable at a glance.
            colors = [(0, 0, 255) if int(d[1]) == 0 else (255, 0, 0) for d in dets]
            base = np.zeros((STREAM_H, STREAM_W, 3), dtype=np.uint8)
            overlay = shrimp_tiled.annotate_boxes(
                base, boxes, (0, 0, 255), label_prefix="", transparent=True,
                labels=labels, colors=colors)
            ok, buf = cv2.imencode(".png", overlay)
            _shrimp_overlay_cache["key"] = key
            _shrimp_overlay_cache["png"] = buf.tobytes() if ok else None
        png = _shrimp_overlay_cache["png"]
    if png is None:
        return "encode failed", 500
    return Response(png, mimetype="image/png")

@app.route('/compare')
def compare_page():
    """Static grid of CONF-threshold comparison images from compare_out/
    (generated by the throwaway sweep script): RED=conf0.10, GREEN=conf0.25,
    BLUE=GT, one annotated frame per eval image."""
    compare_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compare_out")
    files = (sorted(f for f in os.listdir(compare_dir) if f.lower().endswith(".jpg"))
             if os.path.isdir(compare_dir) else [])
    cells = "".join(
        f'<figure><img src="/compare/{f}"><figcaption>{f}</figcaption></figure>'
        for f in files)
    return f"""<!doctype html>
<html><head><meta charset="utf-8"><title>CONF comparison</title>
<style>
body {{ background:#111; color:#eee; font-family:sans-serif; }}
.legend {{ font-size:18px; margin:12px 0; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(480px,1fr)); gap:12px; }}
figure {{ margin:0; }}
img {{ width:100%; border:1px solid #444; }}
figcaption {{ font-size:12px; color:#aaa; }}
</style></head>
<body>
<h1>CONF comparison &mdash; v7, 15 eval frames</h1>
<div class="legend">RED=conf0.10&nbsp;&nbsp;GREEN=conf0.25&nbsp;&nbsp;BLUE=GT</div>
<div class="grid">{cells}</div>
</body></html>"""

@app.route('/compare/<path:filename>')
def compare_image(filename):
    compare_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "compare_out")
    return send_from_directory(compare_dir, filename)

#################################################################
#       CAPTURE IMAGE ROUTE                                     #
#################################################################
timelapse_dir = "/home/pi/Desktop/timelapse"
os.makedirs(timelapse_dir, exist_ok=True)

class CaptureImage(Resource):
    def get(self):
        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        final_filename = f"{timelapse_dir}/capture_{timestamp}.jpg"

        print("Capturing image...")
        global picam2
        
        # Check if the camera is already running for the web stream
        was_already_running = picam2.started
        
        if not was_already_running:
            print("Camera is asleep. Waking it up for capture...")
            picam2.start()
            time.sleep(2) # Let the sensor physically warm up
        
        try:
            # 1. FLUSH THE STALE FRAME BUFFER (The Fix)
            # We capture a throwaway frame to clear the dark/empty image 
            # sitting in the pipeline, forcing the ISP to give us a fresh one.
            _ = picam2.capture_array() 
            time.sleep(0.5) # Give the auto-exposure a split second to adjust
            
            # 2. Capture the REAL frame
            image_array = picam2.capture_array()
            
            # 3. Calculate brightness
            brightness = np.mean(image_array)
            print(f"Image brightness score: {brightness:.2f}")
            
            # 4. The New Threshold (Adjusted for Camera 3 Noise)
            BLACK_THRESHOLD = 100.0 
            
            if brightness < BLACK_THRESHOLD:
                print(f"⏭️ Image is too dark (Score: {brightness:.2f}). Skipping save.")
                # Only stop the camera if we were the ones who turned it on
                if not was_already_running:
                    stop_camera()
                return {
                    "status": "skipped", 
                    "message": "Image was mostly black", 
                    "brightness": round(brightness, 2)
                }

            # 5. Save the image
            image_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
            cv2.imwrite(final_filename, image_bgr)
            
            print(f"✅ Image saved to {final_filename}")
            
            # Put the camera back to sleep if no one is watching the stream
            if not was_already_running:
                stop_camera()

            return {
                "status": "success", 
                "filename": final_filename, 
                "brightness": round(brightness, 2)
            }

        except Exception as e:
            print(f"Error capturing image: {e}")
            if not was_already_running:
                stop_camera()
            return {"status": "error", "message": str(e)}

api.add_resource(CaptureImage, '/capture')

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)
