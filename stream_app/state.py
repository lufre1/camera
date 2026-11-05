"""Process-wide state shared by the camera, worker and web routes.

The stream is a single-process Flask app, so plain module globals (protected by
locks where threads read/write them) are simpler than an object graph. Keeping
them in one module means every entrypoint imports the same values instead of
passing a state object through every function.
"""

import os
from threading import Lock

import shrimp_tiled

# Repo root (this file lives in <repo>/stream_app/state.py).
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# --- Camera / stream -------------------------------------------------------
STREAM_W, STREAM_H = 2560, 1440
REMOTE_PI3_STREAM = "http://raspberrypi3:5000/video_feed"
KEEPALIVE_S = 10

# --- Dataset paths ---------------------------------------------------------
LABEL_ROOT = os.path.join(REPO, "shrimp_dataset")
LABEL_RAW_DIR = os.path.join(LABEL_ROOT, "raw")
LABEL_LABELS_DIR = os.path.join(LABEL_ROOT, "labels")
EVAL_IMAGES_DIR = os.path.join(LABEL_ROOT, "eval", "images")
EVAL_LABELS_DIR = os.path.join(LABEL_ROOT, "eval", "labels")
CLIPS_ROOT = os.path.join(LABEL_ROOT, "clips")
COLLECT_DIR = LABEL_RAW_DIR
TIMELAPSE_DIR = os.environ.get("TIMELAPSE_DIR", "/home/pi/Desktop/timelapse")

# --- Model catalog ---------------------------------------------------------
DEFAULT_MODEL_NAME = shrimp_tiled.DEFAULT_MODEL_CONFIG
NEW_MODEL_PATH = DEFAULT_MODEL_NAME   # /eval "before" -> currently deployed
OLD_MODEL_PATH = "yolo11n.pt"         # /eval "after"  -> pre-fine-tune baseline

BASE_MODELS = ("yolo11n.pt", "yolo11s.pt", "yolo11m.pt")
MODEL_LABELS = {
    "yolo11n.pt": "Nano (Fastest, Recommended)",
    "yolo11s.pt": "Small (Slower)",
    "yolo11m.pt": "Medium (Very Slow)",
    "shrimp_snail_4tile_v2.pt": "Shrimp+Snail 4-tile v2 640px (2x2, 5% trim)",
}
# Only 2-class tiled models drive the live shrimp pipeline. The 1-class snail
# annotator also has a MODEL_CONFIGS entry, but it must not activate the live
# tiled path if it is ever selected.
TILED_MODELS = {
    name: profile
    for name, profile in shrimp_tiled.MODEL_CONFIGS.items()
    if profile.get("CLASSES", 1) >= 2
}
SELECTABLE_MODELS = BASE_MODELS + tuple(TILED_MODELS)

# --- Detection / collection ------------------------------------------------
SHRIMP_TILED_ENABLED = True
SHRIMP_DETECT_INTERVAL = 0.0     # no sleep between passes while a viewer is on
SHRIMP_FULL_SWEEP_EVERY = 3      # focused passes between full-grid sweeps
COLLECT_ENABLED = True
COLLECT_INTERVAL_S = 600         # seconds between saved frames while watched
STATS_INTERVAL_S = 5
STATS_SLOW_EVERY = 6             # Wi-Fi/temp sampling: every N stats ticks

# --- Mutable runtime state (guarded by the locks below) --------------------
ai_enabled = False
current_model_name = DEFAULT_MODEL_NAME
model = None
model_lock = Lock()

viewer_count = 0
lock = Lock()

last_frame = None
shrimp_dets = []
shrimp_dets_lock = Lock()
shrimp_last_update = None
shrimp_state = shrimp_tiled.new_state()
shrimp_track = shrimp_tiled.new_track_state()

overlay_cache = {"key": None, "png": None, "etag": None}
overlay_lock = Lock()

last_collect_ts = 0.0

eval_models = {}
eval_models_lock = Lock()

stats = {
    "cpu": 0.0,
    "cpu_per_core": [],
    "mem_percent": 0.0,
    "mem_used_mb": 0,
    "mem_total_mb": 0,
    "temp_c": None,
    "wifi": {"connected": False, "ssid": None, "signal_dbm": None,
             "quality_percent": None, "rx_mbps": None, "tx_mbps": None,
             "error": None},
}
stats_lock = Lock()

# Apply the default profile once at import; model switches call set_config()
# again. The worker relies on this being current for its whole pass.
shrimp_tiled.set_config(DEFAULT_MODEL_NAME)


def is_tiled_model(name):
    """True when the model drives the live tiled shrimp pipeline."""
    return name in TILED_MODELS


def model_path(name):
    """Resolve a model filename against the repo root (cwd-independent)."""
    return name if os.path.isabs(name) else os.path.join(REPO, name)


def load_model(name):
    """Load a YOLO model (import is lazy so app import stays hardware/torch-free)."""
    from ultralytics import YOLO

    return YOLO(model_path(name))


def get_eval_model(name):
    """Lazily load and cache a model used by the eval/annotate views."""
    with eval_models_lock:
        loaded = eval_models.get(name)
        if loaded is None:
            loaded = load_model(name)
            eval_models[name] = loaded
        return loaded
