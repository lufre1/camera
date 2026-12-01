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
EVAL2_IMAGES_DIR = os.path.join(LABEL_ROOT, "eval2", "images")
EVAL2_LABELS_DIR = os.path.join(LABEL_ROOT, "eval2", "labels")
CLIPS_ROOT = os.path.join(LABEL_ROOT, "clips")
# Manifest of frames whose label file was written by auto_annotate.py and not
# yet proofread via /label (one frame filename per line). Derived state —
# covered by the shrimp_dataset/* gitignore rule; pack_dataset only reads
# labels/*.txt, so this can never leak into training.
SEEDED_MANIFEST = os.path.join(LABEL_ROOT, "seeded.txt")
COLLECT_DIR = LABEL_RAW_DIR
TIMELAPSE_DIR = os.environ.get("TIMELAPSE_DIR", "/home/pi/Desktop/timelapse")

# --- Model catalog ---------------------------------------------------------
DEFAULT_MODEL_NAME = shrimp_tiled.DEFAULT_MODEL_CONFIG
# /eval compares two user-selected models ("A" vs "B") on a held-out split.
# Side A defaults to the pre-fine-tune baseline; side B defaults at request
# time to whatever model is currently live (state.current_model_name).
EVAL_BASELINE_MODEL = "yolo11n.pt"

BASE_MODELS = ("yolo11n.pt", "yolo11s.pt", "yolo11m.pt")
MODEL_LABELS = {
    "yolo11n.pt": "Nano (Fastest, Recommended)",
    "yolo11s.pt": "Small (Slower)",
    "yolo11m.pt": "Medium (Very Slow)",
    "shrimp_snail_4tile_v7.pt": "Shrimp+Snail 4-tile v7 640px (2x2, 5% trim) — live default",
    "shrimp_snail_4tile_v11.pt": "Shrimp+Snail 4-tile v11 640px (2x2, 5% trim) — TEST ONLY (failed gate)",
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


# --- Held-out eval splits (/eval viewer) ------------------------------------
def eval_split_dirs(split):
    """(images_dir, labels_dir) for an eval split name, or None if unknown."""
    return {
        "eval": (EVAL_IMAGES_DIR, EVAL_LABELS_DIR),
        "eval2": (EVAL2_IMAGES_DIR, EVAL2_LABELS_DIR),
    }.get(split)


def eval_splits():
    """Available eval splits as [{"name", "count"}], most frames first."""
    out = []
    for name in ("eval2", "eval"):
        images_dir, _ = eval_split_dirs(name)
        if os.path.isdir(images_dir):
            n = len([f for f in os.listdir(images_dir)
                     if f.lower().endswith((".jpg", ".jpeg", ".png"))])
            out.append({"name": name, "count": n})
    return out


def default_eval_split():
    """The split /eval opens on: eval2 (the current gate split) when populated,
    else the legacy eval/."""
    images_dir, _ = eval_split_dirs("eval2")
    if os.path.isdir(images_dir) and os.listdir(images_dir):
        return "eval2"
    return "eval"

# --- Detection / collection ------------------------------------------------
SHRIMP_TILED_ENABLED = True
SHRIMP_DETECT_INTERVAL = 0.0     # no sleep between passes while a viewer is on
SHRIMP_FULL_SWEEP_EVERY = 3      # focused passes between full-grid sweeps
COLLECT_ENABLED = False        # 2026-11-26: collection paused — proofread backlog first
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


def apply_conf_sidecar(model_name):
    """Apply a val-calibrated conf sidecar (<model>.conf.json next to the
    .pt, written by auto_deploy on deploy) as the live per-class conf
    overrides. Missing/invalid file = no-op, the profile defaults stay.
    The dashboard sliders can still overwrite the overrides afterwards."""
    p = model_path(model_name) + ".conf.json"
    if not os.path.isfile(p):
        return False
    try:
        prof = shrimp_tiled.load_conf_profile(p)
        shrimp_tiled.apply_conf_profile(prof)
        print(f"[state] applied conf sidecar {p}: {prof}", flush=True)
        return True
    except Exception as e:
        print(f"[state] ignoring unreadable conf sidecar {p}: {e}", flush=True)
        return False


def is_tiled_model(name):
    """True when the model drives the live tiled shrimp pipeline."""
    return name in TILED_MODELS


def model_path(name):
    """Resolve a model filename against the repo root (cwd-independent)."""
    return name if os.path.isabs(name) else os.path.join(REPO, name)


# Apply the default model's conf sidecar once at import (no-op unless a
# calibrated <model>.conf.json sits next to the live .pt).
apply_conf_sidecar(DEFAULT_MODEL_NAME)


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


def model_options(scope="live"):
    """Model choices for a UI selector as [{name, label}] — the single source
    of truth behind every model dropdown in the app (dashboard, /label
    annotate, /eval all go through /api/models).

    scope="live":     models that may drive the live stream (SELECTABLE_MODELS:
                      base models + registered 2-class tiled models).
    scope="annotate": registered 2-class tiled models whose weights are on
                      disk — exactly what /api/label/annotate accepts, so the
                      dropdown can never offer a model the backend rejects.
                      The 1-class snail annotator stays out (its class-0 output
                      would be saved as shrimp) and so do base yolo11*.pt
                      (no tiling profile).
    scope="eval":     every .pt in the repo root, registered models first.
    """
    if scope == "live":
        names = list(SELECTABLE_MODELS)
    elif scope == "annotate":
        names = [n for n in TILED_MODELS if os.path.isfile(model_path(n))]
    elif scope == "eval":
        on_disk = sorted(f for f in os.listdir(REPO)
                         if f.endswith(".pt")
                         and os.path.isfile(os.path.join(REPO, f)))
        names = ([n for n in on_disk if n in shrimp_tiled.MODEL_CONFIGS]
                 + [n for n in on_disk
                    if n not in shrimp_tiled.MODEL_CONFIGS])
    else:
        return []
    return [{"name": n, "label": MODEL_LABELS.get(n, n)} for n in names]
