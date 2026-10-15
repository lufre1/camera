# Kaggle Notebook (v2): fine-tune the shrimp model IN-DOMAIN.
#
# Why v2 (2026-09-24): the v1 model (train_shrimp.py) scores mAP50-95 ~0.83 on
# the Roboflow test set but underperforms on the live Pi camera feed — the
# training data is 416x416 macro close-ups with a bluish cast, while the live
# tank is a 2560x1440 wide shot with a greenish cast and a much smaller
# shrimp. This script fine-tunes from the v1 weights on a MERGED set:
#   1) original Roboflow v11 (keeps general shrimp appearance knowledge),
#   2) in-domain frames captured from YOUR tank (capture_frames.py +
#      auto_annotate.py + manual label fixes) — this is what actually fixes
#      the live-detection problem.
#
# v3 (2026-09-28): the in-domain data is now pre-tiled by pack_dataset.py into
# ROI crops identical to the live tiler (shrimp_tiled: 6x1, 25% overlap, ~532x576
# tiles), and training runs at imgsz=512 to match the tiler's per-tile inference
# resolution. The val split is stratified by illumination modality (dim + bright)
# so it covers all lighting conditions.
#
# v4 (2026-09-29): the 8x1 model. pack_dataset.py now tiles at 8x1, 25% overlap,
# ~400x576 tiles (shrimp_tiled: TILE_COLS=8, IMGSZ=416), and training runs at
# imgsz=416 to match the live tiler's per-tile inference resolution for the
# shrimp_red_8x1.pt model. Augmentations: mosaic + copy_paste enabled for
# small-object density, mild degrees, lr0=0.005 + cos_lr to stabilize the tail.
#
# v5 (2026-10-15): two-class model (red_shrimp + snail contrast class) and an
# extended shrimp pool. Adds a second out-of-domain Roboflow dataset
# (aquarium-shrimp-detection-caridina_neocaridina v2, 10k imgs) alongside v11,
# both remapped to class 0. The in-domain tank data now carries class 1 (snail)
# so the model learns to distinguish shrimp from the tank snail. Fine-tunes
# from the currently deployed shrimp_red_416.pt (shrimp-weights-416 dataset)
# instead of the stale v1 weights.
#
# --- Kaggle setup (one-time) ------------------------------------------------
# A) Upload your labeled in-domain data as a Kaggle Dataset with this layout:
#      shrimp-in-domain-shrimp-snail-416/
#        train/images/*.jpg   train/labels/*.txt
#        val/images/*.jpg     val/labels/*.txt   (YOLO: class 0=red_shrimp, 1=snail)
#    (Create it via `kaggle datasets create -p shrimp_in_domain_shrimp_snail_416`
#     or the Kaggle UI; images/labels subfolders directly under the dataset root.)
# B) Upload the current model weights as a Kaggle Dataset file:
#      shrimp-weights-416/best.pt   (best.pt = the deployed shrimp_red_416.pt)
# C) Attach BOTH datasets to this notebook (Add Input -> Datasets).
# D) Set ROBOFLOW_API_KEY as a Kaggle notebook Secret (same as v1).
# -----------------------------------------------------------------------------

import os
import sys
import glob
import shutil
import subprocess

# --- 1) Dependencies ---
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "ultralytics", "roboflow", "pyyaml"], check=True)

os.makedirs("/kaggle/working", exist_ok=True)
os.chdir("/kaggle/working")

# NB: the Kaggle push copy (push_v2/train_shrimp_v2.py) replaces this check
# with `os.environ.get("ROBOFLOW_API_KEY") or "<key>"` — the key fallback
# lives ONLY there (git-ignored); do not blindly cp this file over it.
ROBOFLOW_API_KEY = os.environ.get("ROBOFLOW_API_KEY")
if not ROBOFLOW_API_KEY:
    raise SystemExit("ROBOFLOW_API_KEY env var is not set. Add it as a Kaggle Secret.")

# --- 2) Download Roboflow dataset v11 (same as v1) ---
from roboflow import Roboflow

WORKSPACE = "dee-dee-b9kev"
# Two out-of-domain shrimp datasets, both from the same author/species family:
#   - dwarf-shrimp-detection-dataset v11 (the original, 13 species -> class 0)
#   - aquarium-shrimp-detection-caridina_neocaridina v2 (10k imgs, same 13
#     species -> class 0) — added 2026-10-15 to extend the shrimp pool.
# Both are remapped to class 0 (red_shrimp); the in-domain tank data carries
# class 1 (snail) for the contrast class.
RF_DATASETS = [
    ("dwarf-shrimp-detection-dataset", 11),
    ("aquarium-shrimp-detection-caridina_neocaridina", 2),
]

import yaml

def remap_label(path: str, cls: int = 0) -> None:
    """Rewrite every label row's class id to cls (default 0 = red_shrimp)."""
    out = []
    for line in open(path):
        parts = line.split()
        if len(parts) >= 5:
            parts[0] = str(cls)
            out.append(" ".join(parts))
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")

def _split_dirs(cfg, ds_root, key):
    """Return (images_dir, labels_dir) for a data.yaml split key, or (None, None).

    Resolves the actual split image/label directories from a Roboflow data.yaml.
    Roboflow's yolov8 download writes `train`/`val`/`test` keys (often relative,
    e.g. '../train/images') plus a `path` field pointing at the real dataset
    root. The relative keys are unreliable (they resolve against the working
    dir, not the data.yaml location), so we resolve splits against `path` (or
    ds_root as a fallback) and strip any leading '../' — this is where the
    files actually live (path/train/images). This exact bug zeroed the v11
    merge in the 09-26 run and again in the 09-28 rerun.
    """
    base = cfg.get("path") or ds_root
    if not os.path.isabs(base):
        base = os.path.normpath(os.path.join(ds_root, base))
    bases = [base, ds_root]
    key_val = cfg.get(key)
    cands = []
    if key_val:
        if os.path.isabs(key_val):
            cands.append(os.path.normpath(key_val))
        else:
            bare = os.path.normpath(key_val.lstrip("./"))
            for b in bases:
                cands.append(os.path.normpath(os.path.join(b, bare)))
    for b in bases:
        cands.append(os.path.normpath(os.path.join(b, key, "images")))
    for p in cands:
        if os.path.isdir(p):
            if os.path.basename(p) == "images" and os.path.isdir(os.path.join(os.path.dirname(p), "labels")):
                return p, os.path.join(os.path.dirname(p), "labels")
            if os.path.isdir(os.path.join(p, "images")) and os.path.isdir(os.path.join(p, "labels")):
                return os.path.join(p, "images"), os.path.join(p, "labels")
    return None, None

def download_rf(project_name, version):
    """Download a Roboflow dataset (yolov8 format), remap all classes to 0, and
    return {merge_split: (images_dir, labels_dir)} for train/valid/test."""
    rf = Roboflow(api_key=ROBOFLOW_API_KEY)
    project = rf.workspace(WORKSPACE).project(project_name)
    project.version(version).download("yolov8")
    cands = glob.glob(os.path.join("/kaggle/working", "**", "data.yaml"), recursive=True)
    if not cands:
        raise SystemExit(f"Could not find data.yaml for {project_name}")
    yaml_path = cands[0]
    ds_root = os.path.dirname(yaml_path)
    print(f"ROBOFLOW_DS ({project_name} v{version}):", ds_root)
    with open(yaml_path) as f:
        cfg = yaml.safe_load(f)
    dirs = {}
    for rf_split, merge_split in (("train", "train"), ("valid", "train"), ("test", "test")):
        img_dir, lbl_dir = _split_dirs(cfg, ds_root, rf_split)
        if img_dir and lbl_dir:
            dirs[merge_split] = (img_dir, lbl_dir)
            n = len(glob.glob(os.path.join(lbl_dir, "*.txt")))
            print(f"  {project_name} split '{rf_split}' -> {merge_split}: {img_dir} ({n} labels)")
        else:
            print(f"  {project_name} split '{rf_split}': NOT FOUND (key={cfg.get(rf_split)!r})")
    # Remap all classes to class 0 (red_shrimp).
    for img_dir, lbl_dir in dirs.values():
        n = 0
        for f in glob.glob(os.path.join(lbl_dir, "*.txt")):
            remap_label(f, 0)
            n += 1
        print(f"  remapped {n} label files in {lbl_dir}")
    return dirs

# Download + remap both out-of-domain shrimp datasets.
RF_DIRS = {}
for proj, ver in RF_DATASETS:
    RF_DIRS[proj] = download_rf(proj, ver)

# --- 3) Locate in-domain data + v1 weights (Kaggle Inputs, with fallbacks) ---
# v3-run note (2026-09-25): the attached datasets may surface as raw zips
# (dir-mode zip upload) or may not be attached at all, so the lookup is:
# attached dirs -> extract zips -> kaggle download with the kernel's creds.
print("KAGGLE_INPUT:",
      os.listdir("/kaggle/input") if os.path.isdir("/kaggle/input") else "MISSING")


def _download_dataset(ref, dest):
    """Fallback: pull a private dataset with the kernel's own kaggle creds."""
    import subprocess
    os.makedirs(dest, exist_ok=True)
    for cmd in (["kaggle", "datasets", "download", ref, "-p", dest, "--unzip"],
                [sys.executable, "-m", "kaggle", "datasets", "download", ref,
                 "-p", dest, "--unzip"]):
        try:
            r = subprocess.run(cmd, check=True, timeout=900, capture_output=True,
                               text=True)
            return True
        except subprocess.CalledProcessError as e:
            print("download fallback failed for", ref, "rc=", e.returncode)
            print("  stdout:", (e.stdout or "").strip()[-500:])
            print("  stderr:", (e.stderr or "").strip()[-500:])
        except Exception as e:
            print("download fallback failed for", ref, ":", e)
    return False


IN_DOMAIN = None
# The attached dataset mounts nested under /kaggle/input/datasets/<owner>/<slug>/
# (NOT /kaggle/input/<slug>/), so the search must be recursive. We look for any
# directory that has both train/images and val/images (the dataset root).
for img_dir in glob.glob("/kaggle/input/**/train/images", recursive=True):
    root = os.path.dirname(os.path.dirname(img_dir))
    if os.path.isdir(os.path.join(root, "val", "images")):
        IN_DOMAIN = root
        print("FOUND attached in-domain dataset at:", root)
        break
if IN_DOMAIN is None:
    import zipfile
    zips = (glob.glob("/kaggle/input/**/train.zip", recursive=True)
            + glob.glob("/kaggle/input/**/val.zip", recursive=True))
    if zips:
        IN_DOMAIN = "/kaggle/working/in_domain"
        for zp in zips:
            with zipfile.ZipFile(zp) as z:
                z.extractall(IN_DOMAIN)
            print("EXTRACTED:", zp, "->", IN_DOMAIN)
if IN_DOMAIN is None:
    if _download_dataset("lufre1/shrimp-in-domain-shrimp-snail-416",
                         "/kaggle/working/in_domain") \
       and os.path.isdir("/kaggle/working/in_domain/train/images"):
        IN_DOMAIN = "/kaggle/working/in_domain"
if IN_DOMAIN is None:
    raise SystemExit(
        "In-domain dataset not found (attached inputs listed above). Fix: "
        "Add Input -> Datasets -> lufre1/shrimp-in-domain-shrimp-snail-416 "
        "in the notebook UI.")
print("IN_DOMAIN:", IN_DOMAIN)

V1_WEIGHTS = None
for cand in glob.glob("/kaggle/input/**/best.pt", recursive=True):
    V1_WEIGHTS = cand
    break
if V1_WEIGHTS is None:
    wdir = "/kaggle/working/weights_v1"
    if _download_dataset("lufre1/shrimp-weights-416", wdir) \
       and os.path.isfile(os.path.join(wdir, "best.pt")):
        V1_WEIGHTS = os.path.join(wdir, "best.pt")
if V1_WEIGHTS is None:
    raise SystemExit(
        "v1 weights not found (attached inputs listed above). Fix: Add Input "
        "-> Datasets -> lufre1/shrimp-weights-416 in the notebook UI.")
print("V1_WEIGHTS:", V1_WEIGHTS)

# --- 4) Build merged dataset (symlinked, so we don't copy gigabytes) ---
merged = "/kaggle/working/merged"
for split, src_img, src_lbl in (
    ("train", os.path.join(IN_DOMAIN, "train", "images"), os.path.join(IN_DOMAIN, "train", "labels")),
    ("val",   os.path.join(IN_DOMAIN, "val", "images"),   os.path.join(IN_DOMAIN, "val", "labels")),
):
    os.makedirs(os.path.join(merged, "images", split), exist_ok=True)
    os.makedirs(os.path.join(merged, "labels", split), exist_ok=True)

def link_split(split, img_dir, lbl_dir, prefix):
    n_img = n_lbl = 0
    for i, imgf in enumerate(sorted(glob.glob(os.path.join(img_dir, "*")))):
        stem = os.path.splitext(os.path.basename(imgf))[0]
        dst = os.path.join(merged, "images", split, f"{prefix}_{stem}.jpg")
        os.symlink(imgf, dst)
        n_img += 1
        lb = None
        for ext in ("txt", "yml"):
            c = os.path.join(lbl_dir, stem + "." + ext)
            if os.path.exists(c):
                lb = c
                break
        d = os.path.join(merged, "labels", split, f"{prefix}_{stem}.txt")
        if lb is not None:
            os.symlink(lb, d)
            n_lbl += 1
        # else: unlabeled image => background (no label file), intentional
    print(f"merged split '{split}' from {prefix}: {n_img} images, {n_lbl} labels")

# Out-of-domain shrimp data (train+valid both count as train; test stays
# unused, it's out-of-domain and would only mask overfitting). Both datasets
# are already remapped to class 0 (red_shrimp).
for proj, dirs in RF_DIRS.items():
    if "train" in dirs:
        img_dir, lbl_dir = dirs["train"]
        link_split("train", img_dir, lbl_dir, proj[:3])
    if "train" in dirs and "valid" in dirs:
        img_dir, lbl_dir = dirs["valid"]
        link_split("train", img_dir, lbl_dir, proj[:3] + "val")
# In-domain data (val = in-domain val, so the reported metrics are the ones
# that matter for the live camera). Class 0 = red_shrimp, class 1 = snail.
link_split("train", os.path.join(IN_DOMAIN, "train", "images"),
           os.path.join(IN_DOMAIN, "train", "labels"), "in")
link_split("val", os.path.join(IN_DOMAIN, "val", "images"),
           os.path.join(IN_DOMAIN, "val", "labels"), "in")

with open(os.path.join(merged, "data.yaml"), "w") as f:
    yaml.safe_dump({
        "names": ["red_shrimp", "snail"],
        "nc": 2,
        "path": os.path.abspath(merged),
        "train": "images/train",
        "val": "images/val",
    }, f)
print(open(os.path.join(merged, "data.yaml")).read())

# --- 5) Fine-tune from v1 weights on the merged set ---
from ultralytics import YOLO

model = YOLO(V1_WEIGHTS)
model.train(
    data=os.path.join(merged, "data.yaml"),
    # imgsz matches the live tiler's per-tile inference resolution
    # (shrimp_tiled.IMGSZ = 416 for the 8x1 model). The in-domain data is
    # already tiled ROI crops at ~400x576 (8x1 layout), so the model sees
    # inputs identical to inference.
    imgsz=416,
    epochs=100,
    batch=32,
    device=0,
    workers=2,
    patience=30,
    # Augmentations (2026-09-29): mosaic + copy_paste are enabled to boost
    # small-object instance density (the back-of-tank shrimp are tiny and
    # sparse); copy_paste pastes small shrimp crops onto backgrounds, the
    # single best lever for tiny-object recall. Mild degrees for rotation
    # robustness. close_mosaic un-mosaics the final epochs to stabilize.
    # hsv/fliplr/scale/translate stay conservative; perspective stays off
    # (it distorts small boxes badly).
    hsv_h=0.015,
    hsv_s=0.4,
    hsv_v=0.4,
    fliplr=0.5,
    scale=0.5,
    translate=0.1,
    mosaic=0.5,
    close_mosaic=10,
    copy_paste=0.4,
    degrees=5,
    perspective=0.0,
    # Slightly lower LR for the small dataset + cosine schedule to stabilize
    # the end-of-run val jitter seen in the previous run's results.csv.
    lr0=0.005,
    cos_lr=True,
    project="/kaggle/working/runs",
    name="shrimp_v2",
)

# --- 6) Persist best.pt + results.csv to /kaggle/working (the downloadable dir) ---
best = "/kaggle/working/runs/shrimp_v2/weights/best.pt"
if os.path.exists(best):
    shutil.copy(best, "/kaggle/working/best.pt")
    print("BEST_PT_SAVED /kaggle/working/best.pt, size=",
          round(os.path.getsize(best) / 1e6, 2), "MB", flush=True)
else:
    raise SystemExit("best.pt not found")

csv = "/kaggle/working/runs/shrimp_v2/results.csv"
if os.path.exists(csv):
    shutil.copy(csv, "/kaggle/working/results.csv")

# Clean working dir so the download stays tiny (keep the persisted outputs)
for f in os.listdir("/kaggle/working"):
    if f in ("merged", "best.pt", "results.csv"):
        continue
    p = os.path.join("/kaggle/working", f)
    shutil.rmtree(p, ignore_errors=True)
    if not os.path.isdir(p):
        try:
            os.remove(p)
        except OSError:
            pass
print("FINAL_OUTPUT:", sorted(os.listdir("/kaggle/working")), flush=True)
print("DONE")
