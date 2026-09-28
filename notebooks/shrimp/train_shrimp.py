# Kaggle Notebook: fine-tune YOLO on Roboflow dwarf-shrimp-detection-dataset v11
# Run on a Kaggle GPU (T4) with internet enabled. Set ROBOFLOW_API_KEY as a Kaggle
# notebook Secret (Settings -> Secrets -> ROBOFLOW_API_KEY) before running.

import os
import sys
import glob
import shutil
import subprocess

# --- 1) Dependencies (Kaggle has internet enabled) ---
subprocess.run([sys.executable, "-m", "pip", "install", "-q",
                "ultralytics", "roboflow", "pyyaml"], check=True)

# IMPORTANT: run in /kaggle/working so the downloaded dataset does NOT land in
# /kaggle/output (only best.pt + results.csv should be persisted there).
os.makedirs("/kaggle/working", exist_ok=True)
os.chdir("/kaggle/working")

ROBOFLOW_API_KEY = os.environ.get("ROBOFLOW_API_KEY")
if not ROBOFLOW_API_KEY:
    raise SystemExit("ROBOFLOW_API_KEY env var is not set. Add it as a Kaggle Secret.")

WORKSPACE = "dee-dee-b9kev"
PROJECT = "dwarf-shrimp-detection-dataset"
VERSION = 11

# --- 2) Download Roboflow dataset v11 (YOLOv8 format) ---
from roboflow import Roboflow
rf = Roboflow(api_key=ROBOFLOW_API_KEY)
project = rf.workspace(WORKSPACE).project(PROJECT)
version = project.version(VERSION)
version.download("yolov8")

ds_root = f"{PROJECT}-{VERSION}"
# Locate the downloaded data.yaml robustly (roboflow nests it under <Project>--<Version>/yolov8/).
import glob
cands = glob.glob(os.path.join("/kaggle/working", "**", "data.yaml"), recursive=True)
if not cands:
    cands = glob.glob(os.path.join(".", "**", "data.yaml"), recursive=True)
if not cands:
    raise SystemExit("Could not find the downloaded data.yaml")
yaml_path = cands[0]
ds_root = os.path.dirname(yaml_path)
print("DOWNLOADED_TO:", ds_root)
print("YAML:", yaml_path)
print("--- original data.yaml ---")
print(open(yaml_path).read())

# --- 3) Remap all classes to a single class 0 'red_shrimp' (nc=1) ---
import yaml

def remap_label(path: str) -> None:
    out = []
    for line in open(path):
        parts = line.split()
        if len(parts) >= 5:
            parts[0] = "0"
            out.append(" ".join(parts))
    with open(path, "w") as f:
        f.write("\n".join(out) + "\n")

for split in ("train", "valid", "test"):
    labels_dir = os.path.join(ds_root, "labels", split)
    if os.path.isdir(labels_dir):
        n = 0
        for f in glob.glob(os.path.join(labels_dir, "*.txt")):
            remap_label(f)
            n += 1
        print(f"remapped {n} label files in split '{split}'")

with open(yaml_path) as f:
    cfg = yaml.safe_load(f)
print("ORIGINAL_CLASSES:", cfg.get("names"))
cfg["names"] = ["red_shrimp"]
cfg["nc"] = 1
cfg["path"] = os.path.abspath(ds_root)
with open(yaml_path, "w") as f:
    yaml.safe_dump(cfg, f)
print("--- final data.yaml ---")
print(open(yaml_path).read())

# --- 4) Train YOLO on GPU ---
from ultralytics import YOLO
model = YOLO("yolo11n.pt")
model.train(
    data=yaml_path,
    imgsz=640,
    epochs=150,
    batch=32,
    device=0,
    workers=2,
    patience=50,
    project="/kaggle/working/runs",
    name="shrimp",
)

# --- 5) Capture best weights + metrics; strip everything else so the kernel
# output download is tiny and guaranteed to contain best.pt ---
import glob as _glob

best = "/kaggle/working/runs/shrimp/weights/best.pt"
os.makedirs("/kaggle/output", exist_ok=True)
if os.path.exists(best):
    shutil.copy(best, "/kaggle/output/best.pt")
    shutil.copy(best, "/kaggle/working/best.pt")
    print("BEST_PT_SAVED /kaggle/output + /kaggle/working, size=",
          round(os.path.getsize(best)/1e6, 2), "MB", flush=True)
else:
    print("WARNING: best.pt not found at", best, flush=True)

csv = "/kaggle/working/runs/shrimp/results.csv"
if os.path.exists(csv):
    shutil.copy(csv, "/kaggle/output/results.csv")
    shutil.copy(csv, "/kaggle/working/results.csv")
    print("RESULTS_CSV_SAVED", flush=True)

def _clean(prefix, keep):
    for f in _glob.glob(prefix + "/*"):
        b = os.path.basename(f)
        if b in keep:
            continue
        if os.path.isdir(f):
            shutil.rmtree(f, ignore_errors=True)
        else:
            try:
                os.remove(f)
            except OSError:
                pass

keep = {"best.pt", "results.csv"}
_clean("/kaggle/output", keep)
_clean("/kaggle/working", keep)
print("FINAL_OUTPUT:", sorted(os.listdir("/kaggle/output")), flush=True)
print("FINAL_WORKING:", sorted(os.listdir("/kaggle/working")), flush=True)
print("DONE")
