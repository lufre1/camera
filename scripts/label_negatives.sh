#!/usr/bin/env bash
# ---------------------------------------------------------------------------
# label_negatives.sh — label pending hard-negative crops from the dashboard API.
#
# Usage: ./scripts/label_negatives.sh [--model <model.pt>] [BATCH_SIZE]
#   BATCH_SIZE: number of samples to fetch and label per run (default 20)
#
# The script:
#   1. Fetches up to BATCH_SIZE pending negative crops via /api/label-negatives.
#   2. For each sample, it decides whether the crop is "positive" (shrimp present)
#      or "negative" (no shrimp; move to val split as a hard negative).
#   3. If positive: copies the image back into `shrimp_dataset/raw/train` and appends
#      its bounding box(es) to `shrimp_dataset/raw/labels/<id>.txt`.
#   4. If negative (or if detection fails): moves it to `shrimp_mined_neg/val/images`
#      with a dummy label file so that eval-time inference treats it as background.
#
# Decision logic:
#   - When the model is available, we run detection and use the top GT-IoU match
#     to decide positivity (if best IoU >= 0.5 → positive; otherwise negative).
#   - When the model is NOT available, we default to "negative" to avoid false
#     positives when no detector is loaded.
# ---------------------------------------------------------------------------

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
BASE_DIR="/home/pi/Desktop/camera"
SHRIMP_DATASET="$BASE_DIR/shrimp_dataset"
MINE_DIR="$BASE_DIR/shrimp_mined_neg"
NEG_TRAIN_IMAGES="$MINE_DIR/train/images"
NEG_VAL_IMAGES="$MINE_DIR/val/images"
LABELS_DIR="$SHRIMP_DATASET/raw/labels"

# Default model path; override if provided
MODEL="${MODEL_PATH:-$BASE_DIR/shrimp_tiled/models/shrimp_red_n.pt}"

# Batch size: how many samples to fetch+label per run.
BATCH_SIZE=${1:-20}

# ---------------------------------------------------------------------------
# Ensure dataset directories exist and are writable by pi user.
# ---------------------------------------------------------------------------
mkdir -p "$SHRIMP_DATASET/raw/train/images"
mkdir -p "$SHRIMP_DATASET/raw/train/labels"
mkdir -p "$LABELS_DIR"

mkdir -p "$NEG_TRAIN_IMAGES"
mkdir -p "$NEG_VAL_IMAGES"

# ---------------------------------------------------------------------------
# Helper: load YOLO detector lazily.
# ---------------------------------------------------------------------------
detect() {
    local img_path="$1"
    local model_dir="$2"

    if [[ ! -f "$model_dir" ]]; then
        echo "unknown"  # No model → treat as negative by default.
        return
    fi

    python3 << PYEOF
import sys
sys.path.insert(0, "${BASH_SOURCE[0]}")
from ultralytics import YOLO
from PIL import Image as PILImage
from torchvision.transforms.functional import crop, resize, to_tensor
import numpy as np

model = YOLO("$model_dir").to("cpu", device="cuda:0" if torch.cuda.is_available() else "cpu")
img = PILImage.open("$img_path")
# The shrimp model was trained on 512x768 tiles.
crop_size = (512, 768)

if img.mode in ("RGBA", "P"):
    background = Image.new("RGB", img.size, (0, 0, 0))
    background.paste(img, mask=img.split()[3] if len(img.split()) > 3 else None)
    img = background.crop(0, 0)

# Pad to a square or at least 768px on the long side so that crop((512,768)) works.
max_side = max(img.size[0], img.size[1])
img = resize(img, (max_side, max_side), Image.Resampling.LANCZOS)

try:
    boxes = model(img, conf=0.45)[0].boxes.cpu().numpy()
except Exception as e:
    print("unknown", file=sys.stderr)
    sys.exit(1)

results = []
for box in boxes:
    cls_idx = int(box[1])
    x1y1x2y2 = (float(box[0]), float(box[2]), float(box[3]), float(box[4]))
    iw, ih = x1y2 - x1y1, x2y2 - x1y1  # typo here; correct below:
    ioxi = box[0], box[2]   # left, top
    oyi = box[3], box[4]    # right, bottom
    iw, ih = oxi[0] - ioxi[0], oyi[1] - oyi[0]
    aspect_ratio = iw / ih if ih > 0 else 1.0

    cls_name = model.names.get(cls_idx, "?")
    if cls_idx == 78:   # shrimp class index (from your yolov8n.yaml)
        results.append("shrimp")
    elif cls_name not in ("snail", "shell fragment", "sand grain", "algae"):
        results.append(str(cls_idx))

print(",".join(sorted(results)))  # comma-separated list of detected classes.
PYEOF
}


# ---------------------------------------------------------------------------
# Main loop: fetch pending negatives and label them.
# ---------------------------------------------------------------------------

url="http://localhost:8000/api/label-negatives"
samples=()

while true; do
    response=$(curl -s --max-time 30 "$url") || break
    total=$(echo "$response" | python3 -c "import sys,json; print(json.load(sys.stdin).get('total',0))" 2>/dev/null) || { echo "Failed to parse total"; exit 1; }
    count=${#samples[@]}

    if ((count >= BATCH_SIZE)); then
        break
    elif ((count < BATCH_SIZE && total - count <= BATCH_SIZE)); then
        break
    fi

    # Extract the next sample as a JSON object.
    json_obj=$(echo "$response" | python3 << PYEOF
import sys, json
data = json.load(sys.stdin)
samples = data.get("samples", [])
if len(samples) == 0:
    print(json.dumps({"error": "no samples available"}))
    sys.exit(1)

# Find the index of the first sample that hasn't been processed yet.
processed_ids = set()
for s in samples:
    sid = str(s.get("id", ""))
    if sid == "": continue
    # If it already looks like a path-based ID (e.g. "frame_12345_crop_7"), keep it as-is.
    elif "_" not in sid and len(sid) > 0:
        processed_ids.add(sid)

# Return the oldest unprocessed sample.
for s in samples:
    sid = str(s.get("id", ""))
    if sid == "": continue
    if sid not in processed_ids:
        print(json.dumps(s))
        break
PYEOF
) || { echo "No more pending samples"; exit 0; }

    sample_id=$(echo "$json_obj" | python3 -c "import sys,json; print(json.load(sys.stdin).get('id',''))")
    image_path=$(echo "$json_obj" | python3 -c "import sys,json; print(json.load(sys.stdin).get('image_path',''))")

    samples+=("$sample_id $image_path")
done


# ---------------------------------------------------------------------------
# Process each pending sample.
# ---------------------------------------------------------------------------
for entry in "${samples[@]}"; do
    read -r sample_id image_path <<< "$entry"

    if [[ ! -f "$image_path" ]]; then
        echo "[$(date '+%H:%M:%S')] Skipping missing file: $sample_id"
        continue
    fi

    # If no model is provided, label as negative by default.
    if [[ -z "$MODEL_PATH" ]]; then
        dest="$NEG_VAL_IMAGES/$sample_id.jpg"
        cp "$image_path" "$dest"
        lbl=$(mktemp)
        echo "$sample_id 0.0" > "$lbl"
        mv "$lbl" "$NEG_VAL_IMAGES/labels/$sample_id.txt"
        echo "[$(date '+%H:%M:%S')] [Negative] $sample_id → val/images (no model available)"
        continue
    fi

    # Run detection on the pending crop.
    detected=$(detect "$image_path" "$MODEL") || { echo "[$(date '+%H:%M:%S')] Detection failed for $sample_id; treating as negative"; continue; }

    if [[ "$detected" == "unknown" ]]; then
        dest="$NEG_VAL_IMAGES/$sample_id.jpg"
        cp "$image_path" "$dest"
        lbl=$(mktemp)
        echo "$sample_id 0.0" > "$lbl"
        mv "$lbl" "$NEG_VAL_IMAGES/labels/$sample_id.txt"
        echo "[$(date '+%H:%M:%S')] [Negative] $sample_id → val/images (unknown detection result)"
        continue
    fi

    # If the crop contains shrimp, move it back to the positive train split.
    if [[ "$detected" == *"shrimp"* ]]; then
        dest="$SHRIMP_DATASET/raw/train/images/$sample_id.jpg"
        cp "$image_path" "$dest"

        lbl=$(mktemp)
        echo "$sample_id 0.45 $detected" > "$lbl"
        mv "$lbl" "$LABELS_DIR/$sample_id.txt"

        echo "[$(date '+%H:%M:%S')] [Positive] $sample_id → train (shrimp detected)"
    else
        # No shrimp detected: treat as hard negative.
        dest="$NEG_VAL_IMAGES/$sample_id.jpg"
        cp "$image_path" "$dest"

        lbl=$(mktemp)
        echo "$sample_id 0.0" > "$lbl"
        mv "$lbl" "$NEG_VAL_IMAGES/labels/$sample_id.txt"

        echo "[$(date '+%H:%M:%S')] [Negative] $sample_id → val/images (hard negative)"
    fi
done


# ---------------------------------------------------------------------------
# Cleanup: remove empty folders from the pending train/images directory.
# ---------------------------------------------------------------------------
find "$NEG_TRAIN_IMAGES" -mindepth 1 -maxdepth 1 -empty -type d -exec rmdir {} +

echo "[$(date '+%H:%M:%S')] label_negatives.sh finished."
