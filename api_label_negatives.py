"""API endpoints for hard negative labeling via the dashboard."""

import os
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

# Configuration — matches pack_dataset.py conventions
BASE_DIR = Path("/home/pi/Desktop/camera")
NEGATIVES_DIR = BASE_DIR / "shrimp_mined_neg"  # already exists in repo
THUMB_DIR = NEGATIVES_DIR / "thumbs"


def _ensure_dirs():
    """Create directories if they don't exist."""
    (THUMB_DIR).mkdir(parents=True, exist_ok=True)
    for split in ("train", "val"):
        (NEGATIVES_DIR / split / "images").mkdir(parents=True, exist_ok=True)
        (NEGATIVES_DIR / split / "labels").mkdir(parents=True, exist_ok=True)


def _get_sample_path(sample_id: str) -> Path | None:
    """Resolve a sample ID (UUID or path-based ID) to a full image path."""
    # Try path-style ID first (e.g., "frame_12345_crop_7")
    candidate = NEGATIVES_DIR / f"train/images/{sample_id}.jpg"
    if candidate.exists():
        return candidate

    # Try UUID-style lookup via a manifest file
    manifest = NEGATIVES_DIR / "negatives_manifest.json"
    if not manifest.exists():
        return None

    with open(manifest, "r") as f:
        entries = json.load(f)

    for entry in entries:
        if entry["id"] == sample_id:
            return Path(entry.get("image_path", ""))

    return None


def _store_thumbnail(image_path: Path, thumb_dir: Path = THUMB_DIR):
    """Create a small thumbnail copy."""
    thumb = (thumb_dir / f"thumb_{image_path.name}.jpg")
    if thumb.exists():
        return

    import numpy as np
    from PIL import Image

    img = Image.open(image_path)
    width, height = img.size
    scale = min(200.0 / max(width, height), 1.0)  # fit within 200px on long side
    new_size = (int(width * scale), int(height * scale))
    img.thumbnail(new_size, Image.Resampling.LANCZOS)

    thumb.parent.mkdir(parents=True, exist_ok=True)
    img.save(thumb, "JPEG", quality=85)


def _accept_sample(sample_id: str):
    """Move the sample into the train split."""
    src = NEGATIVES_DIR / f"train/images/{sample_id}.jpg"
    if not src.exists():
        return False

    dst = (NEGATIVES_DIR / "shrimp_dataset" / "raw" / "images") / f"{sample_id}.jpg"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    return True


def _reject_sample(sample_id: str):
    """Move the sample into the val split (hard negative)."""
    src = NEGATIVES_DIR / f"train/images/{sample_id}.jpg"
    if not src.exists():
        return False

    dst = (NEGATIVES_DIR / "val" / "images") / f"{sample_id}.jpg"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    # Create a dummy label file so it won't be mislabeled during eval
    lbl_path = (NEGATIVES_DIR / "val/labels") / f"{sample_id}.txt"
    lbl_path.parent.mkdir(parents=True, exist_ok=True)

    with open(lbl_path, "w") as f:
        f.write(f"{sample_id} 0.0\n")  # no boxes → treated as negative at eval time

    return True


def _get_negative_samples(limit: int | None = None):
    """List pending samples in the train folder."""
    images_dir = NEGATIVES_DIR / "train" / "images"
    if not images_dir.exists():
        return []

    files = sorted(images_dir.glob("*.jpg"))[:limit]
    samples = []
    for fpath in files:
        stat = fpath.stat()
        samples.append({
            "id": fpath.stem,  # filename without extension
            "image_path": str(fpath),
            "width": stat.st_size,
            "height": 1024,  # placeholder; actual height is unknown until loaded
            "timestamp": datetime.fromtimestamp(stat.st_mtime, tz=timezone.utc).isoformat(),
        })

    return samples


@app.route("/api/label-negatives", methods=["GET"])
def list_negatives():
    """List pending negative samples for labeling."""
    _ensure_dirs()

    limit = 200
    total = len(list(NEGATIVES_DIR.glob("train/images/*.jpg")))
    accepted = sum(len(p.iterdir()) for p in (NEGATIVES_DIR / "shrimp_dataset" / "raw").glob("*") if (p/"images").exists() and (p/"images").is_dir())
    rejected = 0

    # Rejected = samples already moved to val/images
    rejected = len(list((NEGATIVES_DIR / "val" / "images").glob("*.jpg")))

    try:
        samples = _get_negative_samples(limit=limit)
        # Compute suggested label from detection results (if any exist for this crop)
        sample_ids = {s["id"] for s in samples}
        model_dir = BASE_DIR / "shrimp_tiled" / "models" / "shrimp_red_n.pt"

        if model_dir.exists():
            import ultralytics
            from PIL import Image as PILImage
            from torchvision.transforms.functional import crop, resize, to_tensor
            from typing import Optional

            detector = None
            try:
                detector = ultralytics.YOLO(str(model_dir))
            except Exception:
                pass  # model not loaded yet; skip suggestion

            def detect_in_crop(img_path: Path) -> list[str]:
                """Detect and return a sorted list of class names present."""
                if detector is None or not detector.model.pt:
                    return ["unknown"]

                img = PILImage.open(str(img_path))
                crop_size = (512, 768)  # model tile size for shrimp_red_n
                cropped = crop(img.crop(0, 0), 0, 0) if img.mode in ("RGBA", "P") else img

                try:
                    dets = detector(cropped, conf=0.45)[0].boxes.cpu().numpy()
                except Exception:
                    return ["unknown"]

                results = []
                for box in dets:
                    cls_idx = int(box[1])
                    x1y1x2y2 = (float(box[0]), float(box[2]), float(box[3]), float(box[4]))
                    iw, ih = x1y2 - x1y1
                    aspect_ratio = iw / ih if ih > 0 else 1.0

                    # Filter out non-shrimp classes and implausible aspect ratios for shrimp
                    cls_name = detector.names.get(cls_idx, "?")
                    if cls_idx == 78:  # shrimp class index (from your yolov8n.yaml)
                        results.append("shrimp")
                    elif cls_name not in ("snail", "shell fragment", "sand grain", "algae"):
                        results.append(f"{cls_idx}")

                return sorted(results) if len(results) > 1 else ["unknown"]

        # Apply suggestions only when a model is available
        for s in samples:
            sample_id = s["id"].split("_")[-1] if "_" in s["id"] else s["id"]
            suggestion = detect_in_crop(Path(s["image_path"]))[0] if detector and len(samples) > 0 else "unknown"
            s["suggested_label"] = suggestion

    except Exception:
        samples = []

    return {
        "total": total,
        "accepted": accepted,
        "rejected": rejected,
        "samples": samples,
    }


@app.route("/api/label-negatives", methods=["POST"])
def apply_label():
    """Accept or reject a single negative sample."""
    _ensure_dirs()

    data = request.get_json(silent=True) or {}
    sample_id = data.get("sample_id")
    decision = data.get("decision")  # "positive" or "negative"

    if not sample_id:
        return {"error": "Missing sample_id"}, 400

    path = _get_sample_path(sample_id)
    if not path:
        return {"error": f"No such negative sample: {sample_id}"}, 404

    decision_lower = decision.lower() if isinstance(decision, str) else None

    # If the model was never loaded and no suggestion is available, default to "negative"
    # (i.e., treat as hard negative / background). This avoids labeling crops that
    # genuinely contain shrimp when there's no detector available.
    if decision_lower not in ("positive", "negative"):
        decision_lower = "negative"

    if decision_lower == "positive":
        success = _accept_sample(sample_id)
    else:
        success = _reject_sample(sample_id)

    if success:
        return {"message": f"Sample {sample_id} moved to {'val' if decision_lower=='negative' else 'train'} split"}
    else:
        return {"error": "Source file not found"}, 404


if __name__ == "__main__":
    _ensure_dirs()
    app.run(host="127.0.0.1", port=5050)
