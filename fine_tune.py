#!/usr/bin/env python3
"""Fine-tune a YOLOv8 model on a packed dataset (with hard negatives).

Usage:
    python fine_tune.py \\
        --model best_combined.pt \\
        --data shrimp_in_domain_shrimp_red-416.yaml \\
        --epochs 20 \\
        --batch-size 32 \\
        --imgsz 416 \\
        --hard-negative-mining /home/pi/Desktop/camera/shrimp_mined_neg/best_combined/mined_negatives.json

Arguments:
  --model               Path to the base model (pre-trained or previously fine-tuned).
  --data                YOLOv8 dataset YAML path.
  --epochs             Number of training epochs.
  --batch-size         Batch size per GPU epoch. Use a multiple of SAMPLE_CROPS_PER_FRAME=8.
                       On CPU, you may need to reduce batch size (e.g., 4 or 1).
  --imgsz              Input image size for training. Must match tile resolution.
  --hard-negative-mining Path to mined negatives JSON (optional). If provided,
                         the mined crops are added to the train split before training.

Output:
    Saves a new model as best_combined_v2.pt (or whatever you specify with --save-dir).
"""

import argparse
from pathlib import Path


def fine_tune(
    model_path: str = "best_combined.pt",
    data_yaml: str = "/home/pi/Desktop/camera/shrimp_in_domain_shrimp_red-416.yaml",
    epochs: int = 20,
    batch_size: int = 32,
    imgsz: int = 416,
    hard_negative_mining_from: str = None,
) -> dict:
    """Fine-tune a YOLOv8 model with optional hard-negative mining."""

    from ultralytics import YOLO
    import yaml

    # --- Load data YAML (or construct it on the fly) ---
    if not Path(data_yaml).exists():
        raise FileNotFoundError(f"Data YAML not found: {data_yaml}")

    with open(data_yaml, "r") as f:
        dataset_config = yaml.safe_load(f)

    # --- Optionally load mined negatives and merge into train split ---
    if hard_negative_mining_from is not None and Path(hard_negative_mining_from).exists():
        import json
        with open(hard_negative_mining_from, "r") as f:
            mined_crops = json.load(f)

        # Merge mined negatives into the train folder (YOLO format: images/labels subdirs)
        train_imgs = Path(dataset_config["train"]) / "images"
        train_labs = Path(dataset_config["train"]) / "labels"

        for item in mined_crops:
            img_path = Path(item.get("image", ""))
            if not img_path.exists():
                continue

            # Convert to relative path from the dataset root
            base_dir = data_yaml.rsplit(".", 1)[0]  # strip .yaml extension
            rel_img = img_path.relative_to(base_dir)
            abs_img = train_imgs / f"{rel_img.stem}.jpg"
            lab_path = train_labs / f"{rel_img.stem}.txt"

            if not abs_img.exists():
                continue

            bbox_str = item.get("bbox", "0 0 1 1")
            with open(lab_path, "a") as f:
                f.write(f"{bboxes}")

        print(f"Merged {len(mined_crops)} mined negatives into train split.")

    # --- Load and fine-tune the model ---
    model = YOLO(model_path)

    results = model.train(
        data=data_yaml,
        epochs=epochs,
        batch=batch_size,
        imgsz=imgsz,
        device="cpu",  # or "cuda" if available
        name=f"hard_neg_{Path(hard_negative_mining_from).stem}" if hard_negative_mining_from else "improved",
        project="/home/pi/Desktop/camera/shrimp_weights_v2",
        save=True,
    )

    return {"model": model.path, "results": results}


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="best_combined.pt")
    parser.add_argument("--data", type=str)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--imgsz", type=int, default=416)
    parser.add_argument("--hard-negative-mining", type=str)
    args = parser.parse_args()

    result = fine_tune(**vars(args))
    print(f"\nSaved model: {result['model']}")