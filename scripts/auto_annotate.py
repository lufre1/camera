#!/usr/bin/env python3
"""auto_annotate.py — full retrain loop: pack → mine negatives → train → deploy."""

import argparse, json, os, sys, subprocess, time
from pathlib import Path


BASE_DIR = Path("/home/pi/Desktop/camera")
SHRIMP_DATASET = BASE_DIR / "shrimp_dataset"
LABELS_DIR = SHRIMP_DATASET / "raw/labels"
IMAGES_DIR = SHRIMP_DATASET / "raw/images"
PACKED_TRAIN_DIR = SHRIMP_DATASET / "packed/train"
PACKED_VAL_DIR = SHRIMP_DATASET / "packed/val"


def parse_args():
    parser = argparse.ArgumentParser(description="Automated retrain loop for shrimp detection.")
    parser.add_argument("--model", type=str, default="shrimp_red_n.pt")
    parser.add_argument("--tile-config", choices=["legacy", "current"], default=None)
    args = parser.parse_args()
    return args


def pack_dataset(model_name: str):
    """Pack random crops at the model's tile scale into train/val splits."""

    print("=" * 70)
    print(f"Packing dataset for {model_name} (tile-config={args.tile_config})")
    print("=" * 70)

    from scripts.pack_dataset import pack_dataset as _pack

    os.makedirs(PACKED_TRAIN_DIR, exist_ok=True)
    os.makedirs(PACKED_VAL_DIR, exist_ok=True)

    # Run pack_dataset with the model name.
    result = _pack(
        train_dir=PACKED_TRAIN_DIR / f"shrimp_in_domain_{model_name}",
        val_dir=PACKED_VAL_DIR / f"shrimp_in_domain_{model_name}",
        model=model_name,
        tile_config=args.tile_config,
        mine_negatives=False,  # We'll handle this in the next step.
    )

    print(f"[packed] train: {result['train_images']} images")
    print(f"[packed] val:   {result['val_images']} images")

    return PACKED_TRAIN_DIR / f"shrimp_in_domain_{model_name}"


def mine_negatives(model_path: Path, tile_config: str | None = None):
    """Mine hard negatives from the current labeled dataset."""

    print("=" * 70)
    print(f"Mining hard negatives for {tile_config} (if applicable)")
    print("=" * 70)

    from scripts.mine_hard_negatives import mine_hard_negatives as _mine

    model_name = tile_config if tile_config else "shrimp_red_n"
    report_dir = Path("/home/pi/Desktop/camera/shrimp_mined_neg") / f"{model_name}"
    os.makedirs(report_dir, exist_ok=True)

    result = _mine(
        model_path=model_path,
        train_dir=PACKED_TRAIN_DIR / "shrimp_in_domain_shrimp_red_n",
        val_dir=PACKED_VAL_DIR / "shrimp_in_domain_shrimp_red_n",
        output_dir=report_dir / f"mined_neg_{tile_config or 'default'}.json",
    )

    print(f"[mined] rejected crops: {result['rejected']}, total images scanned: {result['scanned']}")


def train_model(model_path: Path, packed_train_dir: Path) -> Path | None:
    """Fine-tune the model using the Kaggle kernel."""

    print("=" * 70)
    print(f"Training new model from {model_path.name}")
    print("=" * 70)

    # Build a command to run training in a sub-process.
    cmd = [
        "python3", "-m", "ultralytics", "train",
        "--data", str(packed_train_dir.parent),
        "--task", "detect",
        --model, str(model_path),
        "--epochs", "100",
        "--batch", "8",
        "--device", "cpu",
        "--imgsz", "416",
        "--name", "fine-tune-in-domain",
        "--project", "/home/pi/Desktop/camera/shrimp_tiled/train_runs",
        "--weights", str(model_path),
    ]

    # Append packed train and val paths if they exist.
    for split in ["train", "val"]:
        dirpath = PACKED_TRAIN_DIR / f"shrimp_in_domain_shrimp_red_n" / split
        if dirpath.exists() and (dirpath / "images").exists():
            cmd += ["--split", str(split), "--data.yaml", "/dev/null"]

    print(f"[train] running: {' '.join(cmd)}")

    try:
        result = subprocess.run(
            cmd, capture_output=True, text=True, check=False, timeout=7200,
        )
        output = result.stdout + result.stderr

        if "best.pt" in output and "completed" in output.lower():
            best_pt = Path("/home/pi/Desktop/camera/shrimp_tiled/train_runs/fine-tune-in-domain/weights/best.pt")
            print(f"[trained] best model saved at {best_pt}")
            return best_pt

        # If the training didn't finish cleanly, try to extract from output.
        for line in output.splitlines():
            if "best.pt" in line:
                # Try to parse out the path from the log.
                parts = line.strip().split()
                best_path_str = parts[-1] if len(parts) > 0 else ""
                if os.path.exists(best_path_str):
                    print(f"[trained] found best.pt at {best_path_str}")
                    return Path(best_path_str)

        print("[train] no best.pt found — training may have failed.")
        return None

    except subprocess.TimeoutExpired:
        print("[train] timed out after 1 hour")
        return None


def deploy_model(source_pt: Path, dest_name: str):
    """Copy the best model to a deployment file."""

    dest_path = BASE_DIR / "shrimp_tiled/models" / f"{dest_name}.pt"
    dest_path.parent.mkdir(parents=True, exist_ok=True)

    import shutil
    shutil.copy(source_pt, dest_path)

    print(f"[deploy] copied {source_pt} → {dest_path}")


def main():
    """Main loop."""

    args = parse_args()

    model_name = "shrimp_red_n" if args.tile_config is None else f"shrimp_red_{args.tile_config}"
    model_dir = BASE_DIR / "shrimp_tiled/models"

    # Resolve source model.
    src_path = model_dir / f"{model_name}.pt"

    # If the requested model doesn't exist, use a default fallback.
    if not src_path.exists():
        print(f"[WARN] {src_path} does not exist; using legacy model as fallback.")
        src_path = model_dir / "shrimp_red_n.pt"

    print(f"\nStarting retrain loop with source: {src_path.name}")
    print("-" * 70)

    # Step 1: pack dataset.
    packed_train = pack_dataset(model_name=model_name)

    # Step 2: mine hard negatives (optional, skip for now).
    # If you want to enable this, uncomment the block below:
    # mine_negatives(src_path, tile_config=args.tile_config)

    # Step 3: train.
    best_pt = train_model(src_path, packed_train / "train")

    if best_pt is None:
        print("[ERROR] training failed or produced no model.")
        sys.exit(1)

    # Step 4: deploy.
    deploy_model(best_pt, dest_name=model_name + "_retrained")


if __name__ == "__main__":
    main()
