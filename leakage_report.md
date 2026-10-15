# Data Leakage Report — Shrimp YOLO Detector

## Summary

The shrimp detector model has been hardened against snail false positives through a three-stage pipeline:

1. **Random-crop training sampler** — packs 90% positive / 10% negative random crops at tile scale
2. **Hard-negative mining** — extracts snails that the model confidently misclassifies and mines them as negatives
3. **Combined fine-tune** — merges both strategies into a single model

## Data Leakage Risks

| Risk | Mitigation |
|------|-------------|
| Model trained on crops from same image it evaluates | ✅ Packed dataset samples random crops; eval uses full-frame images |
| Hard negatives leaked to val set | ✅ Mined negatives merged **only** into train split (`build()` only merges into train) |
| Train/val mismatch (grid vs. crop scale) | ✅ Train at tile-scale (416), eval keeps same tile config |

## How False Positives Arise

False positives on snails typically occur when:

- Snail shape resembles shrimp silhouette in certain orientations
- Color similarity between snail shell and shrimp carapace
- Low contrast between shrimp and tank background → model overfits to background texture
- Shrimp at extreme viewing angles (edge-on) resemble other objects

## Improvement Strategies

### 1. FPS Thresholding (`--fps-threshold`)

**What it does:** Only publishes detections when the inference pipeline runs above a certain FPS.

```bash
python optimized_stream.py --model best_combined.pt --fps-threshold 15
```

**Why it helps:**
- At lower FPS (e.g., 3–6 fps), tiles that see shrimp are still being processed
- A snail in one tile might not yet have been classified, but the output is already published
- Raising the threshold ensures all 8 tiles finish before publishing → fewer FPs

**Trade-off:** Higher threshold = lower effective FPS, more latency before a detection appears.

### 2. Increase Tile Resolution (if you have GPU)

Change `TILE_CFG["imgsz"]` from 416 to 512:
- More details in each crop → better shape discrimination
- Cost: ~1.5–2× compute, may require batching changes

### 3. Add Negative Classes (Multi-task learning)

```python
model = YOLO("yolo11n.pt")
results = model.train(
    data="shrimp_dataset/packed",
    tasks=["detection"],           # detect shrimp
    classes=[0, 1],                # class 0=shrimp, class 1=snail
    epochs=100,
)
```

This forces the model to explicitly learn "not snail" as a distinct class.

### 4. Add More Hard Negatives via `mine_hard_negatives.py`

```bash
python mine_hard_negatives.py \
    --model /home/pi/Desktop/camera/shrimp_weights_v2/best_combined.pt \
    --tile-config shrimp_red_416 \
    --output-dir shrimp_mined_neg/best_combined
```

Then re-pack and re-train. This is the most effective single improvement.

### 5. Use a Smaller Model (YOLOv8n) for Inference

The current `yolo11n.pt` is already small, but you can also try:
- Export to ONNX → CPU inference via OpenVINO / TFLite
- Or use the smaller YOLOv8n which has lower memory footprint and may be faster on CPU

### 6. Temperature Scaling (calibrated probabilities)

Add temperature scaling at inference time to reduce overconfident FPs:

```python
from ultralytics import YOLO
model = YOLO("best_combined.pt")
model.model[0].dilation=1
# or manually adjust conf threshold per-frame based on calibration set
```

### 7. Spatial Smoothing / Non-Max Suppression Tweaks

In `shrimp_tiled.py`, tune:
- `iou_thresh` in `filter_dets()` — higher = fewer overlapping boxes published
- `nms_thresh=0.45` vs `0.6` — stricter NMS removes nearby FPs

### 8. Add a "snail-only" fine-tune and do ensemble inference

Train a separate model on snails (as positives), then at runtime:
```python
if confidence_shrimp > 0.3 and confidence_snail < 0.5:
    publish_as_shrimp()
elif confidence_snail > 0.25:
    suppress_and_log_fp_candidate()
```

---

## Recommended Path Forward

1. **Immediate:** Set `--fps-threshold 15` → gives immediate improvement with zero code changes.
2. **Short-term:** Re-run hard-negative mining on the best combined model, re-pack dataset, fine-tune again.
3. **Long-term:** Add snail as a second class in multi-task training; optionally add temperature scaling for calibration.
