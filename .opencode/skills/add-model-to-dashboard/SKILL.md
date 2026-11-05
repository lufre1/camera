---
name: add-model-to-dashboard
description: Use when a new .pt model must be selectable in the live-stream UI — register its tiling profile in shrimp_tiled.MODEL_CONFIGS, add it to the switch_model allowed list and the model dropdown in optimized_stream.py.
---

# Add a model to the dashboard / live stream

"Dashboard" = the `optimized_stream.py` web UI (model-switch dropdown +
`/label` page). A new model must be wired in **three** places, then the
service restarted.

## Runbook

1. `shrimp_tiled.py` — add an entry to `MODEL_CONFIGS` (near line 143).
   Key = the bare filename (e.g. `shrimp_snail_4tile_v2.pt`). All 8 fields, at the
   layout/resolution the model was TRAINED at:
   `ROI_TL, ROI_BR, TILE_COLS, TILE_ROWS, TILE_OVERLAP, IMGSZ, CONF_BY_SIZE,
   MOTION_GATE_TINY_MAX`.
   (Models trained with the 416 packer: 8x2 @ IMGSZ 416.)
   If the model's geometry differs from the generic path (e.g. an edge trim),
   also add the `TRIM` field (fraction cut from each frame edge before
   ROI+tiling) and a dedicated detect function registered in
   `shrimp_tiled.DETECT_BY_MODEL` (see the "Dedicated inference convention"
   in AGENTS.md). `detect_for()` dispatches to it; eval/mining/CLI use
   `detect_for`.
2. `optimized_stream.py` `switch_model()` (near line 1661) — add the filename
   to the hardcoded allowed list.
3. `optimized_stream.py` (near lines 463-467) — add an
   `<option value="<file>.pt">Label</option>` to the model dropdown.
4. `sudo systemctl restart python_camera_stream.service` (or switch via the
   UI, which calls `set_config` on demand).

## Verify

- `SHRIMP_MODELS` (derived from `MODEL_CONFIGS` keys, `optimized_stream.py:42`)
  includes the new name.
- After switching, the service log shows NO `set_config` "no config for model"
  fallback warning (unknown names silently fall back to the default profile).
- The model appears in the dropdown and detection boxes render on the stream.

## Gotchas

- Train/infer layout mismatch silently degrades detection: the legacy model
  got swept to 416 while trained at 512, and the 8x1 model produced confident
  left/right FPs when run at 8x2. Always register the profile the model was
  actually trained at.
- Inference is CPU-only (torch 2.7.0+cpu). Do NOT batch tiles into one
  `model()` call — it is slower on this CPU.
- `dashboard.py` (standalone Flask) loads from `shrimp_weights_v2/` via a
  different path — out of scope unless explicitly requested.
