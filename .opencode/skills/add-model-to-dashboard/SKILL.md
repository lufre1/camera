---
name: add-model-to-dashboard
description: Use when a new .pt model must be selectable in the live-stream UI — register its tiling profile in shrimp_tiled.MODEL_CONFIGS and its display label in stream_app/state.py; the switch allowed list and dropdown are derived automatically.
---

# Add a model to the dashboard / live stream

"Dashboard" = the Flask UI (`optimized_stream.py` entrypoint, routes in
`stream_app/`). A new model needs **two** edits, then a service restart (or a
switch via the UI).

## Runbook

1. `shrimp_tiled.py` — add an entry to `MODEL_CONFIGS` (see the existing
   `shrimp_snail_4tile_v7.pt` entry for the shape). Key = the bare filename
   (e.g. `shrimp_snail_4tile_v7.pt`). All fields, at the layout/resolution the
   model was TRAINED at: `ROI_TL, ROI_BR, TILE_COLS, TILE_ROWS, TILE_OVERLAP,
   IMGSZ, CONF_BY_SIZE, MOTION_GATE_TINY_MAX`, plus `CLASSES`, `CONF_SHRIMP`
   and (for 2-class models) `CONF_SNAIL`.
   If the model's geometry differs from the generic path (e.g. an edge trim),
   also add the `TRIM` field (fraction cut from each frame edge before
   ROI+tiling) and a dedicated detect function registered in
   `shrimp_tiled.DETECT_BY_MODEL` (see the "Dedicated inference convention"
   in AGENTS.md). `detect_for()` dispatches to it; eval/mining/CLI use
   `detect_for`.
2. `stream_app/state.py` — add `"<file>.pt": "<display label>"` to
   `MODEL_LABELS`. Nothing else: `SELECTABLE_MODELS` (base models + registry
   entries with `CLASSES >= 2`) drives the dashboard dropdown and the
   `/api/switch_model` validation. Models with `CLASSES < 2` (e.g. the snail
   annotator) stay out of the live UI by design. The `/label` annotate and
   `/eval` dropdowns are served by `/api/models?scope=annotate|eval`
   (`state.model_options()`), so they pick the model up automatically too.
3. `sudo systemctl restart python_camera_stream.service` (or just pick the
   model in the UI, which calls `set_config` + lazy-loads it).

## Verify

- `state.SELECTABLE_MODELS` includes the new name:
  `/home/pi/cam/bin/python -c "from stream_app import state; print(state.SELECTABLE_MODELS)"`.
- The dropdown on `/` lists it with the label from `MODEL_LABELS`.
- After switching, the service log shows no `no config for model ...` fallback
  warning (unknown names silently use the default profile).
- Detection boxes render on the stream at the model's expected geometry.

## Gotchas

- Train/infer layout mismatch silently degrades detection: the legacy model
  got swept to 416 while trained at 512, and the 8x1 model produced confident
  left/right FPs when run at 8x2. Always register the profile the model was
  actually trained at.
- Inference is CPU-only (torch 2.7.0+cpu). Do NOT batch tiles into one
  `model()` call — it is slower on this CPU.
- Weights are not tracked: place the `.pt` in the repo root (the same directory
  as `optimized_stream.py`), which is where `state.model_path()` resolves bare
  filenames.
