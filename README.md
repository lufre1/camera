# Raspberry Pi 5 tank camera

Flask app that streams the Pi camera over MJPEG, runs tiled YOLO shrimp/snail
detection on the CPU, and serves the tools used to label frames, review the
held-out eval split, and compare model versions.

`AGENTS.md` documents the detection conventions, model registry and the Kaggle
fine-tune loop. This README covers running and installing the app.

## Layout

```
optimized_stream.py     entrypoint: create_app() + background threads
stream_app/
  state.py              shared globals, paths, model catalog
  camera.py             lazy Picamera2 lifecycle, MJPEG generators
  detection.py          tiled-detector worker, overlay PNG, system stats
  web.py                Flask factory + dashboard/API routes
  labels.py             /label page + label API
  evalview.py           /eval page + model A/B/GT overlay API (cached, split-aware)
shrimp_tiled.py         tiling core, motion gate, tracker, profiled inference
templates/ static/      HTML templates and JS/CSS assets
tests/                  unittest suite (no camera or weights required)
```

The camera is created on the first viewer connection, not at import, so the
app and tests can be imported while the service is running.

## Pages

| Path       | Purpose |
|------------|---------|
| `/`        | stream, AI controls, confidence sliders, system stats |
| `/cam`     | full-screen stream |
| `/label`   | label shrimp/snail boxes (optionally on a recorded clip or the eval split) |
| `/eval`    | eval frames with old/new predictions and ground truth as toggleable layers |
| `/compare` | CONF-threshold comparison grid (`compare_out/`) |

## Install on the Pi

```bash
sudo ./install.sh
sudo systemctl daemon-reload
sudo systemctl enable --now python_camera_stream.service
```

`install.sh` installs `python3-picamera2` from apt, creates a venv with
`--system-site-packages` (so Picamera2 is inherited), installs
`requirements.txt`, and writes the systemd unit. The service runs as the
invoking user with the `video` group; if the sensor cannot be opened, check
that the user is in `video` (`groups`) or set `User=root` in the unit.

Run it by hand while developing:

```bash
source cam/bin/activate
python optimized_stream.py
```

## Tests

```bash
/home/pi/cam/bin/python -m unittest discover -v
```

The suite covers tiling geometry, per-model dispatch, the label save/skip/read
round trip, page rendering, the overlay ETag/304 path and model-switch
validation. It stubs no hardware because picamera2/ultralytics are imported
lazily; it does need `flask`, `opencv-python-headless`, `numpy` and `psutil`.

## Models

The live detector is `shrimp_snail_4tile_v7.pt` (2-class, 2x2 tiles at IMGSZ
640 over the frame trimmed 5% per edge). `shrimp_tiled.MODEL_CONFIGS` holds the
tiling profile for every model; `stream_app/state.py` derives the selectable
list from it, so the dashboard dropdown and `/api/switch_model` stay in sync.
Adding a model is described in `.opencode/skills/add-model-to-dashboard`.

## Optional host setup

NGINX (proxy port 80/8080 to Flask on 5000):

```nginx
server {
    listen 80 default_server;
    listen 8080;
    server_name _;
    root /var/www/html;
    client_max_body_size 100M;

    location / {
        proxy_pass http://127.0.0.1:5000$request_uri;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
    }

    location /video_feed {
        proxy_pass http://127.0.0.1:5000/video_feed;
        proxy_buffering off;
    }
}
```

Hourly snapshot for the timelapse folder (`/capture` skips dark frames):

```cron
0 * * * * curl -s http://localhost:5000/capture
```

Hardware watchdog (optional, protects against full system freezes):

```ini
# /etc/systemd/system.conf
RuntimeWatchdogSec=14
RebootWatchdogSec=2min
```

Check it with `systemctl show | grep -i watchdog`.
