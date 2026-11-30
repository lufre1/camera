"""Flask app factory and the main page/API routes."""

import gc
import logging
import os
import time

import cv2
import shrimp_tiled
from flask import (Flask, Response, jsonify, render_template, request,
                   send_from_directory)

from . import camera, detection, state
from . import evalview, labels

# Endpoints polled every few seconds; logging each one floods the journal.
_NOISY_ACCESS_PATHS = ("/shrimp_overlay.png", "/api/stats", "/api/shrimp_dets")


class _QuietAccessLog(logging.Filter):
    def filter(self, record):
        try:
            message = record.getMessage()
        except Exception:
            return True
        return not any(path in message for path in _NOISY_ACCESS_PATHS)


def _reaper_response(gen, sock):
    camera.close_when_disconnected(gen, sock)
    return Response(gen, mimetype="multipart/x-mixed-replace; boundary=frame")


def create_app():
    app = Flask(
        __name__,
        template_folder=os.path.join(state.REPO, "templates"),
        static_folder=os.path.join(state.REPO, "static"),
    )
    app.register_blueprint(labels.bp)
    app.register_blueprint(evalview.bp)

    logging.getLogger("werkzeug").addFilter(_QuietAccessLog())

    @app.route("/")
    def index():
        live = state.model_options("live")
        return render_template(
            "index.html",
            model_labels={m["name"]: m["label"] for m in live},
            selectable_models=[m["name"] for m in live],
            default_model=state.DEFAULT_MODEL_NAME)

    @app.route("/api/models")
    def models():
        """Model choices for any UI selector: ?scope=live|annotate|eval.

        Single source of truth (state.model_options) shared by the dashboard
        dropdown, /label's annotate model and /eval's old/new selectors.
        Returns [{name, label}] plus the live model name as "current".
        """
        scope = request.args.get("scope", "live")
        if scope not in ("live", "annotate", "eval"):
            return jsonify({"status": "error",
                            "message": "scope must be live, annotate or eval"}), 400
        return jsonify({"scope": scope, "current": state.current_model_name,
                        "models": state.model_options(scope)})

    @app.route("/cam")
    def cam_page():
        return render_template("cam.html")

    @app.route("/pi3")
    def pi3_page():
        return render_template("pi3.html")

    @app.route("/video_feed")
    def video_feed():
        sock = request.environ.get("werkzeug.socket")
        return _reaper_response(camera.gen_frames(sock), sock)

    @app.route("/pi3_feed")
    def pi3_feed():
        sock = request.environ.get("werkzeug.socket")
        return _reaper_response(camera.gen_pi3_frames(sock), sock)

    @app.route("/api/toggle_ai", methods=["POST"])
    def toggle_ai():
        state.ai_enabled = not state.ai_enabled
        with state.model_lock:
            if state.ai_enabled:
                if state.model is None:
                    print(f"Lazy loading YOLO model: {state.current_model_name}...",
                          flush=True)
                    state.model = state.load_model(state.current_model_name)
                    shrimp_tiled.set_config(state.current_model_name)
                    state.apply_conf_sidecar(state.current_model_name)
            else:
                print("Unloading YOLO to free RAM...", flush=True)
                state.model = None
                gc.collect()
        return jsonify({"status": "success", "ai_enabled": state.ai_enabled})

    @app.route("/api/ai_status")
    def ai_status():
        return jsonify({
            "ai_enabled": state.ai_enabled,
            "model": state.current_model_name,
            "active": (state.SHRIMP_TILED_ENABLED and state.ai_enabled
                       and state.is_tiled_model(state.current_model_name)),
            "classes": shrimp_tiled.CLASSES,
            "conf": {
                "shrimp": {"active": shrimp_tiled.active_conf_shrimp(),
                           "override": shrimp_tiled.CONF_OVERRIDE},
                "snail": {"active": shrimp_tiled.active_conf_snail(),
                          "override": shrimp_tiled.SNAIL_CONF_OVERRIDE,
                          "available": shrimp_tiled.CLASSES >= 2},
            },
        })

    @app.route("/api/det_conf", methods=["POST"])
    def set_det_conf():
        """Set/reset a per-class confidence override (0=shrimp, 1=snail)."""
        data = request.get_json(silent=True) or {}
        cls = data.get("cls")
        conf = data.get("conf")
        if cls not in (0, 1):
            return jsonify({"status": "error",
                            "message": "cls must be 0 (shrimp) or 1 (snail)"}), 400
        setter = (shrimp_tiled.set_conf_override if cls == 0
                  else shrimp_tiled.set_snail_conf_override)
        if conf is None:
            setter(None)
        else:
            try:
                conf = float(conf)
            except (TypeError, ValueError):
                return jsonify({"status": "error",
                                "message": "conf must be a number or null"}), 400
            if not (0.05 <= conf <= 0.95):
                return jsonify({"status": "error",
                                "message": "conf out of range (0.05-0.95)"}), 400
            setter(conf)
        active = (shrimp_tiled.active_conf_shrimp() if cls == 0
                  else shrimp_tiled.active_conf_snail())
        return jsonify({"status": "success", "cls": cls, "conf": conf,
                        "active": active})

    @app.route("/api/switch_model", methods=["POST"])
    def switch_model():
        data = request.get_json(silent=True) or {}
        name = data.get("model")
        if name not in state.SELECTABLE_MODELS:
            return jsonify({"status": "error", "message": "Invalid model name"}), 400
        if not os.path.isfile(state.model_path(name)):
            return jsonify({"status": "error",
                            "message": f"model file not found on disk: {name}"}), 400
        try:
            with state.model_lock:
                print(f"Switching model to {name}...", flush=True)
                loaded = state.load_model(name)
                state.model = loaded
                state.current_model_name = name
                shrimp_tiled.set_config(name)
                state.apply_conf_sidecar(name)
            return jsonify({"status": "success", "model": state.current_model_name})
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 500

    @app.route("/api/stats")
    def stats():
        with state.stats_lock:
            return jsonify(dict(state.stats))

    @app.route("/api/shrimp_dets")
    def shrimp_dets():
        """Debug endpoint: last worker result, in full-frame pixels."""
        with state.shrimp_dets_lock:
            dets = list(state.shrimp_dets)
        active = (state.SHRIMP_TILED_ENABLED and state.ai_enabled
                  and state.is_tiled_model(state.current_model_name))
        return jsonify({
            "active": active,
            "ai_enabled": state.ai_enabled,
            "model": state.current_model_name,
            "frame": [state.STREAM_W, state.STREAM_H],
            "count": len(dets),
            "detections": dets,
            "last_update": state.shrimp_last_update,
            "rejected": list(state.shrimp_state.get("rejected", [])),
            "registry": [
                {"box": [e[0], e[1], e[2], e[3]], "count": e[4],
                 "first_seen": e[5], "last_seen": e[6],
                 "active": e[4] >= shrimp_tiled.REGISTRY_AFTER}
                for e in state.shrimp_state.get("registry", [])
            ],
            "config": {
                "conf": shrimp_tiled.CONF,
                "classes": shrimp_tiled.CLASSES,
                "conf_shrimp_active": shrimp_tiled.active_conf_shrimp(),
                "conf_snail_active": shrimp_tiled.active_conf_snail(),
                "imgsz": shrimp_tiled.IMGSZ,
                "tiles": [shrimp_tiled.TILE_COLS, shrimp_tiled.TILE_ROWS],
                "overlap": shrimp_tiled.TILE_OVERLAP,
                "roi": [list(shrimp_tiled.ROI_TL), list(shrimp_tiled.ROI_BR)],
                "max_box_frac": shrimp_tiled.MAX_BOX_FRAC,
                "detect_interval_s": state.SHRIMP_DETECT_INTERVAL,
                "motion_gate": shrimp_tiled.MOTION_GATE,
                "motion_thresh": shrimp_tiled.MOTION_THRESH,
                "shape_filter": shrimp_tiled.SHAPE_FILTER,
                "max_aspect": shrimp_tiled.MAX_ASPECT,
                "min_box_px": shrimp_tiled.MIN_BOX_PX,
                "box_scale": shrimp_tiled.BOX_SCALE,
                "track_iou": shrimp_tiled.TRACK_IOU,
                "track_hold_s": shrimp_tiled.TRACK_HOLD_S,
            },
            "tracks": [
                {"box": [t[0], t[1], t[2], t[3]], "misses": t[4], "conf": t[5],
                 "cls": t[6]}
                for t in state.shrimp_track.get("tracks", [])
            ],
        })

    @app.route("/shrimp_overlay.png")
    def shrimp_overlay():
        """Cached transparent PNG overlay; supports conditional GET (ETag)."""
        png, etag = detection.overlay_png()
        if png is None:
            return "encode failed", 500
        response = Response(png, mimetype="image/png")
        response.set_etag(etag)
        response.headers["Cache-Control"] = "no-cache"
        return response.make_conditional(request)

    @app.route("/compare")
    def compare_page():
        compare_dir = os.path.join(state.REPO, "compare_out")
        files = (sorted(f for f in os.listdir(compare_dir)
                        if f.lower().endswith(".jpg"))
                 if os.path.isdir(compare_dir) else [])
        return render_template("compare.html", files=files)

    @app.route("/compare/<path:filename>")
    def compare_image(filename):
        compare_dir = os.path.join(state.REPO, "compare_out")
        return send_from_directory(compare_dir, filename)

    @app.route("/capture")
    def capture_image():
        """One timelapse snapshot; wakes the camera only if it was asleep."""
        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        final_filename = os.path.join(state.TIMELAPSE_DIR,
                                      f"capture_{timestamp}.jpg")
        os.makedirs(state.TIMELAPSE_DIR, exist_ok=True)
        was_already_running = camera.is_running()
        if not was_already_running:
            print("Camera is asleep. Waking it up for capture...", flush=True)
            camera.start()
            time.sleep(2)  # let the sensor warm up
        try:
            camera.capture_array()  # flush the stale/dark pipeline frame
            time.sleep(0.5)         # let auto-exposure settle
            image_array = camera.capture_array()
            brightness = float(image_array.mean())
            print(f"Image brightness score: {brightness:.2f}", flush=True)
            if brightness < 100.0:
                print(f"Skipping dark image (score {brightness:.2f}).",
                      flush=True)
                if not was_already_running:
                    camera.stop()
                return jsonify({"status": "skipped",
                                "message": "Image was mostly black",
                                "brightness": round(brightness, 2)})
            image_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
            cv2.imwrite(final_filename, image_bgr)
            print(f"Image saved to {final_filename}", flush=True)
            if not was_already_running:
                camera.stop()
            return jsonify({"status": "success", "filename": final_filename,
                            "brightness": round(brightness, 2)})
        except Exception as e:
            print(f"Error capturing image: {e}", flush=True)
            if not was_already_running:
                camera.stop()
            return jsonify({"status": "error", "message": str(e)})

    return app
