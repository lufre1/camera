"""Picamera2 lifecycle and MJPEG streaming.

The camera is created lazily: importing this module (or the Flask app) must not
open the sensor, so tooling, tests and the eval viewer can import the app while
the service is running.
"""

import inspect
import io
import socket
import struct
import threading
import time
import urllib.request

import cv2
import numpy as np
from threading import Condition

import shrimp_tiled
from . import state


class StreamingOutput(io.BufferedIOBase):
    def __init__(self):
        self.frame = None
        self.condition = Condition()

    def write(self, buf):
        with self.condition:
            self.frame = buf
            self.condition.notify_all()


output = StreamingOutput()

_picam2 = None
_encoder = None
_stop_timer = None


def _encoder_backend():
    """picamera2 encoder classes (imported here so app import needs no camera)."""
    from picamera2.encoders import MJPEGEncoder
    from picamera2.outputs import FileOutput

    return MJPEGEncoder, FileOutput


def _build_camera():
    """Create a fresh Picamera2 instance configured for the MJPEG stream.

    A stuck sensor/ISP pipeline is not recoverable by restarting the encoder on
    the same object, so the full instance is rebuilt on hard failure.
    """
    from picamera2 import Picamera2

    cam = Picamera2()
    modes = cam.sensor_modes
    if not modes:
        raise RuntimeError("No sensor modes found! Check camera connection.")
    max_mode = max(modes, key=lambda mode: mode["size"])
    print(f"Using Max Resolution: {max_mode['size']}", flush=True)
    video_config = cam.create_video_configuration(
        main={"size": (state.STREAM_W, state.STREAM_H)})
    cam.configure(video_config)
    cam.set_controls({
        "NoiseReductionMode": 1,  # Fast
        "FrameRate": 15,          # 15 fps halves camera/encode CPU vs 30
        "AfMode": 2,              # Continuous autofocus
    })
    return cam


def _ensure_camera():
    """Build the camera + encoder on first use (not at import time)."""
    global _picam2, _encoder
    if _picam2 is None:
        MJPEGEncoder, FileOutput = _encoder_backend()
        _picam2 = _build_camera()
        _encoder = MJPEGEncoder()
        _encoder.output = FileOutput(output)
    return _picam2


def is_running():
    return _picam2 is not None and _picam2.started


def capture_array():
    """Raw RGB frame from the (already started) sensor."""
    return _ensure_camera().capture_array()


def start():
    """Start the stream, retrying the transient restart race, then re-init."""
    global _picam2, _encoder, _stop_timer
    if _stop_timer is not None:
        _stop_timer.cancel()
        _stop_timer = None
    cam = _ensure_camera()
    if cam.started:
        return
    print("Starting camera stream...", flush=True)
    for attempt in range(1, 4):
        try:
            cam.start_encoder(_encoder)
            cam.start()
            print("Camera stream started.", flush=True)
            return
        except Exception as e:
            print(f"Camera start attempt {attempt} failed: {e}", flush=True)
            try:
                cam.stop_encoder()
            except Exception:
                pass
            try:
                cam.stop()
            except Exception:
                pass
            time.sleep(1.0)

    print("Camera start failed repeatedly; re-initializing pipeline...", flush=True)
    try:
        cam.stop_encoder()
    except Exception:
        pass
    try:
        cam.stop()
    except Exception:
        pass
    try:
        _encoder.output = FileOutput(output)
        cam.start_encoder(_encoder)
        cam.start()
        print("Camera stream started after re-init.", flush=True)
        return
    except Exception as e:
        print(f"Camera re-init failed: {e}", flush=True)

    # Hard reset: rebuild the whole Picamera2 instance (re-opens the sensor).
    print("Re-init failed; rebuilding Picamera2 instance...", flush=True)
    try:
        cam.stop_encoder()
    except Exception:
        pass
    try:
        cam.stop()
    except Exception:
        pass
    time.sleep(1.0)
    try:
        MJPEGEncoder, FileOutput = _encoder_backend()
        _picam2 = _build_camera()
        _encoder = MJPEGEncoder()
        _encoder.output = FileOutput(output)
        _picam2.start_encoder(_encoder)
        _picam2.start()
        print("Camera stream started after full rebuild.", flush=True)
    except Exception as e:
        print(f"Camera full rebuild failed: {e}", flush=True)
        raise


def stop():
    global _stop_timer
    _stop_timer = None
    if not is_running():
        return
    print("Stopping camera stream (no viewers)...", flush=True)
    try:
        _picam2.stop_encoder()
    except Exception as e:
        print(f"stop_encoder error: {e}", flush=True)
    try:
        _picam2.stop()
    except Exception as e:
        print(f"stop error: {e}", flush=True)


def schedule_stop():
    """Defer stop() by KEEPALIVE_S so brief browser reconnects are absorbed."""
    global _stop_timer
    if _stop_timer is not None:
        _stop_timer.cancel()
    _stop_timer = threading.Timer(state.KEEPALIVE_S, stop)
    _stop_timer.daemon = True
    _stop_timer.start()
    print(f"Camera keep-alive: stopping in {state.KEEPALIVE_S}s unless a viewer "
          "returns...", flush=True)


def client_gone(sock) -> bool:
    """EOF/error on a non-blocking PEEK means the viewer disconnected."""
    if sock is None:
        return False
    try:
        data = sock.recv(1, socket.MSG_PEEK | socket.MSG_DONTWAIT)
        return data == b""
    except (BlockingIOError, InterruptedError):
        return False
    except OSError:
        return True


def close_when_disconnected(gen, sock):
    """Start a daemon thread that closes `gen` once the client goes away.

    Werkzeug abandons a streaming iterator on disconnect without calling
    close(), so the generator's finally block can wait for GC (minutes). This
    poller releases the viewer slot / camera promptly.
    """
    def _reap():
        while inspect.getgeneratorstate(gen) != "GEN_CLOSED":
            time.sleep(3)
            if (inspect.getgeneratorstate(gen) != "GEN_CLOSED"
                    and client_gone(sock)):
                print("Reaping disconnected viewer (socket gone) - closing "
                      "generator", flush=True)
                try:
                    gen.close()
                except Exception:
                    pass

    thread = threading.Thread(target=_reap, daemon=True)
    thread.start()
    return thread


def gen_frames(sock=None):
    """MJPEG generator for the local camera (one viewer per call)."""
    with state.lock:
        state.viewer_count += 1
        if state.viewer_count == 1:
            start()

    last_frame_time = time.time()
    MAX_CONN_AGE = 600          # force-close viewers older than this
    IDLE_FRAME_TIMEOUT = 20     # give up if no frames arrive for this long

    def _force_close():
        try:
            print("Force-closing stale viewer connection (max age reached)",
                  flush=True)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER,
                            struct.pack("ii", 1, 0))
            sock.close()
        except Exception:
            pass

    watchdog = None
    if sock is not None:
        watchdog = threading.Timer(MAX_CONN_AGE, _force_close)
        watchdog.daemon = True
        watchdog.start()

    try:
        timeout = 2
        while True:
            if client_gone(sock):
                print("Viewer disconnected (socket EOF) - releasing slot",
                      flush=True)
                break
            with output.condition:
                start_time = time.time()
                output.condition.wait(timeout)
                elapsed_time = time.time() - start_time

                if elapsed_time > timeout:
                    if time.time() - last_frame_time > IDLE_FRAME_TIMEOUT:
                        break
                    continue

                frame_bytes = output.frame
                last_frame_time = time.time()

            if state.ai_enabled:
                if (state.SHRIMP_TILED_ENABLED
                        and state.current_model_name in state.TILED_MODELS):
                    # Shrimp model: stream the raw JPEG and let the browser draw
                    # boxes, so the stream never decodes/re-encodes a frame.
                    state.last_frame = frame_bytes
                    final_frame = frame_bytes
                else:
                    nparr = np.frombuffer(frame_bytes, np.uint8)
                    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                    if img is not None:
                        with state.model_lock:
                            if state.model is not None:
                                results = state.model(img, imgsz=320, verbose=False)
                                annotated_img = results[0].plot()
                                _, buffer = cv2.imencode(".jpg", annotated_img)
                                final_frame = buffer.tobytes()
                            else:
                                final_frame = frame_bytes
                    else:
                        final_frame = frame_bytes
            else:
                final_frame = frame_bytes

            yield (b"--frame\r\n"
                   b"Content-Type: image/jpeg\r\n\r\n" + final_frame + b"\r\n")

    finally:
        if watchdog is not None:
            watchdog.cancel()
        with state.lock:
            state.viewer_count -= 1
            no_viewers = state.viewer_count == 0
        if no_viewers:
            # Last viewer left: stop inference on a stale frame and reset gate
            # state (bg / FP registry) so the next session starts fresh.
            state.last_frame = None
            with state.shrimp_dets_lock:
                state.shrimp_dets = []
            state.shrimp_state = shrimp_tiled.new_state()
            state.shrimp_track = shrimp_tiled.new_track_state()
            schedule_stop()


def gen_pi3_frames(sock=None):
    """Proxy the other Pi's MJPEG stream (keeps the remote camera awake)."""
    backoff = 1.0
    while True:
        if sock is not None and client_gone(sock):
            return
        resp = None
        try:
            resp = urllib.request.urlopen(state.REMOTE_PI3_STREAM, timeout=15)
            backoff = 1.0
            while True:
                chunk = resp.read(65536)
                if not chunk:
                    break
                if sock is not None and client_gone(sock):
                    return
                yield chunk
        except Exception as e:
            print(f"[pi3 proxy] {e}", flush=True)
        finally:
            if resp is not None:
                try:
                    resp.close()
                except Exception:
                    pass
        time.sleep(backoff)
        backoff = min(backoff * 2, 10.0)


def capture_bgr():
    """One fresh RGB capture, converted to BGR (OpenCV's channel order)."""
    return cv2.cvtColor(capture_array(), cv2.COLOR_RGB2BGR)
