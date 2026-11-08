"""Tiled shrimp detection worker, overlay rendering and system stats."""

import hashlib
import os
import re
import subprocess
import threading
import time

import cv2
import numpy as np
import psutil

import shrimp_tiled
from . import camera
from . import state


def maybe_collect(img):
    """Save one frame for the in-domain dataset while a viewer is active."""
    now = time.time()
    if now - state.last_collect_ts < state.COLLECT_INTERVAL_S:
        return
    try:
        # Same near-black gate as /capture: a dark tank yields useless frames.
        if float(img.mean()) < 100.0:
            return
        os.makedirs(state.COLLECT_DIR, exist_ok=True)
        name = time.strftime("capture_%Y-%m-%d_%H-%M-%S.jpg")
        if cv2.imwrite(os.path.join(state.COLLECT_DIR, name), img):
            state.last_collect_ts = now
            print(f"[collector] saved {name} (viewer active)", flush=True)
    except Exception as e:
        print(f"[collector] {e}", flush=True)


def _periodic_collect():
    """Save one frame every COLLECT_INTERVAL_S, whether or not anyone watches.

    Wakes the camera if it is asleep (and puts it back to sleep afterwards
    unless a viewer connected meanwhile), applies the same near-black gate as
    maybe_collect, and shares state.last_collect_ts with it so the overall
    rate stays one frame per COLLECT_INTERVAL_S with or without viewers.
    """
    while True:
        time.sleep(state.COLLECT_INTERVAL_S)
        if not state.COLLECT_ENABLED:
            continue
        try:
            now = time.time()
            if now - state.last_collect_ts < state.COLLECT_INTERVAL_S:
                continue  # viewer-driven collector already saved recently
            was_running = camera.is_running()
            if not was_running:
                camera.start()
                time.sleep(2)  # let the sensor warm up
            try:
                camera.capture_array()  # flush the stale/dark pipeline frame
                time.sleep(0.5)         # let auto-exposure settle
                arr = camera.capture_array()
                if float(arr.mean()) < 100.0:
                    continue            # dark tank (lights off) — skip
                os.makedirs(state.COLLECT_DIR, exist_ok=True)
                name = time.strftime("capture_%Y-%m-%d_%H-%M-%S.jpg")
                if cv2.imwrite(os.path.join(state.COLLECT_DIR, name),
                               cv2.cvtColor(arr, cv2.COLOR_RGB2BGR)):
                    state.last_collect_ts = now
                    print(f"[collector] saved {name} (periodic)", flush=True)
            finally:
                if not was_running:
                    with state.lock:
                        viewers = state.viewer_count
                    if viewers == 0:
                        camera.stop()
        except Exception as e:
            print(f"[collector] {e}", flush=True)


def _merge_partial(prev, partial):
    """Union of the last published boxes and a mid-pass partial: the partial's
    boxes win on overlap (IoU >= TRACK_IOU); previous boxes the partial does
    not cover (tiles not inferred yet this pass, or not inferred at all on a
    focused pass) survive, so the visible set never shrinks mid-pass. The
    pass-end gated+tracked result still replaces everything atomically."""
    merged = [list(d) for d in partial]
    for p in prev:
        if not any(shrimp_tiled._iou(p[2:6], q[2:6]) >= shrimp_tiled.TRACK_IOU
                   for q in partial):
            merged.append(list(p))
    return merged


def _publish_partial(partial):
    with state.shrimp_dets_lock:
        state.shrimp_dets = _merge_partial(state.shrimp_dets, partial)
        state.shrimp_last_update = time.time()


def _worker():
    """Re-run tiled detection on the latest frame while a viewer is connected."""
    sweep_counter = 0
    while True:
        time.sleep(state.SHRIMP_DETECT_INTERVAL)
        try:
            with state.lock:
                viewers = state.viewer_count
            if not (state.SHRIMP_TILED_ENABLED and state.ai_enabled
                    and state.is_tiled_model(state.current_model_name)
                    and viewers > 0):
                time.sleep(0.2)
                continue
            frame_bytes = state.last_frame
            if frame_bytes is None:
                continue
            img = cv2.imdecode(np.frombuffer(frame_bytes, np.uint8),
                               cv2.IMREAD_COLOR)
            if img is None:
                continue
            with state.model_lock:
                if state.model is None:
                    continue
                # Keep the tiling globals on the active model's training layout
                # (the motion-gate ROI and focus tiles read them too).
                shrimp_tiled.set_config(state.current_model_name)
                sweep_counter += 1
                active_boxes = [t[:4] for t in state.shrimp_track["tracks"]
                                if t[4] == 0]
                if sweep_counter % state.SHRIMP_FULL_SWEEP_EVERY == 0:
                    tile_idx = None
                else:
                    tile_idx = shrimp_tiled.focus_tile_indices(
                        img.shape[1], img.shape[0], active_boxes)
                dets = shrimp_tiled.update(
                    state.shrimp_state, state.model, img,
                    track_state=state.shrimp_track,
                    on_tile=_publish_partial,
                    tile_indices=tile_idx,
                    model_name=state.current_model_name)
                dets = shrimp_tiled.track_update(state.shrimp_track, dets)
            with state.shrimp_dets_lock:
                state.shrimp_dets = dets
                state.shrimp_last_update = time.time()
            if state.COLLECT_ENABLED:
                maybe_collect(img)
        except Exception as e:
            print(f"[shrimp worker] {e}", flush=True)


def overlay_png():
    """Transparent PNG of the current boxes, plus a cache key/ETag.

    Returns (png_bytes, etag). The PNG is only re-encoded when the rounded
    boxes, confidences or classes change.
    """
    active = (state.SHRIMP_TILED_ENABLED and state.ai_enabled
              and state.is_tiled_model(state.current_model_name))
    with state.shrimp_dets_lock:
        dets = list(state.shrimp_dets) if active else []
    key = tuple((int(d[2]), int(d[3]), int(d[4]), int(d[5]),
                 round(d[0], 2), int(d[1])) for d in dets)
    etag = hashlib.sha1(repr(key).encode()).hexdigest()
    with state.overlay_lock:
        if state.overlay_cache["key"] != key:
            boxes = [(d[2], d[3], d[4], d[5]) for d in dets]
            labels = [f"{shrimp_tiled.CLASS_NAMES.get(int(d[1]), str(int(d[1])))} "
                      f"{d[0]:.2f}" for d in dets]
            colors = [(0, 0, 255) if int(d[1]) == 0 else (255, 0, 0)
                      for d in dets]
            base = np.zeros((state.STREAM_H, state.STREAM_W, 3), dtype=np.uint8)
            overlay = shrimp_tiled.annotate_boxes(
                base, boxes, (0, 0, 255), label_prefix="", transparent=True,
                labels=labels, colors=colors)
            ok, buf = cv2.imencode(".png", overlay)
            state.overlay_cache["key"] = key
            state.overlay_cache["png"] = buf.tobytes() if ok else None
            state.overlay_cache["etag"] = etag
        return state.overlay_cache["png"], state.overlay_cache["etag"]


# --- System stats ----------------------------------------------------------

def _wifi_sample():
    wifi = {"connected": False, "ssid": None, "signal_dbm": None,
            "quality_percent": None, "rx_mbps": None, "tx_mbps": None,
            "error": None}
    try:
        out = subprocess.run(["iw", "dev", "wlan0", "link"],
                             capture_output=True, text=True, timeout=3).stdout
        if "Inaccessible" in out or "Not connected" in out:
            return wifi
        m_ssid = re.search(r"SSID:\s*(\S+)", out)
        m_sig = re.search(r"signal:\s*(-?\d+)\s*dBm", out)
        m_rx = re.search(r"rx bitrate:\s*([\d.]+)\s*MBit/s", out)
        m_tx = re.search(r"tx bitrate:\s*([\d.]+)\s*MBit/s", out)
        if m_ssid or m_sig:
            wifi["connected"] = True
            if m_ssid:
                wifi["ssid"] = m_ssid.group(1)
            if m_sig:
                dbm = int(m_sig.group(1))
                wifi["signal_dbm"] = dbm
                wifi["quality_percent"] = int(max(0, min(100, (dbm + 80) / 30 * 100)))
            if m_rx:
                wifi["rx_mbps"] = float(m_rx.group(1))
            if m_tx:
                wifi["tx_mbps"] = float(m_tx.group(1))
            return wifi
        raise ValueError("unparseable iw output")
    except Exception as e:
        try:
            with open("/proc/net/wireless") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 4 and parts[0].rstrip(":") == "wlan0":
                        quality = float(parts[2])
                        wifi["connected"] = True
                        wifi["signal_dbm"] = int(float(parts[3]))
                        wifi["quality_percent"] = int(
                            max(0, min(100, quality * 100 / 70)))
                        return wifi
            raise ValueError("wlan0 not found in /proc/net/wireless")
        except Exception as e2:
            wifi["error"] = f"{e} / {e2}"
    return wifi


def _temp_sample():
    try:
        out = subprocess.run(["vcgencmd", "measure_temp"],
                             capture_output=True, text=True, timeout=3).stdout
        return float(out.strip().split("=")[1].rstrip("'C"))
    except Exception:
        return None


def _stats_loop():
    psutil.cpu_percent(None)  # prime; first real value after one interval
    tick = 0
    while True:
        time.sleep(state.STATS_INTERVAL_S)
        mem = psutil.virtual_memory()
        cpu = psutil.cpu_percent(None)
        per_core = psutil.cpu_percent(None, percpu=True)
        # Wi-Fi / temperature move slowly and each costs a subprocess; sample
        # them every STATS_SLOW_EVERY ticks (30 s at the 5 s cadence) and reuse
        # the previous values in between. Sample outside the lock so an `iw`
        # timeout never blocks /api/stats.
        if tick % state.STATS_SLOW_EVERY == 0:
            temp_c = _temp_sample()
            wifi = _wifi_sample()
        else:
            with state.stats_lock:
                temp_c = state.stats["temp_c"]
                wifi = state.stats["wifi"]
        snapshot = {
            "cpu": cpu,
            "cpu_per_core": per_core,
            "mem_percent": mem.percent,
            "mem_used_mb": int(mem.used / 1024 / 1024),
            "mem_total_mb": int(mem.total / 1024 / 1024),
            "temp_c": temp_c,
            "wifi": wifi,
        }
        with state.stats_lock:
            state.stats.clear()
            state.stats.update(snapshot)
        tick += 1


_started = False


def start_background_threads():
    """Start the detector and stats threads exactly once."""
    global _started
    if _started:
        return
    _started = True
    threading.Thread(target=_worker, daemon=True).start()
    threading.Thread(target=_stats_loop, daemon=True).start()
    threading.Thread(target=_periodic_collect, daemon=True).start()
