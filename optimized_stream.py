import picamera2
from picamera2 import Picamera2
from picamera2.encoders import MJPEGEncoder
from picamera2.outputs import FileOutput
import io
import time
import os
import cv2
import re
import subprocess
import psutil
from flask import Flask, Response, render_template_string, jsonify, request
from flask_restful import Resource, Api
from threading import Condition, Lock
import threading
import socket
import struct
import numpy as np
from ultralytics import YOLO
import gc

# Initialize Flask app
app = Flask(__name__)
api = Api(app)

# --- AI STATE VARIABLES ---
ai_enabled = False
current_model_name = "yolo11n.pt"
print(f"Loading initial YOLO model: {current_model_name}...")
model = None  # YOLO(current_model_name)
model_lock = Lock()  

# Shared buffer for streaming
class StreamingOutput(io.BufferedIOBase):
    def __init__(self):
        self.frame = None
        self.condition = Condition()

    def write(self, buf):
        with self.condition:
            self.frame = buf
            self.condition.notify_all()

# Global variables
picam2 = Picamera2()
viewer_count = 0  
lock = Lock()  
output = StreamingOutput()

# Detect max resolution
modes = picam2.sensor_modes
if not modes:
    raise RuntimeError("No sensor modes found! Check camera connection.")

max_mode = max(modes, key=lambda mode: mode["size"])
print(f"Using Max Resolution: {max_mode['size']}")

# Configure camera
video_config = picam2.create_video_configuration(main={'size': (2560, 1440)})
picam2.configure(video_config)
# Set Default Hardware Controls
picam2.set_controls({
    "NoiseReductionMode": 1,  # Fast
    "FrameRate": 30,          # Smooth video
    "AfMode": 2               # Continuous Autofocus
})
encoder = MJPEGEncoder()
encoder.output = FileOutput(output)

# Start & Stop Camera Functions
def start_camera():
    global picam2
    if not picam2.started:
        print("Starting camera stream...")
        picam2.start_encoder(encoder)
        picam2.start()

def stop_camera():
    global picam2
    if picam2.started:
        print("Stopping camera stream (no viewers)...")
        picam2.stop_encoder()
        picam2.stop()

# Generate frames for streaming
def genFrames(sock=None):
    global viewer_count, ai_enabled, model

    with lock:
        viewer_count += 1  
        if viewer_count == 1:
            start_camera()  

    # --- Liveness / anti-zombie bookkeeping (NEW) ---
    last_frame_time = time.time()
    MAX_CONN_AGE = 600          # force-close viewers older than this (browsers auto-reconnect)
    IDLE_FRAME_TIMEOUT = 20    # give up if no frames arrive for this long

    def _force_close():
        try:
            print("Force-closing stale viewer connection (max age reached)", flush=True)
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack('ii', 1, 0))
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
            with output.condition:
                start_time = time.time()
                output.condition.wait(timeout)
                elapsed_time = time.time() - start_time

                if elapsed_time > timeout:
                    # No frame arrived. If nothing has arrived for a long time, the
                    # camera is dead or stopped: release this slot instead of spinning forever.
                    if time.time() - last_frame_time > IDLE_FRAME_TIMEOUT:
                        break
                    continue

                frame_bytes = output.frame
                last_frame_time = time.time()

            # --- AI INFERENCE LOGIC ---
            if ai_enabled:
                nparr = np.frombuffer(frame_bytes, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

                if img is not None:
                    with model_lock: 
                        results = model(img, imgsz=320, verbose=False)
                    
                    annotated_img = results[0].plot()
                    _, buffer = cv2.imencode('.jpg', annotated_img)
                    final_frame = buffer.tobytes()
                else:
                    final_frame = frame_bytes 
            else:
                final_frame = frame_bytes 

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + final_frame + b'\r\n')

    finally:
        if watchdog is not None:
            watchdog.cancel()
        with lock:
            viewer_count -= 1  
            if viewer_count == 0:
                stop_camera()  

# --- MAIN DASHBOARD HTML ---
HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Pi Camera Dashboard</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background-color: #f4f4f9; }
        .controls { background: white; padding: 15px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px; display: inline-block; vertical-align: top; max-width: 450px;}
        button { padding: 8px 16px; cursor: pointer; border: none; border-radius: 4px; background-color: #007bff; color: white; font-weight: bold; margin-right: 5px;}
        button:hover { background-color: #0056b3; }
        select { padding: 8px; margin-right: 5px; width: 60%;}
        .full-screen-btn { background-color: #28a745; margin-top: 15px; display: block; text-align: center; text-decoration: none; padding: 10px; border-radius: 4px; color: white; font-weight: bold;}
        .full-screen-btn:hover { background-color: #218838; }
        .stat-row { margin-bottom: 12px; }
        .stat-label { font-size: 0.9em; color: #555; margin-right: 8px;}
        .stat-value { font-weight: bold; }
        .stat-sub { font-size: 0.8em; color: #777; display: block; margin-top: 2px;}
        .meter { height: 8px; background: #e2e6ea; border-radius: 4px; overflow: hidden; margin-top: 4px;}
        .meter > div { height: 100%; width: 0%; background: #007bff; transition: width 0.5s ease; }
        .meter-offline > div { background: #dc3545; }
    </style>
</head>
<body>
    <h2>Raspberry Pi 5 Live Camera Stream</h2>
    
    <div style="display: flex; gap: 20px; flex-wrap: wrap;">
        <div class="controls">
            <h3>Object Detection (YOLO)</h3>
            <div style="margin-bottom: 15px;">
                <strong>AI Detection: </strong>
                <button onclick="toggleAI()">Turn ON / OFF</button>
                <span id="ai_status" style="margin-left: 10px; font-weight: bold; color: red;">OFF</span>
            </div>
            
            <div>
                <strong>Select Model: </strong>
                <select id="model_select">
                    <option value="yolo11n.pt">Nano (Fastest, Recommended)</option>
                    <option value="yolo11s.pt">Small (Slower)</option>
                    <option value="yolo11m.pt">Medium (Very Slow)</option>
                </select>
                <button onclick="switchModel()">Load Model</button>
                <span id="model_status" style="margin-left: 10px; font-style: italic;"></span>
            </div>
            <a href="/cam" class="full-screen-btn">📺 Go to Full Livestream (/cam)</a>
        </div>

        <div class="controls">
            <h3>System Status</h3>
            <div class="stat-row">
                <span class="stat-label">CPU</span><span class="stat-value" id="stat_cpu">–</span>
                <div class="meter"><div id="stat_cpu_bar"></div></div>
            </div>
            <div class="stat-row">
                <span class="stat-label">RAM</span><span class="stat-value" id="stat_ram">–</span>
                <span class="stat-sub" id="stat_ram_detail"></span>
                <div class="meter"><div id="stat_ram_bar"></div></div>
            </div>
            <div class="stat-row">
                <span class="stat-label">WiFi</span><span class="stat-value" id="stat_wifi">–</span>
                <span class="stat-sub" id="stat_wifi_detail"></span>
                <div class="meter" id="stat_wifi_meter"><div id="stat_wifi_bar"></div></div>
            </div>
            <div class="stat-row" id="stat_temp_row">
                <span class="stat-label">Temp</span><span class="stat-value" id="stat_temp">–</span>
            </div>
        </div>
    </div>
    <br>
    <img src="/video_feed" width="800" style="border: 3px solid #333; border-radius: 8px; max-width: 100%;">

    <script>
        function toggleAI() {
            fetch('/api/toggle_ai', { method: 'POST' })
            .then(response => response.json())
            .then(data => {
                const statusSpan = document.getElementById('ai_status');
                statusSpan.innerText = data.ai_enabled ? "ON" : "OFF";
                statusSpan.style.color = data.ai_enabled ? "green" : "red";
            });
        }

        function switchModel() {
            const modelName = document.getElementById('model_select').value;
            const statusSpan = document.getElementById('model_status');
            statusSpan.innerText = "Loading " + modelName + "...";
            
            fetch('/api/switch_model', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ model: modelName })
            })
            .then(response => response.json())
            .then(data => {
                if (data.status === "success") {
                    statusSpan.innerText = "Loaded " + data.model;
                } else {
                    statusSpan.innerText = "Error loading model.";
                }
            });
        }

        function setBar(id, pct) {
            const el = document.getElementById(id);
            if (!el) return;
            el.style.width = Math.max(0, Math.min(100, pct || 0)) + '%';
        }

        async function refreshStats() {
            try {
                const r = await fetch('/api/stats');
                const d = await r.json();

                document.getElementById('stat_cpu').innerText = d.cpu.toFixed(1) + '%';
                setBar('stat_cpu_bar', d.cpu);

                document.getElementById('stat_ram').innerText = d.mem_percent.toFixed(1) + '%';
                document.getElementById('stat_ram_detail').innerText =
                    d.mem_used_mb + ' / ' + d.mem_total_mb + ' MB';
                setBar('stat_ram_bar', d.mem_percent);

                const wifi = d.wifi || {};
                const wifiEl = document.getElementById('stat_wifi');
                const wifiDetail = document.getElementById('stat_wifi_detail');
                const wifiMeter = document.getElementById('stat_wifi_meter');
                if (wifi.connected) {
                    wifiEl.innerText = (wifi.quality_percent != null ? wifi.quality_percent + '%' : 'connected');
                    wifiEl.style.color = 'green';
                    const detail = [];
                    if (wifi.ssid) detail.push(wifi.ssid);
                    if (wifi.signal_dbm != null) detail.push(wifi.signal_dbm + ' dBm');
                    if (wifi.rx_mbps != null || wifi.tx_mbps != null)
                        detail.push((wifi.rx_mbps || 0).toFixed(0) + ' / ' + (wifi.tx_mbps || 0).toFixed(0) + ' Mbps');
                    wifiDetail.innerText = detail.join(' · ');
                    wifiMeter.classList.remove('meter-offline');
                    setBar('stat_wifi_bar', wifi.quality_percent);
                } else {
                    wifiEl.innerText = 'Not connected';
                    wifiEl.style.color = 'red';
                    wifiDetail.innerText = wifi.error ? ('Error: ' + wifi.error) : '';
                    wifiMeter.classList.add('meter-offline');
                    setBar('stat_wifi_bar', 0);
                }

                const tempRow = document.getElementById('stat_temp_row');
                if (d.temp_c != null) {
                    tempRow.style.display = '';
                    document.getElementById('stat_temp').innerText = d.temp_c.toFixed(1) + ' \u00B0C';
                } else {
                    tempRow.style.display = 'none';
                }
            } catch (e) {
                // Server temporarily unreachable; next tick retries
                console.error('stats refresh failed:', e);
            }
        }

        document.addEventListener('DOMContentLoaded', function() {
            refreshStats();
            setInterval(refreshStats, 3000);
        });
    </script>
</body>
</html>
"""

# --- FULL SCREEN CAM OVERLAY HTML ---
CAM_HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Live Cam</title>
    <style>
        body { margin: 0; background-color: #111; display: flex; justify-content: center; align-items: center; height: 100vh; overflow: hidden; }
        .stream-container { position: relative; display: inline-block; }
        img { max-width: 100vw; max-height: 100vh; display: block; }
        .breadcrumbs { 
            position: absolute; 
            top: 15px; 
            left: 15px; 
            background: rgba(0, 0, 0, 0.6); 
            padding: 10px 15px; 
            border-radius: 6px; 
            font-family: Arial, sans-serif; 
            backdrop-filter: blur(4px);
            z-index: 999;
        }
        .breadcrumbs a { color: #4da6ff; text-decoration: none; font-weight: bold; }
        .breadcrumbs a:hover { color: #99ccff; text-decoration: underline; }
        .breadcrumbs span { color: #ccc; margin-left: 5px; }
    </style>
</head>
<body>
    <div class="stream-container">
        <div class="breadcrumbs">
            <a href="/">🏠 Dashboard</a> <span>/ Live Cam</span>
        </div>
        <img src="/video_feed" alt="Live Stream">
    </div>
</body>
</html>
"""

# --- FLASK ROUTES ---
@app.route('/')
def index():
    return render_template_string(HTML_PAGE)

@app.route('/cam')
def cam_page():
    return render_template_string(CAM_HTML_PAGE)

@app.route('/video_feed')
def video_feed():
    sock = request.environ.get('werkzeug.socket')
    return Response(genFrames(sock), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/toggle_ai', methods=['POST'])
def toggle_ai():
    global ai_enabled, model, current_model_name
    ai_enabled = not ai_enabled
    
    with model_lock:
        if ai_enabled:
            # Load into RAM only when turned on
            if model is None:
                print(f"Lazy loading YOLO model: {current_model_name}...")
                model = YOLO(current_model_name)
        else:
            # Destroy the model and forcefully free the RAM
            print("Unloading YOLO to free RAM...")
            model = None
            gc.collect() # Force Python to clean up memory immediately

    return jsonify({"status": "success", "ai_enabled": ai_enabled})

@app.route('/api/switch_model', methods=['POST'])
def switch_model():
    global model, current_model_name
    data = request.get_json()
    new_model_name = data.get('model')

    if new_model_name in ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt"]:
        try:
            with model_lock:
                print(f"Switching model to {new_model_name}...")
                model = YOLO(new_model_name)
                current_model_name = new_model_name
            return jsonify({"status": "success", "model": current_model_name})
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 500
    
    return jsonify({"status": "error", "message": "Invalid model name"}), 400

# --- SYSTEM STATS SAMPLER (replaces the removed VLM section) ---
_stats = {
    "cpu": 0.0,
    "cpu_per_core": [],
    "mem_percent": 0.0,
    "mem_used_mb": 0,
    "mem_total_mb": 0,
    "temp_c": None,
    "wifi": {"connected": False, "ssid": None, "signal_dbm": None,
             "quality_percent": None, "rx_mbps": None, "tx_mbps": None, "error": None},
}
_stats_lock = Lock()


def _wifi_sample():
    wifi = {"connected": False, "ssid": None, "signal_dbm": None,
            "quality_percent": None, "rx_mbps": None, "tx_mbps": None, "error": None}
    try:
        out = subprocess.run(["iw", "dev", "wlan0", "link"],
                             capture_output=True, text=True, timeout=3).stdout
        if "Inaccessible" in out or "Not connected" in out:
            wifi["connected"] = False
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
                # -50 dBm => 100%, -80 dBm => 0%
                wifi["quality_percent"] = int(max(0, min(100, (dbm + 80) / 30 * 100)))
            if m_rx:
                wifi["rx_mbps"] = float(m_rx.group(1))
            if m_tx:
                wifi["tx_mbps"] = float(m_tx.group(1))
            return wifi
        raise ValueError("unparseable iw output")
    except Exception as e:
        # Fallback: /proc/net/wireless (quality is reported as x/70)
        try:
            with open("/proc/net/wireless") as f:
                for line in f:
                    parts = line.split()
                    if len(parts) >= 4 and parts[0].rstrip(":") == "wlan0":
                        quality = float(parts[2])
                        wifi["connected"] = True
                        wifi["signal_dbm"] = int(float(parts[3]))
                        wifi["quality_percent"] = int(max(0, min(100, quality * 100 / 70)))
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
    psutil.cpu_percent(None)  # prime; first real value comes after the 2s wait
    while True:
        time.sleep(2)
        mem = psutil.virtual_memory()
        snapshot = {
            "cpu": psutil.cpu_percent(None),
            "cpu_per_core": psutil.cpu_percent(None, percpu=True),
            "mem_percent": mem.percent,
            "mem_used_mb": int(mem.used / 1024 / 1024),
            "mem_total_mb": int(mem.total / 1024 / 1024),
            "temp_c": _temp_sample(),
            "wifi": _wifi_sample(),
        }
        with _stats_lock:
            _stats.clear()
            _stats.update(snapshot)


threading.Thread(target=_stats_loop, daemon=True).start()


@app.route('/api/stats')
def stats():
    with _stats_lock:
        return jsonify(dict(_stats))

#################################################################
#       CAPTURE IMAGE ROUTE                                     #
#################################################################
timelapse_dir = "/home/pi/Desktop/timelapse"
os.makedirs(timelapse_dir, exist_ok=True)

class CaptureImage(Resource):
    def get(self):
        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        final_filename = f"{timelapse_dir}/capture_{timestamp}.jpg"

        print("Capturing image...")
        global picam2
        
        # Check if the camera is already running for the web stream
        was_already_running = picam2.started
        
        if not was_already_running:
            print("Camera is asleep. Waking it up for capture...")
            picam2.start()
            time.sleep(2) # Let the sensor physically warm up
        
        try:
            # 1. FLUSH THE STALE FRAME BUFFER (The Fix)
            # We capture a throwaway frame to clear the dark/empty image 
            # sitting in the pipeline, forcing the ISP to give us a fresh one.
            _ = picam2.capture_array() 
            time.sleep(0.5) # Give the auto-exposure a split second to adjust
            
            # 2. Capture the REAL frame
            image_array = picam2.capture_array()
            
            # 3. Calculate brightness
            brightness = np.mean(image_array)
            print(f"Image brightness score: {brightness:.2f}")
            
            # 4. The New Threshold (Adjusted for Camera 3 Noise)
            BLACK_THRESHOLD = 100.0 
            
            if brightness < BLACK_THRESHOLD:
                print(f"⏭️ Image is too dark (Score: {brightness:.2f}). Skipping save.")
                # Only stop the camera if we were the ones who turned it on
                if not was_already_running:
                    stop_camera()
                return {
                    "status": "skipped", 
                    "message": "Image was mostly black", 
                    "brightness": round(brightness, 2)
                }

            # 5. Save the image
            image_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
            cv2.imwrite(final_filename, image_bgr)
            
            print(f"✅ Image saved to {final_filename}")
            
            # Put the camera back to sleep if no one is watching the stream
            if not was_already_running:
                stop_camera()

            return {
                "status": "success", 
                "filename": final_filename, 
                "brightness": round(brightness, 2)
            }

        except Exception as e:
            print(f"Error capturing image: {e}")
            if not was_already_running:
                stop_camera()
            return {"status": "error", "message": str(e)}

api.add_resource(CaptureImage, '/capture')

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)
