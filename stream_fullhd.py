import io
import time
import os
import cv2
import numpy as np
from threading import Condition, Lock
from flask import Flask, Response, render_template_string, request
from flask_restful import Resource, Api
import picamera2
from picamera2 import Picamera2
from picamera2.encoders import MJPEGEncoder
from picamera2.outputs import FileOutput

# Initialize Flask app
app = Flask(__name__)
api = Api(app)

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

# Detect max resolution & Configure camera for Full HD (Pi 3 friendly)
modes = picam2.sensor_modes
if not modes:
    raise RuntimeError("No sensor modes found! Check camera connection.")

print(f"Available modes: {[mode['size'] for mode in modes]}")
print("Configuring for Full HD (1920x1080)...")

# Set to Full HD.
video_config = picam2.create_video_configuration(main={'size': (1920, 1080)})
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
        print("▶️ Starting camera stream (First viewer connected)...", flush=True)
        picam2.start_encoder(encoder)
        picam2.start()

def stop_camera():
    global picam2
    if picam2.started:
        print("⏹️ Stopping camera stream (0 viewers remaining)...", flush=True)
        picam2.stop_encoder()
        picam2.stop()

# Generate frames for streaming
def genFrames():
    global viewer_count

    with lock:
        viewer_count += 1
        print(f"[+] Client connected. Total viewers: {viewer_count}", flush=True)
        if viewer_count == 1:
            start_camera()

    try:
        timeout = 2
        while True:
            with output.condition:
                start_time = time.time()
                output.condition.wait(timeout)
                elapsed_time = time.time() - start_time

            if elapsed_time > timeout:
                continue

            frame_bytes = output.frame

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')

    except GeneratorExit:
        print("[-] Browser closed connection cleanly.", flush=True)
    except Exception as e:
        print(f"[!] Client connection error: {e}", flush=True)
    finally:
        with lock:
            viewer_count -= 1
            print(f"[-] Client disconnected. Total viewers: {viewer_count}", flush=True)
            if viewer_count == 0:
                stop_camera()

# --- MAIN DASHBOARD HTML ---
HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Pi 3 Pro Camera Dashboard</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background-color: #f4f4f9; text-align: center; }
        .controls { background: white; padding: 15px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin: 0 auto 20px auto; max-width: 800px; text-align: left; }
        .full-screen-btn { background-color: #28a745; display: inline-block; text-decoration: none; padding: 10px 20px; border-radius: 4px; color: white; font-weight: bold; margin-bottom: 15px;}
        .full-screen-btn:hover { background-color: #218838; }
        .capture-btn { background-color: #007bff; border: none; padding: 10px 20px; border-radius: 4px; color: white; font-weight: bold; cursor: pointer; font-size: 16px;}
        .capture-btn:hover { background-color: #0056b3; }
        .mode-btn { background-color: #6c757d; border: none; padding: 10px 15px; border-radius: 4px; color: white; font-weight: bold; cursor: pointer; font-size: 14px; margin-right: 5px; margin-top: 10px;}
        .mode-btn:hover { background-color: #5a6268; }
        .status-msg { margin-top: 5px; font-weight: bold; color: green; font-size: 14px;}
        .section-title { border-top: 1px solid #eee; margin-top: 15px; padding-top: 15px; }
        .slider-group { margin-bottom: 15px; }
        .slider-group label { font-weight: bold; display: inline-block; width: 120px; }
        input[type=range] { width: 60%; vertical-align: middle; }
        .val-display { display: inline-block; width: 40px; text-align: right; font-family: monospace; }
        
        /* NEW: System Vitals HUD CSS */
        .hud-container { display: flex; justify-content: space-between; background: #222; color: #fff; padding: 10px 15px; border-radius: 6px; margin-bottom: 20px; font-family: monospace; font-size: 14px; }
        .hud-item { display: flex; align-items: center; }
        .hud-icon { margin-right: 5px; font-size: 16px; }
        .warning { color: #ff4d4d; font-weight: bold; }
    </style>
</head>
<body>
    <h2>Raspberry Pi 3 Live Stream</h2>

    <div class="controls">
        
        <div class="hud-container">
            <div class="hud-item"><span class="hud-icon">🌡️</span> CPU: <span id="hud-temp">--</span>°C</div>
            <div class="hud-item"><span class="hud-icon">🧠</span> RAM: <span id="hud-ram">--</span>%</div>
            <div class="hud-item"><span class="hud-icon">📶</span> Wi-Fi: <span id="hud-wifi">--</span>%</div>
        </div>

        <h3>Camera Controls</h3>
        <a href="/cam" class="full-screen-btn">📺 Go to Full Livestream</a>
        <button class="capture-btn" onclick="captureImage()">📸 Capture Full HD Image</button>
        <div id="capture_status" class="status-msg"></div>

        <div class="section-title">
            <h4>1. Performance Mode</h4>
            <button class="mode-btn" onclick="setMode('fps')">🚀 Standard (Fast AutoFocus)</button>
            <button class="mode-btn" onclick="setMode('quality')">📸 Max Quality (Boosted Colors)</button>
            <div id="mode_status" class="status-msg"></div>
        </div>

        <div class="section-title">
            <h4>2. Lens & Exposure</h4>
            <div class="slider-group">
                <label>Focus (Lens):</label>
                <input type="range" id="focusSlider" min="0.0" max="10.0" step="0.25" value="0.0" oninput="updateFocusVal(this.value)" onchange="setFocus(this.value)">
                <span class="val-display" id="focus_val">Auto</span>
            </div>
            <div class="slider-group">
                <label>Brightness:</label>
                <input type="range" id="expSlider" min="-2.0" max="2.0" step="0.25" value="0.0" oninput="updateExpVal(this.value)" onchange="setExposure(this.value)">
                <span class="val-display" id="exp_val">0.0</span>
            </div>
            <div id="lens_status" class="status-msg"></div>
        </div>

        <div class="section-title">
            <h4>3. Digital PTZ (Pan / Tilt / Zoom)</h4>
            <div class="slider-group">
                <label>Zoom In:</label>
                <input type="range" id="zoomSlider" min="1.0" max="4.0" step="0.1" value="1.0" oninput="updatePtzVal()" onchange="setPTZ()">
                <span class="val-display" id="zoom_val">1.0x</span>
            </div>
            <div class="slider-group">
                <label>Pan X (L/R):</label>
                <input type="range" id="panXSlider" min="-1.0" max="1.0" step="0.1" value="0.0" oninput="updatePtzVal()" onchange="setPTZ()">
                <span class="val-display" id="panx_val">0.0</span>
            </div>
            <div class="slider-group">
                <label>Pan Y (U/D):</label>
                <input type="range" id="panYSlider" min="-1.0" max="1.0" step="0.1" value="0.0" oninput="updatePtzVal()" onchange="setPTZ()">
                <span class="val-display" id="pany_val">0.0</span>
            </div>
            <div id="ptz_status" class="status-msg"></div>
        </div>
    </div>

    <img src="/video_feed?t={{ t }}" width="800" style="border: 3px solid #333; border-radius: 8px; max-width: 100%;">

    <script>
        // Utilities
        function updateFocusVal(val) { document.getElementById('focus_val').innerText = val; }
        function updateExpVal(val) { document.getElementById('exp_val').innerText = val; }
        function updatePtzVal() {
            document.getElementById('zoom_val').innerText = document.getElementById('zoomSlider').value + "x";
            document.getElementById('panx_val').innerText = document.getElementById('panXSlider').value;
            document.getElementById('pany_val').innerText = document.getElementById('panYSlider').value;
        }

        // Image Capture
        function captureImage() {
            const statusDiv = document.getElementById('capture_status');
            statusDiv.innerText = "Capturing...";
            statusDiv.style.color = "blue";
            fetch('/capture').then(r => r.json()).then(data => {
                statusDiv.innerText = data.status === "success" ? "✅ Saved: " + data.filename : "❌ Error";
                statusDiv.style.color = data.status === "success" ? "green" : "red";
            });
        }

        // Modes
        function setMode(mode) {
            const statusDiv = document.getElementById('mode_status');
            statusDiv.innerText = "Applying mode...";
            statusDiv.style.color = "blue";
            fetch('/set_mode?mode=' + mode).then(r => r.json()).then(data => {
                statusDiv.innerText = data.status === "success" ? "✅ " + data.message : "❌ Error";
                statusDiv.style.color = data.status === "success" ? "green" : "red";
                if(mode === 'fps' || mode === 'quality') document.getElementById('focus_val').innerText = "Auto";
            });
        }

        // Lens & Exposure
        function setFocus(val) {
            const statusDiv = document.getElementById('lens_status');
            statusDiv.innerText = "Moving lens...";
            fetch('/set_focus?val=' + val).then(r => r.json()).then(data => {
                statusDiv.innerText = "✅ Focus Locked (AF Disabled)";
                statusDiv.style.color = "green";
            });
        }
        
        function setExposure(val) {
            const statusDiv = document.getElementById('lens_status');
            statusDiv.innerText = "Adjusting brightness...";
            fetch('/set_exposure?val=' + val).then(r => r.json()).then(data => {
                statusDiv.innerText = "✅ Exposure Applied";
                statusDiv.style.color = "green";
            });
        }

        // PTZ
        function setPTZ() {
            const z = document.getElementById('zoomSlider').value;
            const x = document.getElementById('panXSlider').value;
            const y = document.getElementById('panYSlider').value;
            const statusDiv = document.getElementById('ptz_status');
            
            statusDiv.innerText = "Adjusting crop...";
            statusDiv.style.color = "blue";
            
            fetch(`/set_ptz?zoom=${z}&x=${x}&y=${y}`).then(r => r.json()).then(data => {
                statusDiv.innerText = "✅ PTZ Updated";
                statusDiv.style.color = "green";
            });
        }

        // NEW: Fetch System Vitals every 5 seconds
        function fetchVitals() {
            fetch('/vitals').then(r => r.json()).then(data => {
                const tempEl = document.getElementById('hud-temp');
                const ramEl = document.getElementById('hud-ram');
                const wifiEl = document.getElementById('hud-wifi');

                tempEl.innerText = data.temp;
                ramEl.innerText = data.ram;
                wifiEl.innerText = data.wifi;

                // Make the text red if it gets dangerously high
                tempEl.className = data.temp > 75 ? 'warning' : '';
                ramEl.className = data.ram > 90 ? 'warning' : '';
                wifiEl.className = data.wifi < 40 ? 'warning' : '';
            }).catch(e => console.log("Vitals fetch error"));
        }
        
        // Start fetching immediately, then loop every 5000ms
        fetchVitals();
        setInterval(fetchVitals, 5000);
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
        .breadcrumbs { position: absolute; top: 15px; left: 15px; background: rgba(0, 0, 0, 0.6); padding: 10px 15px; border-radius: 6px; font-family: Arial, sans-serif; backdrop-filter: blur(4px); z-index: 999; }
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
        <img src="/video_feed?t={{ t }}" alt="Live Stream">
    </div>
</body>
</html>
"""

# --- FLASK ROUTES ---
@app.route('/')
def index():
    return render_template_string(HTML_PAGE, t=time.time())

@app.route('/cam')
def cam_page():
    return render_template_string(CAM_HTML_PAGE, t=time.time())

@app.route('/video_feed')
def video_feed():
    return Response(genFrames(), mimetype='multipart/x-mixed-replace; boundary=frame')

#################################################################
#       SYSTEM VITALS API (NEW)                                 #
#################################################################
class SystemVitals(Resource):
    def get(self):
        # 1. Read CPU Temperature
        temp = 0.0
        try:
            with open('/sys/class/thermal/thermal_zone0/temp', 'r') as f:
                temp = round(int(f.read()) / 1000.0, 1)
        except: pass

        # 2. Read RAM Usage
        ram = 0.0
        try:
            with open('/proc/meminfo', 'r') as f:
                lines = f.readlines()
                total = int(lines[0].split()[1])
                available = int(lines[2].split()[1])
                ram = round(((total - available) / total) * 100, 1)
        except: pass

        # 3. Read Wi-Fi Signal Strength
        wifi = 0
        try:
            with open('/proc/net/wireless', 'r') as f:
                lines = f.readlines()
                if len(lines) > 2:
                    data = lines[2].split()
                    qual = float(data[2].strip('.'))
                    # Link quality on Pi is usually out of 70
                    wifi = round((qual / 70.0) * 100)
        except: pass

        return {"temp": temp, "ram": ram, "wifi": wifi}

api.add_resource(SystemVitals, '/vitals')

#################################################################
#       CAMERA CONTROL APIs                                     #
#################################################################
class SetMode(Resource):
    def get(self):
        mode = request.args.get('mode', 'fps')
        try:
            if mode == 'quality':
                picam2.set_controls({
                    "NoiseReductionMode": 2, "Sharpness": 2.5, "Saturation": 1.3, 
                    "Contrast": 1.2, "AfMode": 2, "FrameRate": 30
                })
                return {"status": "success", "message": "Max Quality (Boosted Colors)"}
            else:
                picam2.set_controls({
                    "NoiseReductionMode": 1, "Sharpness": 1.0, "Saturation": 1.0, 
                    "Contrast": 1.0, "AfMode": 2, "FrameRate": 30
                })
                return {"status": "success", "message": "Standard Mode (Fast AutoFocus)"}
        except Exception as e:
            return {"status": "error", "message": str(e)}, 500
api.add_resource(SetMode, '/set_mode')

class SetFocus(Resource):
    def get(self):
        try:
            val = float(request.args.get('val', 0.0))
            picam2.set_controls({"AfMode": 0, "LensPosition": val})
            return {"status": "success"}
        except Exception as e:
            return {"status": "error", "message": str(e)}, 500
api.add_resource(SetFocus, '/set_focus')

class SetExposure(Resource):
    def get(self):
        try:
            val = float(request.args.get('val', 0.0))
            picam2.set_controls({"ExposureValue": val})
            return {"status": "success"}
        except Exception as e:
            return {"status": "error", "message": str(e)}, 500
api.add_resource(SetExposure, '/set_exposure')

class SetPTZ(Resource):
    def get(self):
        try:
            zoom = float(request.args.get('zoom', 1.0))
            pan_x = float(request.args.get('x', 0.0))
            pan_y = float(request.args.get('y', 0.0))
            
            # IMX708 Native Sensor Resolution
            SENSOR_W, SENSOR_H = 4608, 2592
            
            crop_w = SENSOR_W / zoom
            crop_h = SENSOR_H / zoom
            max_x = (SENSOR_W - crop_w) / 2
            max_y = (SENSOR_H - crop_h) / 2
            
            x = max_x + (pan_x * max_x)
            y = max_y + (pan_y * max_y)
            
            picam2.set_controls({"ScalerCrop": (int(x), int(y), int(crop_w), int(crop_h))})
            return {"status": "success"}
        except Exception as e:
            return {"status": "error", "message": str(e)}, 500
api.add_resource(SetPTZ, '/set_ptz')

#################################################################
#       IMAGE CAPTURE                                           #
#################################################################
timelapse_dir = "/home/pi/Desktop/timelapse"
os.makedirs(timelapse_dir, exist_ok=True)

class CaptureImage(Resource):
    def get(self):
        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        final_filename = f"{timelapse_dir}/capture_{timestamp}.jpg" # .jpg is faster and smaller than .png for timelapse

        print("Capturing image...")
        global picam2
        if picam2.started:
            picam2.stop_encoder()
            picam2.stop()
        time.sleep(1)
        picam2.start()
        time.sleep(2) # Let the sensor warm up and adjust auto-exposure
        
        try:
            # 1. Capture directly into RAM as a NumPy array
            image_array = picam2.capture_array()
            
            # 2. Calculate average brightness (0 is pitch black, 255 is pure white)
            brightness = np.mean(image_array)
            print(f"Image brightness score: {brightness:.2f}")
            
            # 3. Define the cutoff for "Mostly Black"
            # Adjust this! Sensor noise usually sits around 1.0 to 5.0 in pure darkness.
            BLACK_THRESHOLD = 8.0 
            
            if brightness < BLACK_THRESHOLD:
                print(f"⏭️ Image is too dark (Score: {brightness:.2f}). Skipping save.")
                stop_camera()
                return {
                    "status": "skipped", 
                    "message": "Image was mostly black", 
                    "brightness": round(brightness, 2)
                }

            # 4. If it's bright enough, convert RGB to BGR (for OpenCV) and save
            image_bgr = cv2.cvtColor(image_array, cv2.COLOR_RGB2BGR)
            cv2.imwrite(final_filename, image_bgr)
            
            print(f"✅ Image saved to {final_filename}")
            stop_camera()

            return {
                "status": "success", 
                "filename": final_filename, 
                "brightness": round(brightness, 2)
            }

        except Exception as e:
            print(f"Error capturing image: {e}")
            stop_camera()
            return {"status": "error", "message": str(e)}
api.add_resource(CaptureImage, '/capture')

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, threaded=True)
