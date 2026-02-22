import picamera2
from picamera2 import Picamera2
from picamera2.encoders import MJPEGEncoder
from picamera2.outputs import FileOutput
import io
import time
import os
import cv2
from flask import Flask, Response, render_template_string, jsonify, request
from flask_restful import Resource, Api
from threading import Condition, Lock
import numpy as np
from ultralytics import YOLO

# Initialize Flask app
app = Flask(__name__)
api = Api(app)

# --- AI STATE VARIABLES ---
ai_enabled = True
current_model_name = "yolo11n.pt"
print(f"Loading initial YOLO model: {current_model_name}...")
model = YOLO(current_model_name)
model_lock = Lock()  

# --- OCR STATE VARIABLES (Lazy Loaded) ---
ocr_engines = {'easyocr': None, 'paddleocr': None}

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
def genFrames():
    global viewer_count, ai_enabled, model

    with lock:
        viewer_count += 1  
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
        with lock:
            viewer_count -= 1  
            if viewer_count == 0:
                stop_camera()  

# --- MAIN DASHBOARD HTML ---
HTML_PAGE = """
<!DOCTYPE html>
<html>
<head>
    <title>Pi 5 AI Dashboard</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background-color: #f4f4f9; }
        .controls { background: white; padding: 15px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px; display: inline-block; vertical-align: top;}
        button { padding: 8px 16px; cursor: pointer; border: none; border-radius: 4px; background-color: #007bff; color: white; font-weight: bold; margin-right: 5px;}
        button:hover { background-color: #0056b3; }
        .ocr-btn { background-color: #ff9900; }
        .ocr-btn:hover { background-color: #cc7a00; }
        select { padding: 8px; margin-right: 5px;}
        .warning { color: red; font-size: 0.9em; margin-top: 10px; max-width: 400px;}
        .full-screen-btn { background-color: #28a745; margin-top: 15px; display: block; text-align: center; text-decoration: none; padding: 10px; border-radius: 4px; color: white; font-weight: bold;}
        .full-screen-btn:hover { background-color: #218838; }
        .ocr-result-box { margin-top: 10px; padding: 10px; background: #e9ecef; border-radius: 4px; font-family: monospace; font-size: 1.2em; min-height: 24px;}
    </style>
</head>
<body>
    <h2>Raspberry Pi 5 Live AI Stream</h2>
    
    <div style="display: flex; gap: 20px; flex-wrap: wrap;">
        <div class="controls">
            <h3>Object Detection (YOLO)</h3>
            <div style="margin-bottom: 15px;">
                <strong>AI Detection: </strong>
                <button onclick="toggleAI()">Turn ON / OFF</button>
                <span id="ai_status" style="margin-left: 10px; font-weight: bold; color: green;">ON</span>
            </div>
            
            <div>
                <strong>Select Model: </strong>
                <select id="model_select">
                    <option value="yolo11n.pt">Nano (Fastest, Recommended)</option>
                    <option value="yolo11s.pt">Small (Slower)</option>
                    <option value="yolo11m.pt">Medium (Very Slow)</option>
                    <option value="yolo11l.pt">Large (Slideshow!)</option>
                </select>
                <button onclick="switchModel()">Load Model</button>
                <span id="model_status" style="margin-left: 10px; font-style: italic;"></span>
            </div>
            <a href="/cam" class="full-screen-btn">📺 Go to Full Livestream (/cam)</a>
        </div>

        <div class="controls">
            <h3>Read Display (OCR)</h3>
            <div>
                <strong>Engine: </strong>
                <select id="ocr_engine">
                    <option value="easyocr">EasyOCR (Good for Numbers)</option>
                    <option value="paddleocr">PaddleOCR (Fast & Lightweight)</option>
                </select>
                <button class="ocr-btn" onclick="readOCR()">📸 Snapshot & Read</button>
            </div>
            <div class="ocr-result-box">
                <strong style="color: #555;">Result:</strong> <span id="ocr_result">Waiting...</span>
            </div>
            <div class="warning">*Note: First click takes 10-20 seconds to load the OCR model into RAM. Invisible center cropping is applied.</div>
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

        function readOCR() {
            const engineName = document.getElementById('ocr_engine').value;
            const resultSpan = document.getElementById('ocr_result');
            resultSpan.innerText = "Processing center crop...";
            resultSpan.style.color = "#007bff";

            fetch('/api/read_ocr', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ engine: engineName })
            })
            .then(response => response.json())
            .then(data => {
                resultSpan.style.color = "black";
                if (data.status === "success") {
                    resultSpan.innerText = data.text;
                } else {
                    resultSpan.innerText = "Error: " + data.message;
                }
            });
        }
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
    return Response(genFrames(), mimetype='multipart/x-mixed-replace; boundary=frame')

@app.route('/api/toggle_ai', methods=['POST'])
def toggle_ai():
    global ai_enabled
    ai_enabled = not ai_enabled
    return jsonify({"status": "success", "ai_enabled": ai_enabled})

@app.route('/api/switch_model', methods=['POST'])
def switch_model():
    global model, current_model_name
    data = request.get_json()
    new_model_name = data.get('model')

    if new_model_name in ["yolo11n.pt", "yolo11s.pt", "yolo11m.pt", "yolo11l.pt"]:
        try:
            with model_lock:
                print(f"Switching model to {new_model_name}...")
                model = YOLO(new_model_name)
                current_model_name = new_model_name
            return jsonify({"status": "success", "model": current_model_name})
        except Exception as e:
            return jsonify({"status": "error", "message": str(e)}), 500
    
    return jsonify({"status": "error", "message": "Invalid model name"}), 400

# --- UPDATED OCR ROUTE (Fixed Speed & PaddleOCR Crash) ---
@app.route('/api/read_ocr', methods=['POST'])
def read_ocr():
    global ocr_engines
    data = request.get_json()
    engine = data.get('engine', 'easyocr')

    with output.condition:
        frame_bytes = output.frame

    if frame_bytes is None:
        return jsonify({"status": "error", "message": "Camera warming up, try again."})

    nparr = np.frombuffer(frame_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # --- INVISIBLE PRE-PROCESSING ---
    h, w = img.shape[:2]
    
    # 1. Crop exactly the center (using 40% of the width and 20% of the height)
    crop_w, crop_h = int(w * 0.4), int(h * 0.2)
    x1 = int((w - crop_w) / 2)
    y1 = int((h - crop_h) / 2)
    cropped_img = img[y1:y1+crop_h, x1:x1+crop_w]

    # 2. DOWNSIZE THE CROP (This fixes the EasyOCR freeze!)
    # Shrinking it to 400 pixels wide drastically reduces the math the CPU has to do.
    scale_percent = 400.0 / float(crop_w)
    new_w = int(crop_w * scale_percent)
    new_h = int(crop_h * scale_percent)
    small_img = cv2.resize(cropped_img, (new_w, new_h))

    # 3. Convert to grayscale 
    gray_img = cv2.cvtColor(small_img, cv2.COLOR_BGR2GRAY)

    # 4. Save debug image to desktop
    debug_path = "/home/pi/Desktop/ocr_debug.jpg"
    cv2.imwrite(debug_path, gray_img)

    text_result = ""

    try:
        with model_lock:
            if engine == 'easyocr':
                if ocr_engines['easyocr'] is None:
                    print("First run: Loading EasyOCR into memory...")
                    import easyocr
                    ocr_engines['easyocr'] = easyocr.Reader(['en'], gpu=False)
                
                # Run OCR on the tiny grayscale image
                results = ocr_engines['easyocr'].readtext(gray_img, allowlist='0123456789.C°F-')
                text_result = " | ".join([res[1] for res in results])

            elif engine == 'paddleocr':
                if ocr_engines['paddleocr'] is None:
                    print("First run: Loading PaddleOCR into memory...")
                    from paddleocr import PaddleOCR
                    ocr_engines['paddleocr'] = PaddleOCR(use_angle_cls=True, lang='en')
                
                # Convert back to 3-channel for Paddle, but keep it small!
                gray_3c = cv2.cvtColor(gray_img, cv2.COLOR_GRAY2BGR)
                
                # FIX: Removed the buggy 'cls=True' argument
                results = ocr_engines['paddleocr'].ocr(gray_3c)
                
                if results and results[0]:
                    text_result = " | ".join([line[1][0] for line in results[0]])

        if not text_result:
            text_result = f"No text detected. Check {debug_path}!"

        return jsonify({"status": "success", "text": text_result})

    except Exception as e:
        print(f"OCR Error: {e}")
        return jsonify({"status": "error", "message": str(e)})

#################################################################
#       CAPTURE IMAGE ROUTE                                     #
#################################################################
timelapse_dir = "/home/pi/Desktop/timelapse"
os.makedirs(timelapse_dir, exist_ok=True)

class CaptureImage(Resource):
    def get(self):
        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        final_filename = f"{timelapse_dir}/capture_{timestamp}.png"

        print("Capturing image...")
        global picam2
        if picam2.started:
            picam2.stop_encoder()
            picam2.stop()
        time.sleep(1)
        picam2.start()
        time.sleep(2)
        picam2.capture_file(final_filename)
        print(f"Image saved to {final_filename}")
        stop_camera()

        return {"status": "success", "filename": final_filename}

api.add_resource(CaptureImage, '/capture')

if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)