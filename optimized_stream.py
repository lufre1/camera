import picamera2
from picamera2 import Picamera2
from picamera2.encoders import MJPEGEncoder
from picamera2.outputs import FileOutput
import io
import time
import os
import cv2
import base64
import requests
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
    <title>Pi 5 AI Dashboard</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background-color: #f4f4f9; }
        .controls { background: white; padding: 15px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin-bottom: 20px; display: inline-block; vertical-align: top; max-width: 450px;}
        button { padding: 8px 16px; cursor: pointer; border: none; border-radius: 4px; background-color: #007bff; color: white; font-weight: bold; margin-right: 5px;}
        button:hover { background-color: #0056b3; }
        .vlm-btn { background-color: #6f42c1; }
        .vlm-btn:hover { background-color: #59339d; }
        select, input[type="text"] { padding: 8px; margin-right: 5px; width: 60%;}
        .warning { color: #856404; background-color: #fff3cd; padding: 10px; border-radius: 4px; font-size: 0.9em; margin-top: 10px;}
        .full-screen-btn { background-color: #28a745; margin-top: 15px; display: block; text-align: center; text-decoration: none; padding: 10px; border-radius: 4px; color: white; font-weight: bold;}
        .full-screen-btn:hover { background-color: #218838; }
        .vlm-result-box { margin-top: 10px; padding: 10px; background: #e9ecef; border-radius: 4px; font-family: Arial, sans-serif; font-size: 1.1em; min-height: 40px;}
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
            <h3>Vision Language Model (VLM)</h3>
            <div style="margin-bottom: 10px;">
                <strong>Prompt: </strong>
                <input type="text" id="vlm_prompt" value="Describe this image in one short sentence." placeholder="Ask the AI about the image...">
            </div>
            <div>
                <strong>Model: </strong>
                <select id="vlm_model" style="width: 45%; padding: 8px;">
                    <option value="">Loading installed models...</option>
                </select>
                <button class="vlm-btn" id="vlm_btn" onclick="askVLM()" disabled>🧠 Ask VLM</button>
            </div>
            <div class="vlm-result-box">
                <strong style="color: #555;">Result:</strong> <span id="vlm_result">Waiting for prompt...</span>
            </div>
            <div class="warning">*Note: Requires Ollama to be running in the background. Processing takes 10-40 seconds on Pi 5.</div>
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

        function askVLM() {
            const promptText = document.getElementById('vlm_prompt').value;
            const modelName = document.getElementById('vlm_model').value;
            const resultSpan = document.getElementById('vlm_result');
            
            resultSpan.innerText = "Processing image (this may take a minute)...";
            resultSpan.style.color = "#007bff";

            fetch('/api/ask_vision', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ prompt: promptText, model: modelName })
            })
            .then(response => {
                // This checks if the server crashed or dropped the connection
                if (!response.ok) {
                    throw new Error(`Server dropped connection (Status: ${response.status})`);
                }
                return response.json();
            })
            .then(data => {
                resultSpan.style.color = "black";
                if (data.status === "success") {
                    resultSpan.innerText = data.text;
                } else {
                    resultSpan.innerText = "Error: " + data.message;
                }
            })
            .catch(error => {
                // This catches browser timeouts and network disconnects!
                resultSpan.style.color = "red";
                resultSpan.innerText = "Network Error: " + error.message + " (Check terminal to see if Flask crashed!)";
            });
        }
        // Auto-fetch available VLM models on page load
        document.addEventListener('DOMContentLoaded', function() {
            fetch('/api/get_vlm_models')
            .then(response => response.json())
            .then(data => {
                const select = document.getElementById('vlm_model');
                const btn = document.getElementById('vlm_btn');
                select.innerHTML = ''; // Clear the "Loading..." text
                
                if (data.status === 'success' && data.models.length > 0) {
                    data.models.forEach(model => {
                        let option = document.createElement('option');
                        option.value = model;
                        // Capitalize the first letter for a cleaner look
                        option.text = model.charAt(0).toUpperCase() + model.slice(1); 
                        select.appendChild(option);
                    });
                    btn.disabled = false; // Enable the Ask button
                } else {
                    let option = document.createElement('option');
                    option.text = "No models installed! Use terminal to pull one.";
                    select.appendChild(option);
                }
            })
            .catch(err => {
                console.error("Failed to load models:", err);
                document.getElementById('vlm_model').innerHTML = '<option>Error loading models</option>';
            });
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

@app.route('/api/get_vlm_models', methods=['GET'])
def get_vlm_models():
    try:
        # Ask Ollama what models it currently has saved to the Pi
        response = requests.get('http://localhost:11434/api/tags', timeout=2)
        if response.status_code == 200:
            # Extract just the names (e.g., 'moondream:latest')
            models = [m['name'] for m in response.json().get('models', [])]
            return jsonify({"status": "success", "models": models})
        return jsonify({"status": "error", "models": []})
    except Exception as e:
        print(f"Error fetching models: {e}")
        return jsonify({"status": "error", "models": []})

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

def download_model_background(model_name):
    print(f"Starting background download for {model_name}...")
    try:
        # We give it a huge 20-minute timeout for slow internet connections
        requests.post('http://localhost:11434/api/pull', json={"model": model_name, "stream": False}, timeout=1200)
        print(f"✅ Successfully downloaded {model_name}! Ready for use.")
    except Exception as e:
        print(f"❌ Error downloading {model_name}: {e}")


# --- VLM INFERENCE ROUTE ---
@app.route('/api/ask_vision', methods=['POST'])
def ask_vision():
    data = request.get_json()
    prompt = data.get('prompt', 'Describe this image.')
    model_name = data.get('model', 'moondream')

    # 1. CHECK IF OLLAMA IS RUNNING AND MODEL IS INSTALLED
    try:
        tags_resp = requests.get('http://localhost:11434/api/tags', timeout=5)
        if tags_resp.status_code == 200:
            installed_models = [m['name'] for m in tags_resp.json().get('models', [])]
            
            # Ollama often appends ':latest' to default models
            check_name = model_name if ":" in model_name else f"{model_name}:latest"
            
            # 2. TRIGGER AUTO-DOWNLOAD IF MISSING
            if check_name not in installed_models and model_name not in installed_models:
                # Start the download in the background so the browser doesn't freeze/timeout
                threading.Thread(target=download_model_background, args=(model_name,)).start()
                return jsonify({
                    "status": "success", 
                    "text": f"⬇️ Model '{model_name}' was not found. I have automatically started downloading it in the background! Please wait a few minutes for it to finish and then click 'Ask' again."
                })
    except requests.exceptions.ConnectionError:
        return jsonify({"status": "error", "message": "Could not connect to Ollama. Is the Ollama background service running?"})

    # 3. PROCEED WITH IMAGE PROCESSING (If model exists)
    with output.condition:
        frame_bytes = output.frame

    if frame_bytes is None:
        return jsonify({"status": "error", "message": "Camera warming up, try again."})

    nparr = np.frombuffer(frame_bytes, np.uint8)
    img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

    # --- IMAGE PRE-PROCESSING FOR PI 5 ---
    h, w = img.shape[:2]
    
    # 1. DIGITAL ZOOM: Crop to the center 50% of the image
    crop_w, crop_h = int(w * 0.5), int(h * 0.5)
    x1 = int((w - crop_w) / 2)
    y1 = int((h - crop_h) / 2)
    img = img[y1:y1+crop_h, x1:x1+crop_w]
    
    max_dim = 384.0  # 256.0  # Ultra-fast resolution
    scale = max_dim / max(h, w)
    
    if scale < 1.0:
        new_w, new_h = int(w * scale), int(h * scale)
        img = cv2.resize(img, (new_w, new_h))

    # Convert to base64 for Ollama API
    _, buffer = cv2.imencode('.jpg', img)
    img_base64 = base64.b64encode(buffer).decode('utf-8')

    # 4. INFERENCE
    # inject user prompt
    #prompt = f"Answer in maximum 20 words. Do not repeat yourself. {prompt}"
    
    try:
        response = requests.post('http://localhost:11434/api/generate', json={
            "model": model_name,
            "prompt": prompt,
            # small models hate system prompts
            # "system": "You are a robotic vision module. Provide extremely short, direct answers. Never use conversational filler like 'The image shows', 'I can see', or 'This is a'. Output only the core facts. Maximum length: 30 words.",
            "images": [img_base64],
            "stream": False,
            # "format": "json",
            "options": {
                "num_ctx": 2048,
                "temperature": 0.0,       
                # "repeat_penalty": 1.2,    # Lowered slightly so it doesn't hallucinate
                "num_predict": 50,        
                # "stop": ["yes.", "no."]
            }
        }, timeout=300)
        
        if response.status_code == 200:
            text_result = response.json().get('response', 'No response.')
            return jsonify({"status": "success", "text": text_result})
        else:
            try:
                error_detail = response.json().get("error", "Unknown internal error")
            except:
                error_detail = response.text
            return jsonify({"status": "error", "message": f"Ollama Crash: {error_detail}"})

    except requests.exceptions.Timeout:
        return jsonify({"status": "error", "message": "The Pi is taking too long to process the image. Try a smaller model like Moondream!"})
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)})
    finally:
        import gc
        gc.collect() # Free up RAM automatically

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
