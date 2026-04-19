import io
import time
import os
from threading import Condition, Lock
from flask import Flask, Response, render_template_string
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

# Set to Full HD. (Lowered from 2560x1440 to ensure Pi 3 performance)
video_config = picam2.create_video_configuration(main={'size': (1920, 1080)})
picam2.configure(video_config)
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

            # Stream raw MJPEG directly
            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame_bytes + b'\r\n')
                   
    except GeneratorExit:
        # This catches the exact moment the browser tab is closed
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
    <title>Pi 3 Camera Dashboard</title>
    <style>
        body { font-family: Arial, sans-serif; margin: 20px; background-color: #f4f4f9; text-align: center; }
        .controls { background: white; padding: 15px; border-radius: 8px; box-shadow: 0 2px 4px rgba(0,0,0,0.1); margin: 0 auto 20px auto; max-width: 800px; text-align: left; }
        .full-screen-btn { background-color: #28a745; display: inline-block; text-decoration: none; padding: 10px 20px; border-radius: 4px; color: white; font-weight: bold; margin-bottom: 15px;}
        .full-screen-btn:hover { background-color: #218838; }
        .capture-btn { background-color: #007bff; border: none; padding: 10px 20px; border-radius: 4px; color: white; font-weight: bold; cursor: pointer; font-size: 16px;}
        .capture-btn:hover { background-color: #0056b3; }
        .status-msg { margin-top: 10px; font-weight: bold; color: green; }
    </style>
</head>
<body>
    <h2>Raspberry Pi 3 Live Stream</h2>
    
    <div class="controls">
        <h3>Camera Controls</h3>
        <a href="/cam" class="full-screen-btn">📺 Go to Full Livestream</a>
        <button class="capture-btn" onclick="captureImage()">📸 Capture Full HD Image</button>
        <div id="capture_status" class="status-msg"></div>
    </div>
    
    <img src="/video_feed" width="800" style="border: 3px solid #333; border-radius: 8px; max-width: 100%;">

    <script>
        function captureImage() {
            const statusDiv = document.getElementById('capture_status');
            statusDiv.innerText = "Capturing...";
            statusDiv.style.color = "blue";
            
            fetch('/capture')
            .then(response => response.json())
            .then(data => {
                if (data.status === "success") {
                    statusDiv.innerText = "✅ Image saved: " + data.filename;
                    statusDiv.style.color = "green";
                } else {
                    statusDiv.innerText = "❌ Error capturing image.";
                    statusDiv.style.color = "red";
                }
            })
            .catch(err => {
                statusDiv.innerText = "❌ Network error.";
                statusDiv.style.color = "red";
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
        <img src="/video_feed?{{ t }}" alt="Live Stream">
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
#       CAPTURE IMAGE ROUTE                                     #
#################################################################
timelapse_dir = "/home/pi/Desktop/timelapse"
os.makedirs(timelapse_dir, exist_ok=True)

class CaptureImage(Resource):
    def get(self):
        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        # Changed to .jpg because the live stream frames are JPEGs
        final_filename = f"{timelapse_dir}/capture_{timestamp}.jpg" 

        print("Capturing image from live stream...")
        
        # Grab the latest frame directly from the streaming buffer
        with output.condition:
            frame_bytes = output.frame
            
        if frame_bytes:
            # Write the raw JPEG bytes directly to a file
            with open(final_filename, 'wb') as f:
                f.write(frame_bytes)
            
            print(f"✅ Image saved instantly to {final_filename}")
            return {"status": "success", "filename": final_filename}
        else:
            print("❌ Error: No frame available.")
            return {"status": "error", "message": "Camera not streaming."}, 400

api.add_resource(CaptureImage, '/capture')

if __name__ == '__main__':
    # Run securely on the local network
    app.run(host='0.0.0.0', port=5000, threaded=True)
