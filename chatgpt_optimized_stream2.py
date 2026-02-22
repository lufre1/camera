import picamera2
from picamera2 import Picamera2
from picamera2.encoders import MJPEGEncoder
from picamera2.outputs import FileOutput
import io
import time
import os
import cv2
from flask import Flask, Response
from flask_restful import Resource, Api
from threading import Condition, Thread, Lock
import numpy as np
from ultralytics import YOLO  # <-- NEW IMPORT

# Initialize Flask app
app = Flask(__name__)
api = Api(app)

# Load the YOLO Nano model (it will auto-download the first time you run this)
print("Loading YOLO model...")
model = YOLO("yolo11n.pt")
print("Model loaded.")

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
    global viewer_count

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
                    print(f"Warning: No frame received within {timeout} seconds")
                    continue

                frame_bytes = output.frame

            # --- YOLO INTEGRATION START ---
            # 1. Decode the MJPEG bytes into a format OpenCV/YOLO can read
            nparr = np.frombuffer(frame_bytes, np.uint8)
            img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)

            if img is not None:
                # 2. Run inference. imgsz=320 scales it down for the CPU to handle faster.
                # verbose=False stops it from printing to the console every single frame.
                results = model(img, imgsz=320, verbose=False)
                
                # 3. Draw the bounding boxes on the frame
                annotated_img = results[0].plot()

                # 4. Encode it back to JPEG bytes to send to Flask
                _, buffer = cv2.imencode('.jpg', annotated_img)
                final_frame = buffer.tobytes()
            else:
                final_frame = frame_bytes # Fallback if image decode fails
            # --- YOLO INTEGRATION END ---

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + final_frame + b'\r\n')

    finally:
        with lock:
            viewer_count -= 1  
            if viewer_count == 0:
                stop_camera()  

# Define API route for video feed
class VideoFeed(Resource):
    def get(self):
        return Response(genFrames(),
                        mimetype='multipart/x-mixed-replace; boundary=frame')

#################################################################
#       capture image                   #
#################################################################
# Ensure timelapse directory exists
timelapse_dir = "/home/pi/Desktop/timelapse"
os.makedirs(timelapse_dir, exist_ok=True)

def is_mostly_black(image_path, threshold=10, black_ratio=0.9):
    """Check if the image is mostly black"""
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  
    if image is None:
        return True  

    black_pixels = np.sum(image < threshold)
    total_pixels = image.size
    return (black_pixels / total_pixels) > black_ratio  

class CaptureImage(Resource):
    def get(self):
        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        final_filename = f"{timelapse_dir}/capture_{timestamp}.png"

        print("Capturing image...")
        global picam2
        if picam2.started:
            print("Stopping camera stream (no viewers)...")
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
api.add_resource(VideoFeed, '/cam')

# Run Flask app
if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)