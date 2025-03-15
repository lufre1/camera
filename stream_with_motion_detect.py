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
viewer_count = 0  # Track the number of viewers
lock = Lock()  # Prevent race conditions when updating viewer_count
output = StreamingOutput()
prev_frame = None
motion_threshold = 50000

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


def detect_motion(frame):
    global prev_frame
    if prev_frame is None:
        prev_frame = frame
        return False

    diff = cv2.absdiff(prev_frame, frame)
    _, thresh = cv2.threshold(diff, 25, 255, cv2.THRESH_BINARY)
    motion_score = np.sum(thresh)

    prev_frame = frame  # Update previous frame
    return motion_score > motion_threshold

def capture_image():
    timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
    filename = f"{timelapse_dir}/capture_{timestamp}.png"
    picam2.capture_file(filename)
    print(f"Motion detected! Image saved: {filename}")

# Generate frames for streaming
def genFrames():
    global viewer_count

    with lock:
        viewer_count += 1  # A new user connected
        if viewer_count == 1:
            start_camera()  # Start camera if first viewer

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
                frame = output.frame

            np_frame = np.frombuffer(frame, dtype=np.uint8)
            img = cv2.imdecode(np_frame, cv2.IMREAD_GRAYSCALE)
            if detect_motion(img):
                capture_image()

            yield (b'--frame\r\n'
                   b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')

    finally:
        with lock:
            viewer_count -= 1  # A user disconnected
            if viewer_count == 0:
                stop_camera()  # Stop camera if no viewers left

# Define API route for video feed
class VideoFeed(Resource):
    def get(self):
        return Response(genFrames(),
                        mimetype='multipart/x-mixed-replace; boundary=frame')

#################################################################
# 		capture image					#
#################################################################
# Ensure timelapse directory exists
timelapse_dir = "/home/pi/Desktop/motion_captures"
os.makedirs(timelapse_dir, exist_ok=True)

def is_mostly_black(image_path, threshold=10, black_ratio=0.9):
    """Check if the image is mostly black"""
    image = cv2.imread(image_path, cv2.IMREAD_GRAYSCALE)  # Load in grayscale
    if image is None:
        return True  # Assume black if image failed to load

    black_pixels = np.sum(image < threshold)
    total_pixels = image.size
    return (black_pixels / total_pixels) > black_ratio  # True if mostly black

class CaptureImage(Resource):
    def get(self):
        timestamp = time.strftime("%Y-%m-%d_%H-%M-%S")
        temp_filename = f"/tmp/temp_capture.png"
        final_filename = f"{timelapse_dir}/capture_{timestamp}.png"

        print("Capturing image...")
        picam2.capture_file(temp_filename)
        print(f"Image saved to {temp_filename}")

        if is_mostly_black(temp_filename):
            os.remove(temp_filename)  # Delete dark images
            return {"status": "skipped", "reason": "mostly black image"}

        os.rename(temp_filename, final_filename)
        print(f"Image moved to {final_filename}")
        return {"status": "success", "filename": final_filename}


api.add_resource(CaptureImage, '/capture')
api.add_resource(VideoFeed, '/cam')
# api.add_resource(VideoFeed, '/')

# Run Flask app
if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)
