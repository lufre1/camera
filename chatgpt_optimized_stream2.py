import picamera2
from picamera2 import Picamera2
from picamera2.encoders import MJPEGEncoder
from picamera2.outputs import FileOutput
import io
import time
from flask import Flask, Response
from flask_restful import Resource, Api
from threading import Condition, Thread, Lock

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

# Detect max resolution
modes = picam2.sensor_modes
if not modes:
    raise RuntimeError("No sensor modes found! Check camera connection.")

max_mode = max(modes, key=lambda mode: mode["size"])
print(f"Using Max Resolution: {max_mode['size']}")

# Configure camera
video_config = picam2.create_video_configuration(main={'size': max_mode["size"]})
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

api.add_resource(VideoFeed, '/cam')

# Run Flask app
if __name__ == '__main__':
    app.run(debug=False, host='0.0.0.0', port=5000)
