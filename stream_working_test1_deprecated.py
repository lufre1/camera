import picamera2 #camera module for RPi camera
from picamera2 import Picamera2
from picamera2.encoders import JpegEncoder, H264Encoder, MJPEGEncoder
from picamera2.outputs import FileOutput, FfmpegOutput
import io

import subprocess
from flask import Flask, Response
from flask_restful import Resource, Api, reqparse, abort
import atexit
from datetime import datetime
from threading import Condition
import time 

app = Flask(__name__)
api = Api(app)

class StreamingOutput(io.BufferedIOBase):
	def __init__(self):
		self.frame = None
		self.condition = Condition()

	def write(self, buf):
		with self.condition:
			self.frame = buf
			self.condition.notify_all()
		
#defines the function that generates our frames
def genFrames():
    try:
        with picamera2.Picamera2() as camera:
            try:
                camera.configure(camera.create_video_configuration(main={'size': (2560, 1440)})) # (1920, 1080) main={"size": (2200, 1080)}
            except Exception as e:
                print(f"Camera Error: {e}", e)
                # exit, flask will auto restart
                return
            encoder = JpegEncoder() #H264Encoder()
            #output1 = FfmpegOutput('test2.mp4', audio=False) 
            output3 = StreamingOutput()
            output2 = FileOutput(output3)
            encoder.output = [output2] #output1,

            camera.start_encoder(encoder)
            camera.autofocus_cycle(wait=False)
            camera.start()

            print('done')
            
            timeout = 1  # seconds
            print('Streaming...')
            
            while True:
                
                with output3.condition:
                    try:
                        # Check for frame within the timeout
                        start_time = time.time()
                        output3.condition.wait(timeout)
                        elapsed_time = time.time() - start_time
                        if elapsed_time > timeout:
                            print(f"Timeout: No frame received within {timeout} seconds")
                            # Consider investigation, retry, or logging
                            exit(1)  # Exit on 
                        frame = output3.frame
                        
                    except TimeoutError:
                        print("TimeoutError: Frame acquisition timed out")
                        exit(1)
                        
                yield (b'--frame\r\n'
                    b'Content-Type: image/jpeg\r\n\r\n' + frame + b'\r\n')
    except Exception as e:
        print("Unexpected Error:", e)
        exit(1)
            
#defines the route that will access the video feed and call the feed function
class video_feed(Resource):
	def get(self):
		return Response(genFrames(),
                    mimetype='multipart/x-mixed-replace; boundary=frame')


api.add_resource(video_feed, '/cam')


if __name__ == '__main__':
	app.run(debug = False, host = '0.0.0.0', port=5000)

