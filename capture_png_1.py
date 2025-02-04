#!/usr/bin/python3

# Capture a PNG
# scheduled in `crontab -e`

import time
import datetime

from picamera2 import Picamera2, Preview

picam2 = Picamera2()
#picam2.start_preview(Preview.QTGL)

preview_config = picam2.create_preview_configuration() # main={'size': (2560, 1440)}
capture_config = picam2.create_still_configuration()
picam2.configure(preview_config)

picam2.start()
time.sleep(2)
date = datetime.datetime.now().strftime("%Y-%m-%d_%I-%M%p")
#picam2.capture_file(date+".png")

picam2.switch_mode_and_capture_file(capture_config, "/home/pi/Desktop/timelapse/"+date+".png")
exit