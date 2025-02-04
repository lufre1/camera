# autostart

## python camera stream

### installed with

- sudo nano /etc/systemd/system/python_camera_stream.service:

```
[Unit]
Description=My Python Script Service
After=multi-user.target

[Service]
Type=simple
User=pi
WorkingDirectory=/home/pi/Desktop  # Replace with the directory containing your script
ExecStart=/usr/bin/python3 /home/pi/Desktop/stream_working.py &

[Install]
WantedBy=multi-user.target[Unit]
```

- sudo systemctl daemon-reload
- sudo systemctl enable python_camera_stream.service

