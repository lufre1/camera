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
User=root
WorkingDirectory=/home/pi/Desktop/camera
ExecStart=/home/pi/cam/bin/python /home/pi/Desktop/camera/optimized_stream.py &
ExecStartPre=/bin/sleep 10
Restart=always

[Install]
WantedBy=multi-user.target
```

- sudo systemctl daemon-reload
- sudo systemctl enable python_camera_stream.service

