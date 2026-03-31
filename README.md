***

# Raspberry Pi Camera Livestream & Auto-Capture 📷

This repository contains the configuration and setup scripts needed to turn a Raspberry Pi into a reliable, continuously running camera livestreaming server. It features an automated Python video stream, NGINX reverse proxying for traffic management, cron-based automated image capturing, and a hardware watchdog to ensure maximum uptime by recovering from freezes errors.

## Features

* **Continuous Video Feed:** Automatically starts the camera stream on boot using `systemd`.
* **Traffic Forwarding:** Uses NGINX as a reverse proxy to serve the stream cleanly and handle large request sizes.
* **Automated Image Capture:** Schedules hourly snapshot captures using `cron`.
* **High Reliability:** Hardware watchdog configured to reboot the Pi automatically in case of critical system hangs.

---

## ⚙️ Prerequisites

* Raspberry Pi running Raspberry Pi OS.
* A connected and enabled camera module.
* Basic required packages (Python 3, NGINX).

---

## Install Script (NOT TESTED!)
How to use it:

    Make the script executable: Before you can run it, you need to grant execution permissions. Navigate to your downloaded repository and run:
    Bash
```
    chmod +x install.sh
```
    Run the script with sudo: Because it creates a systemd service, it requires root access.
    Bash
```
    sudo ./install.sh
```

## 🛠️ Step-by-Step Setup Guide

### 1. Python Virtual Environment (venv)

Raspberry Pi OS comes with `venv` pre-installed. It is highly recommended to isolate the project dependencies.

**Create and Activate:**
```bash
# Create the virtual environment named 'cam'
python3 -m venv cam

# Activate it
source cam/bin/activate
```
*Once activated, install your required packages using `pip install <package_name>`. To exit the environment, simply run `deactivate`.*

**Running Scripts with Sudo:**
When using `sudo`, the system environment is used instead of the virtual environment. To run a script as root using your venv packages, always use the absolute path to the venv's Python binary. You can find this path by activating the venv and running `which python` (e.g., `/home/pi/cam/bin/python`).

### 2. Autostart Service (Systemd)

To ensure the camera stream starts automatically when the Raspberry Pi boots, create a `systemd` service.

1. Open a new service file:
   ```bash
   sudo nano /etc/systemd/system/python_camera_stream.service
   ```
2. Paste the following configuration:
   ```ini
   [Unit]
   Description=My Python Script Service
   After=multi-user.target

   [Service]
   Type=simple
   User=root
   WorkingDirectory=/home/pi/Desktop/camera
   ExecStart=/home/pi/cam/bin/python /home/pi/Desktop/camera/optimized_stream.py
   ExecStartPre=/bin/sleep 10
   Restart=always

   [Install]
   WantedBy=multi-user.target
   ```
3. Enable and start the service:
   ```bash
   sudo systemctl daemon-reload
   sudo systemctl enable python_camera_stream.service
   sudo systemctl start python_camera_stream.service
   ```

### 3. NGINX Reverse Proxy Configuration

NGINX is used to route traffic from port 80/8080 to the internal Python Flask server running on port 5000. 

1. Open the default NGINX site configuration:
   ```bash
   sudo nano /etc/nginx/sites-available/default
   ```
2. Modify the `server` block to include the following proxy configurations (boilerplate comments removed for clarity):
   ```nginx
   server {
       listen 80 default_server;
       listen [::]:80 default_server;
       listen 8080; # Added listener
       
       server_name _;
       root /var/www/html;
       index index.html index.htm index.nginx-debian.html;

       # Allow large request sizes if needed
       client_max_body_size 100M;

       # Standard traffic routing
       location / {
           proxy_pass http://127.0.0.1:5000$request_uri;
           proxy_set_header Host $host;
           proxy_set_header X-Real-IP $remote_addr;
           proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
       }

       # Livestream video feed routing (buffering disabled for lower latency)
       location /video_feed {
           proxy_pass http://127.0.0.1:5000/video_feed;
           proxy_buffering off;
           proxy_set_header Host $host;
           proxy_set_header X-Real-IP $remote_addr;
       }
   }
   ```
3. Restart NGINX to apply changes:
   ```bash
   sudo systemctl restart nginx
   ```

### 4. Automated Image Capturing (Cron)

Set up a `cron` job to automatically trigger an image capture every hour via the local API.

1. Edit the crontab for the `pi` user:
   ```bash
   crontab -e
   ```
2. Add the following line to the bottom of the file:
   ```cron
   # Triggers an image capture at the top of every hour
   0 * * * * curl -s http://localhost:5000/capture
   ```

*(Note: If you need a daily autoreboot, you can also add a reboot schedule to the root crontab via `sudo nano /etc/crontab`)*.

### 5. Hardware Watchdog Setup

To prevent OOM (Out of Memory) errors and total freezes from remaining undetected, configure the systemd hardware watchdog. This ensures the Pi automatically reboots if the system locks up.

1. Edit the systemd configuration file:
   ```bash
   sudo nano /etc/systemd/system.conf
   ```
2. Find, uncomment, and modify (or add) the following lines:
   ```toml
   RuntimeWatchdogSec=14
   RebootWatchdogSec=2min
   ```
3. Save the file and reboot the Raspberry Pi to apply the watchdog. 

**Monitoring the Watchdog:**
You can verify that the watchdog is actively running with the following command:
```bash
systemctl show | grep -i watchdog
```