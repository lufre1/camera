#!/bin/bash

# 1. Check for sudo privileges
if [ "$EUID" -ne 0 ]; then
  echo "❌ Please run this script with sudo: sudo ./install.sh"
  exit 1
fi

# Detect the actual user who invoked sudo (so root doesn't own the virtual environment)
REAL_USER=${SUDO_USER:-$(whoami)}

# 2. Get the current working directory dynamically
REPO_DIR=$(pwd)
VENV_DIR="$REPO_DIR/cam"
PYTHON_BIN="$VENV_DIR/bin/python"
SCRIPT_PATH="$REPO_DIR/stream_fullhd.py" # Updated to your current script name
SERVICE_FILE="/etc/systemd/system/python_camera_stream.service"
NGINX_CONF="/etc/nginx/sites-available/default"

echo "📂 Detected repository path: $REPO_DIR"
echo "👤 Setting up environment for user: $REAL_USER"
echo "=========================================="

# ---------------------------------------------------------
# ENVIRONMENT SETUP (System Packages, VENV, NGINX)
# ---------------------------------------------------------

echo "📦 [1/7] Installing system hardware libraries and NGINX..."
apt-get update
apt-get install -y python3-picamera2 python3-dev libcap-dev nginx

echo "🧹 [2/7] Cleaning up old environments..."
if [ -d "$VENV_DIR" ]; then
    rm -rf "$VENV_DIR"
    echo "Old 'cam' directory removed."
fi

echo "🐍 [3/7] Creating new virtual environment (inheriting system packages)..."
sudo -u "$REAL_USER" python3 -m venv --system-site-packages "$VENV_DIR"

echo "🌐 [4/7] Installing Python web libraries (Bypassing RAM limits)..."

# Upgrade pip first
sudo -u "$REAL_USER" "$PYTHON_BIN" -m pip install --upgrade pip

# Create a physical temporary folder to prevent the Pi 3B+ from running out of RAM
PHYSICAL_TMP="$REPO_DIR/physical_tmp"
sudo -u "$REAL_USER" mkdir -p "$PHYSICAL_TMP"

# Install everything using the physical SD card for temp storage and disabling cache
sudo -u "$REAL_USER" env TMPDIR="$PHYSICAL_TMP" "$PYTHON_BIN" -m pip install --no-cache-dir flask flask_restful opencv-python-headless

# Clean up the temporary folder
sudo -u "$REAL_USER" rm -rf "$PHYSICAL_TMP"

# ---------------------------------------------------------
# NGINX REVERSE PROXY SETUP
# ---------------------------------------------------------

echo "🛡️ [5/7] Configuring NGINX Reverse Proxy..."

# Backup original NGINX config just in case
if [ ! -f "${NGINX_CONF}.backup" ]; then
    cp "$NGINX_CONF" "${NGINX_CONF}.backup"
    echo "Created backup of default NGINX config."
fi

# Write the new NGINX configuration
cat <<EOF > "$NGINX_CONF"
server {
        listen 80 default_server;
        listen [::]:80 default_server;
        listen 8080;

        server_name _;

        root /var/www/html;
        index index.html index.htm index.nginx-debian.html;

        # Forward standard web traffic to Flask
        location / {
                proxy_pass http://127.0.0.1:5000;
                proxy_set_header Host \$host;
                proxy_set_header X-Real-IP \$remote_addr;
                proxy_set_header X-Forwarded-For \$proxy_add_x_forwarded_for;
        }

        # Forward video feed (with buffering disabled for live stream)
        location /video_feed {
                proxy_pass http://127.0.0.1:5000/video_feed;
                proxy_buffering off;
                proxy_set_header Host \$host;
                proxy_set_header X-Real-IP \$remote_addr;
        }

        # Allow large request sizes if needed
        client_max_body_size 100M;
}
EOF

# Test NGINX configuration
nginx -t
if [ $? -ne 0 ]; then
    echo "❌ NGINX configuration failed! Please check the output above."
    exit 1
fi

echo "🔄 Restarting NGINX..."
systemctl restart nginx

# ---------------------------------------------------------
# HARDWARE WATCHDOG SETUP
# ---------------------------------------------------------

echo "🐕 [6/7] Configuring Hardware Watchdog..."

# 1. Enable watchdog chip in boot config (handles new and old Pi OS paths)
BOOT_CONF="/boot/firmware/config.txt"
if [ ! -f "$BOOT_CONF" ]; then
    BOOT_CONF="/boot/config.txt"
fi

if ! grep -q "^dtparam=watchdog=on" "$BOOT_CONF"; then
    echo "dtparam=watchdog=on" >> "$BOOT_CONF"
    echo "✅ Enabled hardware watchdog in $BOOT_CONF"
else
    echo "✅ Hardware watchdog already enabled in $BOOT_CONF"
fi

# 2. Configure systemd override for the 14-second limit
mkdir -p /etc/systemd/system.conf.d
cat <<EOF > /etc/systemd/system.conf.d/watchdog.conf
[Manager]
RuntimeWatchdogSec=14s
RebootWatchdogSec=2min
EOF

# Reload systemd to apply the watchdog settings
systemctl daemon-reexec
echo "✅ Applied systemd watchdog configuration (14s/2min)."

# ---------------------------------------------------------
# WI-FI KEEP-ALIVE SETUP
# ---------------------------------------------------------

echo "📡 [7/7] Configuring Wi-Fi Keep-Alive Auto-Reconnect..."

KEEPALIVE_SCRIPT="/usr/local/bin/wifi-keepalive.sh"
CRON_FILE="/etc/cron.d/wifi-keepalive"

# Create the bash script
cat <<'EOF' > "$KEEPALIVE_SCRIPT"
#!/bin/bash
# Target your Fritz!Box router
ROUTER_IP="192.168.178.1"

# Ping the router twice. If it fails, restart the network.
if ! ping -c 2 $ROUTER_IP > /dev/null 2>&1; then
    echo "$(date): Wi-Fi connection lost. Restarting NetworkManager..." >> /var/log/wifi-keepalive.log
    systemctl restart NetworkManager
    sleep 10
fi
EOF

# Make it executable
chmod +x "$KEEPALIVE_SCRIPT"

# Add it to system-wide cron to run every single minute as root
echo "* * * * * root $KEEPALIVE_SCRIPT" > "$CRON_FILE"
chmod 644 "$CRON_FILE"

echo "✅ Wi-Fi Keep-Alive installed. Pi will self-rescue if the mesh network drops it."
echo "=========================================="

# ---------------------------------------------------------
# SYSTEMD SERVICE SETUP
# ---------------------------------------------------------

# Verify the main python script exists in this directory
if [ ! -f "$SCRIPT_PATH" ]; then
    echo "❌ Error: $SCRIPT_PATH not found."
    echo "Please ensure you run this script from the root of the cloned repository."
    exit 1
fi

# Create the systemd service file with dynamic paths
echo "⚙️ Creating systemd service file..."

cat <<EOF > "$SERVICE_FILE"
[Unit]
Description=My Python Script Service
After=multi-user.target network.target

[Service]
Type=simple
User=root
WorkingDirectory=$REPO_DIR
ExecStart=$PYTHON_BIN $SCRIPT_PATH
ExecStartPre=/bin/sleep 10
Restart=always

[Install]
WantedBy=multi-user.target
EOF

# Set correct permissions for the service file
chmod 644 "$SERVICE_FILE"

# Reload systemd, enable, and start the service
echo "🔄 Reloading systemd daemon..."
systemctl daemon-reload

echo "🚀 Enabling and starting python_camera_stream.service..."
systemctl enable python_camera_stream.service
systemctl restart python_camera_stream.service

echo "✅ Installation complete!"
echo "🎥 You can now view your stream by typing your Pi's IP address into your browser."
echo "⚠️  NOTE: A reboot is required for the hardware watchdog to fully activate for the first time. (sudo reboot)"
