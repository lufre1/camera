#!/bin/bash

# 1. Check for sudo privileges (required to write to /etc/systemd/system/)
if [ "$EUID" -ne 0 ]; then
  echo "❌ Please run this script with sudo: sudo ./install.sh"
  exit 1
fi

# 2. Get the current working directory dynamically
# This assumes you are running the script from inside the downloaded repository
REPO_DIR=$(pwd)
VENV_DIR="$REPO_DIR/cam"
PYTHON_BIN="$VENV_DIR/bin/python"
SCRIPT_PATH="$REPO_DIR/optimized_stream.py"
SERVICE_FILE="/etc/systemd/system/python_camera_stream.service"

echo "📂 Detected repository path: $REPO_DIR"

# 3. Verify the main python script exists in this directory
if [ ! -f "$SCRIPT_PATH" ]; then
    echo "❌ Error: optimized_stream.py not found in $REPO_DIR."
    echo "Please ensure you run this script from the root of the cloned repository."
    exit 1
fi

# 4. Create the systemd service file with dynamic paths
echo "⚙️ Creating systemd service file..."

cat <<EOF > "$SERVICE_FILE"
[Unit]
Description=My Python Script Service
After=multi-user.target

[Service]
Type=simple
User=root
WorkingDirectory=$REPO_DIR
# Note: Removed the trailing '&' from your original file. 
# Systemd Type=simple handles backgrounding automatically; an '&' can cause systemd to think the service crashed.
ExecStart=$PYTHON_BIN $SCRIPT_PATH
ExecStartPre=/bin/sleep 10
Restart=always

[Install]
WantedBy=multi-user.target
EOF

# 5. Set correct permissions for the service file
chmod 644 "$SERVICE_FILE"

# 6. Reload systemd, enable, and start the service
echo "🔄 Reloading systemd daemon..."
systemctl daemon-reload

echo "🚀 Enabling and starting python_camera_stream.service..."
systemctl enable python_camera_stream.service
systemctl restart python_camera_stream.service

echo "✅ Installation complete!"
echo "Check the status of your stream anytime with: sudo systemctl status python_camera_stream.service"