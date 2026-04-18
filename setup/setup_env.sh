#!/bin/bash

echo "=========================================="
echo " Starting Camera Environment Setup..."
echo "=========================================="

# 1. Install system-level dependencies (requires sudo)
echo "[1/4] Installing system hardware libraries..."
sudo apt-get update
sudo apt-get install -y python3-picamera2 python3-dev libcap-dev

# 2. Clean up any broken/old virtual environments
echo "[2/4] Cleaning up old environments..."
if [ -d "cam" ]; then
    rm -rf cam
    echo "Old 'cam' directory removed."
fi

# 3. Create the new virtual environment (inheriting system packages)
echo "[3/4] Creating new virtual environment..."
python3 -m venv --system-site-packages cam

# 4. Activate the environment and install web dependencies
echo "[4/4] Installing Python web libraries..."
source cam/bin/activate
pip install --upgrade pip
pip install flask flask_restful

echo "=========================================="
echo " Setup Complete!"
echo "=========================================="
echo "To start your camera server, run:"
echo "source cam/bin/activate"
echo "python stream_fullhd.py"
echo "=========================================="
