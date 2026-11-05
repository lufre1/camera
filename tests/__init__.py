"""Test suite. Requires only pip packages (flask/opencv/psutil), not the
camera stack: stream_app imports picamera2 lazily."""

import os
import sys

# Make the repo root importable when unittest is invoked from elsewhere.
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
