#!/usr/bin/env python3
"""Pi 5 tank camera: MJPEG stream, tiled shrimp detection, labeling UI.

Run directly (`python optimized_stream.py`) for the live service. The app is
split into `stream_app/` (camera lifecycle, detection worker, routes, shared
state); this module only wires it together so importing it never opens the
camera or starts background threads.

Pages:
  /        dashboard (stream + controls + stats)
  /cam     full-screen stream
  /label   dataset labeling queue (shrimp/snail boxes)
  /eval    held-out eval split viewer (old/new predictions vs GT)
  /compare CONF-threshold comparison grid

See AGENTS.md for the model/tiling conventions and the Kaggle loop.
"""

from stream_app.web import create_app

app = create_app()


def main():
    from stream_app.detection import start_background_threads

    start_background_threads()
    app.run(debug=False, host="0.0.0.0", port=5000)


if __name__ == "__main__":
    main()
