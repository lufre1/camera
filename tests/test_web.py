"""Flask route and labeling round-trip tests (no camera, no model weights)."""

import os
import shutil
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

import optimized_stream
import shrimp_tiled
from stream_app import detection, state


class _TempDataset:
    """Point the label/eval routes at a throwaway dataset tree."""

    def __enter__(self):
        self.root = tempfile.mkdtemp(prefix="shrimp_test_")
        self.raw = os.path.join(self.root, "raw")
        self.labels = os.path.join(self.root, "labels")
        self.clips = os.path.join(self.root, "clips")
        os.makedirs(self.raw)
        os.makedirs(self.labels)
        self._saved = (state.LABEL_RAW_DIR, state.LABEL_LABELS_DIR,
                       state.CLIPS_ROOT)
        state.LABEL_RAW_DIR = self.raw
        state.LABEL_LABELS_DIR = self.labels
        state.CLIPS_ROOT = self.clips
        return self

    def __exit__(self, *exc):
        (state.LABEL_RAW_DIR, state.LABEL_LABELS_DIR,
         state.CLIPS_ROOT) = self._saved
        shutil.rmtree(self.root, ignore_errors=True)

    def add_frame(self, name, width=100, height=80):
        path = os.path.join(self.raw, name)
        cv2.imwrite(path, np.full((height, width, 3), 180, dtype=np.uint8))
        return path


class WebTests(unittest.TestCase):
    def setUp(self):
        self.client = optimized_stream.app.test_client()
        self._ai = state.ai_enabled
        state.ai_enabled = False
        shrimp_tiled.set_config(state.DEFAULT_MODEL_NAME)
        shrimp_tiled.set_conf_override(None)
        shrimp_tiled.set_snail_conf_override(None)

    def tearDown(self):
        state.ai_enabled = self._ai
        shrimp_tiled.set_config(state.DEFAULT_MODEL_NAME)
        shrimp_tiled.set_conf_override(None)
        shrimp_tiled.set_snail_conf_override(None)

    def test_pages_render(self):
        for path in ("/", "/cam", "/label", "/eval", "/compare"):
            with self.subTest(path=path):
                r = self.client.get(path)
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.mimetype, "text/html")

    def test_index_offers_only_live_models(self):
        html = self.client.get("/").get_data(as_text=True)
        self.assertIn("shrimp_snail_4tile_v2.pt", html)
        self.assertIn("yolo11n.pt", html)
        # The 1-class snail annotator must not be switchable on the live page.
        self.assertNotIn("snail_annotator_416.pt", html)

    def test_label_page_carries_initial_clip_and_static_assets(self):
        html = self.client.get("/label?clip=demo").get_data(as_text=True)
        self.assertIn('data-initial-clip="demo"', html)
        self.assertIn("/static/label.js", html)
        self.assertIn("/static/theme.css", html)
        for marker in ("{{", "{%"):
            self.assertNotIn(marker, html)

    def test_dashboard_uses_canvas_overlay_not_server_png_polling(self):
        html = self.client.get("/").get_data(as_text=True)
        self.assertIn('<canvas id="shrimpOverlay"', html)
        self.assertIn("/static/overlay.js", html)
        self.assertNotIn("/shrimp_overlay.png?t=", html)

    def test_overlay_etag_and_304(self):
        r = self.client.get("/shrimp_overlay.png")
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.mimetype, "image/png")
        self.assertTrue(r.headers.get("ETag"))
        self.assertTrue(r.headers.get("Cache-Control") == "no-cache")

        r2 = self.client.get("/shrimp_overlay.png",
                             headers={"If-None-Match": r.headers["ETag"]})
        self.assertEqual(r2.status_code, 304)

    def test_shrimp_dets_shape(self):
        d = self.client.get("/api/shrimp_dets").get_json()
        self.assertEqual(d["frame"], [state.STREAM_W, state.STREAM_H])
        self.assertIn("count", d)
        self.assertIn("config", d)
        self.assertIn("tracks", d)

    def test_model_switch_rejects_unlisted_name(self):
        r = self.client.post("/api/switch_model", json={"model": "wat.pt"})
        self.assertEqual(r.status_code, 400)
        self.assertEqual(r.get_json()["status"], "error")

    def test_model_switch_rejects_missing_file(self):
        # Point the model lookup at an empty directory so the result does not
        # depend on which weights happen to be present (the dev worktree has
        # none, the live repo has the deployed model).
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(state, "REPO", tmp):
            r = self.client.post("/api/switch_model",
                                 json={"model": state.DEFAULT_MODEL_NAME})
        self.assertEqual(r.status_code, 400)
        self.assertIn("not found", r.get_json()["message"])

    def test_det_conf_validation(self):
        r = self.client.post("/api/det_conf", json={"cls": 2, "conf": 0.5})
        self.assertEqual(r.status_code, 400)
        r = self.client.post("/api/det_conf", json={"cls": 0, "conf": 0.01})
        self.assertEqual(r.status_code, 400)
        r = self.client.post("/api/det_conf", json={"cls": 0, "conf": 0.8})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["active"], 0.8)
        r = self.client.post("/api/det_conf", json={"cls": 0, "conf": None})
        self.assertEqual(r.status_code, 200)
        self.assertEqual(r.get_json()["active"], 0.5)

    def test_label_clip_traversal_is_ignored(self):
        d = self.client.get("/api/label/frames?clip=../evil").get_json()
        self.assertEqual(d["frames"], [])
        self.assertEqual(d["total"], 0)

    def test_label_save_read_skip_roundtrip(self):
        with _TempDataset() as ds:
            ds.add_frame("frame1.jpg", width=100, height=80)
            ds.add_frame("frame2.jpg", width=100, height=80)

            q = self.client.get("/api/label/frames").get_json()
            self.assertEqual(q["frames"], ["frame1.jpg", "frame2.jpg"])
            self.assertEqual(q["total"], 2)

            r = self.client.post("/api/label/save", json={
                "name": "frame1.jpg",
                "boxes": [{"x1": 10, "y1": 20, "x2": 50, "y2": 60, "cls": 0},
                          {"x1": 60, "y1": 10, "x2": 90, "y2": 40, "cls": 1}],
            })
            self.assertEqual(r.status_code, 200)
            self.assertEqual(r.get_json()["boxes"], 2)
            self.assertEqual(r.get_json()["next"], "frame2.jpg")

            with open(os.path.join(ds.labels, "frame1.txt")) as f:
                rows = [line.split() for line in f.read().splitlines()]
            self.assertEqual(len(rows), 2)
            self.assertEqual({row[0] for row in rows}, {"0", "1"})
            self.assertAlmostEqual(float(rows[0][1]), 0.30, places=5)
            self.assertAlmostEqual(float(rows[0][4]), 0.50, places=5)

            boxes = self.client.get(
                "/api/label/boxes?name=frame1.jpg").get_json()["boxes"]
            self.assertEqual(len(boxes), 2)
            self.assertAlmostEqual(boxes[0]["x1"], 10, places=3)
            self.assertAlmostEqual(boxes[1]["cls"], 1)

            r = self.client.post("/api/label/skip", json={"name": "frame2.jpg"})
            self.assertEqual(r.status_code, 200)
            self.assertIsNone(r.get_json()["next"])
            self.assertEqual(r.get_json()["skipped"], 1)
            self.assertEqual(os.path.getsize(
                os.path.join(ds.labels, "frame2.txt")), 0)

    def test_label_save_rejects_empty_and_unknown_frames(self):
        with _TempDataset() as ds:
            ds.add_frame("frame1.jpg")
            r = self.client.post("/api/label/save",
                                 json={"name": "frame1.jpg", "boxes": []})
            self.assertEqual(r.status_code, 400)
            r = self.client.post("/api/label/save",
                                 json={"name": "nope.jpg", "boxes": [
                                     {"x1": 1, "y1": 1, "x2": 5, "y2": 5}]})
            self.assertEqual(r.status_code, 400)

    def test_label_save_clamps_boxes_to_frame(self):
        with _TempDataset() as ds:
            ds.add_frame("frame1.jpg", width=100, height=80)
            r = self.client.post("/api/label/save", json={
                "name": "frame1.jpg",
                "boxes": [{"x1": -20, "y1": -20, "x2": 200, "y2": 200,
                           "cls": 0}],
            })
            self.assertEqual(r.status_code, 200)
            with open(os.path.join(ds.labels, "frame1.txt")) as f:
                _, cx, cy, w, h = f.read().split()
            self.assertAlmostEqual(float(cx), 0.5)
            self.assertAlmostEqual(float(cy), 0.5)
            self.assertAlmostEqual(float(w), 1.0)
            self.assertAlmostEqual(float(h), 1.0)

    def test_label_annotate_rejects_unregistered_model(self):
        with _TempDataset() as ds:
            ds.add_frame("frame1.jpg")
            r = self.client.post("/api/label/annotate", json={
                "name": "frame1.jpg", "model": "not_a_model.pt"})
            self.assertEqual(r.status_code, 400)

    def test_label_annotate_requires_model_weights_on_disk(self):
        with _TempDataset() as ds, tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(state, "REPO", tmp):
            ds.add_frame("frame1.jpg")
            r = self.client.post("/api/label/annotate", json={
                "name": "frame1.jpg", "model": state.DEFAULT_MODEL_NAME})
        self.assertEqual(r.status_code, 400)
        self.assertIn("not found", r.get_json()["message"])

    def test_eval_layers_validate_names(self):
        self.assertEqual(self.client.get(
            "/eval/annotated/whatever.jpg/bogus.png").status_code, 400)
        self.assertEqual(self.client.get(
            "/eval/annotated/../x.jpg/gt.png").status_code, 404)


class PartialMergeTests(unittest.TestCase):
    """_publish_partial must never shrink the visible box set mid-pass."""

    def test_partial_replaces_overlapping_and_keeps_uncovered(self):
        prev = [[0.9, 0, 0, 0, 50, 50], [0.8, 1, 500, 500, 560, 560]]
        # IoU(prev[0], partial[0]) ~ 0.85 >= TRACK_IOU -> prev[0] is replaced
        # by the partial's box; prev[1] (other tile) survives the pass.
        partial = [[0.9, 0, 2, 2, 52, 52]]
        merged = detection._merge_partial(prev, partial)
        self.assertEqual(len(merged), 2)
        self.assertIn([0.9, 0, 2, 2, 52, 52], merged)
        self.assertIn([0.8, 1, 500, 500, 560, 560], merged)

    def test_empty_partial_keeps_previous_set(self):
        prev = [[0.9, 0, 0, 0, 50, 50]]
        self.assertEqual(detection._merge_partial(prev, []), prev)


if __name__ == "__main__":
    unittest.main()
