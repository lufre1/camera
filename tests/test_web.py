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
        self.seeded = os.path.join(self.root, "seeded.txt")
        os.makedirs(self.raw)
        os.makedirs(self.labels)
        self._saved = (state.LABEL_RAW_DIR, state.LABEL_LABELS_DIR,
                       state.CLIPS_ROOT, state.SEEDED_MANIFEST)
        state.LABEL_RAW_DIR = self.raw
        state.LABEL_LABELS_DIR = self.labels
        state.CLIPS_ROOT = self.clips
        state.SEEDED_MANIFEST = self.seeded
        return self

    def __exit__(self, *exc):
        (state.LABEL_RAW_DIR, state.LABEL_LABELS_DIR,
         state.CLIPS_ROOT, state.SEEDED_MANIFEST) = self._saved
        shutil.rmtree(self.root, ignore_errors=True)

    def seed(self, *names):
        with open(self.seeded, "w") as f:
            for n in names:
                f.write(n + "\n")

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
        for path in ("/", "/cam", "/pi3", "/label", "/eval", "/compare"):
            with self.subTest(path=path):
                r = self.client.get(path)
                self.assertEqual(r.status_code, 200)
                self.assertEqual(r.mimetype, "text/html")

    def test_previews_link_to_fullscreen_pages(self):
        html = self.client.get("/").get_data(as_text=True)
        self.assertIn('href="/cam" class="preview-link"', html)
        self.assertIn('href="/pi3" class="preview-link"', html)
        pi3 = self.client.get("/pi3").get_data(as_text=True)
        self.assertIn('src="/pi3_feed"', pi3)

    def test_index_offers_only_live_models(self):
        html = self.client.get("/").get_data(as_text=True)
        self.assertIn("shrimp_snail_4tile_v7.pt", html)
        self.assertIn("yolo11n.pt", html)
        # The 1-class snail annotator must not be switchable on the live page.
        self.assertNotIn("snail_annotator_416.pt", html)

    def test_api_models_scopes(self):
        r = self.client.get("/api/models?scope=bogus")
        self.assertEqual(r.status_code, 400)

        live = self.client.get("/api/models?scope=live").get_json()
        self.assertEqual([m["name"] for m in live["models"]],
                         list(state.SELECTABLE_MODELS))
        self.assertEqual(live["current"], state.current_model_name)
        names = [m["name"] for m in live["models"]]
        self.assertIn("shrimp_snail_4tile_v7.pt", names)
        self.assertNotIn("snail_annotator_416.pt", names)
        for m in live["models"]:
            self.assertTrue(m["label"])

        # annotate/eval depend on which weights are on disk: point REPO at a
        # throwaway dir so the result does not depend on the host's files.
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(state, "REPO", tmp):
            for f in ("b_free.pt", "shrimp_snail_4tile_v7.pt",
                      "snail_annotator_416.pt"):
                open(os.path.join(tmp, f), "w").close()
            ann = self.client.get("/api/models?scope=annotate").get_json()
            ev = self.client.get("/api/models?scope=eval").get_json()
        # annotate offers exactly the registered 2-class models on disk (what
        # /api/label/annotate accepts): not the 1-class snail annotator, not
        # unregistered files.
        self.assertEqual([m["name"] for m in ann["models"]],
                         ["shrimp_snail_4tile_v7.pt"])
        # eval lists every .pt on disk, registered first.
        self.assertEqual([m["name"] for m in ev["models"]],
                         ["shrimp_snail_4tile_v7.pt", "snail_annotator_416.pt",
                          "b_free.pt"])
        # the old one-off endpoint is gone; /api/models is the only list API.
        self.assertEqual(self.client.get("/api/eval/models").status_code, 404)

        # nothing on disk -> empty annotate list
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(state, "REPO", tmp):
            ann = self.client.get("/api/models?scope=annotate").get_json()
        self.assertEqual(ann["models"], [])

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

    def test_label_pending_filter_and_unmark_on_save_skip(self):
        with _TempDataset() as ds:
            ds.add_frame("seeded.jpg")
            ds.add_frame("human.jpg")
            ds.add_frame("negative.jpg")
            ds.add_frame("fresh.jpg")
            ds.seed("seeded.jpg", "human.jpg")   # human.jpg was seeded, then corrected
            box = [{"x1": 10, "y1": 10, "x2": 40, "y2": 40, "cls": 0}]
            self.client.post("/api/label/save", json={"name": "seeded.jpg", "boxes": box})
            self.client.post("/api/label/save", json={"name": "human.jpg", "boxes": box})
            self.client.post("/api/label/skip", json={"name": "negative.jpg"})

            # save removed both frames from the manifest; skip never added one
            with open(ds.seeded) as f:
                self.assertEqual(f.read(), "")

            # re-seed one frame to exercise the filter
            ds.seed("seeded.jpg")
            r = self.client.get("/api/label/frames?mode=review").get_json()
            self.assertEqual(r["frames"], ["human.jpg", "seeded.jpg"])
            r = self.client.get(
                "/api/label/frames?mode=review&pending=1").get_json()
            self.assertEqual(r["frames"], ["seeded.jpg"])
            self.assertEqual(r["pending"], 1)
            # label mode ignores pending; empty labels are not "proofread" frames
            r = self.client.get("/api/label/frames?pending=1").get_json()
            self.assertEqual(r["frames"], ["fresh.jpg"])
            # pending is ignored for clip sets (manifest covers the default set)
            os.makedirs(os.path.join(ds.clips, "demo", "images"))
            os.makedirs(os.path.join(ds.clips, "demo", "labels"))
            cv2.imwrite(os.path.join(ds.clips, "demo", "images", "c1.jpg"),
                        np.full((80, 100, 3), 180, dtype=np.uint8))
            with open(os.path.join(ds.clips, "demo", "labels", "c1.txt"), "w") as f:
                f.write("0 0.5 0.5 0.2 0.2\n")
            r = self.client.get(
                "/api/label/frames?clip=demo&mode=review&pending=1").get_json()
            self.assertEqual(r["frames"], ["c1.jpg"])
            self.assertEqual(r["pending"], 0)

            # skipping a seeded frame also unmarks it
            self.client.post("/api/label/skip", json={"name": "seeded.jpg"})
            with open(ds.seeded) as f:
                self.assertEqual(f.read(), "")
            r = self.client.get(
                "/api/label/frames?mode=review&pending=1").get_json()
            self.assertEqual(r["frames"], [])
            self.assertEqual(r["pending"], 0)

    def test_seeded_manifest_does_not_disturb_counts(self):
        with _TempDataset() as ds:
            ds.add_frame("frame1.jpg")
            ds.seed("frame1.jpg")
            self.client.post("/api/label/save", json={
                "name": "frame1.jpg",
                "boxes": [{"x1": 1, "y1": 1, "x2": 9, "y2": 9, "cls": 0}]})
            q = self.client.get("/api/label/frames").get_json()
            self.assertEqual(q["frames"], [])
            self.assertEqual(q["labeled"], 1)
            self.assertEqual(q["total"], 1)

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
        # legacy "old"/"new" layer names are gone; only a/b/gt are valid
        self.assertEqual(self.client.get(
            "/eval/annotated/whatever.jpg/old.png").status_code, 400)
        # unknown split rejected on every eval endpoint
        self.assertEqual(self.client.get(
            "/eval/annotated/whatever.jpg/gt.png?split=bogus").status_code, 400)
        self.assertEqual(self.client.get(
            "/api/eval/frames?split=bogus").status_code, 400)
        self.assertEqual(self.client.get(
            "/eval/frame/whatever.jpg?split=bogus").status_code, 400)
        # missing frame in a valid split
        self.assertEqual(self.client.get(
            "/eval/annotated/whatever.jpg/gt.png").status_code, 404)

    def test_eval_frames_split_selection(self):
        with tempfile.TemporaryDirectory() as ev1, \
                tempfile.TemporaryDirectory() as ev2:
            os.makedirs(os.path.join(ev1, "images"))
            os.makedirs(os.path.join(ev1, "labels"))
            os.makedirs(os.path.join(ev2, "images"))
            os.makedirs(os.path.join(ev2, "labels"))
            cv2.imwrite(os.path.join(ev1, "images", "a.jpg"),
                        np.full((8, 8, 3), 200, dtype=np.uint8))
            for n in ("b.jpg", "c.jpg"):
                cv2.imwrite(os.path.join(ev2, "images", n),
                            np.full((8, 8, 3), 200, dtype=np.uint8))
            with mock.patch.object(state, "EVAL_IMAGES_DIR",
                                   os.path.join(ev1, "images")), \
                 mock.patch.object(state, "EVAL_LABELS_DIR",
                                   os.path.join(ev1, "labels")), \
                 mock.patch.object(state, "EVAL2_IMAGES_DIR",
                                   os.path.join(ev2, "images")), \
                 mock.patch.object(state, "EVAL2_LABELS_DIR",
                                   os.path.join(ev2, "labels")):
                # default split prefers a populated eval2
                r = self.client.get("/api/eval/frames").get_json()
                self.assertEqual(r["split"], "eval2")
                self.assertEqual(r["frames"], ["b.jpg", "c.jpg"])
                self.assertEqual([s["name"] for s in r["splits"]],
                                 ["eval2", "eval"])
                r = self.client.get("/api/eval/frames?split=eval").get_json()
                self.assertEqual(r["split"], "eval")
                self.assertEqual(r["frames"], ["a.jpg"])
                # the frame route serves from the selected split
                self.assertEqual(self.client.get(
                    "/eval/frame/a.jpg?split=eval").status_code, 200)
                self.assertEqual(self.client.get(
                    "/eval/frame/a.jpg?split=eval2").status_code, 404)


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
