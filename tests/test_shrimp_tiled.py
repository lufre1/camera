"""Unit tests for the tiling core and its per-model dispatch."""

import unittest
from unittest import mock

import numpy as np

import shrimp_tiled as st


class _Box:
    def __init__(self, xyxy, conf, cls):
        self.xyxy = [np.asarray(xyxy, dtype=np.float32)]
        self.conf = [conf]
        self.cls = [cls]


class _Result:
    def __init__(self, boxes):
        self.boxes = boxes


class FakeModel:
    """Mimics the tiny slice of the ultralytics API the tiler uses."""

    def __init__(self, boxes=None):
        self.calls = []
        self._boxes = boxes or []

    def __call__(self, tile, imgsz=640, conf=0.25, verbose=False):
        self.calls.append({"shape": tile.shape, "imgsz": imgsz, "conf": conf})
        return [_Result([_Box(*b) for b in self._boxes])]


class TilingTests(unittest.TestCase):
    def setUp(self):
        st.set_config(st.DEFAULT_MODEL_CONFIG)
        st.set_conf_override(None)
        st.set_snail_conf_override(None)

    def tearDown(self):
        st.set_config(st.DEFAULT_MODEL_CONFIG)
        st.set_conf_override(None)
        st.set_snail_conf_override(None)

    def test_roi_rect_applies_trim_then_roi(self):
        self.assertEqual(st._roi_rect(100, 100, (0.0, 0.0), (1.0, 1.0), 0.05),
                         (5, 5, 95, 95))
        # Trim first, then the ROI fractions inside the trimmed frame.
        self.assertEqual(st._roi_rect(200, 100, (0.5, 0.0), (1.0, 1.0), 0.10),
                         (100, 10, 180, 90))

    def test_tiles_cover_the_roi_exactly(self):
        tiles = st._tiles(1000, 500, 2, 2, 0.0)
        self.assertEqual(len(tiles), 4)
        for x0, y0, x1, y1 in tiles:
            self.assertTrue(0 <= x0 < x1 <= 1000)
            self.assertTrue(0 <= y0 < y1 <= 500)
        self.assertEqual(min(t[0] for t in tiles), 0)
        self.assertEqual(min(t[1] for t in tiles), 0)
        self.assertEqual(max(t[2] for t in tiles), 1000)
        self.assertEqual(max(t[3] for t in tiles), 500)

    def test_tile_overlap_enlarges_interior_edges(self):
        plain = st._tiles(1000, 500, 2, 2, 0.0)
        overlapped = st._tiles(1000, 500, 2, 2, 0.1)
        self.assertEqual(len(overlapped), 4)
        self.assertGreater(overlapped[0][2] - overlapped[0][0],
                           plain[0][2] - plain[0][0])

    def test_conf_ladder_picks_threshold_by_box_size(self):
        ladder = [(40, 0.25), (float("inf"), 0.15)]
        self.assertEqual(st._conf_for_size(10, ladder), 0.25)
        self.assertEqual(st._conf_for_size(39, ladder), 0.25)
        self.assertEqual(st._conf_for_size(40, ladder), 0.15)

    def test_v2_detection_uses_its_own_2x2_trimmed_layout(self):
        img = np.zeros((500, 1000, 3), dtype=np.uint8)
        model = FakeModel(boxes=[((10, 10, 60, 60), 0.9, 0)])
        dets = st.detect_snail_4tile_v2(model, img)

        self.assertEqual(len(model.calls), 4)
        self.assertTrue(all(c["imgsz"] == 640 for c in model.calls))
        self.assertEqual(len(dets), 4)
        # TRIM 5% -> x0=50, y0=25; the tile-local box is offset into the frame.
        xs = sorted((d[2], d[4]) for d in dets)
        self.assertEqual(xs[0][0], 60)      # 5% trim (50 px) + tile-local x1
        self.assertEqual(xs[-1][1], 560)    # + second column offset (450 px)

    def test_v2_detection_honors_ui_conf_overrides(self):
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        st.set_conf_override(0.9)
        st.set_snail_conf_override(0.8)
        model = FakeModel()
        st.detect_snail_4tile_v2(model, img)
        self.assertTrue(model.calls)
        self.assertTrue(all(c["conf"] == 0.8 for c in model.calls))

    def test_detect_for_dispatches_to_dedicated_inference(self):
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        model = FakeModel()
        fn = mock.Mock(return_value=[[0.9, 0, 1, 1, 2, 2]])
        with mock.patch.dict(st.DETECT_BY_MODEL, {st.DEFAULT_MODEL_CONFIG: fn}):
            out = st.detect_for(st.DEFAULT_MODEL_CONFIG, model, img)
        fn.assert_called_once_with(model, img, on_tile=None, tile_indices=None)
        self.assertEqual(out, [[0.9, 0, 1, 1, 2, 2]])

    def test_detect_for_falls_back_to_generic_path(self):
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        model = FakeModel()
        st.detect_for("some_unregistered_model.pt", model, img)
        # Generic path runs the active profile: the default is 2x2.
        self.assertEqual(len(model.calls), 4)

    def test_update_dispatches_through_detect_for_when_named(self):
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        model = FakeModel()
        with mock.patch.object(st, "detect_for", return_value=[]) as fn:
            st.update(st.new_state(), model, img, model_name="model.pt")
        fn.assert_called_once()
        self.assertEqual(fn.call_args.args[0], "model.pt")

    def test_update_without_name_keeps_generic_path(self):
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        model = FakeModel()
        with mock.patch.object(st, "detect_for") as fn:
            st.update(st.new_state(), model, img)
        fn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
