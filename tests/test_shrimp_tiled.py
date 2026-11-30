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

    def test_v7_detection_uses_its_own_2x2_trimmed_layout(self):
        img = np.zeros((500, 1000, 3), dtype=np.uint8)
        model = FakeModel(boxes=[((10, 10, 60, 60), 0.9, 0)])
        dets = st.detect_for("shrimp_snail_4tile_v7.pt", model, img)

        self.assertEqual(len(model.calls), 4)
        self.assertTrue(all(c["imgsz"] == 640 for c in model.calls))
        self.assertEqual(len(dets), 4)
        # TRIM 5% -> x0=50, y0=25; the tile-local box is offset into the frame.
        xs = sorted((d[2], d[4]) for d in dets)
        self.assertEqual(xs[0][0], 60)      # 5% trim (50 px) + tile-local x1
        self.assertEqual(xs[-1][1], 560)    # + second column offset (450 px)

    def test_v7_detection_honors_ui_conf_overrides(self):
        img = np.zeros((200, 200, 3), dtype=np.uint8)
        st.set_conf_override(0.9)
        st.set_snail_conf_override(0.8)
        model = FakeModel()
        st.detect_for("shrimp_snail_4tile_v7.pt", model, img)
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

    def test_static_box_never_reaches_partials_after_warmup(self):
        # Identical frames => zero motion; a 60px-min-side box is gated as
        # static once past warm-up and must not appear in any on_tile partial.
        # Frame sized like the real stream so MAX_BOX_W_FRAC/MAX_BOX_FRAC
        # don't drop the 60px box before the gate.
        img = np.zeros((720, 1280, 3), dtype=np.uint8)
        model = FakeModel(boxes=[((10, 10, 70, 70), 0.9, 0)])
        state = st.new_state()
        per_pass = []
        for _ in range(st.GATE_WARMUP_PASSES + 2):
            captured = []
            out = st.update(state, model, img, on_tile=captured.append)
            per_pass.append((captured, out))
        # During warm-up the gate is skipped: the box is visible.
        for captured, out in per_pass[:st.GATE_WARMUP_PASSES]:
            self.assertTrue(any(captured))
            self.assertTrue(out)
        # After warm-up: no partial and no final box, and the rejection is
        # recorded (counting toward the static-FP registry).
        for captured, out in per_pass[st.GATE_WARMUP_PASSES:]:
            for part in captured:
                self.assertEqual(part, [])
            self.assertEqual(out, [])
        self.assertTrue(any(r[7] == "static" for r in state["rejected"]))
        self.assertTrue(state["registry"])

    def test_moving_box_still_reaches_partials_after_warmup(self):
        model = FakeModel(boxes=[((10, 10, 70, 70), 0.9, 0)])
        state = st.new_state()
        dark = np.zeros((720, 1280, 3), dtype=np.uint8)
        for _ in range(st.GATE_WARMUP_PASSES):
            st.update(state, model, dark)
        moving = dark.copy()
        # Tile-0 box lands at frame (74,46)-(134,106) for the default 2x2
        # trimmed profile on a 1280x720 frame; make that region change.
        moving[46:106, 74:134] = 255
        captured = []
        out = st.update(state, model, moving, on_tile=captured.append)
        self.assertTrue(any(captured))
        self.assertTrue(out)


class TrackerTests(unittest.TestCase):
    def test_hold_expires_by_wall_clock_not_pass_count(self):
        tr = st.new_track_state()
        det = [0.9, 0, 10, 10, 50, 50]
        out = st.track_update(tr, [det], now=1000.0)
        self.assertEqual(len(out), 1)
        # One empty pass within the hold window: the last box is re-drawn.
        out = st.track_update(tr, [], now=1001.0)
        self.assertEqual(out, [[0.9, 0, 10, 10, 50, 50]])
        # Many fast (focused) passes are still held while inside TRACK_HOLD_S:
        # the old pass-count hold would have dropped the track after 2.
        for k in range(2, 9):  # 8 passes within 2.4 s
            out = st.track_update(tr, [], now=1000.0 + 0.3 * k)
            self.assertEqual(len(out), 1)
        # After TRACK_HOLD_S the track is dropped and the box disappears.
        out = st.track_update(tr, [], now=1000.0 + st.TRACK_HOLD_S + 0.1)
        self.assertEqual(out, [])
        self.assertEqual(tr["tracks"], [])

    def test_held_track_keeps_its_class(self):
        tr = st.new_track_state()
        st.track_update(tr, [[0.8, 1, 0, 0, 30, 30]], now=0.0)  # snail
        out = st.track_update(tr, [], now=1.0)
        self.assertEqual(len(out), 1)
        self.assertEqual(out[0][1], 1)  # still class 1, not hardcoded 0

    def test_matching_detection_resets_hold_and_moves_box(self):
        tr = st.new_track_state()
        st.track_update(tr, [[0.9, 0, 10, 10, 50, 50]], now=0.0)
        # IoU((10,10,50,50),(14,12,54,52)) ~ 0.75 > TRACK_IOU -> same track.
        out = st.track_update(tr, [[0.7, 0, 14, 12, 54, 52]], now=1.0)
        self.assertEqual(len(tr["tracks"]), 1)
        self.assertEqual(tr["tracks"][0][4], 0)    # misses reset
        self.assertEqual(tr["tracks"][0][7], 1.0)   # hold window refreshed
        self.assertEqual(len(out), 1)               # no duplicate held box
        self.assertEqual(out[0][2:6], [14, 12, 54, 52])

    def test_fast_move_reassociates_by_center_distance(self):
        tr = st.new_track_state()
        st.track_update(tr, [[0.9, 0, 0, 0, 40, 40]], now=0.0)
        # Jumped 30px right: IoU ~0.14 < TRACK_IOU, but center dist 30 is
        # within TRACK_MAX_JUMP_FRAC * 40 -> same track, box follows the shrimp.
        out = st.track_update(tr, [[0.8, 0, 30, 0, 70, 40]], now=0.5)
        self.assertEqual(len(tr["tracks"]), 1)
        self.assertEqual(tr["tracks"][0][:4], [30, 0, 70, 40])
        self.assertEqual(len(out), 1)  # no stale held duplicate at the old spot

    def test_far_away_box_spawns_a_new_track(self):
        tr = st.new_track_state()
        st.track_update(tr, [[0.9, 0, 0, 0, 40, 40]], now=0.0)
        out = st.track_update(tr, [[0.8, 0, 500, 500, 540, 540]], now=0.5)
        self.assertEqual(len(tr["tracks"]), 2)
        # The old track is in its hold window, so its box is drawn once more.
        self.assertEqual(len(out), 2)

    def test_active_track_tolerates_jitter_and_distance(self):
        tr = {"tracks": [[0, 0, 40, 40, 0, 0.9, 0, 0.0]]}
        # IoU ~0.47: below the old REGISTRY_IOU=0.5 but above 0.3 -> exempt.
        self.assertTrue(st._active_track(tr, (8, 8, 48, 48)))
        # IoU ~0.14 but center dist 30 <= TRACK_MAX_JUMP_FRAC*40 -> exempt.
        self.assertTrue(st._active_track(tr, (30, 0, 70, 40)))
        # Far away -> not exempt.
        self.assertFalse(st._active_track(tr, (500, 500, 540, 540)))
        # A track with misses > 0 never exempts (no re-admitting static FPs
        # during the stale-hold phase).
        tr_missed = {"tracks": [[0, 0, 40, 40, 1, 0.9, 0, 0.0]]}
        self.assertFalse(st._active_track(tr_missed, (0, 0, 40, 40)))


if __name__ == "__main__":
    unittest.main()
