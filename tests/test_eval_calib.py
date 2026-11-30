#!/usr/bin/env python3
"""Tests for the eval2 carve / eval*-exclusion and the val-calibrated conf
profile plumbing (2026-11-30): pack_dataset.collect() must exclude every
shrimp_dataset/eval*/ split, carve_eval2() must build a stratified eval2/,
and shrimp_tiled.load_conf_profile()/apply_conf_profile() must define the
sidecar format shared by eval/auto_deploy/live."""
import json
import os
import shutil
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

import pack_dataset
import shrimp_tiled


def _write_frame(path, right_brightness):
    """64x48 BGR frame: bright left half, right half at right_brightness."""
    img = np.full((48, 64, 3), 200, dtype=np.uint8)
    img[:, 32:] = right_brightness
    cv2.imwrite(path, img)


def _write_label(path, rows):
    with open(path, "w") as f:
        for r in rows:
            f.write(r + "\n")


class CollectExcludesEvalSplitsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="packtest_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        root = os.path.join(self.tmp, "repo")
        raw = os.path.join(root, "shrimp_dataset", "raw")
        labels = os.path.join(root, "shrimp_dataset", "labels")
        for d in (raw, labels,
                  os.path.join(root, "shrimp_dataset", "eval", "images"),
                  os.path.join(root, "shrimp_dataset", "eval2", "images")):
            os.makedirs(d)
        for stem in ("frame_a", "frame_b", "frame_eval", "frame_eval2"):
            _write_frame(os.path.join(raw, stem + ".jpg"), 150)
            _write_label(os.path.join(labels, stem + ".txt"), ["0 0.5 0.5 0.1 0.1"])
        # frame_eval lives only in eval/, frame_eval2 only in eval2/ (the carve
        # copies files; the stems are excluded via the eval*/images listing).
        for split, stem in (("eval", "frame_eval"), ("eval2", "frame_eval2")):
            _write_frame(os.path.join(root, "shrimp_dataset", split, "images",
                                      stem + ".jpg"), 150)
        self.patcher = mock.patch.multiple(
            pack_dataset, ROOT=root, RAW=raw, LABELS=labels)
        self.patcher.start()
        self.addCleanup(self.patcher.stop)

    def test_collect_excludes_all_eval_splits(self):
        items = pack_dataset.collect()
        self.assertEqual(set(items), {"frame_a", "frame_b"})

    def test_eval_stems_covers_eval_and_eval2(self):
        self.assertEqual(pack_dataset.eval_stems(),
                         {"frame_eval", "frame_eval2"})


class CarveEval2Test(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="carvetest_")
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.raw = os.path.join(self.tmp, "raw")
        self.labels = os.path.join(self.tmp, "labels")
        os.makedirs(self.raw)
        os.makedirs(self.labels)
        self.eval2 = os.path.join(self.tmp, "eval2")
        self.legacy_eval = os.path.join(self.tmp, "eval_no_images")

    def _add_frame(self, stem, right_brightness, label_rows):
        _write_frame(os.path.join(self.raw, stem + ".jpg"), right_brightness)
        _write_label(os.path.join(self.labels, stem + ".txt"), label_rows)
        return (stem, (os.path.join(self.raw, stem + ".jpg"),
                       os.path.join(self.labels, stem + ".txt"), bool(label_rows)))

    def test_carve_builds_stratified_eval2_and_excludes_picked(self):
        items = {}
        days = ["2026-11-01", "2026-11-02", "2026-11-03"]
        bright = [40, 110, 200]  # dim / med / bright right-half buckets
        for i, day in enumerate(days):
            for j, b in enumerate(bright):
                # small shrimp box (<=80 px) in the right third -> hot zone
                stem = f"capture_{day}_00-0{j}-00"
                rows = ["0 0.9 0.5 0.02 0.02"] if j == 0 else []
                stem, entry = self._add_frame(stem, b, rows)
                items[stem] = entry
        with mock.patch.object(pack_dataset, "EVAL", self.legacy_eval):
            pack_dataset.carve_eval2(items, target_new=6, eval2=self.eval2)
        picked = {os.path.splitext(f)[0]
                  for f in os.listdir(os.path.join(self.eval2, "images"))}
        self.assertEqual(len(picked), 6)
        # picked stems are removed from the training pool (9 frames total)
        self.assertEqual(len(items), 9 - 6)
        self.assertTrue(picked.isdisjoint(items))
        # labels copied too, manifest written
        self.assertEqual(len(os.listdir(os.path.join(self.eval2, "labels"))), 6)
        with open(os.path.join(self.eval2, "MANIFEST.json")) as f:
            man = json.load(f)
        self.assertEqual(len(man["new_frames"]), 6)
        self.assertEqual(man["target_new"], 6)
        # stratified: all 3 days represented (quota min 1 per day)
        self.assertEqual({m["day"] for m in man["new_frames"]}, set(days))
        # right-brightness buckets represented among picks
        self.assertGreaterEqual(
            len({m["right_brightness"] for m in man["new_frames"]}), 2)

    def test_carve_is_idempotent_when_eval2_populated(self):
        os.makedirs(os.path.join(self.eval2, "images"))
        _write_frame(os.path.join(self.eval2, "images", "x.jpg"), 150)
        items = {"a": ("/nonexistent.jpg", "/nonexistent.txt", True)}
        with mock.patch.object(pack_dataset, "EVAL", self.legacy_eval):
            pack_dataset.carve_eval2(items, target_new=5, eval2=self.eval2)
        # untouched: nothing copied, items unchanged (eval2 stems excluded)
        self.assertEqual(list(items), ["a"])
        self.assertEqual(os.listdir(os.path.join(self.eval2, "images")), ["x.jpg"])


class ConfProfileTest(unittest.TestCase):
    def setUp(self):
        self.addCleanup(shrimp_tiled.set_conf_override, None)
        self.addCleanup(shrimp_tiled.set_snail_conf_override, None)
        self.tmp = tempfile.mkdtemp(prefix="conftest_")
        self.addCleanup(shutil.rmtree, self.tmp, True)

    def _write(self, obj):
        p = os.path.join(self.tmp, "calibrated_conf.json")
        with open(p, "w") as f:
            json.dump(obj, f)
        return p

    def test_load_profile_nested_shape(self):
        p = self._write({"profile": {"CONF_SHRIMP": 0.35, "CONF_SNAIL": 0.2},
                         "best_val_metrics": {}})
        self.assertEqual(shrimp_tiled.load_conf_profile(p),
                         {"CONF_SHRIMP": 0.35, "CONF_SNAIL": 0.2})

    def test_load_profile_flat_shape(self):
        p = self._write({"CONF_SHRIMP": 0.5})
        self.assertEqual(shrimp_tiled.load_conf_profile(p), {"CONF_SHRIMP": 0.5})

    def test_apply_profile_sets_overrides(self):
        shrimp_tiled.apply_conf_profile({"CONF_SHRIMP": 0.42, "CONF_SNAIL": 0.18})
        self.assertEqual(shrimp_tiled.active_conf_shrimp(), 0.42)
        self.assertEqual(shrimp_tiled.active_conf_snail(), 0.18)

    def test_overrides_survive_set_config(self):
        # the live worker calls set_config() every pass; the calibrated
        # overrides must not be reset by it
        shrimp_tiled.apply_conf_profile({"CONF_SHRIMP": 0.42, "CONF_SNAIL": 0.18})
        shrimp_tiled.set_config("shrimp_snail_4tile_v7.pt")
        self.assertEqual(shrimp_tiled.active_conf_shrimp(), 0.42)
        self.assertEqual(shrimp_tiled.active_conf_snail(), 0.18)


if __name__ == "__main__":
    unittest.main()
