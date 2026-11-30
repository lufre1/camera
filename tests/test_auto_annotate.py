"""auto_annotate.py seeding tests: extend-only by default, seeded manifest.

No model weights needed — YOLO and the tiled detector are mocked.
"""

import os
import shutil
import sys
import tempfile
import unittest
from unittest import mock

import cv2
import numpy as np

import auto_annotate
import shrimp_tiled

# (conf, cls, x1, y1, x2, y2): one shrimp above the gate, one snail below it
DETS = [(0.90, 0, 10, 10, 50, 50), (0.20, 1, 0, 0, 5, 5)]


class AutoAnnotateTests(unittest.TestCase):
    def setUp(self):
        self.root = tempfile.mkdtemp(prefix="auto_ann_test_")
        self._cwd = os.getcwd()
        os.chdir(self.root)
        os.makedirs("shrimp_dataset/raw")
        os.makedirs("shrimp_dataset/labels")
        img = np.full((80, 100, 3), 180, dtype=np.uint8)
        cv2.imwrite("shrimp_dataset/raw/a.jpg", img)
        cv2.imwrite("shrimp_dataset/raw/b.jpg", img)
        # a.jpg already has a human-corrected label — must never be touched
        with open("shrimp_dataset/labels/a.txt", "w") as f:
            f.write("0 0.5 0.5 0.1 0.1\n")
        self._patches = [
            mock.patch.object(auto_annotate, "YOLO", lambda *a, **k: object()),
            mock.patch.object(shrimp_tiled, "detect_for",
                              lambda *a, **k: list(DETS)),
            mock.patch.object(shrimp_tiled, "annotate",
                              lambda img, dets: img),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in self._patches:
            p.stop()
        os.chdir(self._cwd)
        shutil.rmtree(self.root, ignore_errors=True)

    def run_main(self, *argv):
        with mock.patch.object(sys, "argv", ["auto_annotate.py", *argv]):
            return auto_annotate.main()

    def read(self, path):
        with open(path) as f:
            return f.read()

    def test_extend_only_by_default_and_seeded_manifest(self):
        rc = self.run_main("--min-conf", "0.30", "--min-conf-snail", "0.45")
        self.assertEqual(rc, 0)
        # existing corrected label untouched
        self.assertEqual(self.read("shrimp_dataset/labels/a.txt"),
                         "0 0.5 0.5 0.1 0.1\n")
        # new frame labeled with only the shrimp box (snail 0.2 < 0.45 gate)
        rows = self.read("shrimp_dataset/labels/b.txt").splitlines()
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0].split()[0], "0")
        # seeded manifest records only the newly seeded frame
        self.assertEqual(self.read("shrimp_dataset/seeded.txt"), "b.jpg\n")
        # second run: nothing new, nothing overwritten
        rc = self.run_main("--min-conf", "0.30")
        self.assertEqual(rc, 0)
        self.assertEqual(self.read("shrimp_dataset/labels/b.txt"), "\n".join(rows) + "\n")
        self.assertEqual(self.read("shrimp_dataset/seeded.txt"), "b.jpg\n")

    def test_overwrite_flag_relabels_existing(self):
        rc = self.run_main("--overwrite", "--min-conf", "0.30")
        self.assertEqual(rc, 0)
        rows = self.read("shrimp_dataset/labels/a.txt").splitlines()
        self.assertEqual(len(rows), 1)   # snail filtered at min-conf 0.30? no: 0.2 < 0.30
        self.assertEqual(sorted(self.read("shrimp_dataset/seeded.txt").split()),
                         ["a.jpg", "b.jpg"])

    def test_zero_boxes_leaves_frame_unlabeled_and_unseeded(self):
        with mock.patch.object(shrimp_tiled, "detect_for", lambda *a, **k: []):
            rc = self.run_main("--min-conf", "0.30")
        self.assertEqual(rc, 0)
        self.assertFalse(os.path.exists("shrimp_dataset/labels/b.txt"))
        self.assertFalse(os.path.exists("shrimp_dataset/seeded.txt"))


if __name__ == "__main__":
    unittest.main()
