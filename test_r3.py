import tempfile
import unittest
from pathlib import Path

import numpy as np

import prepare_r3 as r3


class VisionTests(unittest.TestCase):
    def test_detector(self):
        rgb = np.zeros((480, 640, 3), np.uint8)
        rgb[:, :280, 2] = 200
        rgb[:, 370:] = 180
        lines, score, _ = r3.detect(rgb)
        np.testing.assert_allclose(lines, [[280, 280], [370, 370]], atol=10)
        self.assertTrue((score > 0.45).all())
        self.assertFalse(r3.detect(np.zeros_like(rgb))[1].any())

    def test_supervision(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "train.npz"
            np.savez(
                path,
                keys=[[1, t, 1] for t in range(3)],
                lines=np.zeros((3, 2, 2)),
                candidate=np.ones((3, 2), bool),
            )
            a = dict(split="train", key=[1, 0, 1], blue=[282, 302], outer=[372, 387])
            b = dict(a, key=[1, 1, 1], outer=None)
            _, lines, valid = r3.reviewed(path, [a, b])
            with self.assertRaises(ValueError):
                r3.reviewed(path, [dict(a, split="val")])
            with self.assertRaises(KeyError):
                r3.reviewed(path, [a, a])
        heat, mask, gap, both = r3.targets(lines, valid)
        self.assertEqual(heat.shape, (3, 2, 64, 64))
        np.testing.assert_allclose(heat.sum(-1), mask, atol=1e-6)
        self.assertFalse(mask[2].any() or both[1:].any())
        self.assertTrue(mask[1, 0].any() and not mask[1, 1].any())
        self.assertAlmostEqual(gap[0, 20] * 640, 90 - 5 * (124.5 - 52) / 256, places=4)
        self.assertEqual(heat[0, 0, 20].argmax(), 28)
