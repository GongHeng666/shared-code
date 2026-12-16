import unittest

import numpy as np

import r1
import samples_r2 as r2


class R2Tests(unittest.TestCase):
    def test_release(self):
        action = np.zeros((250, 16))
        action[80:150, 15] = 1
        ep = {"action": action}
        labels, status = r2.stage_labels(ep, 1, 0, 250)
        self.assertEqual(status, "candidate")
        self.assertEqual(np.flatnonzero(labels == 1)[-1], 30)
        np.testing.assert_array_equal(np.flatnonzero(labels == 2), np.arange(65, 80))
        self.assertEqual(np.flatnonzero(labels == 3)[0], 150)
        action[82, 15] = 0
        self.assertTrue((r2.stage_labels(ep, 1, 0, 250)[0] == -1).all())
        action[82, 15] = action[80, 7] = 1
        self.assertEqual(r2.stage_labels(ep, 1, 0, 250)[1], "left_open_in_S2")

    def test_left_exit(self):
        ep = {"action": np.zeros((300, 16)), "ee": np.zeros((300, 30))}
        ep["action"][15:90, 7] = 1
        ep["ee"][:200, [16, 23]] = 1
        labels, _ = r2.stage_labels(ep, 2, 0, 300)
        np.testing.assert_array_equal(np.flatnonzero(labels == 4), np.arange(15))
        np.testing.assert_array_equal(np.flatnonzero(labels == 5), np.arange(90, 151))
        self.assertEqual(np.flatnonzero(labels == 6)[0], 185)

    def test_order(self):
        ds = object.__new__(r2.Dataset)
        ds.split = "train"
        ds.index = np.array([(0, t, t % 8) for t in range(800)])
        draws = r1.schedule(ds, 42, 3200)
        np.testing.assert_array_equal(draws[:32], r1.schedule(ds, 42, 32))
        for block in draws.reshape(-1, 100):
            np.testing.assert_array_equal(np.bincount(ds.index[block, 2]), r2.WEIGHTS)
        ds.split = "val"
        with self.assertRaises(ValueError):
            r1.schedule(ds, 42, 32)

    def test_ranges(self):
        rows = np.array([(1, 2, 1), (1, 3, 1), (1, 5, 2)])
        self.assertEqual(
            r2.intervals("train", rows),
            "train\t1\tS2.1\t2\t4\ntrain\t1\tS2.2\t5\t6\n",
        )
        self.assertEqual(r2.PROMPTS[-1], r1.PROMPTS[-1])
