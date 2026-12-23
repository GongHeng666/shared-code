from types import SimpleNamespace
import unittest

import numpy as np

from r5_data import R5Dataset, labels, starts, validate_pair


class R5Tests(unittest.TestCase):
    def test_boundary(self):
        clock = np.arange(250)
        points = starts([(0, 55), (100, 180)], clock, [59])
        np.testing.assert_array_equal(points, np.r_[4, 104:130])
        for lo, hi in [(0, 55), (100, 180)]:
            for t in points[(lo <= points) & (points < hi)]:
                self.assertGreaterEqual(t - 4, lo)
                self.assertLess(t + 50, hi)

    def test_bad_segments(self):
        clock = np.arange(200)
        for intervals in ([], [(0, 54)], [(0, 70), (69, 200)], [(0, 201)], [(-1, 60)]):
            with self.assertRaises(ValueError):
                starts(intervals, clock, [])
        with self.assertRaises(ValueError):
            starts([(0, 100)], clock, [99])
        clock[20:] += 1
        with self.assertRaises(ValueError):
            starts([(0, 100)], clock, [])

    def test_counts_and_leakage(self):
        a = SimpleNamespace(records={"train"}, signatures={"1"}, pools={0: range(18)})
        b = SimpleNamespace(records={"val"}, signatures={"2"}, pools={0: range(2)})
        validate_pair(a, b, "full20")
        b.records = a.records
        with self.assertRaises(ValueError):
            validate_pair(a, b, "full20")
        b.records = {"val"}
        b.signatures = a.signatures
        with self.assertRaises(ValueError):
            validate_pair(a, b, "full20")
        b.signatures = {"2"}
        a.pools[1] = [0]
        with self.assertRaises(ValueError):
            validate_pair(a, b, "full20")
        for full in (2, 3):
            counts = (full, 3, 3, 2, 1, 2, 1, 1, 1, 1)
            a.pools = {i: range(9 * n) for i, n in enumerate(counts)}
            b.pools = {i: range(n) for i, n in enumerate(counts)}
            validate_pair(a, b, "mix")

    def test_reproducible_schedule(self):
        ds = object.__new__(R5Dataset)
        ds.split = "train"
        ds.prompts, ds.weights = labels()
        ds.pools = {i: [(i, i + 1)] for i in range(10)}
        order = ds.order(42, 100000)
        np.testing.assert_array_equal(ds.order(42, 100), order[:100])
        np.testing.assert_allclose(
            np.bincount(order) / len(order), ds.weights, atol=0.005
        )
        ds.split = "val"
        with self.assertRaises(ValueError):
            ds.order(42, 100)
