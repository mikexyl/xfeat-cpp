"""Regression tests for the inter-robot pose-pair recall sweep."""
import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "python"))
from rescore_lcd_pairs import pair_credits, score_pairs


def detection(tq, tm, score, reference="a"):
    return ("c", round(tq * 1e9), reference, round(tm * 1e9)), score


class PairRecallTest(unittest.TestCase):
    def test_inclusive_at_both_endpoints(self):
        gt = [("c", 20, "a", 10)]
        for q, m in ((15, 15), (25, 5), (15, 5), (25, 15)):
            with self.subTest(q=q, m=m):
                self.assertEqual(pair_credits(gt, [detection(q, m, 0.8)], 5)[0], 0.8)
        for q, m in ((14.99, 10), (25.01, 10), (20, 4.99), (20, 15.01)):
            with self.subTest(q=q, m=m):
                self.assertEqual(pair_credits(gt, [detection(q, m, 0.8)], 5)[0], -np.inf)

    def test_repeated_hits_use_best_score_per_pair(self):
        gt = [("c", 20, "a", 10), ("c", 20, "a", 11), ("c", 20, "b", 10)]
        items = [detection(20, 10, 0.7), detection(20, 10, 0.8), detection(20, 10, 0.8)]
        counts, queries = score_pairs(gt, items, [0.9, 0.8, 0.7], 5)
        np.testing.assert_array_equal(counts, [0, 2, 2])
        np.testing.assert_array_equal(queries, [0, 1, 1])

    def test_window_and_robot_pair(self):
        gt = [("c", 20, "a", 10), ("c", 20, "b", 10)]
        items = [detection(22, 12, 0.9), detection(21, 11, 0.7, "b")]
        np.testing.assert_array_equal(pair_credits(gt, items, 1), [-np.inf, 0.7])
        np.testing.assert_array_equal(pair_credits(gt, items, 5), [0.9, 0.7])
        np.testing.assert_array_equal(pair_credits(gt, [], 5), [-np.inf, -np.inf])


if __name__ == "__main__":
    unittest.main()
