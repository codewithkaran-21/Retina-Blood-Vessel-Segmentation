import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from retina_seg.metrics import (  # noqa: E402
    compute_binary_metrics,
    compute_vessel_stats,
    find_best_threshold,
    summarize_metrics,
)


class TestMetrics(unittest.TestCase):
    def test_perfect_prediction_scores_one(self):
        gt = np.zeros((32, 32), dtype=np.uint8)
        gt[8:16, 8:16] = 1
        prob = gt.astype(np.float32)
        m = compute_binary_metrics(gt, prob, threshold=0.5)
        for key in ("dice", "iou", "auc_roc", "pr_auc", "sensitivity", "specificity", "precision", "accuracy", "mcc"):
            self.assertAlmostEqual(m[key], 1.0, places=5)

    def test_fov_mask_excludes_outer_pixels(self):
        gt = np.zeros((32, 32), dtype=np.uint8)
        prob = np.zeros((32, 32), dtype=np.float32)
        gt[12:18, 12:18] = 1
        prob[12:18, 12:18] = 0.9
        # Put a false positive outside the FOV mask
        prob[0:4, 0:4] = 0.95
        fov = np.zeros((32, 32), dtype=np.uint8)
        fov[8:24, 8:24] = 1

        masked = compute_binary_metrics(gt, prob, threshold=0.5, fov_mask=fov)
        unmasked = compute_binary_metrics(gt, prob, threshold=0.5, fov_mask=None)
        self.assertAlmostEqual(masked["dice"], 1.0, places=5)
        self.assertLess(unmasked["dice"], 1.0)

    def test_all_zero_mask_no_crash(self):
        gt = np.zeros((16, 16), dtype=np.uint8)
        prob = np.zeros((16, 16), dtype=np.float32)
        m = compute_binary_metrics(gt, prob, threshold=0.5)
        self.assertEqual(m["dice"], 0.0)
        self.assertEqual(m["accuracy"], 1.0)

    def test_find_best_threshold(self):
        gt = np.zeros((20, 20), dtype=np.uint8)
        gt[5:10, 5:10] = 1
        prob = np.full((20, 20), 0.1, dtype=np.float32)
        prob[5:10, 5:10] = 0.35
        thresh, best_dice = find_best_threshold([gt], [prob])
        self.assertAlmostEqual(best_dice, 1.0, places=5)
        self.assertLessEqual(thresh, 0.35)

    def test_compute_vessel_stats_and_summary(self):
        mask = np.zeros((20, 20), dtype=np.uint8)
        mask[2:4, 2:4] = 1
        mask[10:12, 10:12] = 1
        stats = compute_vessel_stats(mask)
        self.assertEqual(stats["vessel_pixels"], 8)
        self.assertEqual(stats["connected_components"], 2)
        self.assertAlmostEqual(stats["vessel_density_pct"], 2.0, places=3)

        summary = summarize_metrics([{"dice": 0.6}, {"dice": 0.8}])
        self.assertAlmostEqual(summary["dice"]["mean"], 0.7, places=5)
        self.assertAlmostEqual(summary["dice"]["std"], 0.1, places=5)


if __name__ == "__main__":
    unittest.main()
