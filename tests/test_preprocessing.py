import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from retina_seg.preprocessing import (  # noqa: E402
    apply_clahe,
    preprocess_image,
    preprocess_mask,
    read_binary_mask,
    resize_mask,
    save_png,
)


class TestPreprocessing(unittest.TestCase):
    def test_apply_clahe_modes(self):
        img = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
        for mode in ("raw", "clahe_rgb", "clahe_green_3ch"):
            out = apply_clahe(img, mode=mode)
            self.assertEqual(out.shape, (64, 64, 3))
            self.assertEqual(out.dtype, np.uint8)

        with self.assertRaises(ValueError):
            apply_clahe(img, mode="invalid_mode")

    def test_resize_mask_preserves_binary_values(self):
        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[16:48, 28:36] = 1
        resized = resize_mask(mask, (32, 32))
        self.assertEqual(resized.shape, (32, 32))
        self.assertTrue(set(np.unique(resized)).issubset({0, 1}))

    def test_preprocess_image_and_mask_shapes_and_fov(self):
        img = np.full((64, 64, 3), 180, dtype=np.uint8)
        fov = np.zeros((64, 64), dtype=np.uint8)
        fov[10:54, 10:54] = 1
        out_img = preprocess_image(img, image_size=(32, 32), mode="clahe_rgb", fov_mask=fov)
        self.assertEqual(out_img.shape, (32, 32, 3))
        self.assertEqual(out_img.dtype, np.float32)
        self.assertGreaterEqual(float(out_img.min()), 0.0)
        self.assertLessEqual(float(out_img.max()), 1.0)
        # Corner outside FOV should be zeroed out
        self.assertEqual(float(out_img[0, 0].sum()), 0.0)

        mask = np.zeros((64, 64), dtype=np.uint8)
        mask[20:30, 20:30] = 1
        out_mask = preprocess_mask(mask, image_size=(32, 32))
        self.assertEqual(out_mask.shape, (32, 32, 1))
        self.assertEqual(out_mask.dtype, np.float32)
        self.assertTrue(set(np.unique(out_mask)).issubset({0.0, 1.0}))

    def test_save_png_roundtrip_threshold_binary_mask(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "nested" / "mask.png"
            mask = np.zeros((32, 32), dtype=np.uint8)
            mask[8:16, 8:24] = 254  # simulates near-white artifact that old /255 int32 truncated to 0
            save_png(path, mask)
            loaded = read_binary_mask(path, threshold=127)
            self.assertEqual(int(loaded.sum()), 8 * 16)
            self.assertTrue(set(np.unique(loaded)).issubset({0, 1}))


if __name__ == "__main__":
    unittest.main()
