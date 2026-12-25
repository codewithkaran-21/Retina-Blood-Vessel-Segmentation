import os
import sys
import unittest
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from retina_seg.losses import dice_coef, dice_loss, iou_coef, make_bce_dice_loss, make_tversky_loss  # noqa: E402
from retina_seg.models import build_attention_resunet, build_unet  # noqa: E402


class TestModelsAndLosses(unittest.TestCase):
    def test_unet_and_attention_resunet_shapes_and_range(self):
        x = np.random.rand(2, 64, 64, 3).astype(np.float32)
        for builder in (build_unet, build_attention_resunet):
            model = builder(input_shape=(64, 64, 3), base_filters=8, dropout_rate=0.1)
            y = model(x, training=False).numpy()
            self.assertEqual(y.shape, (2, 64, 64, 1))
            self.assertGreaterEqual(float(y.min()), 0.0)
            self.assertLessEqual(float(y.max()), 1.0)

    def test_unet_regression_conv_block_uses_both_convs(self):
        model = build_unet(input_shape=(64, 64, 3), base_filters=8, dropout_rate=0.0)
        # Ensure enc1_conv1 feeds enc1_gn1 -> enc1_relu1 -> enc1_conv2 (fixing the old overwrite bug)
        relu1 = model.get_layer("enc1_relu1")
        conv2 = model.get_layer("enc1_conv2")
        self.assertIs(conv2.input, relu1.output)
        # Ensure decoder applies convolution after concatenation
        layer_names = {l.name for l in model.layers}
        self.assertIn("dec1_conv1", layer_names)
        self.assertIn("dec4_conv2", layer_names)

    def test_group_norm_eliminates_train_eval_drift(self):
        x = np.random.rand(2, 64, 64, 3).astype(np.float32)
        for builder in (build_unet, build_attention_resunet):
            model = builder(input_shape=(64, 64, 3), base_filters=8, dropout_rate=0.0)
            bn_layers = [l.name for l in model.layers if l.__class__.__name__ == "BatchNormalization"]
            gn_layers = [l.name for l in model.layers if l.__class__.__name__ == "GroupNormalization"]
            self.assertEqual(bn_layers, [])
            self.assertGreater(len(gn_layers), 0)
            y_train = model(x, training=True).numpy()
            y_eval = model(x, training=False).numpy()
            np.testing.assert_allclose(y_train, y_eval, atol=1e-5)

    def test_losses_exact_values(self):
        yt = np.zeros((2, 16, 16, 1), dtype=np.float32)
        yt[:, 4:12, 4:12, :] = 1.0
        yp_perfect = yt.copy()
        yp_wrong = 1.0 - yt

        self.assertAlmostEqual(float(dice_coef(yt, yp_perfect).numpy()), 1.0, places=5)
        self.assertAlmostEqual(float(dice_loss(yt, yp_perfect).numpy()), 0.0, places=5)
        self.assertAlmostEqual(float(iou_coef(yt, yp_perfect).numpy()), 1.0, places=5)

        self.assertAlmostEqual(float(dice_coef(yt, yp_wrong).numpy()), 0.0, places=5)
        self.assertAlmostEqual(float(dice_loss(yt, yp_wrong).numpy()), 1.0, places=5)
        self.assertAlmostEqual(float(iou_coef(yt, yp_wrong).numpy()), 0.0, places=5)

        bce_dice = make_bce_dice_loss(0.5, 0.5)
        tversky = make_tversky_loss(0.3, 0.7)
        self.assertLess(float(bce_dice(yt, yp_perfect).numpy()), 1e-4)
        self.assertGreater(float(bce_dice(yt, yp_wrong).numpy()), 1.0)
        self.assertLess(float(tversky(yt, yp_perfect).numpy()), 1e-4)
        self.assertAlmostEqual(float(tversky(yt, yp_wrong).numpy()), 1.0, places=5)


if __name__ == "__main__":
    unittest.main()
