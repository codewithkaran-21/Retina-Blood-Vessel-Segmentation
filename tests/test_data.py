import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from retina_seg.config import load_config  # noqa: E402
from retina_seg.data import discover_drive_split, get_kfold_splits, get_train_val_split  # noqa: E402
from retina_seg.evaluate import main as eval_main  # noqa: E402


class TestDataAndConfig(unittest.TestCase):
    def test_configs_validate(self):
        for cfg_name in ("baseline_unet.yaml", "attention_resunet.yaml"):
            cfg = load_config(ROOT / "configs" / cfg_name)
            cfg.validate()
            self.assertEqual(len(cfg.data.image_size), 2)

    def test_drive_discovery_and_zero_leakage_split(self):
        train_pool = discover_drive_split(ROOT, "training")
        test_pool = discover_drive_split(ROOT, "test")
        self.assertEqual(len(train_pool), 20)
        self.assertEqual(len(test_pool), 20)

        train_ids = {s.sample_id for s in train_pool}
        test_ids = {s.sample_id for s in test_pool}
        self.assertTrue(train_ids.isdisjoint(test_ids))
        self.assertTrue(all(s.fov_path is not None and s.fov_path.exists() for s in train_pool))
        self.assertTrue(all(s.second_manual_path is not None and s.second_manual_path.exists() for s in test_pool))

        tr, va = get_train_val_split(train_pool, val_split=0.2, seed=42)
        self.assertEqual(len(tr), 16)
        self.assertEqual(len(va), 4)
        self.assertTrue({s.sample_id for s in tr}.isdisjoint({s.sample_id for s in va}))

        folds = get_kfold_splits(train_pool, n_folds=5, seed=42)
        self.assertEqual(len(folds), 5)
        seen_val = []
        for f_tr, f_va in folds:
            self.assertTrue({s.sample_id for s in f_tr}.isdisjoint({s.sample_id for s in f_va}))
            seen_val.extend(s.sample_id for s in f_va)
        self.assertEqual(set(seen_val), train_ids)

    def test_eval_fails_loudly_when_metadata_missing(self):
        with tempfile.TemporaryDirectory() as tmp:
            cfg_path = Path(tmp) / "incomplete.yaml"
            out_posix = (Path(tmp) / "out").as_posix()
            cfg_path.write_text(
                f"name: incomplete\noutput_dir: '{out_posix}'\n",
                encoding="utf-8",
            )
            with self.assertRaises(FileNotFoundError):
                eval_main(["--config", str(cfg_path)])


if __name__ == "__main__":
    unittest.main()
