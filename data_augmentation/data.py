"""Lossless DRIVE dataset preparation script (replaces legacy lossy JPEG export)."""

from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from retina_seg.data import export_lossless_dataset  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Export raw DRIVE dataset as lossless PNGs.")
    parser.add_argument("--root-dir", default=str(ROOT), help="Directory containing training/ and test/.")
    parser.add_argument("--output-dir", default=str(ROOT / "new_data_png"), help="Destination directory.")
    parser.add_argument("--preprocessing", default="clahe_rgb", choices=["raw", "clahe_rgb", "clahe_green_3ch"])
    parser.add_argument("--size", type=int, default=512, help="Square target resolution.")
    args = parser.parse_args()

    export_lossless_dataset(
        root_dir=args.root_dir,
        output_dir=args.output_dir,
        image_size=(args.size, args.size),
        preprocessing=args.preprocessing,
    )
    print(f"Exported lossless PNG dataset to {args.output_dir}")


if __name__ == "__main__":
    main()
