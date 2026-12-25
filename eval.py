"""Backward-compatible CLI wrapper for `retina_seg.evaluate`."""

from pathlib import Path
import sys

SRC = Path(__file__).resolve().parent / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from retina_seg.evaluate import main  # noqa: E402

if __name__ == "__main__":
    main()
