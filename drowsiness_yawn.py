"""Backward-compatible CLI entrypoint for `python drowsiness_yawn.py`.

Delegates to `drowsiness.realtime.main` inside `src/drowsiness/`.
"""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from drowsiness.realtime import main  # noqa: E402

if __name__ == "__main__":
    raise SystemExit(main())
