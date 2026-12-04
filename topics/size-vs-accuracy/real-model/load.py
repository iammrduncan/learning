# load.py -- lazy shim to shared/load_lfm25.py (LiquidAI/LFM2.5-230M pinned loader)
import sys
from pathlib import Path

_SHARED = str(Path(__file__).resolve().parents[3] / "shared")
if _SHARED not in sys.path:
    sys.path.insert(0, _SHARED)

import load_lfm25 as _shared  # noqa: E402

REPO = _shared.REPO
REV = _shared.REV


def __getattr__(name: str):
    return getattr(_shared, name)
