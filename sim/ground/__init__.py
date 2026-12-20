"""Ground program for the real vehicle: receives, computes and records. It sends no command of any kind.

    python -m ground <record | shadow | replay | check | sim> --help        (from the sim folder)

ground/README.md is the manual.
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

VERSION = "0.1"
SIM = Path(__file__).resolve().parents[1]
if str(SIM) not in sys.path:
    sys.path.insert(0, str(SIM))


def now_ms() -> float:
    """The ground clock [ms]: one monotonic clock for every time stamp of a session. perf_counter, because
    time.monotonic() advances in steps of 15.6 ms on Windows before python 3.13. On Linux the two are the
    same clock."""
    return time.perf_counter() * 1e3
