"""The parameter family seen from the analysis side: where a (mass, derate) point sits.

Kept out of airframes/make_airframe.py on purpose: that file is part of the flight version
(runner/manifest.py), and a helper for plots must not make finished runs look like different code.
"""
from __future__ import annotations

from functools import lru_cache

from airframes.make_airframe import G, load_spec


@lru_cache(maxsize=1)
def rated_thrust() -> float:
    """T_max of airframes/sakr3_spec.yaml [N]."""
    return float(load_spec()["max_total_thrust_n"])


def thrust_to_weight(mass: float, derate: float = 1.0) -> float:
    """Rated thrust-to-weight ratio of a family point: derate * T_max / (mass * g), T_max as rated in the
    spec (full pack, sea-level air). The thinner air at the test site scales every point by the same
    factor, so the ratio orders the points as they fly."""
    return derate * rated_thrust() / (mass * G)
