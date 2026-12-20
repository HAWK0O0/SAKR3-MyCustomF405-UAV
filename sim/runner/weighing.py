"""The weighing before the flight, simulated (scenario preflight.weighed_mass).

vehicle.mass_kg is the mass the simulator flies with. What a scale says is another number, with a source, and
there may be none. Only this module turns the one into the other, and only where the scenario asks for it:

  none    no weighing (default). A law that needs the mass is refused; nothing is put in its place
  ideal   the scale shows the simulated mass exactly
  error   mass + bias_kg + one draw of N(0, sd_kg) per run (from the run's seed)
  fixed   value_kg, whatever the vehicle weighs: a reading taken earlier, or of another configuration
"""
from __future__ import annotations

import numpy as np

KINDS = ("none", "ideal", "error", "fixed")
WEIGH_SEED_TAG = 0x3E16


def check(w: dict) -> None:
    assert w["type"] in KINDS, f"preflight.weighed_mass.type: one of {KINDS}"
    assert w["sd_kg"] >= 0, "preflight.weighed_mass.sd_kg >= 0"
    if w["type"] == "fixed":
        assert isinstance(w["value_kg"], (int, float)) and w["value_kg"] > 0 and w["source"], \
            "preflight.weighed_mass fixed: value_kg > 0 and source (who weighed what, when)"
    else:
        assert w["value_kg"] is None, "preflight.weighed_mass.value_kg belongs to type fixed"


def weigh(w: dict, true_mass_kg: float, seed: int) -> dict | None:
    """The record client/laws.make_law takes, or None."""
    if w["type"] == "none":
        return None
    if w["type"] == "fixed":
        v, src = w["value_kg"], w["source"]
    elif w["type"] == "ideal":
        v, src = true_mass_kg, "simulated scale without error"
    else:
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), WEIGH_SEED_TAG]))
        v = true_mass_kg + w["bias_kg"] + w["sd_kg"] * rng.standard_normal()
        src = f"simulated scale, bias {w['bias_kg']:g} kg, sd {w['sd_kg']:g} kg"
    return {"value_kg": float(v), "source": src, "config_id": w["config_id"], "simulated": w["type"] != "fixed"}
