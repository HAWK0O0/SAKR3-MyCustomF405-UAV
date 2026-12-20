"""Outer-loop laws a scenario can name (scenario key controller.law).

A law is any class with `step(state, setpoint, dt) -> Command` (see controller.py). It is built
with `cls.from_config(hover_thrust, **args)` if it has that classmethod, else `cls(hover_thrust, **args)`;
hover_thrust is chosen by hover_prior() from scenario key controller.hover_thrust. A law that declares
`WANTS = ("mass_kg",)` is also given the weighed take-off mass, and the manifest says so; no law gets it
without asking.

controller.law is a short name from REGISTRY or a "package.module:ClassName" path, so new laws
(later the RuleForge ones) plug in without changing the runner. The run manifest records the
class and the SHA-256 of its source file.
"""
from __future__ import annotations

import hashlib
import importlib
import inspect
from pathlib import Path

REGISTRY = {
    "pd": "client.controller:PDPositionController",   # T4/T6 test controller
}


def resolve(name: str) -> type:
    path = REGISTRY.get(name, name)
    if ":" not in path:
        raise ValueError(f"unknown law {name!r}; use one of {sorted(REGISTRY)} or 'module:Class'")
    mod, cls = path.split(":", 1)
    return getattr(importlib.import_module(mod), cls)


def source_sha256(name: str) -> str:
    """SHA-256 of the source file of a law (the manifest's law.source_sha256), without building it."""
    return hashlib.sha256(Path(inspect.getsourcefile(resolve(name))).read_bytes()).hexdigest()


PRIORS = ("fc_out", "fc")


def hover_prior(setting, mot_thst_hover: float, fc_out: float) -> float:
    """The hover thrust the law is told (scenario key controller.hover_thrust):
      "fc_out" (default)  the thrust the FC itself uses in the hover just before handover
                          (mav.fc_thrust: ATTITUDE_TARGET.thrust averaged over 1 s), i.e. what this
                          vehicle needs now;
      "fc"                the parameter MOT_THST_HOVER read at handover. The FC has not learned it by
                          then, so in SITL it is 0.53 from sakr3_base.parm at every vehicle point;
      a number            used as is (a fixed prior, or a value set per point in a sweep).
    """
    if setting == "fc_out":
        return fc_out
    if setting == "fc":
        return mot_thst_hover
    return float(setting)


INSTANCE_INPUTS = ("mass_kg",)     # available to a law that asks for it


def make_law(cfg: dict, hover_thrust: float, mass_kg: float | None = None):
    """cfg = scenario['controller'] -> (law instance, info for the manifest). mass_kg: the weighed mass."""
    cls = resolve(cfg["law"])
    args = dict(cfg.get("args") or {})
    wants = tuple(getattr(cls, "WANTS", ()))
    if set(wants) - set(INSTANCE_INPUTS):
        raise ValueError(f"law {cfg['law']!r} asks for {sorted(set(wants) - set(INSTANCE_INPUTS))}; "
                         f"available: {INSTANCE_INPUTS}")
    if "mass_kg" in wants:
        if mass_kg is None:
            raise ValueError(f"law {cfg['law']!r} needs the weighed mass")
        args.setdefault("mass_kg", float(mass_kg))
    law = cls.from_config(hover_thrust, **args) if hasattr(cls, "from_config") else cls(hover_thrust, **args)
    src = Path(inspect.getsourcefile(cls))
    info = {"law": cfg["law"], "class": f"{cls.__module__}:{cls.__qualname__}", "source": str(src),
            "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "args": args, "wants": list(wants)}
    return law, info
