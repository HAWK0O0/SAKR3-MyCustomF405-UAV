"""Outer-loop laws a scenario can name (scenario key controller.law).

A law is any class with `step(state, setpoint, dt) -> Command` (see controller.py). It is built
with `cls.from_config(hover_thrust, **args)` if it has that classmethod, else `cls(hover_thrust, **args)`;
hover_thrust is chosen by hover_prior() from scenario key controller.hover_thrust. 
What a law may know, the same for every law, hand-written or not:
  in each step        State, Setpoint, dt. Nothing else
  when it is built    hover_thrust: the hover command (hover_prior)
                      the weighed take-off mass, if it declares WANTS = ("mass_kg",) and a weighing exists.
                      Weighing is a measurement of its own (scenario preflight.weighed_mass); the mass of the
                      simulated vehicle is never put in its place: without a weighing such a law is refused
                      its design constants, controller.args: names the law declares in CONSTANTS (or the named
                      arguments of its constructor), with plain values, the same in every flight
make_law refuses everything else: undeclared names, also if the constructor would swallow them; names of
instance inputs (args may not replace a measurement) and of facts only the simulation knows (TRUTH); nested
scenario objects. The manifest records each input with its source.

controller.law is a short name from REGISTRY or a "package.module:ClassName" path, so new laws
(later the RuleForge ones) plug in without changing the runner. The run manifest records the
class and the SHA-256 of its source file.
"""
from __future__ import annotations

import copy
import hashlib
import importlib
import inspect
import json
import math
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
      "fc_out" (default)  the thrust the FC itself uses in the hover just before handover: the estimate of
                          client/hover.py over ATTITUDE_TARGET.thrust, i.e. what this vehicle needs now.
                          None if the estimate was refused: there is no substitute, the handover is refused;
      "fc"                the parameter MOT_THST_HOVER read at handover. The FC has not learned it by
                          then, so in SITL it is 0.53 from sakr3_base.parm at every vehicle point;
      a number            used as is (a fixed prior, or a value set per point in a sweep).
    """
    if setting == "fc_out":
        return fc_out
    if setting == "fc":
        return mot_thst_hover
    return float(setting)


INSTANCE_INPUTS = ("mass_kg",)     # measured before the flight, given to a law that asks for it
MEASURED = INSTANCE_INPUTS + ("hover_thrust",)
TRUTH = ("mass", "true_mass", "true_mass_kg", "derate", "t_max", "tmax", "max_thrust", "max_thrust_n", "inertia",
         "wind", "gusts", "drag", "mdrag_coef", "seed", "instance", "instance_id", "scenario", "vehicle",
         "environment", "preflight", "state_source", "mocap", "link", "delay_s", "events", "faults", "label",
         "params", "nominal_params", "system_info")       # never an argument of a law, at any depth


def _plain(v, path: str, depth: int = 0) -> None:
    """A design constant is a number, a text, a flag, or a small list / mapping of these."""
    if isinstance(v, bool) or v is None or isinstance(v, str):
        return
    if isinstance(v, (int, float)):
        if not math.isfinite(v):
            raise ValueError(f"controller.args: {path} is not finite")
        return
    if depth < 2 and isinstance(v, (list, tuple)):
        for i, x in enumerate(v):
            _plain(x, f"{path}[{i}]", depth + 1)
        return
    if depth < 2 and isinstance(v, dict):
        for k, x in v.items():
            _name(k, f"{path}.{k}")
            _plain(x, f"{path}.{k}", depth + 1)
        return
    raise ValueError(f"controller.args: {path} is a {type(v).__name__}, not a plain design constant")


def _name(k, path: str) -> None:
    if not isinstance(k, str):
        raise ValueError(f"controller.args: name {k!r} is not a text")
    if k.lower() in MEASURED:
        raise ValueError(f"controller.args: {path} is measured before the flight and cannot be set here")
    if k.lower() in TRUTH:
        raise ValueError(f"controller.args: {path} names a fact of the simulation, not a design constant")


def declared_constants(cls) -> tuple:
    """Names controller.args may use: CONSTANTS, else the named arguments of the constructor."""
    if getattr(cls, "CONSTANTS", None) is not None:
        return tuple(cls.CONSTANTS)
    fn = cls.from_config if hasattr(cls, "from_config") else cls.__init__
    named = (inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.KEYWORD_ONLY)
    return tuple(n for n, p in inspect.signature(fn).parameters.items()
                 if p.kind in named and n not in ("self", "cls", *MEASURED))


def check_constants(cls, args: dict) -> dict:
    """controller.args, checked (see the module text)."""
    if not isinstance(args, dict):
        raise ValueError("controller.args: a mapping of design constants")
    for k, v in args.items():
        _name(k, str(k))
        _plain(v, str(k))
    extra = sorted(set(args) - set(declared_constants(cls)))
    if extra:
        raise ValueError(f"controller.args: {extra} not declared by {cls.__name__}; "
                         f"declared: {list(declared_constants(cls))}")
    return dict(args)


def check_weighing(rec) -> dict | None:
    """A weighing record {"value_kg", "source", "config_id", "simulated"} or None (not weighed)."""
    if rec is None:
        return None
    if not isinstance(rec, dict) or "value_kg" not in rec or not rec.get("source"):
        raise ValueError("weighed mass: a record with value_kg and source, or None; a bare number does not say "
                         "where it comes from")
    v = rec["value_kg"]
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not (math.isfinite(v) and v > 0):
        raise ValueError(f"weighed mass: value_kg {v!r}")
    return {**rec, "value_kg": float(v), "unit": "kg"}


def make_law(cfg: dict, hover_thrust: float, weighed_mass: dict | None = None, hover_source: str | None = None):
    """cfg = scenario['controller'] -> (law instance, info for the manifest). weighed_mass: check_weighing();
    hover_source: where hover_thrust comes from, for the manifest."""
    cls = resolve(cfg["law"])
    constants = check_constants(cls, cfg.get("args") or {})
    weighed = check_weighing(weighed_mass)
    wants = tuple(getattr(cls, "WANTS", ()))
    if set(wants) - set(INSTANCE_INPUTS):
        raise ValueError(f"law {cfg['law']!r} asks for {sorted(set(wants) - set(INSTANCE_INPUTS))}; "
                         f"available: {INSTANCE_INPUTS}")
    if hover_thrust is None or not math.isfinite(hover_thrust):
        raise ValueError(f"law {cfg['law']!r}: no hover command ({hover_thrust!r})")
    inputs, given = {"hover_thrust": {"value": hover_thrust, "unit": "1", "source": hover_source}}, {}
    if "mass_kg" in wants:
        if weighed is None:
            raise ValueError(f"law {cfg['law']!r} needs the weighed mass and there is no weighing "
                             "(scenario: preflight.weighed_mass, ground program: vehicle.weighed_mass)")
        given["mass_kg"], inputs["mass_kg"] = weighed["value_kg"], weighed
    args = {**copy.deepcopy(constants), **given}
    law = cls.from_config(hover_thrust, **args) if hasattr(cls, "from_config") else cls(hover_thrust, **args)
    if getattr(law, "hover_used", None) is not None:             # it was told the measured one and ignores it
        inputs["hover_thrust"]["law_uses"] = law.hover_used
    src = Path(inspect.getsourcefile(cls))
    info = {"law": cfg["law"], "class": f"{cls.__module__}:{cls.__qualname__}", "source": str(src),
            "source_sha256": hashlib.sha256(src.read_bytes()).hexdigest(), "args": constants, "wants": list(wants),
            "inputs": inputs, "limits": getattr(law, "limits", None),
            "constants_sha256": hashlib.sha256(json.dumps(constants, sort_keys=True).encode()).hexdigest()}
    return law, info
