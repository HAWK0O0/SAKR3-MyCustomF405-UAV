"""Settings of the ground program: ground/site.yaml with a user's file merged on top.

Unknown keys are refused, and so are values of another kind (text for a number, a list of another length),
because a typing error would otherwise silently run the default.
"""
from __future__ import annotations

import copy
from pathlib import Path

import yaml

from client.hover import check_config
from client.laws import check_weighing
from client.mocap_io import DEFAULTS as INPUT_DEFAULTS
from client.mocap_io import MocapInput
from client.supervisor import SafetyLimits, Supervisor

from . import SIM
from .reference import task_fn

DEFAULT_FILE = Path(__file__).with_name("site.yaml")
FREE = {"fc.params", "tasks", "laws.list"}         # maps whose entries the user names; a given entry replaces
WHOLE = {"vehicle.weighed_mass"}                   # belongs together: what is not given with the rest becomes null
ANY = {"vehicle.weighed_mass.value_kg", "vehicle.weighed_mass.source", "vehicle.weighed_mass.config_id", "mocap.body_id", "mocap.offset_expect_deg", "laws.hover_thrust",
       "placeholders", "fc.params_info"}


def _check(path: str, old, new) -> None:
    if path in ANY:
        return
    num = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool)      # noqa: E731
    if isinstance(old, list):
        ok = isinstance(new, list) and len(new) == len(old)
    elif num(old):
        ok = num(new)
    else:
        ok = isinstance(new, type(old))
    if not ok:
        raise ValueError(f"setting {path}: {new!r} does not fit, the default is {old!r}")


def merge(base: dict, over: dict, path: str = "") -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        key = f"{path}.{k}" if path else str(k)
        if path in FREE:
            out[k] = copy.deepcopy(v)
        elif k not in out:
            raise KeyError(f"unknown setting {key!r}; known here: {', '.join(map(str, out))}")
        elif isinstance(out[k], dict):
            if not isinstance(v, dict):
                raise ValueError(f"setting {key} has to be a map")
            out[k] = merge(dict.fromkeys(out[k]) if key in WHOLE else out[k], v, key)
        else:
            _check(key, out[k], v)
            out[k] = copy.deepcopy(v)
    return out


def get(cfg: dict, dotted: str):
    for k in dotted.split("."):
        cfg = cfg[k]
    return cfg


def with_sets(cfg: dict, sets) -> dict:
    """--set key=value (value as YAML)."""
    for s in sets or ():
        key, eq, val = s.partition("=")
        if not eq:
            raise ValueError(f"--set {s!r}: expected key=value")
        over = cur = {}
        *parents, last = key.strip().split(".")
        for p in parents:
            cur[p] = cur = {}
        cur[last] = yaml.safe_load(val)
        cfg = merge(cfg, over)
    return cfg


def load(path: str | Path | None = None, sets=()) -> dict:
    cfg = yaml.safe_load(DEFAULT_FILE.read_text(encoding="utf-8"))
    if path:
        cfg = merge(cfg, yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {})
    return validate(with_sets(cfg, sets))


def validate(cfg: dict) -> dict:
    """Everything that can be wrong without any hardware is found here. Returns cfg."""
    if cfg["fc"]["source_system"] == 255 or not 1 <= cfg["fc"]["source_system"] <= 254:
        raise ValueError("fc.source_system: 1 ... 254. 255 is the ground station's: the FC may watch its heartbeat")
    if not 1 <= cfg["fc"]["system_id"] <= 254:
        raise ValueError("fc.system_id: 1 ... 254. 255 is the ground station's")
    if cfg["fc"]["source_system"] == cfg["fc"]["system_id"]:
        raise ValueError("fc.source_system must differ from the vehicle's fc.system_id")
    SafetyLimits(**cfg["safety"])
    MocapInput(input_settings(cfg))
    mc = cfg["mocap"]
    if mc["velocity"] not in ("diff_lpf", "sdk"):
        raise ValueError("mocap.velocity: diff_lpf or sdk")
    if mc["velocity"] == "sdk" and any(mc["marker_to_centre_m"]):
        raise ValueError("mocap.velocity sdk is the velocity of the markers' centre: needs marker_to_centre_m 0, or diff_lpf")
    weighing(cfg)
    laws = cfg["laws"]
    ht = laws["hover_thrust"]
    if ht != "fc_out" and not (isinstance(ht, (int, float)) and not isinstance(ht, bool) and 0.0 < ht < 1.0):
        raise ValueError(f"laws.hover_thrust: fc_out, or a number between 0 and 1, not {ht!r}")
    check_config(laws["hover_estimate"])
    if laws["active"] not in laws["list"]:
        raise ValueError(f"laws.active {laws['active']!r} is not in laws.list ({', '.join(laws['list'])})")
    for name, e in laws["list"].items():
        if not str(name).isidentifier():
            raise ValueError(f"law name {name!r}: letters, digits and _ only (it becomes a column name)")
        if not isinstance(e, dict) or set(e) - {"law", "args"} or "law" not in e:
            raise ValueError(f"laws.list.{name}: {{law: ..., args: {{...}}}} expected")
    if cfg["task"]["name"] not in cfg["tasks"]:
        raise ValueError(f"task.name {cfg['task']['name']!r} is not in tasks ({', '.join(cfg['tasks'])})")
    for name in cfg["tasks"]:
        task_fn(cfg["tasks"][name])
    for key in cfg["placeholders"]:
        get(cfg, key)
    return cfg


def input_settings(cfg: dict) -> dict:
    return {k: cfg["mocap"][k] for k in INPUT_DEFAULTS}


def weighing(cfg: dict) -> dict | None:
    """The record client/laws.make_law takes; None: not weighed."""
    w = cfg["vehicle"]["weighed_mass"]
    if w["value_kg"] is None:
        if any(w.values()):
            raise ValueError("vehicle.weighed_mass: value_kg is missing. Give value_kg, source and config_id in one map")
        return None
    return check_weighing({**w, "simulated": False})


def supervisor(cfg: dict, origin=(0.0, 0.0)) -> Supervisor:
    return Supervisor(SafetyLimits(**cfg["safety"]), tuple(origin[:2]))


def sessions_dir(cfg: dict) -> Path:
    p = Path(cfg["sessions"]).expanduser()
    return p if p.is_absolute() else SIM / p
