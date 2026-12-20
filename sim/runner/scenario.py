"""Scenario files and batch expansion.

scenario = scenarios/defaults.yaml  <-deep merge-  scenario file  <-  batch overrides (dotted keys)

A scenario file may start from another one: `extends: other.yaml` (relative to the file) merges that one
first (e.g. scenarios/indoor/_site.yaml, the site all indoor tasks share).

Keys are strict: a key that is not in defaults.yaml is an error (typos must not silently run the
default), except inside the free-form maps listed in FREE_FORM.

A batch file names a base scenario and one or more groups; each group has fixed overrides (`set`),
a `sweep` (Cartesian product over dotted keys; a value list or {range: [start, stop(, step)]}) and
`repeats`. A group may name its own `base` (a suite: one group per task), and `common: {set, sweep}`
applies to every group (a group's own keys win). A group may also list `points`: settings that go
together ([{vehicle.derate: 0.85, controller.hover_thrust: 0.685}, ...]), each combined with every
sweep combination (a value that depends on the point, which a Cartesian sweep cannot express). Every
combination becomes a RunSpec with a readable run_id. Overrides passed to expand_batch (batch.py --set,
e.g. the law under test) apply last.
"""
from __future__ import annotations

import copy
import hashlib
import itertools
import json
import re
import sys
from dataclasses import dataclass, field
from pathlib import Path

import yaml

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))
from client.laws import PRIORS, check_constants, resolve  # noqa: E402
from runner.weighing import check as check_weighing  # noqa: E402
DEFAULTS = SIM / "scenarios/defaults.yaml"
FREE_FORM = {"environment.params", "controller.args", "pass"}
SHORT = {"run.seed": "s", "run.speedup": "x", "vehicle.mass_kg": "m", "vehicle.derate": "d",
         "environment.wind.speed_ms": "w", "environment.wind.dir_deg": "wd",
         "environment.wind.turbulence_ms": "wt", "controller.law": "law", "controller.hover_thrust": "ht",
         "state_source.type": "src", "state_source.mocap.delay_s": "md", "state_source.mocap.rate_hz": "mr",
         "safety.brake_delay_s": "bd", "state_source.mocap.frame_yaw_deg": "fy", "state_source.mocap.align_heading": "al",
         "link.up.delay_s": "ud", "link.down.delay_s": "dd", "link.up.drop_prob": "up", "link.down.drop_prob": "dp"}


def _load_yaml(path: Path) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}


def deep_merge(base: dict, over: dict, path: str = "") -> dict:
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        key = f"{path}.{k}" if path else k
        if key in FREE_FORM:                       # free-form map: merged without key checks
            out[k] = _merge_free(out.get(k) or {}, v or {})
        elif k not in out:
            raise KeyError(f"unknown scenario key {key!r}")
        elif isinstance(out[k], dict):
            if not isinstance(v, dict):
                raise TypeError(f"{key} must be a mapping")
            out[k] = deep_merge(out[k], v, key)
        else:
            out[k] = copy.deepcopy(v)
    return out


def _merge_free(base: dict, over: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in over.items():
        out[k] = _merge_free(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict)             else copy.deepcopy(v)
    return out


def _in_free(key: str) -> bool:
    return any(key == f or key.startswith(f + ".") for f in FREE_FORM)


def set_dotted(sc: dict, key: str, value) -> None:
    parts = key.split(".")
    d = sc
    for i, p in enumerate(parts[:-1]):
        if p not in d:
            if not _in_free(".".join(parts[:i + 1])):
                raise KeyError(f"unknown scenario key {key!r}")
            d[p] = {}
        d = d[p]
    if parts[-1] not in d and not _in_free(key):
        raise KeyError(f"unknown scenario key {key!r}")
    d[parts[-1]] = copy.deepcopy(value)


def apply(sc: dict, settings: dict) -> dict:
    """Dotted settings onto a scenario, in place. Another law starts without the constants of the one before."""
    law = settings.get("controller.law", settings.get("controller", {}).get("law"))
    if law is not None and law != sc["controller"]["law"]:
        sc["controller"]["args"] = {}
    for k, v in settings.items():
        set_dotted(sc, k, v)
    return sc


def one_design(specs: list) -> None:
    """Constants and a hover command given as a number are the law's design: not chosen per vehicle. Refused: two
    vehicles that are each flown with settings the other one never sees, however the batch file spells it."""
    used: dict = {}
    for s in specs:
        c, v = s.scenario["controller"], s.scenario["vehicle"]
        ht = c["hover_thrust"] if not isinstance(c["hover_thrust"], str) else None
        used.setdefault(c["law"], {}).setdefault((v["mass_kg"], v["derate"]), set()).add(json.dumps([c.get("args") or {}, ht], sort_keys=True))
    for law, by in used.items():
        for (a, sa), (b, sb) in itertools.combinations(by.items(), 2):
            if sa - sb and sb - sa:
                raise ValueError(f"law {law}: mass / thrust factor {a} and {b} are flown with different controller.args or "
                                 "hover_thrust numbers. Design constants are the same for every vehicle; sweep them separately")


def validate(sc: dict) -> dict:
    v, task, run = sc["vehicle"], sc["task"], sc["run"]
    assert v["mass_kg"] > 0 and 0 < v["derate"] <= 1, "vehicle: mass > 0, 0 < derate <= 1"
    assert task["type"] in ("steps", "trajectory"), f"task.type {task['type']!r} not implemented"
    steps = task["steps"]
    assert steps and all(len(s) == 4 for s in steps), "task.steps: list of [t_s, dN, dE, dD]"
    ts = [s[0] for s in steps]
    assert ts[0] == 0 and ts == sorted(ts) and ts[-1] < task["duration_s"], \
        "task.steps: first at t=0, increasing, all before duration_s"
    if task["type"] == "trajectory":
        from client.trajectory import Trajectory
        tr = Trajectory.from_config(task["trajectory"])          # raises on a bad shape / value
        assert tr.end_s <= task["duration_s"], \
            f"task.trajectory ends at {tr.end_s:.1f} s, after duration_s {task['duration_s']}"
    for ev in task["events"]:
        kinds = [k for k in ("params", "push", "derate") if k in ev]
        assert set(ev) <= {"t_s", "params", "push", "derate"} and len(kinds) == 1 \
            and 0 <= ev["t_s"] < task["duration_s"], \
            "task.events: {t_s within duration, and one of params: {...}, push: {n, e, d, ms}, derate: k}"
        if "params" in ev:
            assert isinstance(ev["params"], dict), "task.events: params must be a mapping"
        elif "push" in ev:
            p = ev["push"]
            assert set(p) <= {"n", "e", "d", "ms"} and p.get("ms", 0) > 0, "task.events push: {n, e, d [m/s^2], ms > 0}"
        else:
            assert 0 < ev["derate"] <= 1, "task.events derate: 0 < k <= 1 (fraction of the thrust left)"
    gu = sc["environment"]["gusts"]
    assert gu["sigma_ms"] >= 0 and gu["tau_s"] > 0 and gu["rate_hz"] > 0, \
        "environment.gusts: sigma_ms >= 0, tau_s > 0, rate_hz > 0"
    for pm in task["pilot_modes"]:
        assert set(pm) == {"t_s", "mode"} and pm["t_s"] >= 0 and isinstance(pm["mode"], str),             "task.pilot_modes: [{t_s: >= 0, mode: NAME}, ...]"
    assert run["speedup"] > 0 and int(run["seed"]) >= 0, "run: speedup > 0, seed >= 0"
    assert run["setup_speedup"] is None or run["setup_speedup"] > 0, "run.setup_speedup: null or > 0"
    ht = sc["controller"]["hover_thrust"]
    check_constants(resolve(sc["controller"]["law"]), sc["controller"].get("args") or {})
    assert ht in PRIORS or (isinstance(ht, (int, float)) and not isinstance(ht, bool) and 0 < ht < 1), \
        f"controller.hover_thrust: one of {PRIORS} or 0..1"
    assert (SIM / f"params/sensors_{sc['environment']['sensors']}.parm").exists(), \
        f"no params/sensors_{sc['environment']['sensors']}.parm"
    from client.hover import check_config
    check_config(sc["controller"]["hover_estimate"])
    check_weighing(sc["preflight"]["weighed_mass"])
    _validate_state_source(sc)
    _validate_loop(sc)
    return sc


def nominal_origin(sc: dict) -> tuple[float, float, float]:
    """Where the outer loop takes over if everything goes as planned, in its state frame (z down). With
    mocap: above SITL home's place in the mocap frame, at the takeoff altitude over the landed vehicle."""
    if sc["state_source"]["type"] != "mocap":
        return 0.0, 0.0, -sc["task"]["alt_m"]
    x, y, _ = sc["state_source"]["mocap"]["home_xyz_m"]
    return x, y, -sc["task"]["alt_m"]


_margins: dict[str, dict] = {}


def task_margin(sc: dict) -> dict:
    """Supervisor.reference_margin() of the task from the nominal handover point. It takes 0.2 s, and the runs of
    a batch share it."""
    key = json.dumps([sc["task"], sc["safety"], nominal_origin(sc)], sort_keys=True)
    if key not in _margins:
        _margins[key] = _task_margin(sc)
    return dict(_margins[key])


def _task_margin(sc: dict) -> dict:
    from client.controller import Setpoint
    from client.supervisor import SafetyLimits, Supervisor
    from client.trajectory import Trajectory, trajectory_schedule
    o, task = nominal_origin(sc), sc["task"]
    if task["type"] == "trajectory":
        fn = trajectory_schedule(o, 0.0, Trajectory.from_config(task["trajectory"]))
    else:
        def fn(t):
            off = [s for s in task["steps"] if s[0] <= t + 1e-9][-1][1:]
            return Setpoint(tuple(a + b for a, b in zip(o, off)), 0.0)
    return Supervisor(SafetyLimits(**sc["safety"]), o[:2]).reference_margin(fn, task["duration_s"])


def _validate_loop(sc: dict) -> None:
    lo, link, safety = sc["loop"], sc["link"], sc["safety"]
    assert lo["clock"] in ("fc", "ground"), "loop.clock: fc or ground"
    assert 10 <= lo["rate_hz"] <= 200 and lo["sync_window_s"] >= 0.5, "loop: rate_hz 10..200, sync_window_s >= 0.5"
    assert link["type"] in ("direct", "emulated"), "link.type: direct or emulated"
    for d in ("up", "down"):
        c = link[d]
        assert min(c["delay_s"], c["jitter_s"], c["burst_rate_hz"]) >= 0 and 0 <= c["drop_prob"] < 1 \
            and c["burst_mean_s"] > 0, f"link.{d}: delays, rates >= 0, 0 <= drop_prob < 1, burst_mean_s > 0"
    dur = sc["task"]["duration_s"]
    assert all(len(o) == 3 and 0 <= o[0] < dur and o[1] > 0 and o[2] in ("up", "down", "both")
               for o in link["outages"]), "link.outages: [[t_s within duration, dur_s > 0, up | down | both], ...]"
    assert all(len(o) == 3 and o[0] >= 0 and o[1] > 0 and o[2] in ("up", "down", "both")
               for o in link["sync_outages"]), "link.sync_outages: [[t_s >= 0, dur_s > 0, up | down | both], ...]"
    assert all(isinstance(i, int) for i in link["block_up"]), "link.block_up: message ids"
    mc, mocap = sc["state_source"]["mocap"], sc["state_source"]["type"] == "mocap"
    if lo["clock"] == "ground":
        assert mocap, "loop.clock ground needs state_source.type mocap"
        assert sc["run"]["speedup"] == 1, "loop.clock ground runs in real time: run.speedup 1"
        att = safety["att_timeout_s"] if safety["att_timeout_s"] is not None else safety["state_timeout_s"]
        assert att > link["up"]["delay_s"] + 2.0 / lo["rate_hz"], \
            "safety.att_timeout_s must exceed link.up.delay_s + 2 steps (every run would trip)"
    else:
        assert link["type"] == "direct", "link.type emulated needs loop.clock ground"
        assert mc["jitter_s"] == 0 and mc["reported_latency_s"] == "exact" and safety["echo_timeout_s"] is None, \
            "state_source.mocap.jitter_s / reported_latency_s and safety.echo_timeout_s need loop.clock ground"
    if safety["fence_type"] == "rect":
        assert mocap, "safety.fence_type rect is fixed in the mocap frame: state_source.type mocap"
    if safety["fence_type"] == "rect" or safety["alt_stop_check"]:
        m = task_margin(sc)                        # raises on a bad rectangle
        assert min(m["fence_m"], m["fence_stop_m"]) > 0, \
            (f"the task does not fit the fence: margin {m['fence_m']:.2f} m, with braking from the worst point "
             f"(t = {m['t_worst_s']:.1f} s) {m['fence_stop_m']:.2f} m")
        assert m["alt_m"] > 0 and m["alt_stop_m"] > 0, \
            f"the task does not fit the height limits: margin {m['alt_m']:.2f} m, with braking {m['alt_stop_m']:.2f} m"


def _validate_state_source(sc: dict) -> None:
    ss, safety, dur = sc["state_source"], sc["safety"], sc["task"]["duration_s"]
    assert ss["type"] in ("fc", "mocap"), f"state_source.type {ss['type']!r}: fc or mocap"
    mc = ss["mocap"]
    assert mc["rate_hz"] > 0 and mc["delay_s"] >= 0, "state_source.mocap: rate_hz > 0, delay_s >= 0"
    assert min(mc["noise_pos_m"], mc["noise_yaw_deg"], mc["noise_vel_ms"]) >= 0, "state_source.mocap: noise >= 0"
    assert 0 <= mc["drop_prob"] < 1 and mc["burst_rate_hz"] >= 0 and mc["burst_mean_s"] > 0, \
        "state_source.mocap: 0 <= drop_prob < 1, burst_rate_hz >= 0, burst_mean_s > 0"
    assert all(len(o) == 2 and 0 <= o[0] < dur and o[1] > 0 for o in mc["outages"]), \
        "state_source.mocap.outages: [[t_s within duration, dur_s > 0], ...]"
    assert mc["velocity"] in ("diff_lpf", "sdk") and mc["vel_cutoff_hz"] > 0, \
        "state_source.mocap: velocity diff_lpf | sdk, vel_cutoff_hz > 0"
    assert mc["yaw_err_t_s"] >= 0 and isinstance(mc["extrapolate"], bool) and isinstance(mc["align_heading"], bool), \
        "state_source.mocap: yaw_err_t_s >= 0, extrapolate / align_heading true or false"
    assert min(mc["align_window_s"], mc["align_sd_max_deg"], mc["offset_tol_deg"]) > 0, \
        "state_source.mocap: align_window_s, align_sd_max_deg, offset_tol_deg > 0"
    rep = mc["reported_latency_s"]
    assert mc["jitter_s"] >= 0 and mc["assumed_latency_s"] >= 0 and (
        rep in (None, "exact") or (isinstance(rep, (int, float)) and not isinstance(rep, bool) and rep >= 0)), \
        "state_source.mocap: jitter_s, assumed_latency_s >= 0, reported_latency_s a number >= 0, null or exact"
    assert mc["max_jump_m"] is None or mc["max_jump_m"] > 0, "state_source.mocap.max_jump_m: null or > 0"
    assert len(mc["home_xyz_m"]) == 3 and all(len(j) == 5 and 0 <= j[0] < dur and j[1] > 0 for j in mc["jumps"]), \
        "state_source.mocap: home_xyz_m [x, y, height], jumps [[t_s within duration, dur_s > 0, dx, dy, dz], ...]"
    assert mc["offset_expect_deg"] is None or isinstance(mc["offset_expect_deg"], (int, float)), \
        "state_source.mocap.offset_expect_deg: null or a number"
    assert safety["heading_drift_max_deg"] > 0, "safety.heading_drift_max_deg > 0"
    if ss["type"] == "mocap":                      # settings that would trip or refuse every run
        assert safety["mocap_timeout_s"] > mc["delay_s"] + 2.0 / mc["rate_hz"], \
            "safety.mocap_timeout_s must exceed state_source.mocap.delay_s + 2 frames"
        assert safety["heading_drift_max_deg"] > 5 * mc["noise_yaw_deg"], \
            "safety.heading_drift_max_deg must exceed 5 x state_source.mocap.noise_yaw_deg (noise alone would trip)"
        assert mc["align_sd_max_deg"] > 1.5 * mc["noise_yaw_deg"], \
            "state_source.mocap.align_sd_max_deg must exceed 1.5 x noise_yaw_deg (every handover refused)"
        assert mc["align_heading"] or abs((mc["frame_yaw_deg"] + 180) % 360 - 180) < 60, \
            "state_source.mocap: without align_heading keep |frame_yaw_deg| < 60 (at 90 the feedback turns positive)"


def _with_bases(path: Path, seen: tuple = ()) -> list[dict]:
    """The file's overrides preceded by those of the files it extends, oldest first."""
    path = path.resolve()
    if path in seen:
        raise ValueError(f"extends: loop through {path}")
    over = _load_yaml(path)
    ext = over.pop("extends", None)
    return (_with_bases(path.parent / ext, (*seen, path)) if ext else []) + [over]


def load_scenario(src: str | Path | dict) -> dict:
    sc = _load_yaml(DEFAULTS)
    for over in ([src] if isinstance(src, dict) else _with_bases(Path(src))):
        law = ((over or {}).get("controller") or {}).get("law")
        if law is not None and law != sc["controller"]["law"]:
            sc["controller"]["args"] = {}                    # not the constants of the law before
        sc = deep_merge(sc, over)
    return validate(sc)


def scenario_hash(sc: dict) -> str:
    return hashlib.sha256(json.dumps(sc, sort_keys=True, default=str).encode()).hexdigest()


@dataclass
class RunSpec:
    run_id: str
    group: str
    repeat: int
    overrides: dict = field(default_factory=dict)   # dotted key -> value (group set + sweep point)
    scenario: dict = field(default_factory=dict)


def _fmt(v) -> str:
    s = f"{v:g}" if isinstance(v, float) else str(v)
    return re.sub(r"[^A-Za-z0-9.+-]", "-", s)


def _run_id(label: str, point: dict, rep: int, repeats: int) -> str:
    parts = [f"{SHORT.get(k, k.split('.')[-1])}{_fmt(v)}" for k, v in point.items()]
    rid = f"{label}__{'_'.join(parts) or 'base'}"
    return f"{rid}__r{rep}" if repeats > 1 else rid


def expand_batch(path: str | Path, overrides: dict | None = None) -> tuple[dict, list[RunSpec]]:
    """Batch file -> runs. A group may name its own `base` scenario (relative to the batch file), so one
    batch can cover several tasks (a suite). `overrides` (dotted key -> value, e.g. the law under test
    from batch.py --set) apply to every run, after the group's set and sweep."""
    path = Path(path)
    b = _load_yaml(path)
    overrides = dict(overrides or {})
    base_path = (path.parent / b["base"]).resolve() if b.get("base") else None
    base = load_scenario(base_path) if base_path else None
    groups = b.get("groups") or [{"label": "main", "set": b.get("set", {}), "sweep": b.get("sweep", {}),
                                  "repeats": b.get("repeats", 1)}]
    common = b.get("common") or {}                     # set / sweep shared by all groups; a group's own wins
    groups = [{**g, "set": {**(common.get("set") or {}), **(g.get("set") or {})},
               "sweep": {**(common.get("sweep") or {}), **(g.get("sweep") or {})}} for g in groups]
    specs, seen, bases = [], set(), {}
    for g in groups:
        if g.get("base"):
            gb = (path.parent / g["base"]).resolve()
            bases[g["label"]] = str(gb)
            gbase = load_scenario(gb)
        elif base is not None:
            gbase = base
        else:
            raise ValueError(f"group {g['label']!r}: no base scenario (neither the batch nor the group names one)")
        label, fixed = g["label"], g.get("set") or {}
        sweep, repeats = dict(g.get("sweep") or {}), int(g.get("repeats", 1))
        for k, v in sweep.items():
            if isinstance(v, dict) and "range" in v:
                sweep[k] = list(range(*v["range"]))
        keys = list(sweep)
        points = g.get("points") or [{}]
        clash = {k for p in points for k in p} & (set(keys) | set(fixed))
        if clash:
            raise ValueError(f"group {label!r}: {sorted(clash)} both in points and in set / sweep")
        for extra, combo in itertools.product(points, itertools.product(*(sweep[k] for k in keys))):
            point = {**extra, **dict(zip(keys, combo))}
            for rep in range(repeats):
                sc = validate(apply(copy.deepcopy(gbase), {**fixed, **point, **overrides}))
                rid = _run_id(label, point, rep, repeats)
                if rid in seen:
                    raise ValueError(f"duplicate run id {rid}")
                seen.add(rid)
                specs.append(RunSpec(rid, label, rep, {**fixed, **point, **overrides}, sc))
    if not b.get("per_vehicle_settings"):                    # a reason in words, for a batch that asks what it would be worth
        one_design(specs)
    meta = {"name": b["name"], "description": b.get("description", ""), "file": str(path.resolve()),
            "per_vehicle_settings": b.get("per_vehicle_settings"),
            "base": str(base_path) if base_path else None, "group_bases": bases, "overrides": overrides,
            "workers": int(b.get("workers", 4)), "groups": groups,
            "base_sha256": scenario_hash(base) if base is not None else None}
    return meta, specs
