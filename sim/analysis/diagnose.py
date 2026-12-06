"""Why a run went the way it did: saturation on the FC side and in the law, FC warnings, thrust margin.

The supervisor's trip reason says which guard fired ("altitude 1.97 m outside [2.0, 10.0]"), not why the
vehicle got there. These columns, from logs every run already keeps (.BIN RCOU / PARM, rows.csv.gz,
manifest.json), say what was at its limit:

  mot_sat_frac      share of outer-loop time with a motor output at its ceiling
                    (MOT_PWM_MIN + MOT_SPIN_MAX * (MOT_PWM_MAX - MOT_PWM_MIN), as set at that moment)
  mot_sat_motor     the motor (1-4) at its ceiling most often; 0 if none ever was
  mot_sat_first_s   first time [s after handover] a motor stayed at its ceiling for SAT_HOLD_S
  law_lim_frac      share of control steps whose thrust command sat at the law's own thrust_limits
                    (clamped_frac counts only the supervisor's clamps, never these)
  law_lim_first_s   first time the law's thrust command stayed at its limit for SAT_HOLD_S
  fc_thrust_loss_s  when the FC reported "Potential Thrust Loss" (ArduCopter thrust_loss_check:
                    a motor saturated for 1 s while the vehicle sinks); NaN if never
  ev{i}_margin_pwm  thrust margin after event i [PWM us]: the weakest motor's ceiling once the event is
                    applied (a motor in SIM_ENGINE_FAIL counts with its output scaled by SIM_ENGINE_MUL
                    above 1000 us, as SITL does) minus the mean motor output in hover over the second
                    before the event. Below about 0 the vehicle cannot hold its altitude: to keep the
                    attitude level and the heading, the FC holds the other motors at the weak motor's
                    thrust (README, motor fault)
  cause             for a run that stopped early, what was at its limit in the CAUSE_WINDOW_S before the
                    stop: "motor_limit" (a motor at its ceiling: the vehicle had no more thrust),
                    "law_limit" (the law at its own thrust limit, no motor at its ceiling),
                    "motor_and_law_limit" (both; mot_sat_first_s and law_lim_first_s say which came
                    first); "" if neither
  cause_motor       the motor at its ceiling when a motor is part of the cause, else 0

The quad's motors are servo outputs 1-4 (SAKR3, frame X). batch.py adds these columns to runs.csv and
keeps them in <run dir>/diagnosis.json together with the analysis version they were computed with.
"""
from __future__ import annotations

import inspect
import json
import math
import re
from pathlib import Path

import numpy as np
import pandas as pd

from analysis.binlog import read_messages

MOTORS = ("C1", "C2", "C3", "C4")
SAT_TOL_PWM = 2.0        # RCOU is whole microseconds and the ceiling is not: at it = within 2 us below
SAT_HOLD_S = 0.5
CAUSE_WINDOW_S = 2.0
CAUSE_SHARE = 0.5        # at its limit for at least half of the window before the stop
ENGINE_PWM_ZERO = 1000.0  # SITL scales a failed engine's PWM above 1000 us (SIM_Aircraft, SIM_ENGINE_MUL)
DIAG_FILE = "diagnosis.json"
THRUST_LOSS = re.compile(r"^\s*([-\d.]+)\s+Potential Thrust Loss")
NAN = float("nan")


def law_thrust_limits(controller: dict) -> tuple[float, float] | None:
    """The law's own (min, max) thrust: controller.args.thrust_limits, else the default of its constructor."""
    args = controller.get("args") or {}
    if "thrust_limits" in args:
        lo, hi = args["thrust_limits"]
        return float(lo), float(hi)
    from client.laws import resolve
    p = inspect.signature(resolve(controller["law"]).__init__).parameters.get("thrust_limits")
    if p is None or p.default is inspect.Parameter.empty:
        return None
    lo, hi = p.default
    return float(lo), float(hi)


def settings_timeline(base: dict, events_applied: list[dict]) -> list[tuple[float, dict]]:
    """[(t from, settings)] for MOT_PWM_MIN/MAX, MOT_SPIN_MAX, SIM_ENGINE_MUL/FAIL: the first values in the
    .BIN, then each event's parameters from the time it was applied."""
    keys = ("MOT_PWM_MIN", "MOT_PWM_MAX", "MOT_SPIN_MAX", "SIM_ENGINE_MUL", "SIM_ENGINE_FAIL")
    cur = {k: float(base.get(k, 0.0)) for k in keys}
    out = [(-math.inf, dict(cur))]
    for e in sorted(events_applied or [], key=lambda e: e.get("t_applied", e["t_s"])):
        sent = e.get("params_sent") or e.get("params") or {}
        if any(k in sent for k in keys):
            cur = {**cur, **{k: float(sent[k]) for k in keys if k in sent}}
            out.append((float(e.get("t_applied", e["t_s"])), dict(cur)))
    return out


def ceilings(s: dict) -> tuple[float, np.ndarray]:
    """(output ceiling [us], per-motor effective ceiling [us]) under settings s."""
    ceil = s["MOT_PWM_MIN"] + s["MOT_SPIN_MAX"] * (s["MOT_PWM_MAX"] - s["MOT_PWM_MIN"])
    eff = np.full(len(MOTORS), ceil)
    mask = int(s["SIM_ENGINE_FAIL"])
    for i in range(len(MOTORS)):
        if mask & (1 << i):
            eff[i] = ENGINE_PWM_ZERO + s["SIM_ENGINE_MUL"] * (ceil - ENGINE_PWM_ZERO)
    return ceil, eff


def _at(timeline, t: float) -> dict:
    s = timeline[0][1]
    for t0, st in timeline:
        if t0 <= t:
            s = st
    return s


def _first_held(t: np.ndarray, on: np.ndarray, hold: float) -> float:
    """First start of a stretch of `on` lasting at least `hold` seconds; NaN if none."""
    start = None
    for ti, v in zip(t, on):
        if v:
            start = ti if start is None else start
            if ti - start >= hold:
                return float(start)
        else:
            start = None
    return NAN


def diagnose(rcou: pd.DataFrame, rows: pd.DataFrame, manifest: dict, params: dict) -> dict:
    """The diagnosis columns (module doc) from the motor outputs (RCOU, t in s after handover), the
    outer loop's rows, the manifest and the FC parameters at boot."""
    loop = manifest.get("loop") or {}
    t_end = loop.get("trip_t")
    if t_end is None:
        t_end = float(rows.t.max()) if len(rows) else 0.0
    tl = settings_timeline(params, manifest.get("events_applied"))
    out: dict = {}

    rc = rcou[(rcou.t >= 0) & (rcou.t <= t_end)]
    pwm = rc[list(MOTORS)].to_numpy(float)
    ceil_t = np.array([ceilings(_at(tl, t))[0] for t in rc.t])
    sat = pwm >= np.floor(ceil_t)[:, None] - SAT_TOL_PWM
    any_sat = sat.any(axis=1)
    out["mot_sat_frac"] = float(any_sat.mean()) if len(rc) else NAN
    out["mot_sat_motor"] = int(sat.sum(axis=0).argmax()) + 1 if any_sat.any() else 0
    out["mot_sat_first_s"] = _first_held(rc.t.to_numpy(), any_sat, SAT_HOLD_S)

    lim = law_thrust_limits(manifest["scenario"]["controller"])
    lr = rows[(rows.t >= 0) & (rows.t <= t_end)]
    if lim is not None and len(lr):
        thr = lr.cmd_thrust.to_numpy(float)
        at_lim = (np.abs(thr - lim[1]) < 1e-6) | (np.abs(thr - lim[0]) < 1e-6)
        out["law_lim_frac"] = float(at_lim.mean())
        out["law_lim_first_s"] = _first_held(lr.t.to_numpy(), at_lim, SAT_HOLD_S)
    else:
        at_lim, out["law_lim_frac"], out["law_lim_first_s"] = None, NAN, NAN

    hits = [float(m[1]) for m in (THRUST_LOSS.match(x) for x in loop.get("fc_text") or []) if m]
    out["fc_thrust_loss_s"] = min(hits) if hits else NAN

    events = sorted(manifest["scenario"]["task"].get("events") or [], key=lambda e: e["t_s"])
    applied = {e["t_s"]: e.get("t_applied", e["t_s"]) for e in manifest.get("events_applied") or []}
    for i, ev in enumerate(events):
        te = applied.get(ev["t_s"])
        pre = rcou[(rcou.t >= (te or 0) - 1.0) & (rcou.t < (te or 0))]
        if te is None or te > t_end or not len(pre):
            out[f"ev{i}_margin_pwm"] = NAN
            continue
        hover = float(pre[list(MOTORS)].to_numpy(float).mean())
        out[f"ev{i}_margin_pwm"] = float(ceilings(_at(tl, te))[1].min() - hover)

    out["cause"], out["cause_motor"] = "", 0
    if loop.get("trip") and loop.get("trip_t") is not None:
        w = (rc.t >= t_end - CAUSE_WINDOW_S).to_numpy()
        motor = bool(w.any() and any_sat[w].mean() >= CAUSE_SHARE)
        lw = (lr.t >= t_end - CAUSE_WINDOW_S).to_numpy()
        law = bool(at_lim is not None and lw.any() and at_lim[lw].mean() >= CAUSE_SHARE)
        out["cause"] = {(True, False): "motor_limit", (False, True): "law_limit",
                        (True, True): "motor_and_law_limit"}.get((motor, law), "")
        if motor:
            out["cause_motor"] = int(sat[w].sum(axis=0).argmax()) + 1
    return out


def diagnose_run(rd: str | Path) -> dict:
    """diagnose() for a run directory, from its .BIN, rows.csv.gz and manifest.json."""
    rd = Path(rd)
    man = json.loads((rd / "manifest.json").read_text())
    bins = sorted((rd / "logs").glob("*.BIN"))
    if not bins:
        raise FileNotFoundError(f"{rd.name}: no .BIN log")
    if not man.get("loop"):
        raise ValueError(f"{rd.name}: no outer-loop result")
    msgs = read_messages(bins[-1], ["RCOU", "PARM"])
    params = dict(zip(*[msgs["PARM"].drop_duplicates("Name", keep="first")[c] for c in ("Name", "Value")]))
    rcou = msgs["RCOU"].copy()
    rcou["t"] = (rcou.TimeUS - man["loop"]["t0_ms"] * 1e3) / 1e6
    rows = pd.read_csv(rd / "rows.csv.gz", usecols=["t", "cmd_thrust"])
    return diagnose(rcou, rows, man, params)


def load_or_diagnose(rd: str | Path, analysis_sha: str) -> dict:
    """The run's diagnosis for this analysis version: from diagnosis.json if it was computed with it,
    else computed now and stored. A run that cannot be diagnosed (no .BIN, no loop) gets diag_error."""
    rd = Path(rd)
    f = rd / DIAG_FILE
    try:
        d = json.loads(f.read_text())
        if d.get("analysis_sha256") == analysis_sha:
            return d["columns"]
    except (OSError, ValueError, KeyError):
        pass
    try:
        cols = diagnose_run(rd)
    except Exception as e:                       # a run without logs is still a row of the table
        return {"diag_error": f"{type(e).__name__}: {e}"[:200]}
    f.write_text(json.dumps({"analysis_sha256": analysis_sha,
                             "columns": {k: (None if isinstance(v, float) and not math.isfinite(v) else v)
                                         for k, v in cols.items()}}, indent=2))
    return cols
