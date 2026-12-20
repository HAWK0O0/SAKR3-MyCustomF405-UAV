"""One episode, one table, one set of formulas, whoever flew it: the fast model, SITL or the real vehicle.

    ep = load(path)          a SITL run folder (manifest.json, rows.csv.gz, after.csv.gz, link.csv, ...)
                             a session folder of the ground program (session.json, ticks.csv.gz, events.jsonl)
                             a table <name>.csv[.gz] | .npz with the same column names and, next to it or inside
                             it, the facts of the run (<name>.json, npz entry "info"): the fast model
    ep = from_table(df, info)
    m  = evaluate(ep)        {metric key: value}; names, units and help texts: analysis/labels.py

ep.table has every column of COLUMNS (NaN / "" where a source has none) plus shadow_* columns; ep.info the
facts (INFO); ep.events the safety stops and pilot takeovers with their times. Positions are in the frame
the law worked in, z down.

What an error is measured against (m["basis"], never mixed within a run, never averaged across bases by
analysis/report.py):
  truth   t_n, t_e, t_d at the step's time: simulators
  mocap   mc_x, mc_y, mc_z, the newest motion-capture sample as received, at its capture time t - mc_age_ms,
          against the reference interpolated to that time; a sample seen twice counts once. The default without
          a truth: the state the law used is the same sample carried forward by the estimated velocity, so it
          would judge the law partly by its own prediction
  state   x, y, z, if there is nothing else
Motion capture is then both the feedback and the judge: its own error (calibration, marker offset) is not seen.

Formulas. e = position - reference. Samples further apart than GAP_S are not bridged: the time between them
counts nowhere and lowers `cov`.
Every key exists as run_<key> (the whole run) and move_<key> (the moving part of a trajectory: start_s to
end_s of client/trajectory.py, or where the reference velocity is not zero; absent for a step task).
  rmse_m              sqrt( sum w_k |e_k|^2 / sum w_k )         [m]; rmse_h_m with |(e_x, e_y)|, rmse_v_m with e_z,
                      rmse_x_m, rmse_y_m. w_k: the time nearest to sample k (half the interval to each neighbour;
                      at an end or beside a gap twice the other half). Even steps: the plain mean over the
                      samples, which is what metrics.py traj_rms_* take
  max_m, max_h_m, max_v_m      max |e|, max |(e_x, e_y)|, max |e_z|                        [m]
  iae_m_s             int |e| dt, trapezoidal rule                                         [m s]
  cov                 time between samples no further apart than GAP_S / length of the window   [0..1]
  thr_dev             mean |u - u_hover| over the steps, u the thrust command 0..1, u_hover the prior given to
                      the law (INFO hover_thrust; without one the median command)          [-]
  tilt_rms_deg        root mean square over the steps of acos(cos roll_cmd cos pitch_cmd)  [deg]
  tv_roll_dps, tv_pitch_dps, tv_thr_ps    sum |u_k+1 - u_k| / sum dt, over neighbouring steps no further apart
                      than GAP_S                              [deg/s], [deg/s], [1/s]. Depends on the step rate:
                      compare runs of the same rate only (step_p50_ms)
  sat_tilt_frac       share of steps with the commanded tilt at its limit (within 0.1 %)   [0..1]
  sat_thr_frac        share of steps with the thrust command at its upper or lower limit   [0..1]
                      limits: the law's own where known, else or if tighter the supervisor's (INFO limits)
Commands count where they were sent (all computed ones in a shadow session). Whole run only:
  clamped_frac        share of steps in which the supervisor changed the command
  planned_s, flown_s, flown_frac   length of the reference; time in control (until the stop); their ratio
  n_trips, n_takeovers             safety stops, pilot takeovers (times and causes in ep.events)
  step_p50_ms, step_max_ms         time between steps
  att_age_*_ms        age of the attitude a step used (now - FC time stamp, ground clock): p50, p95, max
  cmd_echo_*_ms       time since the newest command known to have arrived was sent (client/pipeline.EchoMonitor)
  rtt_*_ms, tel_loss_frac   round trip of TIMESYNC, MAVLink messages lost by sequence number: statistics of the
                      link's whole life, handover window included
  link_up_*, link_down_*    emulated link only (link.csv): one-way delay and loss of every frame during the loop
  lat_*_ms            SITL: state sample at the FC (ground clock: the attitude used) to the command applied there
                      (metrics.json)
  mocap_age_*_ms      now - capture time of the newest sample, per step
  mocap_loss_frac     1 - samples arrived / (nominal rate * time), first step left out
  mocap_none_frac     share of steps without a new sample; mocap_rejected   samples refused as jumps
Standard library, numpy and pandas only: it also runs where there is no pymavlink.
"""
from __future__ import annotations

import io
import json
import math
import sys
import zlib
from dataclasses import dataclass, field
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
if str(SIM) not in sys.path:
    sys.path.insert(0, str(SIM))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis import labels  # noqa: E402
from client.trajectory import Trajectory  # noqa: E402

GAP_S = 0.1              # five control steps
WINDOWS = ("run", "move")
COLUMNS = (
    "t",                                                              # outer-loop time [s]
    "sp_x", "sp_y", "sp_z", "sp_yaw", "sp_vx", "sp_vy", "sp_vz", "sp_ax", "sp_ay", "sp_az",      # reference
    "x", "y", "z", "vx", "vy", "vz", "roll", "pitch", "yaw", "p", "q", "r",   # state the law used [m, m/s, rad, rad/s]
    "mc_x", "mc_y", "mc_z", "mc_age_ms", "mc_new", "mc_rejected",     # newest mocap sample, as received
    "t_n", "t_e", "t_d", "t_vn", "t_ve", "t_vd", "t_roll", "t_pitch",  # truth
    "cmd_roll", "cmd_pitch", "cmd_yaw", "cmd_thrust",                 # after the supervisor's limits [rad, 0..1]
    "sent", "clamped", "fault",                                       # flags
    "att_age_ms", "echo_ms",
    "fc_mode", "reason",                                              # why a step must not be flown, "" = it may
)
FLAGS, TEXTS = ("sent", "clamped", "fault"), ("fc_mode", "reason")
INFO = ("source", "run_id", "batch", "path", "task", "law", "law_args", "mass_kg", "derate", "seed", "hover_thrust",
        "duration_s", "move", "limits", "status", "reason", "landed", "scenario", "mocap_rate_hz", "passes", "laws", "inputs", "law_limits")
#  source  "sitl" | "model" (fast model) | "vehicle" | "practice" (the simulated vehicle of the ground program)
#  status  completed | trip | takeover | refused | shadow | error
#  laws    what the shadow_<name>_* columns stand for: {name: {"law", "args"}}
#  inputs  what the law was told when it was built: {name: {"value" | "value_kg", "source", ...}} (client/laws.make_law)
#  move    (start_s, end_s) or None             limits  {"tilt_deg", "thr_min", "thr_max"}


@dataclass
class Episode:
    table: pd.DataFrame
    info: dict
    events: list[dict] = field(default_factory=list)      # {"t", "kind": "trip" | "takeover", "reason"}
    extra: dict = field(default_factory=dict)             # metrics that do not come from the table

    @property
    def shadow_laws(self) -> list[str]:
        return list(dict.fromkeys(c[7:].rsplit("_", 1)[0] for c in self.table
                                  if c.startswith("shadow_") and c.endswith("_thrust")))


# ---------------------------------------------------------------- building an episode

def _table(df: pd.DataFrame | dict | None) -> pd.DataFrame:
    df = pd.DataFrame(df) if df is not None else pd.DataFrame()
    n, out = len(df), {}
    for c in COLUMNS:
        if c in TEXTS:
            out[c] = df[c].fillna("").astype(str).to_numpy() if c in df else np.full(n, "", object)
        elif c in FLAGS:
            v = df[c].map(lambda v: str(v).strip().lower() in ("true", "1", "1.0")) if c in df else None
            out[c] = v.to_numpy(float) if v is not None else np.full(n, math.nan)
        else:
            out[c] = pd.to_numeric(df[c], errors="coerce").to_numpy(float) if c in df else np.full(n, math.nan)
    for c in df:
        if c.startswith("shadow_"):
            out[c] = df[c].to_numpy()
    return pd.DataFrame(out)


def _events(tab: pd.DataFrame) -> list[dict]:
    """Every change to another kind of reason. A loop in control ends with the first; a shadow session goes on."""
    out, last = [], ""
    for t, r in zip(tab.t, tab.reason):
        kind = labels.trip_kind(r) if r else ""
        if kind and kind != last:
            out.append({"t": float(t), "kind": "takeover" if kind == "takeover" else "trip", "reason": r})
        last = kind
    return out


def _moving(info: dict, tab: pd.DataFrame) -> tuple[float, float] | None:
    task = (info.get("scenario") or {}).get("task") or {}
    if task.get("type") == "trajectory":
        tr = Trajectory.from_config(task["trajectory"])
        return tr.start_s, tr.end_s
    if task.get("type") == "steps" or not len(tab):
        return None
    on = np.flatnonzero(np.linalg.norm(tab[["sp_vx", "sp_vy", "sp_vz"]].fillna(0.0).to_numpy(), axis=1) > 1e-9)
    if not len(on):
        return None
    t = tab.t.to_numpy()                                  # from the last step at rest to the first one after
    return float(t[max(on[0] - 1, 0)]), float(t[min(on[-1] + 1, len(t) - 1)])


def law_limits(law: str, args: dict | None) -> dict | None:
    """The limits the law states (attribute `limits`), for runs whose manifest does not have them yet. None: unknown."""
    try:
        from client.laws import make_law
        return make_law({"law": law, "args": args or {}}, 0.5, {"value_kg": 1.0, "source": "not flown"})[1]["limits"]
    except Exception:                                     # noqa: BLE001 - a law that is not on this computer
        return None


def _limits(info: dict) -> dict:
    """The law's own limits or the supervisor's, the smaller ones. A law that states none may keep to some that
    nobody here knows: then NaN, for a share of 0 % would be a claim."""
    s = (info.get("scenario") or {}).get("safety") or {}
    tilt, lo, hi = [s.get("max_tilt_deg")], [s.get("thrust_min")], [s.get("thrust_max")]
    if info.get("law"):
        own = info.get("law_limits") or law_limits(info["law"], info.get("law_args"))
        if own is None:
            return dict.fromkeys(("tilt_deg", "thr_min", "thr_max"), math.nan)
        tilt.append(own.get("tilt_deg"))
        if own.get("thrust"):
            lo.append(own["thrust"][0]), hi.append(own["thrust"][1])
    pick = lambda f, v: f([float(x) for x in v if x is not None], default=math.nan)   # noqa: E731
    return {"tilt_deg": pick(min, tilt), "thr_min": pick(max, lo), "thr_max": pick(min, hi)}


def from_table(table, info: dict | None = None, events: list[dict] | None = None, extra: dict | None = None) -> Episode:
    """table: DataFrame or dict of columns (COLUMNS; what is missing is NaN). info: INFO, all optional. The
    status is worked out from the last reason and the planned duration unless it is given."""
    tab = _table(table)
    info = {**dict.fromkeys(INFO), "source": "model", **(info or {})}
    sc = info.get("scenario") or {}
    if info["duration_s"] is None:
        info["duration_s"] = (sc.get("task") or {}).get("duration_s")
    if info["move"] is None:
        info["move"] = _moving(info, tab)
    info["limits"] = {**_limits(info), **(info["limits"] or {})}
    events = _events(tab) if events is None else events
    if info["status"] is None:
        sent = tab.sent.fillna(1.0)
        dt = float(np.median(np.diff(tab.t))) if len(tab) > 1 else 0.0
        short = info["duration_s"] is not None and (not len(tab) or tab.t.iloc[-1] < info["duration_s"] - 1.5 * dt)
        if info["source"] in ("vehicle", "practice") and not sent.any():
            info["status"] = "shadow"
        elif events and tab.reason.iloc[-1]:
            info["status"], info["reason"] = events[-1]["kind"], events[-1]["reason"]
        else:
            info["status"] = "trip" if short else "completed"
    info["reason"] = info["reason"] or ""
    return Episode(tab, info, events, extra or {})


# ---------------------------------------------------------------- loading

def _json(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}


def _csv(p: Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(p, float_precision="round_trip", low_memory=False)
    except (FileNotFoundError, pd.errors.EmptyDataError):
        return None


def _link_log(p: Path, flown_s: float) -> dict:
    """One-way delay and loss of every frame of the emulated link during the loop."""
    df, out = _csv(p), {}
    if df is None or not len(df):
        return out
    df = df[(df.t >= 0) & (df.t <= flown_s) & (df.msg_id != 23)]          # 23: PARAM_SET, not part of the link
    for d, g in df.groupby("dir"):
        out.update(_quant(g.delay_ms.to_numpy(float), f"link_{d}"))
        out[f"link_{d}_loss_frac"] = float(g.delay_ms.isna().mean())
    return out


def _telemetry(tel: dict | None) -> dict:
    """client/telemetry.FcTelemetry.stats()"""
    tel = tel or {}
    ck = tel.get("clock") or {}
    out = {f"rtt_{q}_ms": ck.get(f"rtt_{q}_ms") for q in ("p50", "p95", "max")}
    out["tel_loss_frac"] = tel.get("loss_frac")
    return {k: float(v) for k, v in out.items() if v is not None}


def load_sitl(rd: str | Path) -> Episode:
    """A run folder of runner/run.py. One without a manifest (the run crashed) gives an episode with status error."""
    import yaml
    rd = Path(rd)
    man = _json(rd / "manifest.json")
    sc = man.get("scenario") or (yaml.safe_load((rd / "scenario.yaml").read_text(encoding="utf-8"))
                                 if (rd / "scenario.yaml").exists() else {})
    met = _json(rd / "metrics.json")
    loop, hand, ss = man.get("loop") or {}, man.get("handover") or {}, man.get("state_source") or {}
    reason = str(man.get("reason") or loop.get("trip") or "")
    kind = labels.trip_kind(loop.get("trip")) if loop.get("trip") else ""
    if not man:
        status, reason = "error", "no manifest: the run did not finish"
    elif man.get("outcome") == "ok":
        status = "completed"
    elif loop.get("trip") and man.get("outcome") == "trip":
        status = "takeover" if kind == "takeover" else "trip"
    else:
        status = "refused" if reason.startswith("handover refused") else "error"
    ctl, veh = sc.get("controller") or {}, sc.get("vehicle") or {}
    info = {"source": "sitl", "run_id": man.get("run_id", rd.name), "batch": man.get("batch", rd.parent.name), "path": str(rd),
            "task": sc.get("name"), "law": ctl.get("law"), "law_args": ctl.get("args") or {},
            "mass_kg": veh.get("mass_kg"), "derate": veh.get("derate"), "seed": man.get("seed", (sc.get("run") or {}).get("seed")),
            "hover_thrust": hand.get("hover_thrust"), "status": status, "reason": reason, "landed": bool(man.get("landed")),
            "scenario": sc, "inputs": (man.get("law") or {}).get("inputs"), "law_limits": (man.get("law") or {}).get("limits"),
            "mocap_rate_hz": sc["state_source"]["mocap"]["rate_hz"] if ss.get("type") == "mocap" else None}
    events = []
    if loop.get("trip"):
        events.append({"t": float(loop["trip_t"]), "kind": "takeover" if kind == "takeover" else "trip", "reason": loop["trip"]})
    mode = (man.get("takeover") or {}).get("mode")
    if mode and kind != "takeover":                       # the pilot acted after the stop, while the FC was braking
        after = _csv(rd / "after.csv.gz")
        t = after.t[after["mode"] == mode] if after is not None and "mode" in after else []
        events.append({"t": float(t.iloc[0]) if len(t) else math.nan, "kind": "takeover", "reason": f"FC left GUIDED ({mode})"})
    extra = {k: v for k, v in (met.get("metrics") or {}).items() if k.startswith("lat_") and labels.is_num(v)}
    extra.update(_telemetry((man.get("ground_loop") or {}).get("telemetry")))
    flown = loop.get("trip_t") if loop.get("trip") else (sc.get("task") or {}).get("duration_s")
    if flown is not None:
        extra.update(_link_log(rd / "link.csv", float(flown)))
    return from_table(_csv(rd / "rows.csv.gz"), info, events, extra)


def _session_ticks(p: Path) -> pd.DataFrame | None:
    try:
        return _csv(p)
    except (OSError, EOFError, zlib.error):               # cut off by a crash: what can still be read
        from ground.session import gunzip
        return pd.read_csv(io.StringIO(gunzip(p)[0]), float_precision="round_trip", low_memory=False)


def _session_events(p: Path) -> list[list]:
    out = []
    for line in p.read_text(encoding="utf-8").splitlines() if p.exists() else ():
        try:
            out.append(json.loads(line))
        except ValueError:                                # the last line of a session that was cut off
            break
    return out


def load_session(sd: str | Path, n: int = -1) -> Episode:
    """A folder of the ground program (ground/session.py). A session can fly the task several times; the episode
    is one pass, n counts them (default: the last): the steps of phase run, t = 0 at its start as in SITL. A
    session in which the task never ran: the steps of phase hold. info["passes"] says how many there are.
    A program that only computes and sends nothing gives status shadow: the errors are those of whoever flew."""
    sd = Path(sd)
    s, events = _json(sd / "session.json"), _session_events(sd / "events.jsonl")
    cfg = s.get("config") or {}
    name, laws = (cfg.get("task") or {}).get("name"), cfg.get("laws") or {}
    df, law, hand, passes = _session_ticks(sd / "ticks.csv.gz"), laws.get("active"), {}, []
    if df is not None and len(df):
        for phase in ("run", "hold"):
            on = (df.phase == phase).to_numpy()
            passes = [g for _, g in df[on].groupby(np.cumsum(~on)[on])]
            if passes:
                break
        df = passes[n].reset_index(drop=True) if passes else df.iloc[:0]
    if df is not None and len(df):
        law = df.law.iloc[-1]
        hand = next((json.loads(text) for ms, kind, text in reversed(events) if kind == "handover" and ms <= df.ground_ms.iloc[0]), {})
        df["t"] -= df.t.iloc[0]
    entry, sf = (laws.get("list") or {}).get(law) or {}, cfg.get("safety") or {}
    practice = s.get("simulated") is not None or (s.get("tx") or {}).get("simulated")        # python -m ground sim
    info = {"source": "practice" if practice else "vehicle", "run_id": sd.name, "batch": sd.parent.name,
            "path": str(sd), "task": f"indoor_{name}" if f"indoor_{name}" in labels.TASKS else name, "law": entry.get("law", law),
            "law_args": entry.get("args") or {}, "mass_kg": (cfg.get("vehicle") or {}).get("mass_kg"),
            "hover_thrust": hand.get("hover_thrust"), "mocap_rate_hz": (cfg.get("mocap") or {}).get("rate_hz"),
            "duration_s": ((cfg.get("tasks") or {}).get(name) or {}).get("duration_s"), "passes": len(passes),
            "laws": laws.get("list"), "scenario": {"name": name, "safety": sf}}
    return from_table(df, info, None, _telemetry((s.get("summary") or {}).get("fc")))


def load_table(p: str | Path) -> Episode:
    p = Path(p)
    if p.suffix == ".npz":
        with np.load(p, allow_pickle=False) as z:
            info = json.loads(str(z["info"])) if "info" in z else {}
            cols = {k: z[k] for k in z.files if k != "info"}
        return from_table(cols, {"run_id": p.stem, "path": str(p), "batch": p.parent.name, **info})
    stem = p.name.removesuffix(".gz").removesuffix(".csv")
    return from_table(_csv(p), {"run_id": stem, "path": str(p), "batch": p.parent.name, **_json(p.with_name(stem + ".json"))})


def save_table(p: str | Path, table, info: dict) -> None:
    """Write what load_table reads (<name>.npz). table: dict of columns or DataFrame; info: INFO."""
    np.savez_compressed(p, info=json.dumps(info, default=str), **{k: np.asarray(table[k]) for k in table})


def kind_of(path: str | Path) -> str | None:
    """"sitl" | "session" | "table": what load() would read here, None if nothing."""
    p = Path(path)
    if p.is_dir():
        return "session" if (p / "session.json").exists() else "sitl" if (p / "scenario.yaml").exists() or (p / "manifest.json").exists() else None
    return "table" if p.is_file() and p.name.endswith((".npz", ".csv", ".csv.gz")) else None


def load(path: str | Path) -> Episode:
    kind = kind_of(path)
    if kind is None:
        raise FileNotFoundError(f"{path}: neither a run folder, a ground session nor a table")
    return {"sitl": load_sitl, "session": load_session, "table": load_table}[kind](path)


# ---------------------------------------------------------------- formulas

def _quant(v, key: str) -> dict:
    v = np.asarray(v, float)
    v = v[np.isfinite(v)]
    if not len(v):
        return {}
    return {f"{key}_p50_ms": float(np.median(v)), f"{key}_p95_ms": float(np.quantile(v, 0.95)), f"{key}_max_ms": float(v.max())}


def integrate(t, v, gap_s: float = GAP_S) -> tuple[float, float]:
    """(int v dt, covered time): trapezoids between neighbouring samples no further apart than gap_s. Samples
    with a NaN are left out first, so a missing one is bridged only if its neighbours are close enough."""
    t, v = np.asarray(t, float), np.asarray(v, float)
    ok = np.isfinite(v) & np.isfinite(t)
    t, v = t[ok], v[ok]
    if len(t) < 2:
        return 0.0, 0.0
    dt = np.diff(t)
    use = (dt > 0) & (dt <= gap_s + 1e-9)
    return float((dt * (v[1:] + v[:-1]) / 2)[use].sum()), float(dt[use].sum())


def rms(t, v, gap_s: float = GAP_S) -> float:
    """Root mean square over time of samples that need not be evenly spaced, weights w_k of the module text."""
    t, v = np.asarray(t, float), np.asarray(v, float)
    ok = np.isfinite(v) & np.isfinite(t)
    t, v = t[ok], v[ok]
    if len(t) < 2:
        return float(abs(v[0])) if len(t) else math.nan
    dt = np.diff(t)
    half = np.where((dt > 0) & (dt <= gap_s + 1e-9), dt / 2, math.nan)
    left, right = np.r_[math.nan, half], np.r_[half, math.nan]
    w = np.where(np.isnan(left), right, left) + np.where(np.isnan(right), left, right)
    w = np.where(np.isnan(w), 0.0, w)                     # a sample with a gap on both sides
    return math.sqrt(float((w * v ** 2).sum() / w.sum())) if w.sum() > 0 else math.sqrt(float((v ** 2).mean()))


def position(ep: Episode, basis: str | None = None) -> tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    """(t, position (n, 3), reference (n, 3), basis): the samples the errors are taken from, see the module text."""
    tab = ep.table
    if basis is None:
        has = lambda c: len(tab) > 0 and tab[c].notna().any()                # noqa: E731
        basis = "truth" if has("t_n") else "mocap" if has("mc_x") and has("mc_age_ms") else "state"
    t, sp = tab.t.to_numpy(), tab[["sp_x", "sp_y", "sp_z"]].to_numpy()
    p = tab[{"truth": ["t_n", "t_e", "t_d"], "mocap": ["mc_x", "mc_y", "mc_z"], "state": ["x", "y", "z"]}[basis]].to_numpy()
    if basis == "mocap":
        tc = t - tab.mc_age_ms.to_numpy() / 1e3
        new = np.isfinite(tc) & np.isfinite(p).all(axis=1)
        tc, p = tc[new], p[new]
        keep = np.r_[True, np.diff(np.maximum.accumulate(tc)) > 1e-4] if len(tc) else np.zeros(0, bool)   # each sample once
        keep &= tc >= (t[0] if len(t) else 0.0)
        tc, p = tc[keep], p[keep]
        sp = np.column_stack([np.interp(tc, t, sp[:, i]) for i in range(3)]) if len(tc) else np.zeros((0, 3))
        t = tc
    return t, p, sp, basis


def commands(ep: Episode, law: str | None = None) -> pd.DataFrame:
    """t, roll, pitch, thrust of the steps that count. law: a shadow law's instead of the one in control."""
    tab = ep.table
    pre = "cmd_" if law is None else f"shadow_{law}_"
    out = pd.DataFrame({"t": tab.t, **{k: pd.to_numeric(tab[pre + k], errors="coerce") for k in ("roll", "pitch", "thrust")}})
    sent = tab.sent.to_numpy()
    if law is None and np.nansum(sent) > 0:
        out = out[sent == 1.0]
    return out


def tilt_deg(roll, pitch) -> np.ndarray:
    return np.degrees(np.arccos(np.clip(np.cos(np.asarray(roll, float)) * np.cos(np.asarray(pitch, float)), -1, 1)))


def _error_metrics(t, e, t0: float, t1: float) -> dict:
    w = (t >= t0) & (t <= t1)
    t, e = t[w], e[w]
    d3, dh, dv = np.linalg.norm(e, axis=1), np.hypot(e[:, 0], e[:, 1]), np.abs(e[:, 2])
    out = {"cov": integrate(t, d3)[1] / (t1 - t0) if t1 > t0 else math.nan}
    for k, v in (("", d3), ("_h", dh), ("_v", dv), ("_x", e[:, 0]), ("_y", e[:, 1])):
        out[f"rmse{k}_m"] = rms(t, v)
    for k, v in (("", d3), ("_h", dh), ("_v", dv)):
        out[f"max{k}_m"] = float(np.nanmax(v)) if np.isfinite(v).any() else math.nan
    s, T = integrate(t, d3)
    out["iae_m_s"] = s if T > 0 else math.nan
    return out


def _control_metrics(c: pd.DataFrame, hover: float, lim: dict, t0: float, t1: float) -> dict:
    c = c[(c.t >= t0) & (c.t <= t1)]
    t, out = c.t.to_numpy(), {}
    thr, tilt = c.thrust.to_numpy(), tilt_deg(c.roll, c.pitch)
    ok = np.isfinite(thr) & np.isfinite(tilt)
    if not ok.any():
        return dict.fromkeys(("thr_dev", "tilt_rms_deg", "tv_roll_dps", "tv_pitch_dps", "tv_thr_ps", "sat_tilt_frac", "sat_thr_frac"), math.nan)
    out["thr_dev"] = float(np.abs(thr[ok] - hover).mean())
    out["tilt_rms_deg"] = float(np.sqrt((tilt[ok] ** 2).mean()))
    dt = np.diff(t)
    for k, v in (("tv_roll_dps", np.degrees(c.roll.to_numpy())), ("tv_pitch_dps", np.degrees(c.pitch.to_numpy())), ("tv_thr_ps", thr)):
        dv = np.abs(np.diff(v))
        use = np.isfinite(dv) & (dt > 0) & (dt <= GAP_S + 1e-9)
        out[k] = float(dv[use].sum() / dt[use].sum()) if use.any() else math.nan
    out["sat_tilt_frac"] = float((tilt[ok] >= lim["tilt_deg"] * 0.999).mean()) if math.isfinite(lim["tilt_deg"]) else math.nan
    out["sat_thr_frac"] = (float(((thr[ok] >= lim["thr_max"] * 0.999) | (thr[ok] <= lim["thr_min"] * 1.001)).mean())
                           if math.isfinite(lim["thr_min"]) and math.isfinite(lim["thr_max"]) else math.nan)
    return out


def _span(ep: Episode, w: str) -> tuple[float, float] | None:
    """The window in loop time, cut where the loop ended. None: no such window, or not reached."""
    t = ep.table.t
    if not len(t):
        return None
    lo, hi = float(t.iloc[0]), float(t.iloc[-1])
    if w == "move":
        if ep.info["move"] is None:
            return None
        lo, hi = max(lo, ep.info["move"][0]), min(hi, ep.info["move"][1])
    return (lo, hi) if hi > lo else None


def hover_thrust(ep: Episode) -> float:
    h = ep.info.get("hover_thrust")
    return float(h) if labels.is_num(h) else float(np.nanmedian(commands(ep).thrust)) if ep.table.cmd_thrust.notna().any() else math.nan


def evaluate(ep: Episode, basis: str | None = None) -> dict:
    """All metrics of one episode (module text), and "basis". Nothing to compute from: the key is NaN or missing."""
    tab, info, m = ep.table, ep.info, {}
    t, p, sp, m["basis"] = position(ep, basis)
    for w in WINDOWS:
        span = _span(ep, w)
        if span is None:
            continue
        m.update({f"{w}_{k}": v for k, v in _error_metrics(t, p - sp, *span).items()})
        m.update({f"{w}_{k}": v for k, v in _control_metrics(commands(ep), hover_thrust(ep), info["limits"], *span).items()})
    m["n_trips"] = sum(e["kind"] == "trip" for e in ep.events)
    m["n_takeovers"] = sum(e["kind"] == "takeover" for e in ep.events)
    planned = info["duration_s"]
    if not len(tab):
        return {**m, "planned_s": planned, "flown_s": 0.0, "flown_frac": 0.0, **ep.extra}
    step = np.diff(tab.t)
    dt = float(np.median(step)) if len(step) else 0.0
    end = float(tab.t.iloc[-1])
    m["flown_s"] = (planned if info["status"] == "completed" and planned is not None else
                    ep.events[0]["t"] if ep.events and info["status"] in ("trip", "takeover") else end + dt)
    m["planned_s"] = planned if planned is not None else m["flown_s"]
    m["flown_frac"] = min(1.0, m["flown_s"] / m["planned_s"]) if m["planned_s"] else math.nan
    if len(step):
        m["step_p50_ms"], m["step_max_ms"] = dt * 1e3, float(step.max() * 1e3)
    if tab.clamped.notna().any():
        m["clamped_frac"] = float(tab.clamped.mean())
    m.update(_quant(tab.att_age_ms, "att_age"))
    m.update(_quant(tab.echo_ms, "cmd_echo"))
    m.update(_quant(tab.mc_age_ms, "mocap_age"))
    if tab.mc_new.notna().any() and len(tab) > 1:
        m["mocap_none_frac"] = float((tab.mc_new.iloc[1:] == 0).mean())
        if labels.is_num(info.get("mocap_rate_hz")):
            due = info["mocap_rate_hz"] * (end - float(tab.t.iloc[0]))
            m["mocap_loss_frac"] = max(0.0, 1.0 - float(tab.mc_new.iloc[1:].sum()) / due)
    if tab.mc_rejected.notna().any():
        m["mocap_rejected"] = float(tab.mc_rejected.max())
    return {**m, **ep.extra}


def shadow_metrics(ep: Episode) -> dict[str, dict]:
    """Per law computed alongside: the control-input metrics of its own commands (run_*), and how far they are
    from the commands of the law in front: d_roll_deg, d_pitch_deg, d_thr (root mean square over the steps)."""
    out, span = {}, _span(ep, "run")
    for law in ep.shadow_laws if span else []:
        c, c0 = commands(ep, law), commands(ep)
        entry = (ep.info["laws"] or {}).get(law) or {}
        lim = _limits({"law": entry.get("law", law), "law_args": entry.get("args"), "scenario": ep.info["scenario"]})
        j = c.join(c0.drop(columns="t"), rsuffix="_0", how="inner")
        diff = lambda a, b, k=1.0: float(np.sqrt(np.nanmean(((a - b) * k) ** 2))) if (a - b).notna().any() else math.nan   # noqa: E731
        out[law] = {**{f"run_{k}": v for k, v in _control_metrics(c, hover_thrust(ep), lim, *span).items()},
                    "d_roll_deg": diff(j.roll, j.roll_0, 180 / math.pi), "d_pitch_deg": diff(j.pitch, j.pitch_0, 180 / math.pi),
                    "d_thr": diff(j.thrust, j.thrust_0)}
    return out
