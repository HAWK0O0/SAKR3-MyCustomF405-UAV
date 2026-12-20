"""Replay export: finished run directories -> data files for the replay viewer (analysis/replay_viewer.html).

The viewer is one HTML page with its files next to it (no internet, no server: open it by double-click).
It shows a run in a rendered 3D scene (WebGL through three.js, copied next to the page: checker floor of
1 m squares, a model of the vehicle at its true attitude with its shadow, true path, reference, EKF
estimate, wind, pushes), with a timeline and time-series plots, and can overlay a second run. Everything it shows comes from the files
the metrics were computed from: rows.csv.gz (outer loop, truth attached), the .BIN (whole-flight truth
and modes), after.csv.gz, gusts.csv.gz, manifest.json, metrics.json.

Frame: positions relative to the handover point, east / north / up [m]; time relative to the start of
the outer loop [s] (takeoff is at negative times). With motion capture as the state source
(manifest state_source) "north" / "east" are the mocap frame's axes, the frame the law flew in; the
EKF is drawn in it by the rigid move that puts the EKF's handover point on the mocap one, rotated by
the heading offset delta0 measured there (so its error starts at zero at handover). Such a run also
carries "abs", the handover point in the mocap frame (y, x, height): the viewer then shows mocap
coordinates and heights above the floor. With a rectangular fence it carries "site" (net, area for the
vehicle's centre, height limits) and "stop", where a BRAKE would have stopped from each moment
(client/supervisor.py, from the state the law used); with a ground-clock loop the ages of the data.

Next to the viewer it writes the batch overview (analysis/overview.html -> <out>/overview.html): every
task x theta point at a glance, why runs did not pass, and a link from each run to its replay.

Usage (WSL, venv active):
    python sim/analysis/replay.py results/suite_core             # a batch -> results/suite_core/replay/
    python sim/analysis/replay.py --run ~/uavsim_runs/adhoc/<id>  # single runs -> results/replay/
then open <out>/overview.html (or index.html for the runs) in a browser.
"""
from __future__ import annotations

import argparse
import json
import math
import shutil
import sys
import time
from multiprocessing import Pool
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
if str(SIM) not in sys.path:
    sys.path.insert(0, str(SIM))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from pymavlink import mavutil  # noqa: E402

from analysis.family import rated_thrust, thrust_to_weight  # noqa: E402
from analysis import labels  # noqa: E402
from analysis.binlog import read_messages  # noqa: E402
from analysis.diagnose import DIAG_FILE  # noqa: E402
from analysis.truth import truth_frame, truth_frame_mocap  # noqa: E402
from client.supervisor import SafetyLimits, Supervisor  # noqa: E402
from sitl_runner import DEFAULT_HOME  # noqa: E402

VIEWER = SIM / "analysis/replay_viewer.html"
OVERVIEW = SIM / "analysis/overview.html"
THREE_JS = SIM / "analysis/three.min.js"              # three.js r159 (MIT), the viewer's only dependency
RESULTS = SIM / "results"
TRUTH_HZ = 25.0
STOP_HZ = 10.0                                        # predicted stop points: 0.3 ms each
KEY_METRICS = ["iae_m_s", "hold_rms_h_m", "hold_rms_v_m", "traj_rms_m", "traj_max_m", "ev0_max_dev_m",
               "ev0_recover_s", "ev1_max_dev_m", "ev2_max_dev_m", "seg1_overshoot_pct", "seg3_overshoot_pct",
               "max_tilt_deg", "thrust_p99", "est_err_h_rms_m", "est_err_v_rms_m", "est_drift_h_m",
               "lat_p95_ms", "cmd_rate_hz"]
MODE_NAMES = dict(mavutil.mode_mapping_acm)          # ArduCopter mode number -> name


def _r(a, nd=4):
    """Array -> list of rounded floats (None for NaN), compact JSON."""
    a = np.asarray(a, float)
    return [None if not math.isfinite(v) else round(float(v), nd) for v in a]


def _num(v):
    return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else v


def site_info(sc: dict) -> dict | None:
    """The indoor site of a scenario for the viewer, in the mocap frame [m]; None without a rectangular fence."""
    lim = SafetyLimits(**(sc.get("safety") or {}))
    if lim.fence_type != "rect":
        return None
    return {"net": list(lim.fence_rect_m), "inner": list(lim.inner_rect()), "alt": [lim.alt_min_m, lim.alt_max_m]}


def stop_series(r: pd.DataFrame, safety: dict, centre, rel) -> dict | None:
    """Where a BRAKE commanded at each moment would stop, and how far that is inside the limits: the smallest
    of the distances of the vehicle and of the stop point to the fence and to the height limits (< 0: stopped)."""
    ok = np.flatnonzero(np.isfinite(r[["x", "y", "z", "vx", "vy", "vz"]]).all(axis=1))
    if not len(ok):
        return None
    sup, lim = Supervisor(SafetyLimits(**safety), centre), SafetyLimits(**safety)
    ok = ok[np.r_[True, np.diff(np.floor(r.t.to_numpy()[ok] * STOP_HZ)) > 0] | (ok == ok[-1])]
    out = []
    for q in r.iloc[ok].itertuples():
        acc = (q.ax, q.ay, q.az) if hasattr(q, "ax") and math.isfinite(q.ax) else None        # as the check had it
        sx, sy, sa = sup.stop_point((q.x, q.y, q.z), (q.vx, q.vy, q.vz), acc)
        room = min(sup.fence_distance(q.x, q.y), sup.fence_distance(sx, sy), *(d for a in (-q.z, sa) for d in (a - lim.alt_min_m, lim.alt_max_m - a)))
        out.append((q.t, sx, sy, -sa, room))
    t, n, e, d, room = np.array(out).T
    x, y, z = rel(n, e, d)
    return {"t": _r(t, 3), "x": _r(x, 3), "y": _r(y, 3), "z": _r(z, 3), "room": _r(room, 3)}


def export_run(rd: str | Path, group: str | None = None, headline: str | None = None) -> dict:
    """One run -> the viewer's data. headline: the metric pattern the overview shows for the run's task
    (batch file: group `headline`); default the task's first pass bound, else the IAE."""
    rd = Path(rd)
    man = json.loads((rd / "manifest.json").read_text())
    met = json.loads((rd / "metrics.json").read_text())
    summ, metrics = met["summary"], met["metrics"]
    df = rd / DIAG_FILE                  # what was at its limit (analysis/diagnose.py; written by batch.py)
    diag = json.loads(df.read_text())["columns"] if df.exists() else {}
    metrics = {**metrics, **{k: v for k, v in diag.items() if k != "cause_motor" and not isinstance(v, str)}}
    sc, loop, hand = man["scenario"], man.get("loop") or {}, man["handover"]
    t0_ms = loop.get("t0_ms")
    o = np.asarray(hand["origin_ned"] or (0.0, 0.0, 0.0), float)   # handover point, NED of the loop's frame

    def enu(n, e, d):                    # NED of the loop's frame -> relative to handover, east / north / up
        return np.asarray(e) - o[1], np.asarray(n) - o[0], -(np.asarray(d) - o[2])

    ss = man.get("state_source") or {}
    frame = ss.get("frame") if ss.get("type") == "mocap" else None
    if frame and hand.get("origin_ekf_ned") is not None:
        oe = np.asarray(hand["origin_ekf_ned"], float)
        dl = math.radians(((ss.get("heading") or {}).get("delta0_deg")) or 0.0)
        c, s_ = math.cos(dl), math.sin(dl)

        def enu_ekf(n, e, d):            # EKF frame -> the mocap frame by the rigid move at handover
            # (origin_ekf_ned: the EKF at the handover step itself, the step of origin_ned)
            n, e = np.asarray(n) - oe[0], np.asarray(e) - oe[1]
            return c * e - s_ * n, c * n + s_ * e, -(np.asarray(d) - oe[2])   # east, north, up
    else:
        enu_ekf = enu

    out = {"id": man["run_id"], "batch": man.get("batch"), "group": group,
           "meta": {"name": sc.get("name"), "description": (sc.get("description") or "").strip(),
                    "task_type": sc["task"].get("type", "steps"), "mass_kg": sc["vehicle"]["mass_kg"],
                    "derate": sc["vehicle"]["derate"], "sensors": sc["environment"]["sensors"],
                    "wind": sc["environment"]["wind"], "gusts": sc["environment"].get("gusts"),
                    "law": sc["controller"]["law"], "law_args": sc["controller"].get("args"),
                    # the scene is drawn in the mocap frame: the viewer turns wind and pushes (true NED) by it
                    "view_yaw_deg": float(frame.get("yaw_deg") or 0.0) if frame else 0.0,
                    "seed": man.get("seed"), "speedup": man.get("speedup"),
                    "hover_thrust": hand.get("hover_thrust"), "alt_m": sc["task"]["alt_m"],
                    "duration_s": sc["task"]["duration_s"], "band_m": sc["metrics"]["band_m"],
                    "outcome": summ.get("outcome"), "reason": summ.get("reason"),
                    "completed": summ.get("completed", summ.get("outcome") == "ok"),   # older runs: from outcome
                    "pass": summ.get("pass"), "landed": summ.get("landed"),
                    "pass_fails": summ.get("pass_fails"), "pass_bounds": sc.get("pass") or {},
                    "trip": loop.get("trip"), "trip_t": loop.get("trip_t"),
                    "takeover": (man.get("takeover") or {}).get("mode"), "wall_s": man.get("wall_s")},
           "metrics": {k: _num(v) for k, v in metrics.items() if not isinstance(v, (list, dict))},
           "key_metrics": [k for k in KEY_METRICS if k in metrics]}
    site = site_info(sc) if frame else None
    if frame:
        out["abs"] = [round(float(v), 4) for v in (o[1], o[0], -o[2])]
        sf = SafetyLimits(**sc["safety"])
        out["limits_ms"] = {k: 1e3 * v for k, v in (("age", sf.att_timeout_s or sf.state_timeout_s), ("mage", sf.mocap_timeout_s),
                                                    ("echo", sf.echo_timeout_s)) if v}
    if site:
        out["site"] = site

    # outer loop at 50 Hz: truth (attached), reference, EKF, command
    rows_f = rd / "rows.csv.gz"
    if rows_f.exists():
        r = pd.read_csv(rows_f)
        x, y, z = enu(r.t_n, r.t_e, r.t_d) if "t_n" in r else (None, None, None)
        sx, sy, sz = enu(r.sp_x, r.sp_y, r.sp_z)
        ex, ey, ez = enu_ekf(r.ekf_x, r.ekf_y, r.ekf_z) if "ekf_x" in r else enu(r.x, r.y, r.z)
        out["loop"] = {"t": _r(r.t, 3), "x": _r(x) if x is not None else None, "y": _r(y) if y is not None else None,
                       "z": _r(z) if z is not None else None, "sx": _r(sx), "sy": _r(sy), "sz": _r(sz),
                       "ex": _r(ex), "ey": _r(ey), "ez": _r(ez),
                       "roll": _r(np.degrees(r.t_roll if "t_roll" in r else r.roll), 2),
                       "pitch": _r(np.degrees(r.t_pitch if "t_pitch" in r else r.pitch), 2),
                       "yaw": _r(np.degrees(r.yaw), 2),
                       "croll": _r(np.degrees(r.cmd_roll), 2), "cpitch": _r(np.degrees(r.cmd_pitch), 2),
                       "thrust": _r(r.cmd_thrust, 4), "clamped": [int(v) for v in r.clamped.astype(bool)]}
        for k, col in (("age", "att_age_ms"), ("mage", "mc_age_ms"), ("echo", "echo_ms")):
            if col in r and r[col].max() > 0:                  # 0 all the time: a loop paced by the FC's clock
                out["loop"][k] = _r(r[col], 1)
        if site:
            out["stop"] = stop_series(r, sc["safety"], o[:2], enu)

    # whole flight (takeoff, loop, landing): truth from the .BIN, modes
    bins = sorted((rd / "logs").glob("*.BIN"))
    if bins and t0_ms is not None:
        msgs = read_messages(bins[-1], ["SIM", "SIM2", "ORGN", "MODE"])
        home = (man.get("sitl") or {}).get("home", DEFAULT_HOME)   # manifests before 2026-11-26 lack "sitl"
        truth = (truth_frame_mocap(msgs, frame) if frame else
                 truth_frame(msgs, home, vertical_ref="rest" if hand.get("ekf_origin_set") else "origin"))
        t = truth.TimeUS.values / 1e6 - t0_ms / 1e3
        keep = np.r_[0, np.where(np.diff(np.floor(t * TRUTH_HZ)) > 0)[0] + 1]
        tr = truth.iloc[keep]
        fx, fy, fz = enu(tr.n, tr.e, tr.d)
        out["flight"] = {"t": _r(t[keep], 3), "x": _r(fx), "y": _r(fy), "z": _r(fz),
                         "roll": _r(np.degrees(tr.roll), 2), "pitch": _r(np.degrees(tr.pitch), 2),
                         "yaw": _r(np.degrees(tr.yaw), 2)}
        d_rest = float(truth.d.iloc[0])                     # landed position = the floor under the vehicle
        out["ground_z"] = round(-(d_rest - o[2]), 3)
        mo, modes = msgs["MODE"], []
        for tm, n in zip(mo.TimeUS, mo.Mode):           # the log repeats the mode at its start: keep changes
            name = MODE_NAMES.get(int(n), str(int(n)))
            if not modes or modes[-1]["mode"] != name:
                modes.append({"t": round(float(tm) / 1e6 - t0_ms / 1e3, 3), "mode": name})
        out["modes"] = modes
    else:
        out["ground_z"] = round(-float(sc["task"]["alt_m"]), 3)

    # landing / BRAKE hold after the loop: EKF only
    af = rd / "after.csv.gz"
    try:
        a = pd.read_csv(af)
        if len(a):
            ax_, ay_, az_ = enu_ekf(a.x, a.y, a.z)
            out["after"] = {"t": _r(a.t, 3), "ex": _r(ax_), "ey": _r(ay_), "ez": _r(az_)}
    except (FileNotFoundError, pd.errors.EmptyDataError):
        pass

    # events: steps / trajectory phases, disturbances, pilot modes, the trip. Labels are display text in
    # both languages (analysis/labels.py); "raw" keeps what was actually set.
    ev = []
    task = sc["task"]
    if task.get("type") == "trajectory":
        tj = task["trajectory"]
        T = tj["cycles"] * tj["period_s"] + tj["ramp_s"]
        ev += [{"t": tj["start_s"], "kind": "phase", "label": labels.phase_text(tj["shape"], True)},
               {"t": tj["start_s"] + T, "kind": "phase", "label": labels.phase_text(tj["shape"], False)}]
    else:
        st = task["steps"]
        for i in range(1, len(st)):
            ev.append({"t": st[i][0], "kind": "step", "label": labels.step_text(st[i - 1][1:], st[i][1:])})
    for e in man.get("events_applied") or []:
        raw = json.dumps({k: v for k, v in e.items() if k not in ("t_s", "t_applied")}, separators=(",", ":"))
        if "push" in e:
            p = e["push"]
            ev.append({"t": e["t_applied"], "kind": "push", "label": labels.event_text(e), "raw": raw,
                       "vec": [p.get("e", 0), p.get("n", 0), -p.get("d", 0)], "ms": p["ms"]})
        else:
            ev.append({"t": e["t_applied"], "kind": "theta" if "derate" in e else "param",
                       "label": labels.event_text(e), "raw": raw})
    for p in man.get("pilot_modes_applied") or []:
        ev.append({"t": p.get("t_applied", p["t_s"]), "kind": "pilot", "label": labels.pilot_text(p["mode"])})
    if loop.get("trip"):
        ev.append({"t": loop["trip_t"], "kind": "trip", "raw": loop["trip"], "short": labels.TRIP_KINDS[labels.trip_kind(loop["trip"])],
                   "label": labels.fill(labels.L("外环停止：{w}", "outer loop stopped: {w}"), w=labels.trip_text(loop["trip"]))})
        ct = labels.cause_text(diag)
        if ct is not None:
            ev[-1]["label"] = labels.fill(labels.L("{w}；原因：{c}", "{w}; cause: {c}"), w=ev[-1]["label"], c=ct)
    out["events"] = sorted(ev, key=lambda e: e["t"])
    out["text"] = labels.run_text(sc, summ, metrics, loop, hand.get("hover_thrust"), out["events"], diag)
    hp = headline or next(iter(sc.get("pass") or {}), "iae_m_s")
    out["group_info"] = {"name": sc.get("name"), "headline": labels.headline_info(sc, hp),
                         "attrs": labels.group_attrs(sc), "summary": out["text"]["summary"]}
    out["headline_value"] = labels.headline_value(metrics, hp)

    gf = rd / "gusts.csv.gz"
    if gf.exists():
        g = pd.read_csv(gf)
        out["gusts"] = {"t": _r(g.t, 3), "wx": _r(g.air_e, 3), "wy": _r(g.air_n, 3)}   # air velocity, E/N
    return out


def _write_run(args):
    rd, data_dir, group, headline = args
    try:
        d = export_run(rd, group, headline)
    except Exception as e:                              # one bad run must not stop the export
        return {"id": Path(rd).name, "error": repr(e)}
    (data_dir / f"{d['id']}.js").write_text(
        "window.REPLAY_LOADED(" + json.dumps(d, separators=(",", ":")) + ");\n", encoding="utf-8")
    m = d["meta"]
    g = group or m["name"]
    return {"id": d["id"], "group": g, "name": m["name"], "mass_kg": m["mass_kg"],
            "derate": m["derate"], "sensors": m["sensors"], "seed": m["seed"], "outcome": m["outcome"],
            "pass": m["pass"], "landed": m["landed"], "law": m["law"], "law_args": m["law_args"],
            "tw": round(thrust_to_weight(m["mass_kg"], m["derate"]), 4),        # x axis of the robustness curves
            "completed": m["completed"], "state": d["text"]["verdict"]["state"],
            # for the overview: the result in words, why it did not pass, the task's headline value
            "verdict": d["text"]["verdict"], "causes": d["text"]["causes"], "hv": d["headline_value"],
            "_gi": d["group_info"], "_sc": json.loads((Path(rd) / "manifest.json").read_text())["scenario"]}


def export(targets: list[tuple[Path, str | None]], out: Path, title: str, workers: int = 8,
           headlines: dict | None = None) -> dict:
    """headlines: {group label: metric pattern} from the batch file (`headline` of each group)."""
    data_dir = out / "data"
    data_dir.mkdir(parents=True, exist_ok=True)
    idx_f = out / "index.js"
    old, groups, order = {}, {}, []
    if idx_f.exists():                                   # adding runs keeps the ones exported before
        txt = idx_f.read_text(encoding="utf-8")
        prev = json.loads(txt[txt.index("=") + 1:].rstrip().rstrip(";"))
        old = {r["id"]: r for r in prev["runs"]}
        groups, order = prev.get("groups") or {}, prev.get("group_order") or []
    headlines = headlines or {}
    with Pool(min(workers, max(len(targets), 1))) as pool:
        res = pool.map(_write_run, [(str(rd), data_dir, g, headlines.get(g)) for rd, g in targets])
    errors = [r for r in res if "error" in r]
    for g in {r["group"] for r in res if "error" not in r}:   # runs of one group that were not flown alike: say how
        rs = [r for r in res if "error" not in r and r["group"] == g]
        for r, v in zip(rs, labels.variant_texts([r.pop("_sc") for r in rs])):
            r["cond"] = v
    for r in res:
        if "error" not in r:
            g = r["group"]
            groups[g] = r.pop("_gi")
            order = order if g in order else order + [g]
            old[r["id"]] = r
    titles = labels.group_titles(groups)                 # a group is named by its task + what sets it apart
    for g, t in titles.items():
        groups[g]["title"] = t
    for r in old.values():
        r["group_title"] = titles.get(r["group"], labels.task_title(r["group"]))
    order = [g for g in order if g in groups] + [g for g in groups if g not in order]
    rank = {g: i for i, g in enumerate(order)}
    # "stamp" goes into the data URLs, so a browser never shows a cached older export
    for r in old.values():                               # entries exported before the curves existed
        r.setdefault("tw", round(thrust_to_weight(r["mass_kg"], r["derate"]), 4))
    index = {"title": title, "stamp": int(time.time()), "tmax_n": rated_thrust(), "group_order": order, "groups": groups,
             "runs": sorted(old.values(), key=lambda r: (rank.get(r["group"], len(rank)), str(r["group"]), r["mass_kg"],
                                                         -r["derate"], r["seed"] or 0, r["id"]))}
    idx_f.write_text("window.REPLAY_INDEX = " + json.dumps(index, separators=(",", ":")) + ";\n", encoding="utf-8")
    shutil.copyfile(VIEWER, out / "index.html")
    shutil.copyfile(THREE_JS, out / "three.min.js")
    shutil.copyfile(OVERVIEW, out / "overview.html")
    return {"out": str(out), "runs": len(res) - len(errors), "errors": errors}


def main() -> int:
    ap = argparse.ArgumentParser(description="export runs for the replay viewer")
    ap.add_argument("batch", nargs="?", help="results/<batch> folder (its runs.csv names the runs)")
    ap.add_argument("--run", action="append", default=[], help="a run directory (repeatable)")
    ap.add_argument("--out", help="output folder (default: <batch>/replay or results/replay)")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    headlines = {}
    if a.batch:
        bd = Path(a.batch)
        df = pd.read_csv(bd / "runs.csv")
        targets = [(Path(rd), g) for rd, g in zip(df.run_dir, df.group) if isinstance(rd, str)]
        out, title = Path(a.out or bd / "replay"), bd.name
        bj = bd / "batch.json"
        if bj.exists():
            headlines = {g["label"]: g["headline"] for g in json.loads(bj.read_text())["groups"] if g.get("headline")}
    elif a.run:
        targets = [(Path(r), None) for r in a.run]
        out, title = Path(a.out or RESULTS / "replay"), "runs"
    else:
        ap.error("give a results/<batch> folder or --run <run_dir>")
    r = export(targets, out, title, a.workers, headlines)
    print(json.dumps(r, indent=2))
    print(f"open {out / 'overview.html'}")
    return 0 if not r["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
