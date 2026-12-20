"""One scenario run: SITL -> FC takeoff -> outer loop -> land -> truth, metrics, manifest.

Three separate verdicts per run, none implies another:
  completed  the script ran to its end and the outer loop flew the whole planned duration
             (outcome "ok"; "trip" = the loop stopped early, "error" = setup / SITL / analysis failed)
  pass       completed and every bound of the scenario's `pass` section holds (task criteria)
  landed     the vehicle was seen disarmed at the end (landing confirmed)
The CLI exit code is 0 only if all three hold: 1 error, 2 trip, 3 task bounds not met, 4 landing not
confirmed.

Who lands: the client commands LAND itself, unless the FC left GUIDED on its own (pilot, GCS on
another link, FC failsafe). Then the FC owns the vehicle and the client only watches: no mode command,
no attitude target, no parameter. What the client sent after the takeover is counted from its own link
(client.mav.TxLog) and stored in the manifest (takeover.tx_after).

Everything belonging to a run goes into its own directory ~/uavsim_runs/<batch>/<run_id>/:
  cmdline.txt, sitl_stdout.log, eeprom.bin, logs/*.BIN   SITL (BIN removed if run.keep_bin is false)
  model/                frame model JSON (+ .parm with MOT_SPIN_MAX for a derated variant)
  scenario.yaml         the fully resolved scenario
  scenario.parm         wind + extra parameters generated from it (last in the defaults chain)
  rows.csv.gz           one row per control step (state, setpoint, command) with truth attached
  mocap.csv.gz          state_source mocap: every emulated mocap sample, measured and noise-free
  after.csv.gz          BRAKE hold / landing, from the monitor
  metrics.json          metrics + pass/fail
  manifest.json         firmware, parameter files, model, code and law hashes, seed, timing; the flight
                        version and the analysis version (runner/manifest.py)
reanalyze() computes truth, metrics and verdicts again from the stored logs of a finished run.

State source (scenario state_source): fc flies on the FC's EKF as before. mocap starts the SITL mocap
emulator right after connecting (runner/mocap_sim.py; SIM_STATE truth, so it is warm long before
takeoff), measures the heading offset delta0 = FC yaw - mocap yaw in a hover of align_window_s after
the FC's own settle, refuses the handover (outcome "error", reason "handover refused: ...", not retried)
on a stream fault, too few samples, a newest sample older than the mocap timeout, a delta that scatters
or a delta0 far from the expected value, and hands over at the mocap position. Truth for the tracking
metrics is then in the mocap frame (t_*), the EKF's error is judged in its own frame (te_*).

Loop clock (scenario loop.clock): fc is the event-driven loop described above. ground hands the part
between takeoff and landing to runner/ground_run.py (steps on the ground clock, emulated link, the checks
of the indoor site); everything before and after it, the files and the verdicts are the same. Such a run
also writes telemetry.jsonl.gz (every telemetry message as received) and link.csv (emulated link).

Usage (WSL, venv active):  python sim/runner/run.py scenarios/t4_steps.yaml [--instance N] [--speedup X] [--seed S]
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sys
import time
import traceback
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
if str(SIM) not in sys.path:
    sys.path.insert(0, str(SIM))

import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from airframes.make_airframe import Variant, spin_max_for_derate  # noqa: E402
from analysis.binlog import read_messages  # noqa: E402
from analysis.metrics import evaluate_pass, mocap_metrics, run_metrics  # noqa: E402
from analysis.truth import attach, truth_frame, truth_frame_mocap  # noqa: E402
from client import mav  # noqa: E402
from client.laws import hover_prior, make_law  # noqa: E402
from client.outer_loop import STATE_HZ, OuterLoop, fc_took_over, monitor, step_schedule  # noqa: E402
from client.state_source import MocapState, measure_heading_offset, wrap_pi  # noqa: E402
from client.supervisor import SafetyLimits, Supervisor  # noqa: E402
from client.trajectory import Trajectory, trajectory_schedule  # noqa: E402
from runner import manifest as mf  # noqa: E402
from runner.disturbance import GustProfile, gust_hook, push_params  # noqa: E402
from runner.ground_run import GroundFlight, HandoverRefused  # noqa: E402
from runner.weighing import weigh  # noqa: E402
from runner.mocap_sim import SitlMocapStream  # noqa: E402
from runner.pilot import Pilot  # noqa: E402
from runner.scenario import load_scenario, scenario_hash  # noqa: E402
from runner.seed import sitl_env  # noqa: E402
from sakr3 import (OUTER_LOOP_PARM, fly_to_hover, needs_ekf_origin, param_check,  # noqa: E402
                   require_outer_loop_params, sakr3_sitl)

LOG_TYPES = ["GUIA", "MODE", "SIM", "SIM2", "ORGN", "PARM"]
FC_PARAMS = ("GUID_OPTIONS", "GUID_TIMEOUT", "ATC_ANGLE_BOOST", "MOT_SPIN_MAX", "MOT_THST_HOVER",
             "SIM_WIND_T", "SIM_WIND_SPD", "SIM_WIND_DIR", "SIM_WIND_TURB", "SIM_BARO_RND", "SIM_SPEEDUP",
             "GPS1_TYPE", "FLOW_TYPE", "RNGFND1_TYPE", "EK3_SRC1_POSXY", "EK3_SRC1_VELXY", "EK3_SRC1_POSZ",
             "EK3_SRC1_VELZ", "EK3_SRC1_YAW", "SIM_FLOW_RATE", "SIM_FLOW_RND", "SIM_FLOW_DELAY", "SIM_SONAR_RND")


def scenario_parm(sc: dict) -> str:
    w = sc["environment"]["wind"]
    lines = ["# generated from scenario.yaml",
             "SIM_WIND_T 1                 # wind constant with altitude",
             f"SIM_WIND_SPD {w['speed_ms']}", f"SIM_WIND_DIR {w['dir_deg']}", f"SIM_WIND_TURB {w['turbulence_ms']}"]
    lines += [f"{k} {v}" for k, v in sc["environment"]["params"].items()]
    return "\n".join(lines) + "\n"


def event_params(ev: dict, yaw: float, derate: float) -> dict:
    """One task.event as parameters: params as given; push (NED) -> SIM_SHOVE_* with the handover yaw;
    derate k -> MOT_SPIN_MAX for k times the variant's available thrust (same mapping as the variants)."""
    if "params" in ev:
        return dict(ev["params"])
    if "push" in ev:
        return push_params(ev["push"], yaw)
    return {"MOT_SPIN_MAX": round(spin_max_for_derate(derate * float(ev["derate"])), 4)}


def _event_hook(m, events, applied: list, log, yaw: float = 0.0, derate: float = 1.0):
    pending = sorted(events, key=lambda e: e["t_s"])

    def hook(t: float):
        while pending and t >= pending[0]["t_s"]:
            ev = pending.pop(0)
            params = event_params(ev, yaw, derate)
            for k, v in params.items():
                mav.set_param_nowait(m, k, v)
            applied.append({**ev, "t_applied": t, "params_sent": params})
            log(f"event at t={t:.2f}: {ev}")
    return hook


HOVER_SOURCE = {"fc_out": "ATTITUDE_TARGET.thrust in the hover before handover (client/hover.py)",
                "fc": "parameter MOT_THST_HOVER"}


def law_for(sc: dict, hover_fc: float, fc_out: dict, seed: int):
    """The law of a run from what is known before the loop starts: the hover command and, if there is one, the
    weighing. The only place a run builds its law, so every law gets the same. -> (law, info, hover)"""
    c = sc["controller"]
    hover = hover_prior(c["hover_thrust"], hover_fc, fc_out["mean"])
    if hover is None:
        raise HandoverRefused("handover refused: hover thrust estimate refused: " + ", ".join(fc_out["reasons"]))
    weighed = weigh(sc["preflight"]["weighed_mass"], sc["vehicle"]["mass_kg"], seed)
    law, info = make_law(c, hover, weighed, HOVER_SOURCE.get(c["hover_thrust"], "number set in the scenario"))
    return law, info, hover


def setpoint_fn(task: dict, origin, yaw: float):
    if task["type"] == "trajectory":
        return trajectory_schedule(origin, yaw, Trajectory.from_config(task["trajectory"]))
    return step_schedule(origin, yaw, [(s[0], tuple(s[1:])) for s in task["steps"]])


def mocap_handover(m, state: MocapState, mc: dict, expect_deg: float | None, timeout_s: float,
                   time_scale: float, log=print):
    """Measure delta0 before handover and decide whether to hand over: (info for the manifest, Reading at
    handover, reason to refuse or None). expect_deg: the expected delta0 [deg], None = not checked.
    timeout_s: the newest sample may not be older than the loop's mocap timeout (the handover point would
    be stale, and the loop would trip on its first step)."""
    h = measure_heading_offset(m, state, mc["align_window_s"], time_scale)
    rd = h["reading"]
    expect = expect_deg
    d = math.degrees(h["delta"])
    info = {"delta0_deg": d, "sd_deg": h["sd_deg"], "n": h["n"], "expected_deg": expect,
            "applied": bool(mc["align_heading"]), "yaw_fc": h["yaw_fc"],
            "age_ms": None if rd is None or rd.pos is None else rd.age_s * 1e3, "ekf_ned": h["ekf_ned"]}
    need = 0.5 * mc["align_window_s"] * min(mc["rate_hz"], STATE_HZ)   # one pair per step with a new sample
    why = None
    if rd is not None and rd.fault:
        why = f"handover refused: mocap fault: {rd.fault}"
    elif rd is None or rd.pos is None or h["n"] < need:
        why = f"handover refused: too few mocap samples ({h['n']} in {mc['align_window_s']:g} s)"
    elif rd.age_s > timeout_s:
        why = f"handover refused: newest mocap sample {rd.age_s:.3f} s old (limit {timeout_s:g} s)"
    elif h["sd_deg"] > mc["align_sd_max_deg"]:
        why = f"handover refused: heading offset scatter {h['sd_deg']:.1f} deg > {mc['align_sd_max_deg']:g}"
    elif expect is not None and abs(math.degrees(wrap_pi(math.radians(d - expect)))) > mc["offset_tol_deg"]:
        why = f"handover refused: heading offset {d:.1f} deg, expected {expect:.1f}"
    log(f"mocap: delta0 {d:+.2f} deg (sd {h['sd_deg']:.2f}, {h['n']} pairs, expected "
        f"{'-' if expect is None else format(expect, 'g')})" + (f"; {why}" if why else ""))
    return info, rd, why


def _num(v):
    return None if v is None or (isinstance(v, float) and not math.isfinite(v)) else v


def _flight_outcome(error: str | None, loop: dict | None, host: dict | None = None) -> tuple[str, str]:
    """host: ground_run.GroundFlight.host(). A run on a computer that was too slow is void, whatever it shows."""
    if error:
        return "error", error.strip().splitlines()[-1]
    if host and host["problem"]:
        return "error", host["problem"]
    if loop is None or loop["trip"]:
        return "trip", (loop or {}).get("trip") or "no loop result"
    return "ok", ""


def run_scenario(sc: dict, run_id: str, batch: str = "adhoc", instance: int = 0, log=print) -> dict:
    """Fly one resolved scenario; returns the summary row for the batch table."""
    task, run = sc["task"], sc["run"]
    speedup, seed = float(run["speedup"]), int(run["seed"])
    setup_speedup = float(run["setup_speedup"] or speedup)   # boot / takeoff / landing
    variant = Variant("model", sc["vehicle"]["mass_kg"], sc["vehicle"]["derate"])
    sensors = SIM / "params" / f"sensors_{sc['environment']['sensors']}.parm"
    sitl = sakr3_sitl(f"{batch}/{run_id}", variant, instance, extra_parms=[OUTER_LOOP_PARM, sensors],
                      speedup=setup_speedup)
    rd = sitl.run_dir
    (rd / "scenario.yaml").write_text(yaml.safe_dump(sc, sort_keys=False))
    sparm = rd / "scenario.parm"
    sparm.write_text(scenario_parm(sc))
    sitl.extra_defaults.append(str(sparm))
    sitl.env = sitl_env(seed)
    # no GPS (profile B): the EKF origin is set to SITL home, so the truth frame needs no shift
    ekf_origin = tuple(float(x) for x in sitl.home.split(",")[:3]) if needs_ekf_origin(sitl) else None

    gu, wind = sc["environment"]["gusts"], sc["environment"]["wind"]
    gust_prof = (GustProfile(wind["speed_ms"], wind["dir_deg"], gu["sigma_ms"], gu["tau_s"], gu["rate_hz"],
                             task["duration_s"], seed) if gu["sigma_ms"] > 0 else None)
    if gust_prof is not None:
        pd.DataFrame(gust_prof.table()).to_csv(rd / "gusts.csv.gz", index=False)

    ss = sc["state_source"]
    mocap, mc = ss["type"] == "mocap", ss["mocap"]
    mstream = mstate = heading = origin_ekf = None
    yaw_ctl, yaw_offset, delta0 = None, 0.0, 0.0

    started = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    wall0 = time.monotonic()
    res = loop = m = pilot = tx = None
    after, applied, gust_applied = [], [], []
    hover = hover_fc = fc_out = law_info = error = takeover = None
    origin = yaw0 = None
    gf = GroundFlight(sc, sitl, seed, rd, log) if sc["loop"]["clock"] == "ground" else None
    try:
        sitl.start()
        m = mav.connect(gf.open() if gf else sitl.connection)
        tx = mav.TxLog(m)
        require_outer_loop_params(m)
        if mocap and gf is None:                       # from now on, so it is warm by handover
            mstream = SitlMocapStream(m, sitl.home, mc, seed, task["duration_s"])
            mstate = MocapState(mstream, mc, sc["safety"]["mocap_timeout_s"])
            mstream.start()
        lpn, yaw0 = fly_to_hover(m, task["alt_m"], log, task["settle_s"], ekf_origin=ekf_origin)
        hover_fc = mav.get_param(m, "MOT_THST_HOVER")
        if gf:                                         # measured in the handover window instead
            def build(thrust):
                nonlocal fc_out, hover, law_info
                fc_out = {**thrust, "seconds": mc["align_window_s"]}
                law, law_info, hover = law_for(sc, hover_fc, fc_out, seed)
                return law
            ho = gf.handover(m, lambda o, y: setpoint_fn(task, o, y), build)
            mstream, mstate = gf.stream, gf.mstate
            origin, yaw_ctl, yaw0, origin_ekf = ho["origin"], ho["yaw_ctl"], ho["yaw_fc"], ho["origin_ekf"]
            heading = {k: gf.h[k] for k in ("delta0_deg", "sd_deg", "n", "yaw_fc")}
        else:
            fc_out = mav.fc_thrust(m, cfg=sc["controller"]["hover_estimate"])     # in every run, so all runs
            law, law_info, hover = law_for(sc, hover_fc, fc_out, seed)                # hand over alike
            origin = (lpn.x, lpn.y, lpn.z)
            yaw_ctl = yaw0
        if mocap and gf is None:                                      # law in mocap axes; origin and fence in the mocap frame
            # SITL knows the bearing of the mocap +X axis: it is the emulated frame's rotation
            expect = mc["offset_expect_deg"] if mc["offset_expect_deg"] is not None else mc["frame_yaw_deg"]
            heading, rd0, refused = mocap_handover(m, mstate, mc, expect, sc["safety"]["mocap_timeout_s"],
                                                   setup_speedup, log)
            if refused:
                raise HandoverRefused(refused)
            # the EKF at the same step as rd0 (the replay maps the EKF into the mocap frame through it)
            origin_ekf, origin = tuple(heading["ekf_ned"] or origin), tuple(rd0.pos)
            delta0 = math.radians(heading["delta0_deg"])
            yaw_offset = delta0 if mc["align_heading"] else 0.0
            yaw_ctl = wrap_pi(yaw0 - yaw_offset)
        events = _event_hook(m, task["events"], applied, log, yaw0, sc["vehicle"]["derate"])
        if gust_prof is not None:
            gusts = gust_hook(gust_prof, lambda k, v: mav.set_param_nowait(m, k, v), gust_applied)
        if task["pilot_modes"]:
            pilot = Pilot(sitl, task["pilot_modes"], log)

        def hook(t: float):
            events(t)
            if gust_prof is not None:
                gusts(t)
            if pilot:
                pilot.poll(t)

        if gf is None:
            sup = Supervisor(SafetyLimits(**sc["safety"]), origin[:2])
            loop = OuterLoop(m, law, sup, setpoint_fn(task, origin, yaw_ctl), step_hook=hook,
                             time_scale=speedup, log=log, state=mstate, yaw_offset=yaw_offset, delta0=delta0)
            if setup_speedup != speedup:               # SITL applies SIM_SPEEDUP on the next frame
                mav.set_param(m, "SIM_SPEEDUP", speedup)
        log(f"handover at alt {-origin[2]:.2f} m, hover thrust {hover:.4f}; outer loop {task['duration_s']} s "
            f"at x{speedup:g}")
        if gf:
            res = gf.fly(hook, task["duration_s"])
            loop = gf.loop
        else:
            res = loop.run(task["duration_s"])
        watch = pilot.poll if pilot else None          # the pilot keeps acting after the loop has stopped
        fc_mode, takeover_wall = res.fc_mode, res.takeover_wall
        if res.trip and gf:
            hold, fc_mode = gf.after(watch)
            after += hold
            takeover_wall = (res.takeover_wall or time.monotonic()) if fc_mode else None
        elif res.trip and loop.fallback_mode:          # the loop commanded its fallback (BRAKE): hold
            hold = monitor(m, 4.0, res.t0_ms, time_scale=speedup, hook=watch)
            after += hold
            fc_mode = fc_took_over(hold, loop.fallback_mode)    # ... unless someone else took over meanwhile
            takeover_wall = time.monotonic() if fc_mode else None
        if fc_mode:
            # The FC (pilot / GCS / failsafe) owns the vehicle: watch only. No LAND, no parameter, nothing.
            log(f"FC is in {fc_mode}, not commanded by this client: sending nothing, watching until disarmed")
            after += (gf.watch_until_disarmed(watch) if gf else
                      monitor(m, 60.0, res.t0_ms, stop=lambda r: not r["armed"], time_scale=speedup, hook=watch))
            takeover = {"mode": fc_mode, "detected_t": res.trip_t if res.fc_owned else None,
                        "tx_after": tx.counts(since=takeover_wall)}
        else:
            if setup_speedup != speedup:
                mav.set_param_nowait(m, "SIM_SPEEDUP", setup_speedup)
            if gf:
                landing, fc_mode = gf.land(watch, setup_speedup)
                after += landing
                if fc_mode:                            # somebody took over during the landing
                    takeover_wall = time.monotonic()
                    after += gf.watch_until_disarmed(watch)
                    takeover = {"mode": fc_mode, "detected_t": None, "tx_after": tx.counts(since=takeover_wall)}
            else:
                m.set_mode(m.mode_mapping()["LAND"])
                after += monitor(m, 60.0, res.t0_ms, stop=lambda r: not r["armed"], time_scale=setup_speedup,
                                 hook=watch)
    except HandoverRefused as e:                       # SITL stops with the vehicle hovering in GUIDED;
        error = str(e)                                 # the real runner must land it (TODO(mocap-real) 12)
        log(f"ERROR {error}")
    except Exception:
        error = traceback.format_exc()
        log(f"ERROR {error.strip().splitlines()[-1]}")
    finally:
        if pilot is not None:
            pilot.close()
        if gf is not None:
            gf.close()
        elif mstream is not None:
            mstream.close()
        if m is not None:
            m.close()
        sitl.stop()
    wall = time.monotonic() - wall0

    # raw flight data first, so a failed analysis loses nothing and a later one starts from the same files
    rows = pd.DataFrame(res.rows) if res is not None else pd.DataFrame()
    after = pd.DataFrame(after)
    if len(rows):
        rows.to_csv(rd / "rows.csv.gz", index=False)
    after.to_csv(rd / "after.csv.gz", index=False)
    state_source = {"type": ss["type"]}
    if mstream is not None:
        pd.DataFrame(mstream.table()).to_csv(rd / "mocap.csv.gz", index=False)
        state_source.update({"frame": mstream.frame(), "heading": heading, "stats": mstream.stats(),
                             "taken": mstate.taken if mstate else None, "files": ["mocap.csv.gz"]})
    ground = None
    if gf is not None:
        ground = {**gf.records(), "files": [f for f in (gf.save_messages(),) if f]}
    manifest = {
        "run_id": run_id, "batch": batch, "instance": instance, "started_utc": started, "wall_s": wall,
        "seed": seed, "speedup": speedup, "setup_speedup": setup_speedup, "scenario_sha256": scenario_hash(sc),
        "scenario": sc,
        "ardupilot": mf.ardupilot_info(), "defaults_chain": mf.param_files(sitl.defaults_chain()),
        "frame_model": mf.param_files(sorted((rd / "model").glob("*"))),
        "seed_shim": mf.param_files([sitl.env["LD_PRELOAD"]]), "law": law_info, "code": mf.code_info(),
        "flight": mf.flight_info(), "host": mf.host_info(),
        "sitl": {"home": sitl.home, "extra_defaults": list(sitl.extra_defaults)},
        "handover": {"origin_ned": origin, "yaw": yaw0, "hover_thrust": hover, "mot_thst_hover_fc": hover_fc,
                     "fc_thrust": fc_out,
                     "ekf_origin_set": ekf_origin, "yaw_ctl": yaw_ctl, "origin_ekf_ned": origin_ekf},
        "state_source": state_source, "ground_loop": ground,
        "loop": None if res is None else {"t0_ms": res.t0_ms, "trip": res.trip, "trip_t": res.trip_t,
                                          "fault": res.fault, "end_reason": res.end_reason,
                                          "wall_s": res.wall_s, "fc_s": res.fc_s,
                                          "fallback_mode": loop.fallback_mode, "fc_text": res.text},
        "events_applied": applied, "pilot_modes_applied": pilot.applied if pilot else [],
        "gusts": None if gust_prof is None else {
            "samples_applied": len(gust_applied), "last_t": gust_applied[-1][0] if gust_applied else None,
            "max_wind_ms": float(max(p[0] for p in gust_prof.params)), "file": "gusts.csv.gz"},
        "takeover": takeover, "client_tx": tx.counts() if tx else None, "flight_error": error,
    }
    return _analyze(rd, manifest, rows, after, log)


def _analyze(rd: Path, manifest: dict, rows: pd.DataFrame, after: pd.DataFrame, log=print) -> dict:
    """Truth, metrics and the three verdicts from the raw data of a flight; writes manifest and metrics."""
    sc, loop, handover = manifest["scenario"], manifest["loop"], manifest["handover"]
    task, error = sc["task"], manifest["flight_error"]
    outcome, reason = _flight_outcome(error, loop, (manifest.get("ground_loop") or {}).get("host"))

    metrics, params, param_problems = {}, {}, None
    try:
        bins = sorted((rd / "logs").glob("*.BIN"))
        if len(rows) and bins:
            msgs = read_messages(bins[-1], LOG_TYPES)
            params = dict(zip(msgs["PARM"].Name, msgs["PARM"].Value))
            first = msgs["PARM"].drop_duplicates("Name", keep="first")
            # our own files (not ArduPilot's copter*.parm): every value must have reached the FC
            param_problems = param_check(dict(zip(first.Name, first.Value)), manifest["sitl"]["extra_defaults"])
            if param_problems:
                log(f"PARAM PROBLEMS {param_problems}")
                if outcome == "ok":
                    outcome, reason = "error", "params: " + "; ".join(param_problems)
            truth = truth_frame(msgs, manifest["sitl"]["home"],
                                vertical_ref="rest" if handover["ekf_origin_set"] else "origin")
            ss_info = manifest.get("state_source") or {}
            frame = ss_info.get("frame") if ss_info.get("type") == "mocap" else None
            if frame:                                  # law flew in the mocap frame: track against that,
                truth_ctl = truth_frame_mocap(msgs, frame)     # the EKF against its own frame (te_*)
                rows = attach(attach(rows, truth_ctl), truth, prefix="te_")
            else:
                rows = attach(rows, truth)
            rows.to_csv(rd / "rows.csv.gz", index=False)
            traj = (Trajectory.from_config(task["trajectory"]) if task.get("type") == "trajectory" else None)
            metrics = run_metrics(rows, msgs["GUIA"], [[0.0, 0.0, 0.0, 0.0]] if traj else task["steps"],
                                  handover["origin_ned"], task["duration_s"], t0_ms=loop["t0_ms"],
                                  trajectory=(traj.start_s, traj.end_s) if traj else None,
                                  event_times=[ev["t_s"] for ev in task["events"]], **sc["metrics"])
            win = truth[(truth.TimeUS >= loop["t0_ms"] * 1e3) & (truth.TimeUS <= rows.t_ms.iloc[-1] * 1e3)]
            metrics["speedup_fc_aspd"] = float(win.aspd.mean()) if len(win) else float("nan")
            metrics["truth_origin_offset_m"] = truth.attrs["origin_offset_ned"]
            if frame:
                mlog = pd.read_csv(rd / "mocap.csv.gz") if (rd / "mocap.csv.gz").exists() else pd.DataFrame()
                metrics.update(mocap_metrics(rows, mlog, truth_ctl, ss_info, loop["t0_ms"]))
        if bins and not sc["run"].get("keep_bin", True):
            for b in bins:
                b.unlink()
    except Exception:
        tb = traceback.format_exc()
        error = (error or "") + "\n[analysis]\n" + tb
        if outcome == "ok":
            outcome, reason = "error", "analysis: " + tb.strip().splitlines()[-1]
        log(f"ANALYSIS ERROR {tb.strip().splitlines()[-1]}")

    if loop is not None and loop["wall_s"] > 0:
        metrics["speedup_achieved"] = loop["fc_s"] / loop["wall_s"]
    completed = outcome == "ok"
    landed = bool(len(after)) and not bool(after.armed.iloc[-1])
    ok, fails = evaluate_pass(metrics, sc["pass"], outcome)
    takeover = manifest.get("takeover")

    manifest = {**manifest, "analysis": {**mf.analysis_info(),
                                         "analysed_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")},
                "fc_params": {k: params.get(k) for k in FC_PARAMS}, "param_problems": param_problems,
                "completed": completed, "pass": ok, "landed": landed, "outcome": outcome, "reason": reason,
                "error": error}
    (rd / "manifest.json").write_text(json.dumps(manifest, indent=2, default=str))
    summary = {"run_id": manifest["run_id"], "outcome": outcome, "reason": reason, "completed": completed,
               "pass": ok, "pass_fails": "; ".join(fails), "landed": landed,
               "fc_takeover": takeover["mode"] if takeover else "",
               "seed": manifest["seed"], "speedup": manifest["speedup"],
               "setup_speedup": manifest["setup_speedup"], "sensors": sc["environment"]["sensors"],
               "state_source": (manifest.get("state_source") or {}).get("type", "fc"),
               "mass_kg": sc["vehicle"]["mass_kg"], "derate": sc["vehicle"]["derate"],
               "hover_thrust": handover["hover_thrust"],
               "fc_thrust": (handover.get("fc_thrust") or {}).get("mean"), "wall_s": manifest["wall_s"], "run_dir": str(rd),
               "flight_sha": manifest["flight"]["sha256"][:12], "analysis_sha": manifest["analysis"]["sha256"][:12],
               **{k: _num(v) for k, v in metrics.items() if not isinstance(v, list)}}
    (rd / "metrics.json").write_text(json.dumps({"summary": summary, "metrics": metrics}, indent=2, default=str))
    log(f"{outcome} {reason} | completed={completed} pass={ok} landed={landed} | wall {manifest['wall_s']:.0f} s")
    return summary


def reanalyze(rd: str | Path, log=print) -> dict:
    """Analyse a finished run again from its stored logs (rows, after, .BIN) with the current analysis code.

    The flight is untouched; the manifest keeps the analysis versions it was analysed with before
    (analysis_history). Needs the .BIN log (run.keep_bin) and a manifest written by this version of the
    runner; raises otherwise.
    """
    rd = Path(rd)
    manifest = json.loads((rd / "manifest.json").read_text())
    for k in ("flight", "sitl", "loop", "handover"):
        if k not in manifest:
            raise KeyError(f"manifest of {rd.name} has no {k!r} (flown by an older runner)")
    if not sorted((rd / "logs").glob("*.BIN")):
        raise FileNotFoundError(f"{rd.name}: no .BIN log to analyse again")
    rows_file = rd / "rows.csv.gz"
    rows = pd.read_csv(rows_file, float_precision="round_trip") if rows_file.exists() else pd.DataFrame()
    try:
        after = pd.read_csv(rd / "after.csv.gz", float_precision="round_trip")
    except pd.errors.EmptyDataError:
        after = pd.DataFrame()
    old = manifest.get("analysis") or {}
    manifest["analysis_history"] = manifest.get("analysis_history", []) + [
        {"sha256": old.get("sha256"), "analysed_utc": old.get("analysed_utc")}]
    return _analyze(rd, manifest, rows, after, log)


EXIT = {"ok": 0, "error": 1, "trip": 2, "task bounds not met": 3, "landing not confirmed": 4}


def verdict(summary: dict) -> str:
    """ok only if the run completed, met its task bounds and the landing was confirmed (see EXIT)."""
    if summary["outcome"] != "ok":
        return summary["outcome"]
    if not summary["pass"]:
        return "task bounds not met"
    return "ok" if summary["landed"] else "landing not confirmed"


def main() -> int:
    import argparse
    ap = argparse.ArgumentParser(description="fly one scenario",
                                 epilog="exit code: " + ", ".join(f"{v} {k}" for k, v in EXIT.items()))
    ap.add_argument("scenario")
    ap.add_argument("--instance", type=int, default=0)
    ap.add_argument("--speedup", type=float)
    ap.add_argument("--seed", type=int)
    ap.add_argument("--batch", default="adhoc")
    a = ap.parse_args()
    sc = load_scenario(a.scenario)
    if a.speedup:
        sc["run"]["speedup"] = a.speedup
    if a.seed is not None:
        sc["run"]["seed"] = a.seed
    rid = f"{sc['name']}__s{sc['run']['seed']}_x{sc['run']['speedup']:g}"
    s = run_scenario(sc, rid, a.batch, a.instance, log=lambda x: print(f"[{rid}] {x}", flush=True))
    print(json.dumps(s, indent=2, default=str))
    v = verdict(s)
    print(f"[{rid}] verdict: {v} (completed={s['completed']} pass={s['pass']} landed={s['landed']})", flush=True)
    return EXIT[v]


if __name__ == "__main__":
    sys.exit(main())
