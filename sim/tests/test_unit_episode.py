"""Unit checks of the evaluation shared by fast model, SITL and real vehicle (analysis/episode.py, report.py); no SITL.

    python -m pytest sim/tests/test_unit_episode.py        or        python sim/tests/test_unit_episode.py

What they guard: every formula gives the known answer on signals made for it (also with gaps, missing steps
and uneven steps), the three kinds of folders load into the same table, a run that did not complete never
enters a mean, errors against different things never share a group, and every text exists in both languages.
Where the runs of batch indoor_check exist, the metrics are those of their metrics.json.
"""
from __future__ import annotations

import gzip
import json
import math
import re
import sys
import tempfile
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis import episode as E  # noqa: E402
from analysis import labels  # noqa: E402
from analysis import report as R  # noqa: E402
from sitl_runner import RUNS_ROOT  # noqa: E402

SAFETY = {"max_tilt_deg": 20.0, "thrust_min": 0.1, "thrust_max": 0.9, "att_timeout_s": 0.15, "mocap_timeout_s": 0.15}


def close(a, b, tol=1e-9):
    return abs(a - b) <= tol * max(1.0, abs(b))


def table(t, err=(0.0, 0.0, 0.0), **cols) -> dict:
    """Columns of a flight on the point (0, 0, -1) with the given error on the truth."""
    n = len(t)
    f = lambda v: np.broadcast_to(np.asarray(v, float), n).copy()        # noqa: E731
    out = {"t": t, "sp_x": f(0), "sp_y": f(0), "sp_z": f(-1), "t_n": f(err[0]), "t_e": f(err[1]), "t_d": -1 + f(err[2]),
           "cmd_roll": f(0), "cmd_pitch": f(0), "cmd_yaw": f(0), "cmd_thrust": f(0.5), "reason": [""] * n}
    return {**out, **{k: v if isinstance(v, list) else f(v) for k, v in cols.items()}}


def episode(t, err=(0.0, 0.0, 0.0), info=None, **cols) -> E.Episode:
    return E.from_table(table(t, err, **cols), {"hover_thrust": 0.5, "scenario": {"safety": SAFETY}, **(info or {})})


# ---------------------------------------------------------------- formulas

def test_errors_of_known_signals():
    t = np.arange(0, 10.0001, 0.02)
    m = E.evaluate(episode(t, (0.3, -0.4, 1.2)))
    for k, v in (("rmse_m", 1.3), ("rmse_h_m", 0.5), ("rmse_v_m", 1.2), ("rmse_x_m", 0.3), ("rmse_y_m", 0.4), ("max_m", 1.3), ("max_h_m", 0.5),
                 ("max_v_m", 1.2), ("iae_m_s", 13.0), ("cov", 1.0)):
        assert close(m[f"run_{k}"], v), (k, m[f"run_{k}"], v)
    assert m["basis"] == "truth" and "move_rmse_m" not in m           # a hover has no moving part
    s = 0.2 * np.sin(2 * np.pi * t / 5)                               # two whole periods: A / sqrt 2, 2 A / pi x T
    m = E.evaluate(episode(t, (s, 0, 0)))
    assert close(m["run_rmse_m"], 0.2 / math.sqrt(2), 2e-3) and close(m["run_iae_m_s"], 4 / math.pi, 1e-3) and close(m["run_max_m"], 0.2, 1e-4)


def test_uneven_steps_weigh_by_time():
    t = np.r_[np.arange(0, 1, 0.01), np.arange(1, 2.0001, 0.05)]      # 100 samples with 1 m, 21 with 3 m, 1 s each
    e = np.where(t < 1, 1.0, 3.0)
    m = E.evaluate(episode(t, (e, 0, 0)))
    assert close(m["run_rmse_m"], math.sqrt(5), 0.02), m["run_rmse_m"]                  # the plain mean would give 1.54
    assert close(m["run_iae_m_s"], 4.0, 0.01)


def test_gaps_are_not_bridged():
    t = np.r_[np.arange(0, 2.0001, 0.02), np.arange(5, 8.0001, 0.02)]
    m = E.evaluate(episode(t, (np.where(t < 3, 1.0, 2.0), 0, 0)))
    assert close(m["run_cov"], 5 / 8) and close(m["run_iae_m_s"], 2 * 1 + 3 * 2)        # not + 3 s x 1.5 m
    assert close(m["run_rmse_m"], math.sqrt((2 * 1 + 3 * 4) / 5), 2e-3)
    assert close(m["step_max_ms"], 3000)
    assert close(E.rms([0, 1, 2], [3, 4, 5]), math.sqrt(50 / 3))                       # nothing but gaps: the plain mean


def test_missing_steps():
    t = np.arange(0, 4.0001, 0.02)
    e = np.ones_like(t)
    e[10], e[100:150] = np.nan, np.nan                                                  # one step (bridged), then 1 s (not)
    m = E.evaluate(episode(t, (e, 0, 0)))
    assert close(m["run_rmse_m"], 1.0) and close(m["run_cov"], 1 - 51 * 0.02 / 4) and close(m["run_iae_m_s"], 4 - 1.02)
    m = E.evaluate(episode(t, (e * np.nan, 0, 0)), basis="truth")
    assert math.isnan(m["run_rmse_m"]) and math.isnan(m["run_iae_m_s"]) and m["run_cov"] == 0


def test_control_metrics():
    t = np.arange(0, 10, 0.02)
    sq = np.where(np.arange(len(t)) % 2, 1.0, -1.0)
    m = E.evaluate(episode(t, cmd_roll=np.radians(sq), cmd_thrust=0.5 + 0.1 * sq))
    assert close(m["run_tv_roll_dps"], 2 / 0.02) and close(m["run_tv_thr_ps"], 0.2 / 0.02) and m["run_tv_pitch_dps"] == 0
    assert close(m["run_thr_dev"], 0.1) and close(m["run_tilt_rms_deg"], 1.0) and m["run_sat_tilt_frac"] == m["run_sat_thr_frac"] == 0
    r, p = math.radians(12), math.radians(16.2)                       # each axis inside 20 deg, the tilt outside of it
    n = len(t)
    m = E.evaluate(episode(t, cmd_roll=np.where(np.arange(n) < n / 4, r, 0), cmd_pitch=np.where(np.arange(n) < n / 4, p, 0),
                           cmd_thrust=np.where(np.arange(n) < n / 2, 0.9, np.where(np.arange(n) < 0.6 * n, 0.1, 0.5))))
    assert close(m["run_sat_tilt_frac"], 0.25) and close(m["run_sat_thr_frac"], 0.6)    # counted apart
    c = E.evaluate(episode(t, cmd_thrust=np.where(np.arange(n) < 10, 0.9, 0.5), sent=np.arange(n) >= 10, clamped=np.arange(n) < n / 10))
    assert c["run_sat_thr_frac"] == 0 and close(c["clamped_frac"], 0.1)                 # only what was sent
    ep = episode(t, info={"law": "pd", "law_args": {"max_tilt_deg": 10.0, "thrust_limits": [0.2, 0.95]}})
    assert ep.info["limits"] == {"tilt_deg": 10.0, "thr_min": 0.2, "thr_max": 0.9}      # the tighter of law and supervisor


def test_ages_and_losses():
    t = np.arange(0, 4, 0.02)
    age = np.tile(np.arange(1, 101), 2).astype(float)
    new = np.full(len(t), 2.0)                                        # 100 Hz mocap at 50 Hz steps
    new[50:60] = 0
    m = E.evaluate(episode(t, info={"mocap_rate_hz": 100.0}, att_age_ms=age, echo_ms=2 * age, mc_age_ms=age, mc_new=new, mc_rejected=3))
    assert close(m["att_age_p50_ms"], 50.5) and close(m["att_age_p95_ms"], np.quantile(age, 0.95)) and m["att_age_max_ms"] == 100
    assert m["cmd_echo_max_ms"] == 200 and m["mocap_rejected"] == 3
    assert close(m["mocap_none_frac"], 10 / 199) and close(m["mocap_loss_frac"], 20 / 398)


def test_mocap_samples_count_at_their_capture_time():
    t = np.arange(0, 10, 0.02)
    v, age = 0.5, 0.03
    cols = dict(sp_x=v * t, sp_vx=v, t_n=np.nan, t_e=np.nan, t_d=np.nan, mc_x=v * (t - age), mc_y=0, mc_z=-1, mc_age_ms=1e3 * age, x=v * t + 0.02, y=0, z=-1)
    m = E.evaluate(episode(t, **cols))
    assert m["basis"] == "mocap" and m["run_rmse_m"] < 1e-9           # on the reference, seen 30 ms late: no error
    s = E.evaluate(episode(t, **cols), basis="state")
    assert s["basis"] == "state" and close(s["run_rmse_m"], 0.02)
    cols["mc_x"] = np.where(np.arange(len(t)) % 2, np.r_[0, cols["mc_x"][:-1]], cols["mc_x"])       # every other sample seen twice
    cols["mc_age_ms"] = np.where(np.arange(len(t)) % 2, 1e3 * age + 20, 1e3 * age)
    ep = episode(t, **cols)
    assert len(E.position(ep)[0]) == len(t) // 2 - 1                  # once each, none from before the start
    assert E.evaluate(ep)["run_rmse_m"] < 1e-9


def test_windows():
    t = np.arange(0, 20, 0.02)
    on = (t >= 5) & (t < 15)
    ep = episode(t, (np.where(on, 0.2, 0.0), 0, 0), sp_vx=np.where(on, 0.3, 0.0))
    m = E.evaluate(ep)
    assert np.allclose(ep.info["move"], (5, 15), atol=0.021)
    assert close(m["move_rmse_m"], 0.2, 2e-3) and close(m["run_rmse_m"], 0.2 / math.sqrt(2), 2e-3)
    sc = {"task": {"type": "trajectory", "duration_s": 20.0, "trajectory": {"shape": "circle", "size_m": 1.0, "period_s": 8.0, "cycles": 1.0,
                                                                          "start_s": 4.0, "ramp_s": 2.0}}}
    assert episode(t, info={"scenario": sc}).info["move"] == (4.0, 14.0)


def test_how_an_episode_ended():
    t = np.arange(0, 5, 0.02)
    why = "attitude stale: newest 0.160 s old (limit 0.15 s)"
    full = episode(t, info={"duration_s": 5.0})
    assert full.info["status"] == "completed" and not full.events and E.evaluate(full)["flown_frac"] == 1
    tail = lambda r: [""] * (len(t) - 1) + [r]                        # noqa: E731
    ep = episode(t, info={"duration_s": 10.0}, reason=tail(why))
    m = E.evaluate(ep)
    assert ep.info["status"] == "trip" and ep.info["reason"] == why and close(ep.events[0]["t"], t[-1])
    assert (m["n_trips"], m["n_takeovers"]) == (1, 0) and close(m["flown_frac"], t[-1] / 10)
    ep = episode(t, info={"duration_s": 10.0}, reason=tail("FC left GUIDED (LOITER)"))
    assert ep.info["status"] == "takeover" and E.evaluate(ep)["n_takeovers"] == 1
    assert episode(t, info={"duration_s": 10.0}).info["status"] == "trip"               # short without a reason is not completed


# ---------------------------------------------------------------- loaders

def flight(T=10.0, amp=0.1) -> dict:
    t = np.round(np.arange(0, T, 0.02), 3)
    return table(t, (amp * np.sin(t), 0.02, 0.01), sp_vx=np.where((t > 2) & (t < 8), 0.1, 0.0), att_age_ms=20.0, sent=True)


def make_sitl(d: Path, trip: str | None = None, amp=0.1, law="pd", args=None, seed=1) -> Path:
    d.mkdir(parents=True)
    f = flight(4.0 if trip else 10.0, amp)
    if trip:
        f["reason"][-1] = trip
    pd.DataFrame(f).to_csv(d / "rows.csv.gz", index=False)
    sc = {"name": "steps", "controller": {"law": law, "args": args or {}}, "vehicle": {"mass_kg": 1.3, "derate": 1.0}, "safety": SAFETY,
          "run": {"seed": seed}, "task": {"type": "steps", "duration_s": 10.0, "steps": [[0.0, 0.0, 0.0, 0.0]]}}
    man = {"run_id": d.name, "batch": d.parent.name, "seed": seed, "scenario": sc, "handover": {"hover_thrust": 0.5}, "landed": True,
           "outcome": "trip" if trip else "ok", "loop": {"trip": trip, "trip_t": 3.98 if trip else None},
           "ground_loop": {"telemetry": {"loss_frac": 0.01, "clock": {"rtt_p50_ms": 20.0, "rtt_p95_ms": 30.0, "rtt_max_ms": 40.0}}}}
    (d / "manifest.json").write_text(json.dumps(man))
    (d / "metrics.json").write_text(json.dumps({"summary": {"reason": trip}, "metrics": {"lat_p95_ms": 12.0}}))
    ln = [{"dir": w, "t": i * 0.1, "msg_id": 30, "delay_ms": None if i % 10 == 0 else 8.0} for w in ("up", "down") for i in range(1, 101)]
    pd.DataFrame(ln).to_csv(d / "link.csv", index=False)
    return d


def make_session(d: Path, cut: bool = False) -> Path:
    """A shadow session in the format of ground/session.py: 1 s waiting, 1 s holding, the task, holding again;
    ticks in two gzip members."""
    d.mkdir(parents=True)
    f = pd.DataFrame(flight())
    n, hold = len(f), 50
    f = pd.concat([f.iloc[[0] * 2 * hold], f, f.iloc[[-1] * hold]], ignore_index=True)
    f["t"] = np.arange(len(f)) * 0.02
    f["ground_ms"] = 5000.0 + 1e3 * f.t
    f["phase"] = ["wait"] * hold + ["hold"] * hold + ["run"] * n + ["hold"] * hold
    f["law"] = ["" if p == "wait" else "a" for p in f.phase]
    f.loc[f.phase == "wait", ["sp_x", "sp_y", "sp_z", "cmd_roll", "cmd_pitch", "cmd_yaw", "cmd_thrust"]] = np.nan
    f["sent"] = False
    for k in ("roll", "pitch", "yaw", "thrust"):
        f[f"shadow_a_{k}"], f[f"shadow_b_{k}"] = np.nan, f[f"cmd_{k}"] + (0.1 if k == "thrust" else 0.0)
    f = f.rename(columns={"t_n": "x", "t_e": "y", "t_d": "z"})
    a, b = f.iloc[:300].to_csv(index=False), f.iloc[300:].to_csv(index=False, header=False)
    a, b = gzip.compress(a.encode()), gzip.compress(b.encode())
    (d / "ticks.csv.gz").write_bytes(a + (b[:len(b) // 3] if cut else b))
    pd_entry = {"law": "pd", "args": {}}
    cfg = {"vehicle": {"mass_kg": 1.3}, "mocap": {"rate_hz": 100.0}, "loop": {"rate_hz": 50.0}, "safety": SAFETY, "task": {"name": "hover"},
           "tasks": {"hover": {"type": "steps", "duration_s": 10.0, "steps": [[0.0, 0.0, 0.0, 0.0]]}},
           "laws": {"active": "a", "list": {"a": pd_entry, "b": {"law": "pd", "args": {"thrust_limits": [0.2, 0.6]}}}}}
    (d / "session.json").write_text(json.dumps({"format": 1, "mode": "shadow", "config": cfg, "summary": {"fc": {"loss_frac": 0.02}}}))
    ev = [[5000.0, "session", "start"], [6000.0, "handover", json.dumps({"hover_thrust": 0.48})], [7000.0, "phase", "run"]]
    (d / "events.jsonl").write_text("".join(json.dumps(e) + "\n" for e in ev) + '[8000.0, "pha')
    return d


def test_all_sources_give_the_same_numbers():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        f = flight()
        info = {"source": "model", "task": "steps", "law": "pd", "hover_thrust": 0.5, "duration_s": 10.0, "scenario": {"safety": SAFETY}}
        E.save_table(d / "m.npz", f, info)
        pd.DataFrame(f).to_csv(d / "c.csv.gz", index=False)
        (d / "c.json").write_text(json.dumps(info))
        eps = [E.load(d / "m.npz"), E.load(d / "c.csv.gz"), E.load(make_sitl(d / "b" / "r1")), E.load(make_session(d / "s" / "x"))]
        assert [e.info["source"] for e in eps] == ["model", "model", "sitl", "vehicle"]
        assert [e.info["status"] for e in eps] == ["completed", "completed", "completed", "shadow"]
        ms = [E.evaluate(e) for e in eps]
        for k in ("run_rmse_m", "run_rmse_v_m", "run_max_m", "run_iae_m_s", "run_tilt_rms_deg", "att_age_p95_ms", "flown_s"):
            assert all(close(m[k], ms[0][k], 1e-6) for m in ms), (k, [m[k] for m in ms])
        assert [m["basis"] for m in ms] == ["truth", "truth", "truth", "state"]
        s = ms[2]
        assert s["rtt_p95_ms"] == 30 and s["tel_loss_frac"] == 0.01 and s["lat_p95_ms"] == 12 and close(s["link_up_loss_frac"], 0.1) and s["link_down_p95_ms"] == 8
        assert E.kind_of(d) is None
        try:
            E.load(d / "nothing")
            raise AssertionError("no error for a path that is not there")
        except FileNotFoundError:
            pass


def test_ground_session():
    with tempfile.TemporaryDirectory() as tmp:
        ep = E.load(make_session(Path(tmp) / "x"))
        assert len(ep.table) == 500 and ep.table.t.iloc[0] == 0           # phase run alone, from its start
        assert (ep.info["task"], ep.info["law"], ep.info["hover_thrust"], ep.info["passes"]) == ("indoor_hover", "pd", 0.48, 1)
        man = json.loads((Path(tmp) / "x" / "session.json").read_text())
        (Path(tmp) / "x" / "session.json").write_text(json.dumps({**man, "simulated": {"seed": 1}}))
        assert E.load(Path(tmp) / "x").info["source"] == "practice"       # never taken for the real vehicle
        sh = E.shadow_metrics(ep)
        assert close(sh["b"]["d_thr"], 0.1) and sh["b"]["run_sat_thr_frac"] == 1 and close(sh["b"]["run_thr_dev"], 0.12)   # its own 0.6 limit
        try:
            import ground.session  # noqa: F401
        except ImportError:
            return
        cut = E.load(make_session(Path(tmp) / "cut", cut=True))           # the end of the file is missing: what is left counts
        assert 0 < len(cut.table) < 500 and E.evaluate(cut)["flown_frac"] < 1


def test_a_run_that_did_not_finish():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp) / "r"
        d.mkdir()
        (d / "manifest.json").write_text(json.dumps({"outcome": "error", "reason": "handover refused: 0.90 m from the planned handover point (limit 0.3)",
                                                     "scenario": {"name": "steps", "task": {"type": "steps", "duration_s": 10.0}}}))
        ep = E.load(d)
        assert ep.info["status"] == "refused" and E.evaluate(ep)["flown_frac"] == 0


def test_same_as_the_metrics_of_the_run():
    """Only where the runs are: the 12 flights of indoor_check."""
    runs = sorted((RUNS_ROOT / "indoor_check").glob("*/metrics.json"))
    for p in runs:
        old, new = json.loads(p.read_text())["metrics"], E.evaluate(E.load(p.parent))
        for a, b, tol in (("traj_rms_m", "move_rmse_m", 1e-3), ("traj_rms_h_m", "move_rmse_h_m", 1e-3), ("traj_rms_v_m", "move_rmse_v_m", 1e-3),
                          ("traj_max_m", "move_max_m", 1e-9), ("iae_m_s", "run_iae_m_s", 1e-9), ("clamped_frac", "clamped_frac", 1e-9),
                          ("mocap_age_p50_ms", "mocap_age_p50_ms", 1e-9), ("mocap_age_max_ms", "mocap_age_max_ms", 1e-9)):
            if a in old:
                tiny = 1e-6 if "_rms" in a else 1e-12             # rms: a skipped step weighs double here, not there
                assert abs(old[a] - new[b]) <= tol * abs(old[a]) + tiny, (p.parent.name, a, old[a], new[b])
    print(f"      ({len(runs)} runs of indoor_check compared)")


# ---------------------------------------------------------------- report

def test_groups_and_means():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for i, a in enumerate((0.1, 0.2, 0.3)):
            make_sitl(d / "x" / f"good{i}", amp=a, seed=i)
        make_sitl(d / "x" / "tripped", amp=5.0, trip="fence: at 5.00 m, predicted stop 6.00 m from centre > 5.0 m", seed=9)
        make_sitl(d / "x" / "other", args={"feedforward": False}, amp=0.4)
        (d / "x" / "broken").mkdir()
        (d / "x" / "broken" / "manifest.json").write_text("{")
        make_session(d / "s" / "x1")
        E.save_table(d / "model.npz", flight(), {"source": "model", "task": "steps", "law": "pd", "mass_kg": 1.3, "derate": 1.0, "duration_s": 10.0,
                                                 "hover_thrust": 0.5, "scenario": {"safety": SAFETY}})
        r = R.report([str(d / "x"), str(d / "s"), str(d / "model.npz")], d / "out", "en", workers=2, figures=False)
        runs, groups = pd.read_csv(d / "out" / "runs.csv"), pd.read_csv(d / "out" / "groups.csv")
        assert r["runs"] == len(runs) == 8 and runs.status.value_counts().to_dict() == {"completed": 5, "trip": 1, "error": 1, "shadow": 1}
        g = groups[(groups.source == "sitl") & (groups.n == 4)].iloc[0]
        want = runs[runs.run.str.startswith("good")].run_rmse_m
        assert (g.n_completed, g.n_trip, g.n_landed) == (3, 1, 4)
        assert close(g.run_rmse_m_mean, want.mean()) and close(g.run_rmse_m_sd, want.std()) and close(g.run_rmse_m_worst, want.max())
        assert len(groups[groups.source == "model"]) == 1 and len(groups[groups.source == "vehicle"]) == 1      # never with SITL
        sess = groups[groups.source == "vehicle"].iloc[0]
        assert sess.n_completed == 0 and sess.n_shadow == 1 and "run_rmse_m_mean" in groups and math.isnan(sess.run_rmse_m_mean)
        md = (d / "out" / "report.md").read_text(encoding="utf-8")
        assert "tripped" in md and "8 runs planned: 5 completed" in md
        r = R.report([str(d / "x")], d / "out2", "en", exclude=["good*"], workers=2, figures=False)
        assert r["runs"] == 3 and r["left_out"] == ["Left out with --exclude: good0, good1, good2"]             # said, not silent


def test_groups_never_hide_a_difference():
    a = {"name": "x", "task": {"type": "trajectory", "duration_s": 20.0, "steps": [[0, 0, 0, 0]],
                               "trajectory": {"shape": "circle", "size_m": 0.5, "period_s": 10.0, "cycles": 2, "vertical_m": 0.0}},
         "controller": {"law": "pd"}, "safety": SAFETY}
    b = json.loads(json.dumps(a)); b["task"]["trajectory"]["period_s"] = 20.0
    va, vb = labels.variant_texts([a, b])
    assert va and vb and va != vb and "20" in vb["en"], (va, vb)                   # one task name, two curves
    assert labels.variant_texts([a, a]) == [None, None]
    c = {**a, "state_source": {"type": "mocap"}}                                   # an older run has no such section
    assert labels.variant_texts([a, a, c])[2] is not None
    g = R.make_groups([{"source": "sitl", "task": "x", "law": "pd", "law_args": {}, "mass": m, "derate": 1.0, "scenario": a, "status": "completed",
                        "m": {"basis": "truth"}} for m in (1.2, 1.4)], ["law", "task"])
    assert len(g) == 1 and g[0].mixed == {"mass"}


def test_limits_are_the_laws_own():
    S = {"safety": {**SAFETY, "max_tilt_deg": 25.0, "thrust_min": 0.05, "thrust_max": 0.95}}
    assert E._limits({"law": "pd", "law_args": {"max_tilt_deg": 12.0}, "scenario": S})["tilt_deg"] == 12.0
    lim = E._limits({"law": "client.baselines:Baseline", "law_args": {"name": "pd_too_stiff"}, "scenario": S})
    assert close(lim["tilt_deg"], 20.0) and (lim["thr_min"], lim["thr_max"]) == (0.1, 0.9)
    lim = E._limits({"law": "client.baselines:Baseline", "law_args": {"name": "cascade_pi"}, "scenario": S})
    assert close(lim["tilt_deg"], math.degrees(0.35))
    lim = E._limits({"law": "nowhere:Law", "law_args": {}, "scenario": S})
    assert all(math.isnan(v) for v in lim.values())                                # unknown is not "never reached"
    assert E._limits({"law": None, "scenario": S})["tilt_deg"] == 25.0


def test_the_best_controller_is_not_one_that_mostly_fails():
    def run(law, rmse, status="completed"):
        return {"source": "sitl", "task": "x", "law": "client.baselines:Baseline", "law_args": {"name": law}, "mass": 1.3, "derate": 1.0, "scenario": {},
                "status": status, "landed": True, "run": law, "batch": "b", "reason": None, "events": [], "passes": None, "inputs": {},
                "m": {"basis": "truth", "run_rmse_m": rmse} if status == "completed" else {"basis": "truth"}}
    runs = [run("pd_ff", 0.02)] * 3 + [run("pd_too_stiff", 0.01), run("pd_too_stiff", 0, "trip"), run("pd_too_stiff", 0, "trip")]
    txt = " ".join(x["en"] for x in R.conclusions(runs, R.make_groups(runs, None)))
    best = labels.law_text("client.baselines:Baseline", {"name": "pd_ff"})["en"]
    assert "not ranked" in txt and txt.index(best) < txt.index("1 of 3 completed"), txt


def test_report_page():
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        for i in range(2):
            make_sitl(d / "x" / f"a{i}", amp=0.1 + 0.1 * i, seed=i)
            make_sitl(d / "x" / f"b{i}", args={"feedforward": False}, amp=0.3 + 0.1 * i, seed=i)
        for lang, head in (("zh", "结论"), ("en", "Conclusion")):
            R.report([str(d / "x" / "*")], d / lang, lang, workers=2, figures=lang == "zh")
            page = (d / lang / "report.html").read_text(encoding="utf-8")
            assert head in page and not re.search(r'(src|href)="(?!data:)', page)         # nothing from outside
            text = re.sub(r"<[^>]*>", " ", re.sub(r'src="data:[^"]*"', "", page))
            assert not re.search(r"\b(run|move)_[a-z]", text) and not re.search(r"\bnan\b|\bNone\b(?!\.)", text)      # no raw field names
        figs = {p.name for p in (d / "zh" / "figures").iterdir()}
        make_session(d / "s" / "x1"), make_session(d / "s" / "x2")
        runs = [R.evaluate_run((str(d / "s" / k), True)) for k in ("x1", "x2")]
        runs[1]["law_args"] = {"feedforward": False}                      # two sessions that only computed, another law selected
        jobs = R.figure_jobs(R.make_groups(runs, None), "en", d)
        assert {j["kind"] for j in jobs} == {"path", "track", "ctl", "age"}      # no comparison of laws that did not fly
        assert all(j["name"]["en"] == "Flown path (not under this law)" for j in jobs)
        assert {"steps_groups.pdf", "steps_groups.png", "steps_controllers.pdf", "steps_g1_track.pdf", "steps_g2_ctl.png"} <= figs, figs


# ---------------------------------------------------------------- words

def both(v, where=""):
    assert isinstance(v, dict) and set(v) == {"zh", "en"} and all(isinstance(x, str) and x.strip() for x in v.values()), (where, v)


def test_every_text_in_both_languages():
    for name, d in (("T", R.T), ("FIG", labels.FIG), ("COLUMNS", labels.COLUMNS), ("STATUS", labels.STATUS), ("SOURCES", labels.SOURCES),
                    ("BASES", labels.BASES), ("WINDOWS", labels.WINDOWS), ("TRIP_KINDS", labels.TRIP_KINDS)):
        for k, v in d.items():
            both(v, f"{name}.{k}")
            assert set(re.findall(r"{(\w+)", v["zh"])) == set(re.findall(r"{(\w+)", v["en"])), (name, k)
    t = np.arange(0, 10, 0.02)
    ep = episode(t, info={"mocap_rate_hz": 100.0}, sp_vx=0.1, att_age_ms=1, echo_ms=1, mc_age_ms=1, mc_new=1, mc_rejected=0, clamped=0)
    keys = set(E.evaluate(ep)) | set(R.LINK) | {f"{w}_{k}" for w in E.WINDOWS for k in R.ERROR + R.CONTROL}
    for k in keys - {"basis"}:
        s, _ = labels.find_spec(k)
        assert s is not None, f"{k} has no name"
        both(s.name, k), both(s.help, k)


def test_viewer_texts_in_both_languages():
    s = (SIM / "analysis/replay_viewer.html").read_text(encoding="utf-8")
    s = s[s.index("const TXT"):]
    s = s[:s.index("\n};")]
    zh, en = s[:s.index("\n  en: {")], s[s.index("\n  en: {"):]
    keys = lambda x: set(re.findall(r"[{,]\s*(\w+):", re.sub(r'"(?:[^"\\]|\\.)*"|`[^`]*`', '""', x))) - {"zh", "en"}    # noqa: E731
    assert keys(zh) == keys(en) and len(keys(zh)) > 100, keys(zh) ^ keys(en)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for f in fns:
        f()
        print("ok  ", f.__name__)
    print(f"{len(fns)} passed")
