"""Unit checks of the run diagnosis (analysis/diagnose.py) and its words (analysis/labels.py); no SITL.

    python sim/tests/test_unit_diagnose.py

What they guard: a motor counts as at its ceiling against the MOT_SPIN_MAX in force at that moment, a
failed engine's ceiling is scaled the way SITL scales it, the margin after an event is that ceiling
minus the hover output before it, the law's own thrust limit is told apart from the motors' ceiling,
and a stored diagnosis is reused only for the analysis version it was computed with.
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))

from analysis import diagnose as dg  # noqa: E402
from analysis import labels  # noqa: E402

BASE = {"MOT_PWM_MIN": 1000.0, "MOT_PWM_MAX": 2000.0, "MOT_SPIN_MAX": 0.95, "SIM_ENGINE_MUL": 1.0,
        "SIM_ENGINE_FAIL": 0.0}
TRIP = "altitude 1.97 m outside [2.0, 10.0]"


def _rcou(t, c1, others):
    return pd.DataFrame({"t": t, "C1": c1, "C2": others, "C3": others, "C4": others})


def _manifest(events, trip_t=None, fc_text=(), controller=None):
    task_events = [{k: v for k, v in e.items() if k in ("t_s", "params", "derate")} for e in events]
    return {"scenario": {"controller": controller or {"law": "pd", "args": {}}, "task": {"events": task_events}},
            "events_applied": events,
            "loop": {"t0_ms": 0, "trip": TRIP if trip_t else None, "trip_t": trip_t, "fc_text": list(fc_text)}}


def _motor_fault_run(law_from=10.5):
    """Hover at 1739 us, motor 1 fails at 8 s (x0.8) and goes to its 1950 us ceiling, trip at 12 s."""
    t = np.round(np.arange(0.0, 12.0 + 1e-9, 0.1), 3)
    c1 = np.where(t < 8.0, 1739.0, 1950.0)
    rcou = _rcou(t, c1, np.where(t < 8.0, 1739.0, 1745.0))
    rt = np.round(np.arange(0.0, 12.0 + 1e-9, 0.02), 3)
    rows = pd.DataFrame({"t": rt, "cmd_thrust": np.where(rt < law_from, 0.6, 0.9)})
    ev = [{"t_s": 8.0, "params": {"SIM_ENGINE_MUL": 0.8, "SIM_ENGINE_FAIL": 1}, "t_applied": 8.0,
           "params_sent": {"SIM_ENGINE_MUL": 0.8, "SIM_ENGINE_FAIL": 1}}]
    return rcou, rows, _manifest(ev, trip_t=12.0, fc_text=["   9.72 Potential Thrust Loss (1)"])


def test_failed_engine_ceiling_and_margin():
    s = {**BASE, "SIM_ENGINE_MUL": 0.8, "SIM_ENGINE_FAIL": 1.0}
    ceil, eff = dg.ceilings(s)
    assert ceil == 1950.0 and eff[0] == 1760.0 and list(eff[1:]) == [1950.0] * 3   # 1000 + 0.8 * 950
    d = dg.diagnose(*_motor_fault_run(), BASE)
    assert abs(d["ev0_margin_pwm"] - (1760.0 - 1739.0)) < 1e-9
    assert d["mot_sat_motor"] == 1 and d["mot_sat_first_s"] == 8.0
    assert d["fc_thrust_loss_s"] == 9.72


def test_cause_names_what_was_at_its_limit_and_which_came_first():
    d = dg.diagnose(*_motor_fault_run(law_from=10.5), BASE)
    assert d["cause"] == "motor_and_law_limit" and d["cause_motor"] == 1
    assert d["law_lim_first_s"] == 10.5 and d["mot_sat_first_s"] < d["law_lim_first_s"]
    assert "电机先到" in labels.cause_text(d)["zh"]
    d = dg.diagnose(*_motor_fault_run(law_from=99.0), BASE)          # the law never at its limit
    assert d["cause"] == "motor_limit" and d["law_lim_frac"] == 0.0 and math.isnan(d["law_lim_first_s"])
    assert labels.cause_text(d)["zh"].startswith("1 号电机输出到顶")


def test_law_limit_without_motor_ceiling():
    rcou, rows, man = _motor_fault_run(law_from=9.0)
    rcou["C1"] = 1800.0                                               # far below the 1950 us ceiling
    d = dg.diagnose(rcou, rows, man, BASE)
    assert d["cause"] == "law_limit" and d["cause_motor"] == 0 and d["mot_sat_frac"] == 0.0
    assert d["mot_sat_motor"] == 0 and math.isnan(d["mot_sat_first_s"])
    assert "电机并未到顶" in labels.cause_text(d)["zh"]


def test_ceiling_follows_mot_spin_max_set_by_an_event():
    """A thrust drop lowers MOT_SPIN_MAX at 8 s: 1800 us is at the new ceiling, not at the old one."""
    t = np.round(np.arange(0.0, 20.0 + 1e-9, 0.1), 3)
    rcou = _rcou(t, 1799.0, 1799.0)
    rows = pd.DataFrame({"t": t, "cmd_thrust": 0.7})
    ev = [{"t_s": 8.0, "derate": 0.85, "t_applied": 8.0, "params_sent": {"MOT_SPIN_MAX": 0.8008}}]
    d = dg.diagnose(rcou, rows, _manifest(ev, trip_t=20.0), BASE)
    assert d["mot_sat_first_s"] == 8.0 and abs(d["mot_sat_frac"] - 121 / 201) < 1e-9   # 8.0 .. 20.0 s
    assert abs(d["ev0_margin_pwm"] - (1800.8 - 1799.0)) < 1e-6 and d["cause"] == "motor_limit"
    ok = dg.diagnose(rcou, rows, _manifest(ev), BASE)                 # flew to the end: no cause
    assert ok["cause"] == "" and ok["cause_motor"] == 0


def test_no_trip_and_events_after_the_stop():
    rcou, rows, man = _motor_fault_run()
    man["loop"]["trip_t"], man["loop"]["trip"] = 6.0, TRIP            # stopped before the fault
    d = dg.diagnose(rcou, rows, man, BASE)
    assert math.isnan(d["ev0_margin_pwm"]) and d["mot_sat_frac"] == 0.0 and d["cause"] == ""


def test_law_limits_from_args_or_constructor():
    assert dg.law_thrust_limits({"law": "pd", "args": {}}) == (0.1, 0.9)
    assert dg.law_thrust_limits({"law": "pd", "args": {"thrust_limits": [0.2, 0.8]}}) == (0.2, 0.8)


def test_stored_diagnosis_is_reused_only_for_its_analysis_version():
    with tempfile.TemporaryDirectory() as tmp:
        rd = Path(tmp)
        (rd / dg.DIAG_FILE).write_text(json.dumps({"analysis_sha256": "aaa", "columns": {"cause": "motor_limit"}}))
        assert dg.load_or_diagnose(rd, "aaa") == {"cause": "motor_limit"}
        other = dg.load_or_diagnose(rd, "bbb")                        # no manifest / .BIN to compute it again
        assert set(other) == {"diag_error"} and "FileNotFoundError" in other["diag_error"]


def test_labels_for_the_viewer_and_overview():
    d = dg.diagnose(*_motor_fault_run(law_from=99.0), BASE)
    cs = labels.causes({"outcome": "trip", "pass": False}, [], {"trip": TRIP}, d)
    assert cs[0]["id"] == "trip:alt_low:motor_limit" and "电机输出到顶" in cs[0]["name"]["zh"]
    assert labels.causes({"outcome": "trip"}, [], {"trip": TRIP})[0]["id"] == "trip:alt_low"   # no diagnosis
    v = labels.verdict({"outcome": "trip", "pass": False, "landed": True}, [], {"trip": TRIP, "trip_t": 12.0}, [], d)
    assert "原因：1 号电机输出到顶" in v["detail"]["zh"]
    ctx = labels.Context({"name": "motor_fault", "task": {"type": "steps", "steps": [[0, 0, 0, 0]],
                                                          "events": [{"t_s": 8.0, "params": {"SIM_ENGINE_FAIL": 1}}]},
                          "metrics": {"band_m": 0.1, "final_window_s": 2.0}})
    assert ctx.value("mot_sat_motor", 0)["zh"] == "无" and ctx.value("mot_sat_motor", 1)["zh"] == "1 号"
    assert ctx.value("fc_thrust_loss_s", float("nan"))["zh"] == "没有发生"
    assert ctx.value("ev0_margin_pwm", 21.0)["zh"] == "21.0 µs"
    assert labels.cause_text({}) is None


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for f in fns:
        f()
        print("ok  ", f.__name__)
    print(f"{len(fns)} passed")
