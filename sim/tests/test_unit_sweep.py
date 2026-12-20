"""Unit checks of the thrust-to-weight sweep design and of paired `points` in batch files; no SITL.

    python -m pytest sim/tests/test_unit_sweep.py        or        python sim/tests/test_unit_sweep.py

What they guard: the two arms fly exactly the same points and seeds and differ only in the hover thrust
the law is told; the values told in arm B are the airframe model's; adding `points` changed no run of the
batches flown before (their run ids, hence --resume, stay the same).
"""
from __future__ import annotations

import sys
import tempfile
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))

import pandas as pd  # noqa: E402

from airframes.make_airframe import fc_voltage_ratio, predicted_hover_throttle, spin_max_for_derate  # noqa: E402
from analysis.family import thrust_to_weight  # noqa: E402
from analysis import labels  # noqa: E402
from runner.scenario import expand_batch  # noqa: E402

BATCHES = SIM / "scenarios/batches"
HOVER_V = 12.248         # hover voltage of 1.4 kg in T2/T3 (results/m1_hover_family.csv)
HOVER_VR = 12.340        # its resting-voltage estimate, used by the FC's voltage compensation
PAIRS = {  # arm A, arm B, the run id of arm B's first run
    "sweep": ("sweep_tw", "sweep_tw__prior", "circle__d1_ht0.566_s1"),
}


def _key(s):
    return s.group, s.scenario["vehicle"]["mass_kg"], s.scenario["vehicle"]["derate"], s.scenario["run"]["seed"]


def test_arms_fly_the_same_points():
    for na, nb, first_b in PAIRS.values():
        _, a = expand_batch(BATCHES / f"{na}.yaml")
        _, b = expand_batch(BATCHES / f"{nb}.yaml")
        assert len(a) == len(b) == 13 * 4 + 13 * 6
        assert sorted(map(_key, a)) == sorted(map(_key, b))
        assert {s.scenario["controller"]["hover_thrust"] for s in a} == {"fc"}
        sa = {_key(s): s.scenario for s in a}
        for s in b:                                   # nothing but the hover thrust differs
            other = dict(sa[_key(s)], controller=dict(sa[_key(s)]["controller"], hover_thrust=s.scenario["controller"]["hover_thrust"]))
            assert other == s.scenario, s.run_id
        assert b[0].run_id == first_b and a[0].run_id == "circle__d1_s1"


def test_prior_is_the_model_hover_thrust():
    _, b = expand_batch(BATCHES / "sweep_tw__prior.yaml")
    for s in b:
        d = s.scenario["vehicle"]["derate"]
        want = predicted_hover_throttle(1.4, HOVER_V, round(spin_max_for_derate(d), 4) if d < 1 else None,
                                        fc_volt_ratio=fc_voltage_ratio(HOVER_VR))
        assert abs(s.scenario["controller"]["hover_thrust"] - want) < 0.0006, (d, want)


def test_grid_spans_the_failures_and_meets_the_suite():
    _, a = expand_batch(BATCHES / "sweep_tw.yaml")
    tw = sorted({round(thrust_to_weight(1.4, s.scenario["vehicle"]["derate"]), 3) for s in a}, reverse=True)
    assert len(tw) == 13 and tw[0] > 1.70 and tw[-1] < 1.21                     # past both failures seen
    steps = [x - y for x, y in zip(tw, tw[1:])]
    assert max(steps) - min(steps) < 0.002                                    # evenly spaced
    for m, d in ((1.6, 1.0), (1.6, 0.85)):                                    # the suite's 1.6 kg points
        assert min(abs(x - thrust_to_weight(m, d)) for x in tw) < 0.012


def test_points_combine_with_the_sweep_and_refuse_clashes():
    def write(text):
        f = Path(tempfile.mkdtemp()) / "b.yaml"
        f.write_text(text.replace("TASK", str(SIM / "scenarios/tasks/circle.yaml")), encoding="utf-8")
        return f
    _, specs = expand_batch(write("name: t\nper_vehicle_settings: a test\ngroups:\n  - label: g\n    base: TASK\n"
                                  "    points: [{vehicle.derate: 0.9, controller.hover_thrust: 0.65}, {vehicle.derate: 0.8, controller.hover_thrust: 0.73}]\n"
                                  "    sweep: {run.seed: [1, 2]}\n"))
    assert [s.run_id for s in specs] == ["g__d0.9_ht0.65_s1", "g__d0.9_ht0.65_s2", "g__d0.8_ht0.73_s1", "g__d0.8_ht0.73_s2"]
    assert specs[2].scenario["controller"]["hover_thrust"] == 0.73 and specs[2].scenario["vehicle"]["derate"] == 0.8
    try:
        expand_batch(write("name: t\ngroups:\n  - label: g\n    base: TASK\n    points: [{run.seed: 1}]\n    sweep: {run.seed: [1, 2]}\n"))
    except ValueError as e:
        assert "both in points" in str(e)
    else:
        raise AssertionError("a key in points and in the sweep must be refused")


def test_batches_flown_before_keep_their_run_ids():
    for name in ("suite_core", "m4_profiles", "tasks_smoke", "sweep_tw", "sweep_tw__prior"):
        csv = SIM / "results" / name / "runs.csv"
        if not csv.exists():
            continue
        _, specs = expand_batch(BATCHES / f"{name}.yaml")
        assert {s.run_id for s in specs} == set(pd.read_csv(csv).run_id), name


def test_the_arms_are_named_apart():
    for na, nb, _ in PAIRS.values():
        _, a = expand_batch(BATCHES / f"{na}.yaml")
        _, b = expand_batch(BATCHES / f"{nb}.yaml")
        ga, gb = labels.group_attrs(a[0].scenario), labels.group_attrs(b[0].scenario)
        assert [k for k in ga if ga[k] != gb[k]] == ["prior"]
        assert "飞控参数" in ga["prior"]["zh"] and "场景" in gb["prior"]["zh"]


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for f in fns:
        f()
        print("ok  ", f.__name__)
    print(f"{len(fns)} passed")
