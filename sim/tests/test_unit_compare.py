"""Unit checks of the baseline / candidate comparison (analysis/compare.py); no SITL.

    python -m pytest sim/tests/test_unit_compare.py        or        python sim/tests/test_unit_compare.py

What they guard: the intervals are the published ones, a verdict says only what the runs can show (few
runs -> "can't tell", never "same"), theta points weigh equally, the page data is valid JSON, and only
conditions flown in both batches are counted (a task or theta point of one batch only is listed apart).
"""
from __future__ import annotations

import copy
import json
import math
import sys
import tempfile
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(SIM / "tests"))

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

from analysis import compare as C  # noqa: E402
from test_unit_labels import scenario  # noqa: E402


def close(a, b, tol=5e-4):
    return abs(a - b) <= tol


def test_rate_interval_is_newcombes():
    # Newcombe (1998), Stat Med 17:873, example (a): 56/70 vs 48/80, method 10 -> 0.0524 .. 0.3339
    r = C.rate_diff(48, 80, 56, 70)
    assert close(r["diff"], 0.2) and close(r["lo"], 0.0524) and close(r["hi"], 0.3339), r
    assert r["verdict"] == "better"


def test_rate_verdicts():
    assert C.rate_diff(15, 18, 0, 18)["verdict"] == "worse"
    assert C.rate_diff(14, 18, 15, 18)["verdict"] == "unclear"          # 1 run more is not a finding
    assert C.rate_diff(0, 18, 0, 18)["verdict"] == "both_none"
    assert C.rate_diff(18, 18, 18, 18)["verdict"] == "both_all"
    assert C.rate_diff(0, 18, 9, 18, higher_better=False)["verdict"] == "worse"   # stopping early more often
    assert C.rate_diff(0, 0, 3, 18)["verdict"] == "insufficient"


def _cells(rng, n, shifts, sd=1.0, mu=(0.0, 5.0, 10.0), nb=None):
    """theta points with very different levels (mu), the candidate shifted by `shifts`."""
    nb = nb or n
    return [(list(m + sd * rng.standard_normal(n)), list(m + s + sd * rng.standard_normal(nb))) for m, s in zip(mu, shifts)]


def test_metric_verdicts():
    rng = np.random.default_rng(1)
    assert C.mean_diff(_cells(rng, 60, (0, 0, 0)))["verdict"] == "same"
    assert C.mean_diff(_cells(rng, 30, (3, 3, 3)))["verdict"] == "worse"
    assert C.mean_diff(_cells(rng, 30, (-3, -3, -3)))["verdict"] == "better"
    # a real shift of half a sigma, measured tightly: inside +-sigma, so "same" (the T5 rule) ...
    assert C.mean_diff(_cells(rng, 3000, (0.5, 0.5, 0.5)))["verdict"] == "same"
    # ... and a shift just under sigma whose interval reaches past it: found, but smaller than the scatter
    z = stats.norm.ppf((np.arange(40) + 0.5) / 40)                  # a fixed sample, no draw luck
    sd = z.std(ddof=1)
    m = C.mean_diff([(list(mu + z), list(mu + z + 0.95 * sd)) for mu in (0.0, 5.0, 10.0)])
    assert m["verdict"] == "slightly_worse" and m["lo"] > 0 and m["diff"] < m["sigma"] < m["hi"], m
    # 3 runs at each of 6 points, no true difference (the core suite's design): "same" or "can't tell";
    # a better / worse by luck about as often as the 5 % the interval allows (here 7 %, 28 of 400)
    mu = (0.0, 2.0, 4.0, 6.0, 8.0, 10.0)
    few = [C.mean_diff(_cells(np.random.default_rng(s), 3, (0,) * 6, mu=mu))["verdict"] for s in range(400)]
    luck = sum(v in ("better", "worse", "slightly_better", "slightly_worse") for v in few) / len(few)
    assert 0.02 <= luck <= 0.09, (luck, {v: few.count(v) for v in set(few)})
    # 1 run per point and side less: the scatter is barely known, "same" is rare
    fewer = [C.mean_diff(_cells(np.random.default_rng(s), 2, (0,) * 3))["verdict"] for s in range(200)]
    assert fewer.count("same") / len(fewer) < 0.15 and fewer.count("unclear") / len(fewer) > 0.75, {v: fewer.count(v) for v in set(fewer)}
    one = C.mean_diff([([1.0], [2.0]), ([3.0], [4.0])])               # no repeat: no scatter, no verdict
    assert one["verdict"] == "insufficient" and close(one["diff"], 1.0)
    assert C.mean_diff([([], [1.0, 2.0])])["verdict"] == "insufficient"


def test_metric_interval_matches_welch_for_one_point():
    rng = np.random.default_rng(2)
    a, b = list(rng.normal(0, 1, 12)), list(rng.normal(0.4, 2, 9))
    m = C.mean_diff([(a, b)])
    lo, hi = stats.ttest_ind(b, a, equal_var=False).confidence_interval(0.95)
    assert close(m["lo"], lo, 1e-9) and close(m["hi"], hi, 1e-9)


def test_theta_points_weigh_equally():
    # the candidate flew mostly the easy point: a pooled mean would call it better, per point it is the same
    a = [([0.0, 0.1, -0.1, 0.05], [0.0, 0.1, -0.1, 0.0, 0.05, -0.05, 0.02, -0.02]),
         ([10.0, 10.1, 9.9, 10.05], [10.0, 9.95])]
    m = C.mean_diff(a)
    assert abs(m["diff"]) < 0.05, m
    pooled = np.mean(a[0][1] + a[1][1]) - np.mean(a[0][0] + a[1][0])
    assert pooled < -3                                              # what the naive mean would say


def test_task_verdict():
    assert C.task_verdict("worse", "unclear", "worse") == "worse"
    assert C.task_verdict("both_none", "better", "unclear") == "better"
    assert C.task_verdict("worse", "unclear", "better") == "mixed"
    assert C.task_verdict("both_none", "unclear", "slightly_worse") == "slight"
    assert C.task_verdict("unclear", "unclear", "same") == "same"
    assert C.task_verdict("unclear", "unclear", "unclear") == "unclear"


def _run(i, sc, mass, seed, v, state="pass"):
    done = state in ("pass", "fail")
    return {"id": f"circle__m{mass}_s{seed}", "group": "circle", "mass_kg": mass, "derate": 1.0, "seed": seed,
            "state": state, "completed": done, "landed": True, "hv": v if done else None, "sc": sc, "hp": "traj_rms_m",
            "rules": {p: {"v": v if p == "traj_rms_m" else 0.1, "ok": state == "pass"} for p in sc["pass"]}}


def test_compare_end_to_end():
    sa = scenario("circle.yaml")
    sb = copy.deepcopy(sa)
    sb["controller"].setdefault("args", {})["feedforward"] = False
    sb["run"]["seed"] = 99                                          # differs by design: not reported
    rng = np.random.default_rng(3)
    A = {"name": "base", "order": ["circle"], "info": {"overrides": {}}, "errors": [],
         "runs": [_run(i, sa, m, s, 0.23 + 0.02 * rng.standard_normal()) for i, (m, s) in
                  enumerate((m, s) for m in (1.2, 1.4, 1.6) for s in (1, 2, 3))]}
    B = {"name": "cand", "order": ["circle", "push"], "info": {"overrides": {"controller.args.feedforward": False}},
         "errors": [], "runs": [_run(i, sb, m, s, 1.5 + 0.05 * rng.standard_normal(), "fail") for i, (m, s) in
                                enumerate((m, s) for m in (1.2, 1.4, 1.6) for s in (1, 2, 3))]}
    B["runs"][0]["state"] = "trip"
    B["runs"][0]["completed"] = False
    out = C.compare(A, B)
    t = out["tasks"][0]
    assert t["verdict"] == "worse" and t["main"]["verdict"] == "worse" and t["pass"]["verdict"] == "worse"
    assert t["main"]["n_b_used"] == 8                                # the run that stopped early is left out
    assert [len(p["a"]) for p in t["points"]] == [3, 3, 3]
    assert [round(p["tw"], 2) for p in t["points"]] == [2.0, 1.71, 1.5]    # x axis of the robustness curve
    assert [x["group"] for x in out["only_b"]] == ["push"] and out["only_a"] == []
    w = out["differences"]["words"]
    assert [x["key"] for x in w] == ["law"] and "无前馈" in w[0]["b"]["zh"] and "带前馈" in w[0]["a"]["zh"]
    assert [r["key"] for r in out["differences"]["raw"]] == ["controller.args.feedforward"]
    rule = next(r for r in t["rules"] if r["rule"] == "traj_rms_m")
    assert rule["headline"] and rule["missed_a"] == [0, 9] and rule["missed_b"] == [8, 8]
    s = json.dumps(C._clean(out), allow_nan=False)                     # NaN -> null: valid JSON for the page
    assert "NaN" not in s and math.isfinite(t["main"]["sigma"])


def test_thrust_to_weight_orders_the_family():
    from airframes.make_airframe import G
    from analysis.family import rated_thrust, thrust_to_weight
    assert close(thrust_to_weight(1.4), rated_thrust() / (1.4 * G), 1e-12)
    pts = [(m, d) for d in (1.0, 0.85) for m in (1.2, 1.4, 1.6)]
    tw = {p: thrust_to_weight(*p) for p in pts}
    assert max(tw, key=tw.get) == (1.2, 1.0) and min(tw, key=tw.get) == (1.6, 0.85)
    assert abs(tw[(1.4, 1.0)] - tw[(1.2, 0.85)]) < 0.02             # the near-equal pair the curves rely on


def test_robustness_chart_code_is_the_same_in_both_pages():
    # the pages are self-contained, so the chart code is copied; a fix in one must reach the other
    key = "// ------------------------------------------------------------------ robustness curve"
    ov = (SIM / "analysis/overview.html").read_text(encoding="utf-8").replace("\r\n", "\n")
    cp = (SIM / "analysis/compare.html").read_text(encoding="utf-8").replace("\r\n", "\n")
    block = ov[ov.index(key):ov.index("// one chart per task")]
    assert len(block) > 2000 and block in cp


def test_versions_note_names_the_files():
    fa = {"flight": {"sha256": "1", "files": {"client/laws.py": "a", "sakr3.py": "x"}}}
    fb = {"flight": {"sha256": "2", "files": {"client/laws.py": "b", "sakr3.py": "x"}}}
    v = C.versions(fa, fb)
    assert len(v) == 1 and "client/laws.py" in v[0]["zh"] and "sakr3.py" not in v[0]["en"]
    assert C.versions(fa, fa) == []


def _cell_runs(group, sc, mass, derate, seeds, v, state="pass"):
    return [{"id": f"{group}__m{mass}_d{derate:g}_s{s}", "group": group, "mass_kg": mass, "derate": derate, "seed": s,
             "state": state, "completed": True, "landed": True, "hv": v, "sc": sc, "hp": "traj_rms_m",
             "rules": {p: {"v": v if p == "traj_rms_m" else 0.1, "ok": state == "pass"} for p in sc["pass"]}}
            for s in seeds]


def test_partial_batch_compares_only_the_common_cells():
    # baseline: circle at 3 masses (full thrust) + 1.4 kg at 85 % (all failing), and a push task;
    # candidate: circle at 1.2 / 1.4 kg full thrust only, push declared but not flown (--only)
    sc = scenario("circle.yaml")
    A = {"name": "old", "order": ["circle", "push"], "not_flown": [], "info": {"overrides": {}}, "errors": [],
         "runs": (_cell_runs("circle", sc, 1.2, 1.0, (1, 2, 3), 0.20) + _cell_runs("circle", sc, 1.4, 1.0, (1, 2, 3), 0.21)
                  + _cell_runs("circle", sc, 1.6, 1.0, (1, 2, 3), 0.24) + _cell_runs("circle", sc, 1.4, 0.85, (1, 2, 3), 0.40, "fail")
                  + _cell_runs("push", sc, 1.4, 1.0, (1, 2, 3), 0.5, "fail"))}
    B = {"name": "new", "order": ["circle"], "not_flown": ["push"], "info": {"overrides": {}}, "errors": [],
         "runs": _cell_runs("circle", sc, 1.2, 1.0, (1, 2), 0.19) + _cell_runs("circle", sc, 1.4, 1.0, (1, 2), 0.20, "fail")}
    out = C.compare(A, B)
    t = out["tasks"][0]
    assert (t["pass"]["ka"], t["pass"]["na"], t["pass"]["kb"], t["pass"]["nb"]) == (6, 6, 2, 4)   # 1.2 / 1.4 kg full only
    o = out["overall"]["pass"]
    assert (o["ka"], o["na"], o["kb"], o["nb"]) == (6, 6, 2, 4)                  # push and the extra points left out
    assert [(p["mass_kg"], p["derate"]) for p in t["points"]] == [(1.2, 1.0), (1.4, 1.0)]
    assert [(x["mass_kg"], x["derate"], x["runs"], x["pass"]) for x in t["points_only"]["a"]] == [(1.6, 1.0, 3, 3), (1.4, 0.85, 3, 0)]
    assert t["points_only"]["b"] == []
    assert out["only_a"] == [{"group": "push", "runs": 3, "pass": 0, "trip": 0}] and out["only_b"] == []
    assert (out["a"]["compared"], out["a"]["runs"], out["b"]["compared"], out["b"]["runs"]) == (6, 15, 4, 4)
    assert out["b"]["not_flown"] == ["push"]
    assert t["main"]["points"] == 2 and t["main"]["n_a_used"] == 6


def test_task_without_a_common_theta_point_is_not_compared():
    sc = scenario("circle.yaml")
    A = {"name": "a", "order": ["circle"], "info": {"overrides": {}}, "errors": [], "runs": _cell_runs("circle", sc, 1.2, 1.0, (1, 2), 0.2)}
    B = {"name": "b", "order": ["circle"], "info": {"overrides": {}}, "errors": [], "runs": _cell_runs("circle", sc, 1.6, 1.0, (1, 2), 0.3)}
    out = C.compare(A, B)
    assert out["tasks"] == [] and out["unmatched"][0]["group"] == "circle"
    assert out["overall"]["pass"]["verdict"] == "insufficient" and (out["a"]["compared"], out["b"]["compared"]) == (0, 0)


def test_load_batch_drops_declared_groups_without_runs():
    d = Path(tempfile.mkdtemp())
    (d / "batch.json").write_text(json.dumps({"name": "part", "groups": [{"label": "flow"}, {"label": "gps"}]}))
    (d / "runs.csv").write_text("group,run_id,run_dir,vehicle.mass_kg,vehicle.derate,run.seed" + chr(10)
                                + f"flow,flow__s1,{d / 'missing'},1.4,1.0,1" + chr(10))
    X = C.load_batch(d)                          # the run's files are missing: it counts as an error run
    assert X["order"] == ["flow"] and X["not_flown"] == ["gps"] and X["runs"][0]["state"] == "error"


M4 = SIM / "results/m4_profiles"


def test_m4_profiles_against_a_flow_only_copy():
    # acceptance on real data (skipped where the batch or its run folders are not on this machine): the
    # baseline is m4_profiles as flown (groups flow, flow_full_1x, gps), the candidate the same batch as if
    # flown with --only 'flow__*' (its batch.json still declares all three groups)
    if not (M4 / "runs.csv").exists():
        print("     (skipped: m4_profiles results not here)")
        return
    import pandas as pd
    df = pd.read_csv(M4 / "runs.csv")
    if not Path(df.run_dir.iloc[0]).exists():
        print("     (skipped: run folders not on this machine)")
        return
    d = Path(tempfile.mkdtemp())
    (d / "batch.json").write_text((M4 / "batch.json").read_text())
    df[df.group == "flow"].to_csv(d / "runs.csv", index=False)
    out = C.compare(C.load_batch(M4), C.load_batch(d))
    k = int(df[df.group == "flow"]["pass"].sum())
    o = out["overall"]["pass"]
    assert (o["ka"], o["na"], o["kb"], o["nb"]) == (k, 60, k, 60)
    assert [t["group"] for t in out["tasks"]] == ["flow"]
    assert [(x["group"], x["runs"]) for x in out["only_a"]] == [("flow_full_1x", 60), ("gps", 60)]
    assert out["only_b"] == [] and (out["a"]["compared"], out["b"]["compared"]) == (60, 60)


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for f in fns:
        f()
        print("ok  ", f.__name__)
    print(f"{len(fns)} passed")
