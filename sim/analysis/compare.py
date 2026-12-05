"""Baseline vs candidate: two batches of the same suite compared task by task, as one page.

Only conditions flown in both batches are compared: tasks with runs in both and, within a task, the theta
points (mass, derate) flown in both. A task or theta point of one batch only (a batch flown with --only,
a partial sweep) is listed apart with its run count and enters no rate or mean, so both sides of every
number count runs of the same conditions.

For every task flown in both batches:
  pass rate     candidate - baseline, 95 % interval (Newcombe's hybrid score interval)
  stopped early  the same for the share of runs whose outer loop stopped early
  main metric    the task's headline (batch file: group `headline`) and every pass rule, over the runs
                 flown to the end: difference of the means, theta points weighted equally (each theta
                 point is compared with itself, so a law that is only flown at easy points gains
                 nothing), 95 % t interval with each batch's run-to-run spread pooled within theta
                 points (Welch).

A metric is judged against one run-to-run standard deviation of the baseline (sigma, the T5 rule,
tests/t5_repeatability.py; at least the metric's resolution):
  same      the whole 95 % interval lies within +-sigma: any difference is smaller than the scatter of
            single runs
  better    the interval lies below zero and the difference is larger than sigma (every metric with a
            pass bound is an error: lower is better)
  worse     the interval lies above zero, the difference larger than sigma
  slightly_better / slightly_worse   the interval excludes zero, but the difference is within sigma:
            real, smaller than the scatter of single runs
  unclear   none of these: the runs cannot tell (the usual result with few runs)
A rate is better / worse if its interval excludes zero, else unclear. A task's verdict comes from its
pass rate, stopped-early rate and main metric only (the other requirements are shown, as a reference:
each one tested is another 5 % chance of a "worse" by luck): worse if one of them is worse and none
better, better the other way round, mixed if both; slight if only slight differences are found, same if
the main metric is the same and nothing else differs, else unclear. With no true difference, about one
comparison in 15 still comes out better or worse (tests/test_unit_compare.py).

Seeds do not reproduce a flight (sitl-batch-policy), so runs are compared unpaired; the replay links
pair runs of the same task, theta point and seed only to look at them side by side.

Usage (WSL, venv active):
    python sim/analysis/compare.py results/suite_core results/suite_core__pd_noff
writes results/compare/<baseline>__vs__<candidate>/index.html (+ compare.js); open it in a browser.
The run links open the replay pages of the two batches (python sim/analysis/replay.py results/<batch>).
"""
from __future__ import annotations

import argparse
import json
import math
import os
import shutil
import sys
import time
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
if str(SIM) not in sys.path:
    sys.path.insert(0, str(SIM))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from scipy import stats  # noqa: E402

from analysis.family import rated_thrust, thrust_to_weight  # noqa: E402
from analysis import labels  # noqa: E402
from analysis.labels import L  # noqa: E402

PAGE = SIM / "analysis/compare.html"
RESULTS = SIM / "results"
Z = 1.959963984540054                      # two-sided 95 %
# below these a difference is irrelevant whatever the scatter (tests/t5_repeatability.py KEYS)
RESOLUTION = {"m": 0.002, "m·s": 0.02, "s": 0.05, "%": 0.5, "°": 0.1, "ms": 0.1}
DEFAULT_RESOLUTION = 1e-3
IGNORE = ("run.seed", "description")       # scenario keys that differ between runs by design


# ---------------------------------------------------------------- statistics

def wilson(k: int, n: int, z: float = Z) -> tuple[float, float]:
    if n == 0:
        return math.nan, math.nan
    p, d = k / n, 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def rate_diff(ka: int, na: int, kb: int, nb: int, higher_better: bool = True) -> dict:
    """Candidate rate kb/nb minus baseline ka/na, Newcombe's hybrid score interval (his method 10).

    verdict: better | worse | unclear | both_none (0 in both) | both_all (every run in both) | insufficient
    """
    out = {"ka": ka, "na": na, "kb": kb, "nb": nb}
    if not na or not nb:
        return {**out, "verdict": "insufficient"}
    pa, pb = ka / na, kb / nb
    la, ua = wilson(ka, na)
    lb, ub = wilson(kb, nb)
    d = pb - pa
    lo = d - math.sqrt((pb - lb) ** 2 + (ua - pa) ** 2)
    hi = d + math.sqrt((ub - pb) ** 2 + (pa - la) ** 2)
    if ka == 0 and kb == 0:
        v = "both_none"
    elif ka == na and kb == nb:
        v = "both_all"
    elif lo > 0:
        v = "better" if higher_better else "worse"
    elif hi < 0:
        v = "worse" if higher_better else "better"
    else:
        v = "unclear"
    return {**out, "pa": pa, "pb": pb, "diff": d, "lo": lo, "hi": hi, "verdict": v}


def mean_diff(cells: list[tuple[list, list]], resolution: float = DEFAULT_RESOLUTION) -> dict:
    """Candidate minus baseline of a metric where lower is better. cells: (baseline values, candidate
    values) per theta point; a theta point counts if both have a value there, all count equally.

    The run-to-run variance of each batch is pooled within theta points (the points differ on purpose);
    the interval is Welch's (Satterthwaite degrees of freedom). sigma = the baseline's run-to-run
    standard deviation, at least `resolution`: the margin for "same". mde = the smallest difference these
    runs would find four times out of five (two-sided 5 %, power 80 %).
    """
    clean = []
    for a, b in cells:
        a = np.asarray([v for v in a if labels.is_num(v)], float)
        b = np.asarray([v for v in b if labels.is_num(v)], float)
        clean.append((a, b))
    used = [(a, b) for a, b in clean if len(a) and len(b)]
    out = {"n_a": int(sum(len(a) for a, _ in clean)), "n_b": int(sum(len(b) for _, b in clean)),
           "n_a_used": int(sum(len(a) for a, _ in used)), "n_b_used": int(sum(len(b) for _, b in used)),
           "points": len(used), "points_all": len(clean)}
    if not used:
        return {**out, "verdict": "insufficient"}
    k = len(used)
    mean_a = float(np.mean([a.mean() for a, _ in used]))
    mean_b = float(np.mean([b.mean() for _, b in used]))
    out.update(mean_a=mean_a, mean_b=mean_b, diff=mean_b - mean_a)
    ss_a = sum(float(((a - a.mean()) ** 2).sum()) for a, _ in used)
    ss_b = sum(float(((b - b.mean()) ** 2).sum()) for _, b in used)
    df_a = sum(len(a) - 1 for a, _ in used)
    df_b = sum(len(b) - 1 for _, b in used)
    if df_a < 1 or df_b < 1:                         # no repeat within any theta point: no scatter known
        return {**out, "verdict": "insufficient"}
    var_a, var_b = ss_a / df_a, ss_b / df_b
    wa = var_a * sum(1 / len(a) for a, _ in used) / k ** 2
    wb = var_b * sum(1 / len(b) for _, b in used) / k ** 2
    se = math.sqrt(wa + wb)
    df = (wa + wb) ** 2 / (wa ** 2 / df_a + wb ** 2 / df_b) if wa + wb > 0 else float(df_a + df_b)
    t = float(stats.t.ppf(0.975, df))
    lo, hi = out["diff"] - t * se, out["diff"] + t * se
    sigma = max(math.sqrt(var_a), resolution)
    d = out["diff"]
    if -sigma <= lo and hi <= sigma:
        v = "same"
    elif hi < 0:
        v = "better" if d < -sigma else "slightly_better"     # real, but smaller than single runs scatter
    elif lo > 0:
        v = "worse" if d > sigma else "slightly_worse"
    else:
        v = "unclear"
    return {**out, "sd_a": math.sqrt(var_a), "sd_b": math.sqrt(var_b), "sigma": sigma, "se": se, "df": df,
            "lo": lo, "hi": hi, "mde": (t + float(stats.t.ppf(0.8, df))) * se, "verdict": v}


def task_verdict(pass_v: str, trip_v: str, main_v: str) -> str:
    """From the three numbers fixed in advance (pass rate, stopped early, main metric) only: every further
    requirement tested is one more chance of a "worse" by luck (5 % each), and a requirement that really
    got worse lowers the pass rate anyway."""
    vs = [pass_v, trip_v, main_v]
    worse, better = "worse" in vs, "better" in vs
    if worse and better:
        return "mixed"
    if worse:
        return "worse"
    if better:
        return "better"
    if any(v in ("slightly_worse", "slightly_better") for v in vs):
        return "slight"
    return "same" if main_v == "same" else "unclear"


# ---------------------------------------------------------------- runs

def _resolution(unit: str) -> float:
    return RESOLUTION.get(unit, DEFAULT_RESOLUTION)


def run_record(rd: str | Path, group: str, headline: str | None) -> dict:
    """What the comparison needs of one run: its theta point, its result, its headline value and the
    value of each pass rule (the largest of the matching metrics, as the headline)."""
    rd = Path(rd)
    man = json.loads((rd / "manifest.json").read_text())
    met = json.loads((rd / "metrics.json").read_text())
    summ, metrics, sc, loop = met["summary"], met["metrics"], man["scenario"], man.get("loop") or {}
    completed = bool(summ.get("completed", summ.get("outcome") == "ok"))
    chk = labels.checks(sc, metrics, completed, loop.get("trip_t"))
    rules = {}
    for pat in sc.get("pass") or {}:
        rows = [c for c in chk if c["rule"] == pat]
        rules[pat] = {"v": labels.headline_value(metrics, pat), "ok": bool(rows) and all(c["status"] == "ok" for c in rows)}
    hp = headline or next(iter(sc.get("pass") or {}), "iae_m_s")
    return {"id": man["run_id"], "group": group, "mass_kg": sc["vehicle"]["mass_kg"], "derate": sc["vehicle"]["derate"],
            "seed": man.get("seed"), "state": labels.verdict(summ, chk, loop)["state"], "completed": completed,
            "landed": summ.get("landed"), "hv": labels.headline_value(metrics, hp), "rules": rules, "sc": sc, "hp": hp}


def load_batch(bd: Path) -> dict:
    info = json.loads((bd / "batch.json").read_text())
    df = pd.read_csv(bd / "runs.csv")
    heads = {g["label"]: g.get("headline") for g in info["groups"]}
    runs, errors = [], []
    for _, row in df.iterrows():
        g, rd = row["group"], row.get("run_dir")
        try:
            runs.append(run_record(rd, g, heads.get(g)))
        except Exception as e:                       # a run without usable files counts as failed to run
            errors.append({"run_dir": str(rd), "error": repr(e)})
            runs.append({"id": str(row.get("run_id")), "group": g, "mass_kg": float(row["vehicle.mass_kg"]),
                         "derate": float(row["vehicle.derate"]), "seed": row.get("run.seed"), "state": "error",
                         "completed": False, "landed": None, "hv": None, "rules": {}, "sc": None, "hp": heads.get(g)})
    flown = {r["group"] for r in runs}
    declared = [g["label"] for g in info["groups"]]
    # A batch flown with --only, or stopped early, declares groups it has no runs of: those are not tasks
    # of this batch, or the comparison would count them (with 0 runs) as common tasks.
    return {"name": info["name"], "dir": bd, "info": info, "order": [g for g in declared if g in flown],
            "not_flown": [g for g in declared if g not in flown], "runs": runs, "errors": errors}


# ---------------------------------------------------------------- what differs between the batches

def _flat(d, pre=""):
    for k, v in (d or {}).items():
        if isinstance(v, dict):
            yield from _flat(v, pre + k + ".")
        else:
            yield pre + k, json.dumps(v, sort_keys=True)


def differences(pairs: list[tuple[str, dict, dict]]) -> dict:
    """(group, baseline scenario, candidate scenario) per task -> the settings that differ, in words
    (group_attrs) and raw (every scenario key)."""
    words, raw = [], {}
    for g, sa, sb in pairs:
        if sa is None or sb is None:
            continue
        ga, gb = labels.group_attrs(sa), labels.group_attrs(sb)
        for k in ga:
            if ga[k] != gb[k]:
                item = {"key": k, "name": labels.ATTRS.get(k, labels.same(k)), "a": ga[k], "b": gb[k]}
                hit = next((w for w in words if {x: w[x] for x in ("key", "a", "b")} == {x: item[x] for x in ("key", "a", "b")}), None)
                if hit:
                    hit["groups"].append(g)
                else:
                    words.append({**item, "groups": [g]})
        fa, fb = dict(_flat(sa)), dict(_flat(sb))
        for k in sorted(set(fa) | set(fb)):
            if k not in IGNORE and fa.get(k) != fb.get(k):
                raw.setdefault(k, {"key": k, "a": fa.get(k, "—"), "b": fb.get(k, "—"), "groups": []})["groups"].append(g)
    return {"words": words, "raw": list(raw.values())}


def versions(ia: dict, ib: dict) -> list[dict]:
    """Notes on code that is not the same in both batches: then a difference may come from it."""
    out = []
    fa, fb = (ia.get("flight") or {}), (ib.get("flight") or {})
    if fa.get("sha256") and fb.get("sha256") and fa["sha256"] != fb["sha256"]:
        files = sorted(k for k in set(fa.get("files") or {}) | set(fb.get("files") or {})
                       if (fa.get("files") or {}).get(k) != (fb.get("files") or {}).get(k))
        out.append(labels.fill(L("两批用的飞行代码不同（{f}）。如果这不是要比较的改动，差异也可能来自它。",
                                 "The two batches flew different code ({f}). Unless that is the change under test, a difference may come from it."),
                               f=", ".join(files) or "?"))
    aa, ab = (ia.get("ardupilot") or {}), (ib.get("ardupilot") or {})
    if aa.get("binary_sha256") and ab.get("binary_sha256") and aa["binary_sha256"] != ab["binary_sha256"]:
        out.append(L("两批用的 ArduPilot 固件不同。", "The two batches used different ArduPilot firmware."))
    return out


# ---------------------------------------------------------------- the comparison

def _vals(rs, f):
    return [f(r) for r in rs if r["completed"] and labels.is_num(f(r))]


def _run_out(r: dict) -> dict:
    return {"id": r["id"], "seed": r["seed"], "state": r["state"], "hv": r["hv"] if r["completed"] else None}


def _theta(r: dict) -> tuple:
    return (r["mass_kg"], r["derate"])


def _cell_count(rs: list[dict]) -> dict:
    return {"runs": len(rs), "pass": sum(r["state"] == "pass" for r in rs), "trip": sum(r["state"] == "trip" for r in rs)}


def _order_out(X: dict, Y: dict) -> list[dict]:
    """Tasks X has runs of and Y has none: listed apart, with what X flew of them."""
    return [{"group": g, **_cell_count([r for r in X["runs"] if r["group"] == g])}
            for g in X["order"] if g not in Y["order"]]


def compare(A: dict, B: dict) -> dict:
    """Only what both batches flew is compared: tasks with runs in both, and within a task the theta
    points (mass, derate) flown in both. Everything else (a task or a theta point of one batch only) is
    listed apart with its run count and left out of every rate and mean, so the two sides always count
    runs of the same conditions."""
    common = [g for g in A["order"] if g in B["order"]]
    tasks, pairs, cells_a, cells_b = [], [], [], []
    first = lambda rs: next((r for r in rs if r["sc"]), None)          # noqa: E731
    titles = labels.group_titles({g: {"name": first(r for r in A["runs"] if r["group"] == g)["sc"]["name"],
                                      "attrs": labels.group_attrs(first(r for r in A["runs"] if r["group"] == g)["sc"])}
                                  for g in common if first(r for r in A["runs"] if r["group"] == g)})
    unmatched = []
    for g in common:
        ga = [r for r in A["runs"] if r["group"] == g]
        gb = [r for r in B["runs"] if r["group"] == g]
        both = {_theta(r) for r in ga} & {_theta(r) for r in gb}
        at = lambda rs, th: [r for r in rs if _theta(r) == th]      # noqa: E731
        only = {side: [{"mass_kg": th[0], "derate": th[1], **_cell_count(at(rs, th))}
                       for th in sorted({_theta(r) for r in rs} - both, key=lambda t: (-t[1], t[0]))]
                for side, rs in (("a", ga), ("b", gb))}
        ra = [r for r in ga if _theta(r) in both]
        rb = [r for r in gb if _theta(r) in both]
        fa, fb = first(ra), first(rb)
        if not fa or not fb:                           # no theta point in common (or no usable run)
            unmatched.append({"group": g, "a": _cell_count(ga), "b": _cell_count(gb)})
            continue
        sa, sb = fa["sc"], fb["sc"]
        pairs.append((g, sa, sb))
        cells_a += ra
        cells_b += rb
        thetas = sorted(both, key=lambda t: (-t[1], t[0]))
        head = labels.headline_info(sa, fa["hp"])
        main = mean_diff([(_vals(at(ra, th), lambda r: r["hv"]), _vals(at(rb, th), lambda r: r["hv"])) for th in thetas],
                         _resolution(head["unit"]))
        rules = []
        for pat, ub in (sa.get("pass") or {}).items():
            hi = labels.headline_info(sa, pat)
            get = lambda r, p=pat: (r["rules"].get(p) or {}).get("v")                # noqa: E731
            done_a, done_b = [r for r in ra if r["completed"]], [r for r in rb if r["completed"]]
            rules.append({"rule": pat, "name": hi["name"], "help": hi["help"], "unit": hi["unit"], "scale": hi["scale"],
                          "bound": ub, "bound_text": hi["bound_text"], "headline": pat == fa["hp"],
                          "missed_a": [sum(not (r["rules"].get(pat) or {}).get("ok") for r in done_a), len(done_a)],
                          "missed_b": [sum(not (r["rules"].get(pat) or {}).get("ok") for r in done_b), len(done_b)],
                          "metric": mean_diff([(_vals(at(ra, th), get), _vals(at(rb, th), get)) for th in thetas],
                                              _resolution(hi["unit"]))})
        pas = rate_diff(sum(r["state"] == "pass" for r in ra), len(ra), sum(r["state"] == "pass" for r in rb), len(rb))
        trp = rate_diff(sum(r["state"] == "trip" for r in ra), len(ra), sum(r["state"] == "trip" for r in rb), len(rb),
                        higher_better=False)
        same_bounds = (sa.get("pass") or {}) == (sb.get("pass") or {})
        tasks.append({"group": g, "title": titles.get(g, labels.task_title(g)), "summary": labels.summary(sa),
                      "headline": head, "pass": pas, "trip": trp, "main": main, "rules": rules,
                      "same_bounds": same_bounds, "points_only": only,
                      "verdict": task_verdict(pas["verdict"], trp["verdict"], main["verdict"]),
                      "points": [{"mass_kg": th[0], "derate": th[1], "tw": thrust_to_weight(*th), "a": [_run_out(r) for r in sorted(at(ra, th), key=lambda r: r["seed"] or 0)],
                                  "b": [_run_out(r) for r in sorted(at(rb, th), key=lambda r: r["seed"] or 0)]} for th in thetas]})
    ra, rb = cells_a, cells_b                          # the runs of the (task, theta point) cells of both
    law = lambda X: next((labels.group_attrs(r["sc"])["law"] for r in X["runs"] if r["sc"]), None)   # noqa: E731
    return {
        "made": time.strftime("%Y-%m-%d %H:%M"), "tmax_n": rated_thrust(),
        "a": {"name": A["name"], "law": law(A), "runs": len(A["runs"]), "compared": len(ra),
              "not_flown": A.get("not_flown", []), "overrides": A["info"].get("overrides") or {}},
        "b": {"name": B["name"], "law": law(B), "runs": len(B["runs"]), "compared": len(rb),
              "not_flown": B.get("not_flown", []), "overrides": B["info"].get("overrides") or {}},
        "only_a": _order_out(A, B), "only_b": _order_out(B, A), "unmatched": unmatched,
        "differences": differences(pairs), "versions": versions(A["info"], B["info"]),
        "overall": {"pass": rate_diff(sum(r["state"] == "pass" for r in ra), len(ra), sum(r["state"] == "pass" for r in rb), len(rb)),
                    "trip": rate_diff(sum(r["state"] == "trip" for r in ra), len(ra), sum(r["state"] == "trip" for r in rb), len(rb),
                                      higher_better=False),
                    "error": [sum(r["state"] == "error" for r in ra), sum(r["state"] == "error" for r in rb)]},
        "tasks": tasks,
    }


def _clean(o):
    """NaN / inf -> null, numpy scalars -> Python: valid JSON."""
    if isinstance(o, dict):
        return {k: _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (float, np.floating)):
        return float(o) if math.isfinite(o) else None
    return o


def write(cmp: dict, out: Path, A: dict, B: dict) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    rel = lambda X: os.path.relpath(X["dir"] / "replay", out).replace(os.sep, "/") + "/"       # noqa: E731
    cmp["a"]["replay"] = rel(A) if (A["dir"] / "replay/index.js").exists() else None
    cmp["b"]["replay"] = rel(B) if (B["dir"] / "replay/index.js").exists() else None
    (out / "compare.js").write_text("window.COMPARE = " + json.dumps(_clean(cmp), ensure_ascii=False, separators=(",", ":"))
                                    + ";\n", encoding="utf-8")
    shutil.copyfile(PAGE, out / "index.html")
    return out / "index.html"


def main() -> int:
    ap = argparse.ArgumentParser(description="compare two batches of the same suite (baseline, candidate)")
    ap.add_argument("baseline", help="results/<batch> folder of the baseline")
    ap.add_argument("candidate", help="results/<batch> folder of the candidate")
    ap.add_argument("--out", help="output folder (default results/compare/<baseline>__vs__<candidate>)")
    a = ap.parse_args()
    A, B = load_batch(Path(a.baseline)), load_batch(Path(a.candidate))
    out = Path(a.out) if a.out else RESULTS / "compare" / f"{A['name']}__vs__{B['name']}"
    cmp = compare(A, B)
    page = write(cmp, out, A, B)
    o = cmp["overall"]["pass"]
    print(f"compared: baseline {cmp['a']['compared']}/{cmp['a']['runs']} runs, candidate {cmp['b']['compared']}/{cmp['b']['runs']}"
          f" (common task x theta cells); overall pass {o['ka']}/{o['na']} -> {o['kb']}/{o['nb']}")
    for side, key in (("baseline", "only_a"), ("candidate", "only_b")):
        for x in cmp[key]:
            print(f"  only in the {side}: {x['group']} ({x['runs']} runs, {x['pass']} passed), not compared")
    for x in cmp["unmatched"]:
        print(f"  {x['group']}: no theta point flown in both, not compared")
    for t in cmp["tasks"]:
        for side, xs in t["points_only"].items():
            for x in xs:
                print(f"  {t['group']}: {x['mass_kg']} kg / {x['derate']:g} only in the {'baseline' if side == 'a' else 'candidate'}"
                      f" ({x['runs']} runs), not compared")
    for t in cmp["tasks"]:
        m = t["main"]
        print(f"{t['group']:14s} {t['verdict']:8s} pass {t['pass']['ka']}/{t['pass']['na']} -> {t['pass']['kb']}/{t['pass']['nb']}"
              f" ({t['pass']['verdict']}); main {m.get('mean_a', float('nan')):.4g} -> {m.get('mean_b', float('nan')):.4g}"
              f" [{m.get('lo', float('nan')):+.3g}, {m.get('hi', float('nan')):+.3g}] sigma {m.get('sigma', float('nan')):.3g} ({m['verdict']})")
    errs = A["errors"] + B["errors"]
    if errs:
        print(json.dumps(errs, indent=2))
    print(f"open {page}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
