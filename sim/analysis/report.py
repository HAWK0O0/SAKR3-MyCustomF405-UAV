"""Report of flown episodes: SITL batches, ground sessions, fast-model tables, alone or side by side.

    python analysis/report.py indoor_check indoor_link [--out DIR] [--lang zh|en] [--group-by law,task,mass]
                              [--exclude GLOB] [--law-name pd=PD] [--workers 6]

Every argument is a batch name (~/uavsim_runs/<name>), a folder of runs or sessions, one run folder, one session,
one table (.csv[.gz], .npz), or a glob of any of these. Where results/<batch>/runs.csv exists it says which runs
were planned: a planned run without a folder is listed as failed, a folder that is not in it is left out (and named).

Writes into --out (default results/report/<first name>):
  report.html    one offline page, conclusion first
  report.md      the same tables
  groups.csv     one row per group: planned, completed, stopped, landed; mean, sd, worst over the completed runs
  runs.csv       one row per run with every metric of analysis/episode.py and how the run ended
  figures/       vector PDF and 300 dpi PNG, English, sized for a two-column paper (analysis/figures.py)

Groups: runs that share --group-by (any of law, task, mass, derate, variant, batch, seed). Unless --group-by is
given, the available thrust and the other conditions (link, state source, disturbances, limits) split a group as
soon as they differ, so nothing is averaged over different conditions unseen. Runs of different sources (SITL,
fast model, real vehicle) or with errors measured against different things never share a group.
Only completed runs enter mean, sd and worst. The others are listed with reason and time.
"""
from __future__ import annotations

import argparse
import fnmatch
import glob
import html
import json
import math
import re
import sys
import textwrap
from multiprocessing import Pool
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
if str(SIM) not in sys.path:
    sys.path.insert(0, str(SIM))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from analysis import episode as E  # noqa: E402
from analysis import labels  # noqa: E402
from analysis.labels import L, fill, join, same  # noqa: E402
from sitl_runner import RUNS_ROOT  # noqa: E402

RESULTS = SIM / "results"
KEYS = ("law", "task", "mass", "derate", "variant", "batch", "seed")
DEFAULT_KEYS = ("law", "task", "mass")
ERROR = ("rmse_m", "rmse_h_m", "rmse_v_m", "rmse_x_m", "rmse_y_m", "max_m", "iae_m_s", "cov")       # with a window prefix
CONTROL = ("thr_dev", "tilt_rms_deg", "tv_roll_dps", "tv_pitch_dps", "tv_thr_ps", "sat_tilt_frac", "sat_thr_frac")
LINK = ("att_age_p50_ms", "att_age_p95_ms", "att_age_max_ms", "cmd_echo_p95_ms", "cmd_echo_max_ms", "rtt_p50_ms", "rtt_p95_ms",
        "tel_loss_frac", "link_up_p95_ms", "link_up_loss_frac", "link_down_p95_ms", "link_down_loss_frac", "lat_p95_ms",
        "mocap_age_p50_ms", "mocap_age_p95_ms", "mocap_age_max_ms", "mocap_loss_frac")
DIFF = ("d_roll_deg", "d_pitch_deg", "d_thr")
LOW_IS_WORST = ("cov",)
MAX_DRAWN = 4                                          # controllers in one figure: figures.MAX_LINES

T = {
    "title": L("飞行评估报告", "Flight evaluation"), "conclusion": L("结论", "Conclusion"), "groups": L("各组结果", "Results by group"),
    "failed": L("没有飞完的飞行（不计入均值）", "Runs that did not complete (not in any mean)"), "group": L("条件", "Conditions"),
    "err": L("跟踪误差", "Tracking error"), "ctl": L("控制输入", "Control input"), "lnk": L("链路与数据时延", "Link and data age"),
    "detail": L("逐组图", "Figures of each group"), "defs": L("指标定义", "Definitions"), "shadow": L("只计算的控制律", "Laws that only computed"),
    "session": L("只计算、没有控制飞机的会话（误差属于当时控制飞机的一方，不计入均值）",
                 "Sessions that only computed (the errors belong to whoever flew; not in any mean)"),
    "would": L("若由外环控制，会中止于", "In control, stopped at"), "front": L("{v}（选中）", "{v} (selected)"),
    "why_shadow": L("只计算的会话，取最长的一次", "sessions that only computed; the longest one"),
    "window": L("时段", "Window"), "metric": L("指标", "Metric"), "unit": L("单位", "Unit"), "def": L("含义", "Meaning"),
    "stats": L("表中为飞完的飞行的均值 ± 标准差，括号内为最差的一次。", "Mean ± standard deviation over the completed runs, the worst run in brackets."),
    "until": L("到结束为止的三维 RMSE", "3D RMSE until then"), "none": L("没有。", "None."),
    "landed": L("是", "yes"), "notlanded": L("未确认", "not confirmed"), "ignored": L("文件夹里有、但不在计划内，未列入：{v}", "In the folder but not planned, left out: {v}"),
    "excluded": L("按 --exclude 排除，未列入：{v}", "Left out with --exclude: {v}"),
    "mixed": L("该组混合了不同条件", "mixes different conditions"),
    "total": L("计划 {n} 次，飞完 {k} 次，安全中止 {t} 次，飞手接管 {p} 次，未飞成 {o} 次；确认落地 {l} 次。",
               "{n} runs planned: {k} completed, {t} stopped by the supervisor, {p} taken over by the pilot, {o} not flown; {l} confirmed landed."),
    "shadow_n": L("其中 {n} 次只计算、没有控制飞机，误差属于当时控制飞机的一方。", "{n} of them only computed and did not control the vehicle: their errors belong to whoever flew."),
    "one": L("{task}：{k}/{n} 次飞完，{m} {v}，最差 {w}。", "{task}: {k} of {n} completed, {m} {v}, worst {w}."),
    "many": L("{task}：{g} 组条件，{k}/{n} 次飞完；飞完的各组{m}均值 {lo} 至 {hi}。", "{task}: {g} groups, {k} of {n} runs completed; {m} means of the completed ones from {lo} to {hi}."),
    "zero": L("{task}：{n} 次都没有飞完。", "{task}: none of {n} runs completed."),
    "zero_g": L("{task}，{g}：{n} 次都没有飞完。", "{task}, {g}: none of {n} runs completed."),
    "best": L("{task}{c}：误差最小的是{a}，{m} {va}；其余由小到大：{v}，最大的是最小的 {r:.2f} 倍。",
              "{task}{c}: smallest error with {a}, {m} {va}; then, in order, {v}; the last has {r:.2f} times the error of the first."),
    "fewer": L("{task}{c}：飞完的比例低于{a}（{va}），因此不参加误差排名的有：{v}。",
               "{task}{c}: not ranked, because they completed a smaller share of their runs than {a} with {va}: {v}."),
    "who": L("“{v}”（飞完 {k}/{n}）", "{v} ({k} of {n} completed)"),
    "passes": L("会话 {r} 里任务飞了 {n} 遍，这里只评价最后一遍。", "The task was flown {n} times in session {r}; only the last one is evaluated here."),
    "causes": L("没有飞完的原因：{v}。", "Why runs did not complete: {v}."), "times": L("{w} {n} 次", "{w} ({n})"),
    "basis": L("误差基准：{v}。", "Errors are measured against: {v}."),
    "shared": L("实机飞行中动捕既提供反馈又用来评分，标定误差和标记点偏差在这些误差里看不出来。",
                "On the real vehicle motion capture is both the feedback and the judge: calibration and marker offset errors do not show in these numbers."),
    "told": L("控制律在接手前得到的数值：{v}。", "What the laws were told before taking over: {v}."),
    "told_hover": L("悬停推力（{s}，{n} 次）", "hover thrust ({s}, {n} runs)"), "told_mass": L("称重（{s}，{n} 次）", "weighed mass ({s}, {n} runs)"),
    "cap_dots": L("{task}，每次飞完的飞行一个点。", "{task}, one dot per completed run."),
    "cap_rest": L("另有 {n} 组各只计划一次且没有飞完，见下表。", " {n} more groups of a single run that did not complete are in the table below."),
    "cap_cmp": L("{task}{c}：各控制律各取误差居中的一次画轨迹和误差，点为全部飞完的飞行。",
                 "{task}{c}: path and error of each controller's median run; the dots are all completed runs."),
    "cap_top": L("图中只有误差最小的 {k} 种，共 {n} 种，其余见表。", " Only the {k} with the smallest errors out of {n} are drawn; the rest are in the tables."),
    "cap_run": L("所画飞行：{r}（{why}）。", "Run shown: {r} ({why})."), "why_med": L("飞完的飞行中误差居中", "median error of the completed runs"),
    "why_long": L("没有飞完的，取飞得最久的一次", "none completed; the longest one"),
    "files": L("数据：groups.csv、runs.csv；论文用图（PDF、PNG）：figures/。", "Data: groups.csv, runs.csv; figures for a paper (PDF, PNG): figures/."),
    "d": L("与控制中的控制律之差（均方根）：横滚、俯仰 [°]、推力", "Difference from the law in front (RMS): roll, pitch [°], thrust"),
}
T["fig_path"], T["fig_track"] = L("三维轨迹", "Path"), L("位置与误差", "Position and error")
T["fig_ctl"], T["fig_age"] = L("控制输入", "Control input"), L("数据时延与上限", "Data age and limits")


# ---------------------------------------------------------------- which runs

def _children(d: Path) -> list[Path]:
    return [p for p in sorted(d.iterdir()) if E.kind_of(p)]


def find_runs(args: list[str], exclude: list[str] = ()) -> tuple[list[tuple[str, bool]], list[dict]]:
    """([(path, exists)], sentences on what was left out and why). Stops on an argument that names nothing."""
    out, extra, dropped = {}, [], []
    for a in args:
        hits = [Path(a).expanduser()] if Path(a).expanduser().exists() else []
        hits = hits or [Path(p) for p in sorted(glob.glob(str(Path(a).expanduser())))]
        hits = hits or ([RUNS_ROOT / a] if (RUNS_ROOT / a).exists() else [Path(p) for p in sorted(glob.glob(str(RUNS_ROOT / a)))])
        found = []
        for h in hits:
            if E.kind_of(h):
                found.append(h)
                continue
            if not h.is_dir():
                continue
            name, kids = h.name, _children(h)
            table = h / "runs.csv" if (h / "batch.json").exists() or (h / "plan.json").exists() else RESULTS / name / "runs.csv"
            if table.exists() and not (kids and E.kind_of(kids[0]) != "sitl"):
                listed = table.with_name("plan.json")         # runs.csv holds only what is finished
                plan = (list(json.loads(listed.read_text(encoding="utf-8"))["runs"]) if listed.exists() else
                        pd.read_csv(table).run_id.astype(str).tolist())
                extra += [k.name for k in _children(RUNS_ROOT / name) if k.name not in plan] if (RUNS_ROOT / name).is_dir() else []
                found += [RUNS_ROOT / name / r for r in plan]
            else:
                found += kids
        if not found:
            raise SystemExit(f"{a}: no run, session or table there (also looked in {RUNS_ROOT})")
        for p in found:
            if any(fnmatch.fnmatch(p.name, x) for x in exclude):
                dropped.append(p.name)
            else:
                out[str(p)] = p.exists()
    if not out:
        raise SystemExit("--exclude leaves no run")
    return list(out.items()), [fill(T[k], v=", ".join(dict.fromkeys(v))) for k, v in (("ignored", extra), ("excluded", dropped)) if v]


def _planned(p: Path) -> dict:
    """What a run that left nothing to load was meant to be: its scenario.yaml, else the batch's plan."""
    import yaml
    f, sc = p / "scenario.yaml", {}
    if f.exists():
        sc = yaml.safe_load(f.read_text(encoding="utf-8")) or {}
    elif (plan := RESULTS / p.parent.name / "plan.json").exists():
        sc = json.loads(plan.read_text(encoding="utf-8"))["runs"].get(p.name) or {}
    if not sc.get("task"):
        return {}
    return {"source": "sitl", "task": sc.get("name"), "law": sc["controller"]["law"], "law_args": sc["controller"].get("args") or {},
            "mass_kg": sc["vehicle"]["mass_kg"], "derate": sc["vehicle"]["derate"], "seed": sc["run"]["seed"], "scenario": sc}


def evaluate_run(item: tuple[str, bool]) -> dict:
    """One run as a flat row plus what the report needs of it. A run that cannot be read is a failed run."""
    path, exists = item
    p = Path(path)
    try:
        ep = E.load(p) if exists else E.from_table(None, {"run_id": p.name, "batch": p.parent.name, "path": path, "source": None, **_planned(p), "status": "error",
                                                          "reason": "planned, but there is no run folder"})
        m, sh = E.evaluate(ep), E.shadow_metrics(ep)
    except Exception as e:                                # noqa: BLE001 - reported in the table
        ep = E.from_table(None, {"source": None, **_planned(p), "run_id": p.name, "batch": p.parent.name, "path": path, "status": "error",
                                 "reason": f"{type(e).__name__}: {e}"})
        m, sh = {"basis": None}, {}
    i = ep.info
    return {"path": path, "run": i["run_id"], "batch": i["batch"], "source": i["source"], "task": i["task"], "law": i["law"],
            "law_args": i["law_args"] or {}, "mass": i["mass_kg"], "derate": i["derate"], "seed": i["seed"], "status": i["status"], "passes": i["passes"], "laws": i["laws"] or {},
            "inputs": i["inputs"] or {}, "reason": i["reason"], "landed": i["landed"], "events": ep.events, "scenario": i["scenario"] or {}, "shadow": sh, "m": m}


# ---------------------------------------------------------------- groups

def _law_key(r) -> str:
    return json.dumps([r["law"], r["law_args"]], sort_keys=True)


def key_text(k: str, v, r: dict) -> dict:
    """A group key's value in words (r: any run of the group)."""
    if k == "law":
        return labels.law_text(r["law"], r["law_args"]) if r["law"] else L("控制律未知", "unknown controller")
    if k == "task":
        return labels.task_title(r["task"])
    if k == "mass":
        return same(f"{r['mass']:g} kg") if labels.is_num(r["mass"]) else L("质量未知", "unknown mass")
    if k == "derate":
        return (L(f"可用推力 {r['derate'] * 100:g} %", f"{r['derate'] * 100:g} % thrust") if labels.is_num(r["derate"])
                else L("可用推力未知", "unknown thrust"))
    if k == "variant":
        return r["variant"] or L("基准条件", "base conditions")
    if k == "source":
        return labels.SOURCES.get(r["source"], L("无法读取", "unreadable"))
    if k == "basis":
        return labels.BASES.get(r["m"]["basis"], same("—"))
    return same(f"{k} {v}" if k == "seed" else str(v))


class Group:
    def __init__(self, runs: list[dict], keys: dict):
        self.runs, self.keys, self.r0 = runs, keys, runs[0]
        self.done = [r for r in runs if r["status"] == "completed"]
        self.w = "move" if any("move_rmse_m" in r["m"] for r in runs) else "run"      # the window the errors are judged on

    def count(self, *status) -> int:
        return sum(r["status"] in status for r in self.runs)

    def stat(self, key: str) -> tuple[float, float, float]:
        """mean, sd (n - 1), worst over the completed runs"""
        v = np.array([r["m"].get(key) for r in self.done if labels.is_num(r["m"].get(key))], float)
        if not len(v):
            return (math.nan,) * 3
        worst = v.min() if key.split("_", 1)[-1] in LOW_IS_WORST else v.max()
        return float(v.mean()), float(v.std(ddof=1)) if len(v) > 1 else math.nan, float(worst)

    def cell(self, key: str) -> str:
        """0.0968 ± 0.0032 (0.1005), in the unit of the column's head."""
        mu, sd, worst = self.stat(key)
        if not labels.is_num(mu):
            return "—"
        s, _ = labels.find_spec(key)
        head = labels.num(mu * s.scale)
        d = len(head.partition(".")[2])                   # the decimals of the mean for all three
        return head if len(self.done) < 2 else f"{head} ± {sd * s.scale:.{d}f} ({worst * s.scale:.{d}f})"

    def shown(self) -> tuple[dict, dict] | None:
        """The run drawn for the group, and why this one."""
        key = f"{self.w}_rmse_m"
        ok = sorted((r for r in self.done if labels.is_num(r["m"].get(key))), key=lambda r: r["m"][key])
        if ok:
            return ok[(len(ok) - 1) // 2], T["why_med"]
        rest = [r for r in self.runs if r["m"].get("run_rmse_m") is not None]
        return (max(rest, key=lambda r: r["m"].get("flown_s") or 0), T["why_shadow" if self.count("shadow") else "why_long"]) if rest else None


def make_groups(runs: list[dict], by: list[str] | None) -> list[Group]:
    for task in dict.fromkeys(r["task"] for r in runs):   # what sets the runs of one task apart
        same_task = [r for r in runs if r["task"] == task]
        for r, v in zip(same_task, labels.variant_texts([r["scenario"] for r in same_task])):
            r["variant"] = v
    val = {"law": _law_key, "variant": lambda r: json.dumps(r["variant"], ensure_ascii=False), "basis": lambda r: r["m"]["basis"]}
    get = lambda r, k: val[k](r) if k in val else r[k]    # noqa: E731
    keys = list(by or DEFAULT_KEYS)
    if not by:
        keys += [k for k in ("derate", "variant") if len({(r["task"], get(r, k)) for r in runs}) > len({r["task"] for r in runs})]
    keys += [k for k in ("source", "basis") if k not in keys]
    for r in runs:                                        # a run that never got to a position: as the others of its kind
        if "run_rmse_m" not in r["m"]:
            r["m"]["basis"] = next((q["m"]["basis"] for q in runs if "run_rmse_m" in q["m"] and q["source"] == r["source"]), None)
    out: dict = {}
    for r in runs:
        out.setdefault(tuple(get(r, k) for k in keys), []).append(r)
    order = list(dict.fromkeys(r["task"] for r in runs))
    gs = [Group(v, dict(zip(keys, k))) for k, v in out.items()]
    for g in gs:                                          # what tells it from the other groups of its task
        sib = [x for x in gs if x.r0["task"] == g.r0["task"]]
        diff = [k for k in keys if k != "task" and len({json.dumps(x.keys[k], default=str) for x in sib}) > 1]
        g.name = join([key_text(k, g.keys[k], g.r0) for k in diff] or [key_text("law", None, g.r0)], " · ", " · ")
        g.full = join([key_text(k, g.keys[k], g.r0) for k in keys if k != "basis"], " · ", " · ")
        g.mixed = {k for k in ("law", "mass", "derate", "variant") if len({json.dumps(get(r, k), default=str) for r in g.runs}) > 1}
    gs.sort(key=lambda g: order.index(g.r0["task"]))
    for _, sib in tasks(gs):                              # the name of its files in figures/
        for j, g in enumerate(sib, 1):
            g.files = f"{_slug(g.r0['task'] or 'task')}_g{j}"
    return gs


def tasks(groups: list[Group]) -> list[tuple[dict, list[Group]]]:
    out: dict = {}
    for g in groups:
        out.setdefault(g.r0["task"], []).append(g)
    return [(labels.task_title(k), v) for k, v in out.items()]


# ---------------------------------------------------------------- words

def conclusions(runs: list[dict], groups: list[Group]) -> list[dict]:
    n = lambda *s: sum(r["status"] in s for r in runs)    # noqa: E731
    out = [fill(T["total"], n=len(runs), k=n("completed"), t=n("trip"), p=n("takeover"), o=n("refused", "error"),
                l=sum(bool(r["landed"]) for r in runs))]
    if n("shadow"):
        out.append(fill(T["shadow_n"], n=n("shadow")))
    for title, gs in tasks(groups):
        key = f"{gs[0].w}_rmse_m"
        name = labels.metric_name(key)
        ok = [g for g in gs if g.done and labels.is_num(g.stat(key)[0])]
        done, total = sum(len(g.done) for g in gs), sum(len(g.runs) for g in gs)
        if not ok:
            if not any(g.count("shadow") for g in gs):
                out.append(fill(T["zero"], task=title, n=total))
            continue
        val = lambda g, i=0: labels.metric_value(key, g.stat(key)[i])      # noqa: E731
        if len(gs) == 1:
            g = gs[0]
            v = val(g) if len(g.done) < 2 else f"{val(g)} ± {val(g, 1)}"
            out.append(fill(T["one"], task=title, k=done, n=total, m=name, v=v, w=val(g, 2)))
            continue
        lo, hi = min(ok, key=lambda g: g.stat(key)[0]), max(ok, key=lambda g: g.stat(key)[0])
        out.append(fill(T["many"], task=title, g=len(gs), k=done, n=total, m=name, lo=val(lo), hi=val(hi)))
        for cond, cmp in _same_conditions(ok):            # controllers against each other, all else equal
            share = lambda g: len(g.done) / len(g.runs)                    # noqa: E731
            most = max(map(share, cmp))                  # surviving the fewest runs is no way to the top
            a, *rest = sorted(cmp, key=lambda g: (share(g) < most, g.stat(key)[0]))
            who = lambda g: fill(T["who"], v=key_text("law", None, g.r0), k=len(g.done), n=len(g.runs))         # noqa: E731
            ranked, not_ranked = [g for g in rest if share(g) == most], [g for g in rest if share(g) < most]
            each = lambda gs: join([join([who(g), same(val(g))], " ", " ") for g in gs], "、", ", ")           # noqa: E731
            if ranked:
                out.append(fill(T["best"], task=title, c=cond, a=who(a), m=name, va=val(a), v=each(ranked), r=ranked[-1].stat(key)[0] / a.stat(key)[0]))
            if not_ranked:
                out.append(fill(T["fewer"], task=title, c=cond, a=who(a), va=val(a), v=each(not_ranked)))
        out += [fill(T["zero_g"], task=title, g=g.name, n=len(g.runs)) for g in gs if len(g.runs) > 1 and not g.done and not g.count("shadow")]
    kinds: dict = {}
    for r in runs:
        if r["status"] in ("trip", "takeover"):
            w = labels.TRIP_KINDS[labels.trip_kind(r["reason"])]
        elif r["status"] in ("refused", "error"):
            w = labels.STATUS[r["status"]]
        else:
            continue
        kinds.setdefault(w["en"], [w, 0])[1] += 1
    if kinds:
        out.append(fill(T["causes"], v=join([fill(T["times"], w=w, n=k) for w, k in sorted(kinds.values(), key=lambda x: -x[1])], "，", ", ")))
    out.append(fill(T["basis"], v=join([labels.BASES[b] for b in dict.fromkeys(r["m"]["basis"] for r in runs if "run_rmse_m" in r["m"]) if b], "；", "; ")))
    out += [fill(T["passes"], r=r["run"], n=r["passes"]) for r in runs if (r["passes"] or 0) > 1]
    if any(r["source"] in ("vehicle", "practice") and r["m"]["basis"] == "mocap" and "run_rmse_m" in r["m"] for r in runs):
        out.append(T["shared"])
    told: dict = {}
    for r in runs:
        for k, t in (("hover_thrust", "told_hover"), ("mass_kg", "told_mass")):
            if k in r["inputs"]:
                s = labels.input_source_text(r["inputs"][k].get("source"))
                told.setdefault((t, s["en"]), [s, 0])[1] += 1
    if told:
        out.append(fill(T["told"], v=join([fill(T[t], s=s, n=n) for (t, _), (s, n) in told.items()], "；", "; ")))
    return out


def _same_conditions(groups: list[Group]) -> list[tuple[dict, list[Group]]]:
    """Groups of one task that differ in the controller alone: [(text of the shared conditions, groups)]."""
    sets: dict = {}
    for g in groups:
        sets.setdefault(json.dumps({k: v for k, v in g.keys.items() if k != "law"}, default=str), []).append(g)
    sets = {k: v for k, v in sets.items() if len(v) > 1 and "law" in v[0].keys}
    out = []
    for v in sets.values():
        diff = [k for k in v[0].keys if k not in ("law", "task") and len({json.dumps(g.keys[k], default=str) for g in groups}) > 1]
        cond = join([key_text(k, v[0].keys[k], v[0].r0) for k in diff], "，", ", ")
        out.append((fill(L("（{c}）", " ({c})"), c=cond) if diff else same(""), v))
    return out


def _head(key: str, lang: str) -> str:
    s, _ = labels.find_spec(key)
    name = re.split(r" · (?=全程|运动段)|, (?=whole run|moving part)", s.name[lang])[0]
    return f"{name} [{s.unit}]" if s.unit else name


def build_tables(runs: list[dict], groups: list[Group], lang: str) -> dict[str, tuple[list[str], list[list[str]]]]:
    """{name: (head, rows)}, plain text: for the page and for report.md."""
    c = lambda k: labels.COLUMNS[k][lang]                 # noqa: E731
    out = {}
    first = [c("task"), c("law"), c("mass"), c("variant")]
    cell = lambda g, k: key_text(k, None, g.r0)[lang] if k not in g.mixed else T["mixed"][lang]                                # noqa: E731
    lead = lambda g: [cell(g, k) for k in ("task", "law", "mass", "variant")]                                                  # noqa: E731
    if len({g.r0["derate"] for g in groups}) > 1:
        first.insert(3, c("derate"))
        lead0 = lead
        lead = lambda g: (v := lead0(g))[:3] + [cell(g, "derate")] + v[3:]                                  # noqa: E731
    if len({g.r0["source"] for g in groups}) > 1:
        first.insert(0, c("source"))
        lead1 = lead
        lead = lambda g: [key_text("source", None, g.r0)[lang]] + lead1(g)                                                     # noqa: E731
    n_basis = len({g.r0["m"]["basis"] for g in groups} - {None})                  # one only: said in the conclusion
    out["groups"] = (first + [c(k) for k in ("n", "n_completed", "n_trip", "n_takeover", "n_other", "n_landed")] +
                     [T["window"][lang], _head("run_rmse_m", lang), _head("run_max_m", lang)] + [c("basis")] * (n_basis > 1),
                     [lead(g) + [str(len(g.runs)), str(len(g.done)), str(g.count("trip")), str(g.count("takeover")),
                                 str(g.count("refused", "error")), str(sum(bool(r["landed"]) for r in g.runs)), labels.WINDOWS[g.w][lang],
                                 g.cell(f"{g.w}_rmse_m"), g.cell(f"{g.w}_max_m")] + [key_text("basis", None, g.r0)[lang]] * (n_basis > 1) for g in groups])
    ok = [g for g in groups if g.done]
    rows = []
    for g in ok:                                          # both windows, always named
        rows += [lead(g) + [labels.WINDOWS[w][lang]] + [g.cell(f"{w}_{k}") for k in ERROR] for w in E.WINDOWS
                 if any(f"{w}_rmse_m" in r["m"] for r in g.done)]
    out["err"] = (first + [T["window"][lang]] + [_head(f"run_{k}", lang) for k in ERROR], rows)
    out["ctl"] = (first + [T["window"][lang]] + [_head(f"run_{k}", lang) for k in CONTROL],
                  [lead(g) + [labels.WINDOWS[g.w][lang]] + [g.cell(f"{g.w}_{k}") for k in CONTROL] for g in ok])
    if all(g.stat(f"{w}_cov")[2] > 0.99 for g in ok for w in E.WINDOWS if labels.is_num(g.stat(f"{w}_cov")[0])):
        i = out["err"][0].index(_head("run_cov", lang))   # nothing missing anywhere: not worth a column
        out["err"] = (out["err"][0][:i], [r[:i] for r in out["err"][1]])
    used = [k for k in LINK if any(labels.is_num(r["m"].get(k)) for g in ok for r in g.done)]
    if used:
        out["lnk"] = (first + [_head(k, lang) for k in used], [lead(g) + [g.cell(k) for k in used] for g in ok])
    bad = [(g, r) for g in groups for r in g.runs if r["status"] not in ("completed", "shadow")]
    rows = []
    for g, r in bad:
        t = r["events"][0]["t"] if r["events"] else None
        more = [f"{e['t']:.2f} s {labels.trip_text(e['reason'])[lang]}" for e in r["events"][1:4]]
        rows.append([r["batch"] or "", r["run"], g.full[lang], labels.STATUS[r["status"]][lang], f"{t:.2f} s" if labels.is_num(t) else "—",
                     "; ".join([labels.reason_text(r["reason"] or (r["events"][0]["reason"] if r["events"] else ""))[lang]] + more),
                     f"{labels.num(100 * r['m']['flown_frac'])}%" if labels.is_num(r["m"].get("flown_frac")) else "—",
                     T["landed" if r["landed"] else "notlanded"][lang], labels.metric_value("run_rmse_m", r["m"].get("run_rmse_m"))])
    out["failed"] = ([c("batch"), c("run"), T["group"][lang], c("status"), c("t_end"), c("reason"), labels.metric_name("flown_frac")[lang],
                      c("n_landed"), T["until"][lang]], rows)
    sh = [r for r in runs if r["status"] == "shadow"]
    if sh:
        stops = lambda r: "; ".join(f"{e['t']:.2f} s {labels.trip_text(e['reason'])[lang]}" for e in r["events"][:3]) + (      # noqa: E731
            f" … ({len(r['events'])})" if len(r["events"]) > 3 else "")
        out["session"] = ([c("run"), c("source"), c("task"), labels.metric_name("flown_frac")[lang], _head("run_rmse_m", lang), _head("run_max_m", lang),
                           c("basis"), T["would"][lang]],
                          [[r["run"], key_text("source", None, r)[lang], key_text("task", None, r)[lang], labels.metric_value("flown_frac", r["m"].get("flown_frac"))] +
                           [labels.num(r["m"].get(k)) for k in ("run_rmse_m", "run_max_m")] + [key_text("basis", None, r)[lang], stops(r) or "—"] for r in sh])
        rows = []
        for r in sh:
            alone = labels.law_text(r["law"], r["law_args"])
            rows.append([r["run"], fill(T["front"], v=alone)[lang]] + [labels.num(r["m"].get(f"run_{k}")) for k in CONTROL[:5]] + ["—"])
            for name, m in r["shadow"].items():
                e = r["laws"].get(name) or {}
                if all(labels.is_num(m[k]) for k in DIFF):      # the selected law has no column of its own
                    rows.append([r["run"], labels.law_text(e.get("law", name), e.get("args"))[lang]] + [labels.num(m.get(f"run_{k}")) for k in CONTROL[:5]] +
                                [", ".join(labels.num(m[k]) for k in DIFF)])
        out["shadow"] = ([c("run"), c("law")] + [_head(f"run_{k}", lang) for k in CONTROL[:5]] + [T["d"][lang]], rows)
    return out


def definitions(runs: list[dict], lang: str) -> tuple[list[str], list[list[str]]]:
    keys = [f"run_{k}" for k in ERROR + CONTROL] + ["flown_frac"] + [k for k in LINK if any(k in r["m"] for r in runs)]
    rows = []
    for k in keys:
        s, _ = labels.find_spec(k)
        h = s.help[lang]
        for w in labels.WINDOWS.values():
            h = h.removeprefix(w[lang]).lstrip("，: ")
        rows.append([_head(k, lang).split(" [")[0], s.unit or "—", h])
    rows += [[labels.WINDOWS["run"][lang], "", L("外环从接手到结束的全部时间", "from the handover to the end of the outer loop")[lang]],
             [labels.WINDOWS["move"][lang], "", L("参考轨迹在运动的时间；阶跃任务没有", "while the reference moves; step tasks have none")[lang]]]
    return [T["metric"][lang], T["unit"][lang], T["def"][lang]], rows


# ---------------------------------------------------------------- figures

def _wrap(s: str, lang: str, width: int = 0) -> str:
    """Lines of at most `width` characters, broken between the conditions first, then at punctuation or spaces."""
    width = width or (30 if lang == "zh" else 46)
    out = []
    for part in s.split(" · "):
        if out and len(out[-1]) + len(part) + 3 <= width:
            out[-1] += " · " + part
        elif lang != "zh":
            out += textwrap.wrap(part, width)
        else:
            out.append("")
            for bit in re.findall(r"[^，；、]+[，；、]?", part):
                if out[-1] and len(out[-1]) + len(bit) > width:
                    out.append("")
                out[-1] += bit
    return "\n".join(out)


def _slug(s: str) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "-", s).strip("-").lower()[:60] or "x"


def _draw(job: dict) -> tuple[str, list[str]]:
    """One job: the English files for a paper and the picture for the page, in its language."""
    from analysis import figures as F
    labels.LAWS.update(job["laws"])
    eps = {p: E.load(p) for p in job["paths"]}
    out = []
    for lang, page in ((("en", False), (job["lang"], True)) if job["paper"] else ((job["lang"], True),)):
        with F.style(lang, page):
            k = job["kind"]
            if k == "dots":
                fig = F.dots([(_wrap(n[lang], lang), planned, ms) for n, planned, ms in job["rows"]], job["metrics"])
            elif k == "compare":
                fig = F.compare([(f"{n[lang]} ({len(ms)}/{planned})", eps[p], ms) for n, p, ms, planned in job["rows"]], job["metrics"])
            else:
                runs = [(job["name"], eps[job["paths"][0]])]
                fig = {"path": lambda: F.path3d(runs, wide=True), "track": lambda: F.tracking(runs), "ctl": lambda: F.control(runs),
                       "age": lambda: F.ages(runs[0][1])}[k]()
                if fig is not None and k == "path" and not page:
                    F.save(F.path3d(runs), job["file"] + "_single")
            if fig is None:
                continue
            if page:
                out.append(F.png_base64(fig))
            else:
                F.save(fig, job["file"])
    return job["id"], out


def _dot_groups(gs: list[Group]) -> list[Group]:
    """All groups but single runs that did not complete: a row without a dot says less than the table."""
    return [g for g in gs if not g.count("shadow") and (g.done or len(g.runs) > 1)]


def _compared(gs: list[Group]) -> list[tuple[dict, list[Group]]]:
    """Controllers to draw against each other. Not those of sessions that only computed: others flew them."""
    return _same_conditions([g for g in gs if g.shown() and not g.count("shadow")])


def figure_jobs(groups: list[Group], lang: str, out: Path) -> list[dict]:
    base = {"lang": lang, "laws": dict(labels.LAWS), "paper": True, "paths": []}
    jobs = []
    for i, (title, gs) in enumerate(tasks(groups)):
        tag = gs[0].files.rpartition("_g")[0]
        w = gs[0].w
        if any(g.done for g in gs):
            jobs.append({**base, "id": f"dots{i}", "kind": "dots", "file": str(out / f"{tag}_groups"), "metrics": [f"{w}_rmse_m", f"{w}_max_m", f"{w}_tv_roll_dps"],
                         "rows": [(g.name, len(g.runs), [r["m"] for r in g.done]) for g in _dot_groups(gs)]})
        for j, (_, cmp) in enumerate(_compared(gs)):
            best = sorted(cmp, key=lambda g: (math.isnan(g.stat(f"{w}_rmse_m")[0]), g.stat(f"{w}_rmse_m")[0]))[:MAX_DRAWN]
            rows = [(key_text("law", None, g.r0), g.shown()[0]["path"], [r["m"] for r in g.done], len(g.runs)) for g in cmp if g in best]
            jobs.append({**base, "id": f"cmp{i}_{j}", "kind": "compare", "file": str(out / f"{tag}_controllers{j or ''}"), "rows": rows,
                         "paths": [r[1] for r in rows], "metrics": [f"{w}_{k}" for k in ("rmse_m", "rmse_h_m", "rmse_v_m", "max_m")]})
        for j, g in enumerate(gs):
            s = g.shown()
            if not s:
                continue
            for k in (["path"] if g.w == "move" else []) + ["track", "ctl", "age"]:
                jobs.append({**base, "id": f"g{i}_{j}_{k}", "kind": k, "file": str(out / f"{g.files}_{k}"), "paths": [s[0]["path"]],
                             "name": labels.FIG["other"] if g.count("shadow") else key_text("law", None, g.r0)})
    return jobs


# ---------------------------------------------------------------- output

def to_csv(runs: list[dict], groups: list[Group], out: Path) -> None:
    rows = []
    for g, r in ((g, r) for g in groups for r in g.runs):
        rows.append({**{k: r[k] for k in ("batch", "run", "source", "task", "law", "mass", "derate", "seed", "status", "reason", "landed", "passes")},
                     "law_args": json.dumps(r["law_args"]), "law_inputs": json.dumps(r["inputs"]), "variant": (r["variant"] or {}).get("en", ""), "group": g.full["en"],
                     "events": "; ".join(f"{e['t']:.3f} {e['kind']} {e['reason']}" for e in r["events"]), **r["m"], "path": r["path"]})
    pd.DataFrame(rows).to_csv(out / "runs.csv", index=False)
    metrics = [f"{w}_{k}" for w in E.WINDOWS for k in ERROR + ("max_h_m", "max_v_m") + CONTROL] + list(LINK)
    rows = []
    for g in groups:
        row = {"group": g.full["en"], "figures": f"figures/{g.files}_*", **{k: g.r0[k] if k not in g.mixed else "mixed" for k in ("source", "task", "law", "mass", "derate")}, "basis": g.r0["m"]["basis"],
               "variant": (g.r0["variant"] or {}).get("en", "") if "variant" not in g.mixed else "mixed", "n": len(g.runs), "n_completed": len(g.done),
               "n_trip": g.count("trip"), "n_takeover": g.count("takeover"), "n_other": g.count("refused", "error"), "n_shadow": g.count("shadow"),
               "n_landed": sum(bool(r["landed"]) for r in g.runs)}
        for k in metrics:
            if any(k in r["m"] for r in g.done):
                row.update(zip((f"{k}_mean", f"{k}_sd", f"{k}_worst"), g.stat(k)))
        rows.append(row)
    pd.DataFrame(rows).to_csv(out / "groups.csv", index=False)


def to_markdown(lines: list[dict], tabs: dict, defs, ignored: list[dict], lang: str) -> str:
    cell = lambda s: str(s).replace("|", "\\|").replace("\n", " ")       # noqa: E731
    table = lambda h, rs: "\n".join(["| " + " | ".join(map(cell, r)) + " |" for r in [h]] + ["|" + "---|" * len(h)] +     # noqa: E731
                                    ["| " + " | ".join(map(cell, r)) + " |" for r in rs])
    out = [f"# {T['title'][lang]}", f"## {T['conclusion'][lang]}", "\n".join(f"- {x[lang]}" for x in lines)]
    for k in ("groups", "failed", "err", "ctl", "lnk", "session", "shadow"):
        if k in tabs and (tabs[k][1] or k == "failed"):
            out += [f"## {T[k][lang]}"] + ([T["stats"][lang]] if k in ("groups", "err", "ctl", "lnk") else []) + [table(*tabs[k]) if tabs[k][1] else T["none"][lang]]
    out += [x[lang] for x in ignored]
    return "\n\n".join(out + [f"## {T['defs'][lang]}", table(*defs), T["files"][lang]]) + "\n"


CSS = """
:root { --surface:#fff; --plane:#f9f9f9; --ink:#191919; --ink2:#666; --line:#e7e7e7; --crit:#dc3c3d; }
* { box-sizing:border-box } body { margin:0; background:var(--plane); color:var(--ink); font:14px/1.6 system-ui,-apple-system,"Segoe UI","Microsoft YaHei",sans-serif }
main { max-width:1360px; margin:0 auto; padding:24px 20px 60px } h1 { font-size:22px; margin:0 0 4px } h2 { font-size:17px; margin:34px 0 8px } h3 { font-size:14px; margin:20px 0 6px }
.sub, .cap, .note { color:var(--ink2); font-size:13px } .card { background:var(--surface); border:1px solid var(--line); border-radius:8px; padding:14px 18px; margin:10px 0 }
.card ul { margin:0; padding-left:20px } .card li { margin:3px 0 } .wrap { overflow-x:auto } table { border-collapse:collapse; font-size:13px; width:100% }
th, td { text-align:left; padding:5px 10px 5px 0; border-bottom:1px solid var(--line); vertical-align:top } th { color:var(--ink2); font-weight:600; vertical-align:bottom }
th.s { white-space:nowrap }
td.n { white-space:nowrap; font-variant-numeric:tabular-nums } td.t { min-width:120px; overflow-wrap:anywhere } tr.bad td { border-left:0 } tr.bad td:first-child { box-shadow:inset 3px 0 0 var(--crit); padding-left:9px }
figure { margin:14px 0 } figure img { max-width:100%; height:auto; display:block } .two { display:grid; grid-template-columns:repeat(auto-fit,minmax(420px,1fr)); gap:10px 24px; align-items:start }
details { background:var(--surface); border:1px solid var(--line); border-radius:8px; padding:8px 18px; margin:8px 0 } summary { cursor:pointer; font-weight:600 } summary span { font-weight:400; color:var(--ink2) }
"""


def to_html(runs, groups, lines, tabs, defs, pics: dict, ignored, lang: str, names: list[str]) -> str:
    esc, t = html.escape, lambda k: html.escape(T[k][lang])        # noqa: E731
    numeric = re.compile(r"^[-—\d.]")

    def table(h, rs, bad=lambda r: False):
        body = "".join(f"<tr{' class=bad' if bad(r) else ''}>" + "".join(
            f"<td class={'n' if len(str(v)) < 6 or numeric.match(str(v)) and len(str(v)) < 34 else 't'}>{esc(str(v))}</td>" for v in r) + "</tr>" for r in rs)
        head = "".join(f"<th{' class=s' if len(x) < 8 else ''}>{esc(x)}</th>" for x in h)
        return f"<div class=wrap><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>"

    def pic(i, cap, alt=""):
        return (f'<figure><img alt="{esc(alt or cap)}" src="data:image/png;base64,{pics[i][0]}">'
                f"<figcaption class=cap>{esc(cap)}</figcaption></figure>") if pics.get(i) else ""

    n_col = tabs["groups"][0].index(labels.COLUMNS["n"][lang])                # planned; completed is the next one
    out = [f"<h1>{t('title')}</h1><div class=sub>{esc(' · '.join(names))}</div>",
           f"<h2>{t('conclusion')}</h2><div class=card><ul>{''.join(f'<li>{esc(x[lang])}</li>' for x in lines)}</ul></div>",
           *(f"<p class=note>{esc(x[lang])}</p>" for x in ignored),
           f"<h2>{t('groups')}</h2><p class=note>{t('stats')}</p><div class=card>{table(*tabs['groups'], bad=lambda r: r[n_col] != r[n_col + 1])}</div>"]
    ts = tasks(groups)
    for i, (title, gs) in enumerate(ts):
        if pics.get(f"dots{i}"):
            n = sum(not g.count("shadow") for g in gs) - len(_dot_groups(gs))
            cap = fill(T["cap_dots"], task=title)[lang] + (fill(T["cap_rest"], n=n)[lang] if n else "")
            out.append(f"<div class=card>{pic(f'dots{i}', cap)}</div>")
        for j, (cond, cmp) in enumerate(_compared(gs)):
            cap = fill(T["cap_cmp"], task=title, c=cond)[lang] + (fill(T["cap_top"], k=MAX_DRAWN, n=len(cmp))[lang] if len(cmp) > MAX_DRAWN else "")
            out.append(f"<div class=card>{pic(f'cmp{i}_{j}', cap)}</div>")
    out.append(f"<h2>{t('failed')}</h2><div class=card>{table(*tabs['failed']) if tabs['failed'][1] else t('none')}</div>")
    for k in ("err", "ctl", "lnk", "session", "shadow"):
        if k in tabs and tabs[k][1]:
            out.append(f"<h2>{t(k)}</h2><div class=card>{table(*tabs[k])}</div>")
    out.append(f"<h2>{t('detail')}</h2>")
    for i, (title, gs) in enumerate(ts):
        for j, g in enumerate(gs):
            s = g.shown()
            if not s:
                continue
            cap = fill(T["cap_run"], r=f"{s[0]['batch']}/{s[0]['run']}", why=s[1])[lang] + f" figures/{g.files}_*"
            body = pic(f"g{i}_{j}_path", T["fig_path"][lang]) + pic(f"g{i}_{j}_track", T["fig_track"][lang])
            body += f"<div class=two>{pic(f'g{i}_{j}_ctl', T['fig_ctl'][lang])}{pic(f'g{i}_{j}_age', T['fig_age'][lang])}</div>"
            out.append(f"<details{' open' if i == j == 0 else ''}><summary>{esc(title[lang])} <span>{esc(g.name[lang])} · "
                       f"{len(g.done)}/{len(g.runs)}</span></summary><p class=note>{esc(cap)}</p>{body}</details>")
    out.append(f"<h2>{t('defs')}</h2><div class=card>{table(*defs)}</div>")
    out.append(f"<p class=note>{t('files')}</p>")
    return (f'<!doctype html>\n<html lang="{"zh-CN" if lang == "zh" else "en"}"><head><meta charset="utf-8"><title>{t("title")}</title>'
            f'<meta name="viewport" content="width=device-width, initial-scale=1"><style>{CSS}</style></head>\n<body><main>'
            + "\n".join(out) + "</main></body></html>\n")


def report(args: list[str], out: Path, lang: str = "zh", by: list[str] | None = None, exclude=(), law_names: dict | None = None,
           workers: int = 6, figures: bool = True) -> dict:
    labels.LAWS.update({k: same(v) for k, v in (law_names or {}).items()})
    items, ignored = find_runs(args, exclude)
    (out / "figures").mkdir(parents=True, exist_ok=True)
    with Pool(min(workers, len(items))) as pool:
        runs = pool.map(evaluate_run, items, chunksize=1)
        groups = make_groups(runs, by)
        jobs = figure_jobs(groups, lang, out / "figures") if figures else []
        pics = dict(pool.imap_unordered(_draw, jobs, chunksize=1))
    lines, tabs, defs = conclusions(runs, groups), build_tables(runs, groups, lang), definitions(runs, lang)
    to_csv(runs, groups, out)
    (out / "report.md").write_bytes(to_markdown(lines, tabs, defs, ignored, lang).encode())
    (out / "report.html").write_bytes(to_html(runs, groups, lines, tabs, defs, pics, ignored, lang, [Path(a).name for a in args]).encode())
    return {"out": str(out), "runs": len(runs), "groups": len(groups), "figures": len(jobs), "left_out": [x[lang] for x in ignored], "conclusions": [x[lang] for x in lines]}


def main() -> int:
    ap = argparse.ArgumentParser(description="evaluate flown episodes: tables, figures, one offline page")
    ap.add_argument("runs", nargs="+", help="batch names, folders, run folders, sessions, tables, globs")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--lang", choices=labels.LANGS, default="zh")
    ap.add_argument("--group-by", help=f"any of {','.join(KEYS)}; default {','.join(DEFAULT_KEYS)} and every condition that differs")
    ap.add_argument("--exclude", action="append", default=[], metavar="GLOB", help="run names to leave out")
    ap.add_argument("--law-name", action="append", default=[], metavar="LAW=TEXT", help="display name of a law")
    ap.add_argument("--no-figures", action="store_true")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    by = [k.strip() for k in a.group_by.split(",")] if a.group_by else None
    if by and set(by) - set(KEYS):
        ap.error(f"--group-by: {sorted(set(by) - set(KEYS))} not in {KEYS}")
    r = report(a.runs, a.out or RESULTS / "report" / _slug(Path(a.runs[0]).name), a.lang, by, a.exclude,
               dict(x.split("=", 1) for x in a.law_name), a.workers, not a.no_figures)
    sys.stdout.buffer.write((json.dumps(r, indent=1, ensure_ascii=False) + f"\nopen {Path(r['out']) / 'report.html'}\n").encode())
    return 0


if __name__ == "__main__":
    sys.exit(main())
