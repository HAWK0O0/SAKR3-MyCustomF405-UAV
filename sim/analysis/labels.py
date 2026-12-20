"""Display names: what a reader sees instead of internal keys.

One place turns metric keys, tasks, events, trip reasons and verdicts into text that can be read
without knowing the code, in Chinese and English. The replay export (analysis/replay.py) writes the
result into each run's data file; tables can use the same functions.

Every text is a {"zh": ..., "en": ...} dict (made with L()). The raw key stays next to each text
(`key` / `raw`), so whatever is shown can be found again in runs.csv and metrics.json.

Scenario files carry no display names on purpose: a new key there would change the scenario hash,
and --resume would fly finished runs again.
"""
from __future__ import annotations

import fnmatch
import functools
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

LANGS = ("zh", "en")


def L(zh: str, en: str) -> dict:
    return {"zh": zh, "en": en}


def same(s: str) -> dict:
    return {"zh": s, "en": s}


def join(parts: list[dict], zh: str, en: str) -> dict:
    return {"zh": zh.join(p["zh"] for p in parts), "en": en.join(p["en"] for p in parts)}


def fill(text: dict, /, **kw) -> dict:
    """Format both languages; an argument that is itself a text dict is taken per language."""
    return {lang: s.format(**{k: (v[lang] if isinstance(v, dict) else v) for k, v in kw.items()})
            for lang, s in text.items()}


def is_num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def num(v, sig: int = 3) -> str:
    """A number with `sig` significant digits, never in exponent form (0.0497, 3.00, 15.8, 300)."""
    if not is_num(v):
        return "—"
    if v == 0:
        return "0"
    d = sig - 1 - math.floor(math.log10(abs(v)))
    return f"{v:.{max(0, min(d, 4))}f}"


def with_unit(s: str, unit: str) -> str:
    return s if not unit else s + unit if unit in ("%", "°", "×") else f"{s} {unit}"


# ---------------------------------------------------------------- directions, moves, wind

_AXES = ((L("向北", "north"), L("向南", "south")),      # +N / -N
         (L("向东", "east"), L("向西", "west")),        # +E / -E
         (L("向下", "down"), L("向上", "up")))          # +D / -D
_COMPASS = (L("北", "N"), L("东北", "NE"), L("东", "E"), L("东南", "SE"),
            L("南", "S"), L("西南", "SW"), L("西", "W"), L("西北", "NW"))


def _components(n, e, d):
    return [(abs(v), pos if v > 0 else neg) for v, (pos, neg) in zip((n, e, d), _AXES) if abs(v) > 1e-9]


def move_text(n: float, e: float, d: float) -> dict | None:
    """A displacement in NED [m]: "向北 2 m" / "2 m north"; vertical: "上升 1 m" / "1 m up"."""
    comps = _components(n, e, d)
    if not comps:
        return None
    vert = {"向上": "上升", "向下": "下降"}
    return join([L(f"{vert.get(w['zh'], w['zh'])} {a:g} m", f"{a:g} m {w['en']}") for a, w in comps], "、", ", ")


def direction_text(n: float, e: float, d: float) -> dict:
    comps = _components(n, e, d)
    return join([w for _, w in comps], "、", " and ") if comps else L("", "")


def compass(deg: float) -> dict:
    return _COMPASS[int((deg % 360) / 45 + 0.5) % 8]


# ---------------------------------------------------------------- events

def push_text(p: dict) -> dict:
    """task.events push: an extra acceleration [m/s^2] in NED for ms milliseconds."""
    n, e, d = p.get("n", 0), p.get("e", 0), p.get("d", 0)
    a, s = math.sqrt(n * n + e * e + d * d), p["ms"] / 1000
    return fill(L("{dir}推扰（{a:g} m/s²，持续 {s:g} s，约 {dv:g} m/s）", "push {dir} ({a:g} m/s² for {s:g} s, about {dv:g} m/s)"),
                dir=direction_text(n, e, d), a=a, s=s, dv=round(a * s, 2))


def derate_text(k: float) -> dict:
    return fill(L("可用推力降到 {p:g} %", "available thrust drops to {p:g} %"), p=round(k * 100, 1))


def params_text(params: dict) -> dict:
    """A parameter event in plain words where the parameters are known ones, else `name=value`."""
    p, parts = dict(params or {}), []
    if "SIM_ENGINE_FAIL" in p:                         # bit i = motor i+1; SIM_ENGINE_MUL scales its output
        mask, mul = int(p.pop("SIM_ENGINE_FAIL")), p.pop("SIM_ENGINE_MUL", None)
        motors = "、".join(str(i + 1) for i in range(12) if mask >> i & 1), ", ".join(
            str(i + 1) for i in range(12) if mask >> i & 1)
        if not mask:
            parts.append(L("电机恢复正常", "motors back to normal"))
        elif mul is None:
            parts.append(L(f"{motors[0]} 号电机故障", f"motor {motors[1]} fails"))
        else:
            parts.append(L(f"{motors[0]} 号电机输出降到 {mul * 100:g} %", f"motor {motors[1]} output drops to {mul * 100:g} %"))
    if "SIM_WIND_SPD" in p:
        v = p.pop("SIM_WIND_SPD")
        parts.append(L(f"风速变为 {v:g} m/s", f"wind speed becomes {v:g} m/s"))
    if "SIM_WIND_DIR" in p:
        v = p.pop("SIM_WIND_DIR")
        parts.append(fill(L("风改为来自{c}（{v:g}°）", "wind now from {c} ({v:g}°)"), c=compass(v), v=v))
    for k, v in p.items():
        val = f"{v:g}" if is_num(v) else str(v)
        parts.append(L(f"参数 {k} 设为 {val}", f"parameter {k} set to {val}"))
    return join(parts, "，", ", ") if parts else L("参数事件", "parameter event")


def event_text(ev: dict) -> dict:
    """One entry of task.events (or of the manifest's events_applied)."""
    if "push" in ev:
        return push_text(ev["push"])
    if "derate" in ev:
        return derate_text(ev["derate"])
    return params_text(ev.get("params") or ev.get("params_sent") or {})


def _event_short(ev: dict) -> dict:
    if "push" in ev:
        p = ev["push"]
        return fill(L("推扰（{d}）", "push ({d})"), d=direction_text(p.get("n", 0), p.get("e", 0), p.get("d", 0)))
    if "derate" in ev:
        return L("推力下降", "thrust loss")
    keys = set(ev.get("params") or ev.get("params_sent") or {})
    if "SIM_ENGINE_FAIL" in keys:
        return L("电机故障", "motor fault")
    if keys & {"SIM_WIND_SPD", "SIM_WIND_DIR"}:
        return L("风变化", "wind change")
    return L("事件", "event")


def step_text(before, after) -> dict:
    """A setpoint step from offset `before` to `after` (NED, relative to the handover point)."""
    mv = move_text(*(a - b for a, b in zip(after, before)))
    if mv is None:
        return L("目标不变", "setpoint unchanged")
    back = all(abs(v) < 1e-9 for v in after)
    return fill(L("目标{mv}（回到起点）", "setpoint {mv} (back to the start)") if back else L("目标{mv}", "setpoint {mv}"), mv=mv)


def phase_text(shape: str, start: bool) -> dict:
    s = _SHAPES.get(shape, same(shape))
    return fill(L("{s}轨迹开始", "{s} starts") if start else L("{s}轨迹结束", "{s} ends"), s=s)


def pilot_text(mode: str) -> dict:
    return L(f"飞手把飞控切到 {mode} 模式", f"pilot switches the FC to {mode}")


_XY = r"\((?P<{0}x>[-\d.]+), (?P<{0}y>[-\d.]+)\) m"
_TRIPS = (
    (r"altitude (?P<a>[-\d.]+) m, predicted stop (?P<s>[-\d.]+) m outside \[(?P<lo>[-\d.]+), (?P<hi>[-\d.]+)\]", "altstop"),
    (r"fence: at " + _XY.format("a") + ", predicted stop " + _XY.format("s") +
     r" outside x \[(?P<x0>[-\d.]+), (?P<x1>[-\d.]+)\], y \[(?P<y0>[-\d.]+), (?P<y1>[-\d.]+)\]", "rect"),
    (r"tracking error (?P<e>[-\d.]+) m > (?P<l>[-\d.]+) m", "track"),
    (r"attitude stale: none received", "attnone"),
    (r"attitude stale: (?P<s>[-\d.]+) s old \(limit (?P<l>[-\d.]+) s\)", "attold"),
    (r"commands not arriving: FC target unmatched for (?P<s>[-\d.]+) s", "echo"),
    (r"altitude (?P<a>[-\d.]+) m outside \[(?P<lo>[-\d.]+), (?P<hi>[-\d.]+)\]", "alt"),
    (r"fence: at (?P<r>[-\d.]+) m, predicted stop (?P<s>[-\d.]+) m from centre > (?P<f>[-\d.]+) m", "fence"),
    (r"tilt (?P<t>[-\d.]+) deg > (?P<m>[-\d.]+)", "tilt"),
    (r"controller fault: non-finite command \((?P<w>.*)\)", "nonfinite"),
    (r"controller fault: the step took (?P<t>\d+) ms", "slow"),
    (r"controller fault: (?P<w>.*)", "fault"),
    (r"no state for (?P<s>[-\d.]+) s wall.*", "nostate"),
    (r"state gap (?P<s>[-\d.]+) s \(FC time\)", "gap"),
    (r"loop stalled: no step for (?P<s>[-\d.]+) s \(limit (?P<l>[-\d.]+) s\)", "stall"),
    (r"state fault: non-finite state \((?P<w>.*)\)", "badstate"),
    (r"attitude stale: (?P<s>[-\d.]+) s old \(FC time\)", "stale"),
    (r"FC left GUIDED \((?P<m>.*)\)", "left"),
    (r"mocap fault: (?P<w>.*)", "mocapfault"),
    (r"mocap lost: no sample", "mocapnone"),
    (r"mocap lost: newest sample (?P<s>[-\d.]+) s old \(limit (?P<l>[-\d.]+) s\)", "mocapold"),
    (r"heading drift (?P<d>[-\d.]+) deg > (?P<l>[-\d.]+) \(FC yaw vs mocap yaw\)", "heading"),
)


TRIP_KINDS = {
    "alt_low": L("高度低于下限", "altitude below the floor"),
    "alt_high": L("高度高于上限", "altitude above the ceiling"),
    "alt_stop": L("预计刹停高度超限", "predicted stopping height over the limit"),
    "fence": L("超出围栏", "outside the fence"),
    "track": L("跟踪误差超限", "tracking error over the limit"),
    "tilt": L("倾角超限", "tilt over the limit"),
    "fault": L("控制律出错", "the law failed"),
    "link": L("飞控状态中断", "state from the FC lost"),
    "stall": L("控制循环停顿", "control loop stood still"),
    "state": L("飞控状态数据异常", "bad state data from the FC"),
    "att": L("飞控姿态数据过期", "attitude from the FC too old"),
    "cmd": L("指令没有到达飞控", "commands not reaching the FC"),
    "takeover": L("飞控被切出 GUIDED", "FC switched out of GUIDED"),
    "mocap": L("动捕数据中断", "motion capture lost"),
    "heading": L("航向偏差漂移", "heading offset drifted"),
    "other": L("其他原因", "other reason"),
}


def _below(a: float, lo: float, hi: float) -> bool:
    """An altitude trip at the floor, not the ceiling. The reason prints the altitude to 0.01 m, so 1.998 m
    reads "2.00 m outside [2.0, 10.0]": decide by the nearer bound, not by a < lo."""
    return a < (lo + hi) / 2


def trip_kind(reason: str | None) -> str:
    """The trip reason as a category without numbers (a key of TRIP_KINDS), to count trips by cause."""
    reason = (reason or "").strip()
    for rx, kind in _TRIPS:
        m = re.fullmatch(rx, reason)
        if m:
            if kind == "alt":
                return "alt_low" if _below(float(m["a"]), float(m["lo"]), float(m["hi"])) else "alt_high"
            return {"nonfinite": "fault", "slow": "fault", "stall": "stall", "nostate": "link", "gap": "link", "left": "takeover",
                    "badstate": "state", "stale": "state", "attnone": "att", "attold": "att", "echo": "cmd",
                    "altstop": "alt_stop", "rect": "fence", "mocapfault": "mocap", "mocapnone": "mocap",
                    "mocapold": "mocap"}.get(kind, kind)
    return "other"


def trip_text(reason: str | None) -> dict:
    """Why the outer loop stopped early (client/supervisor.py, client/outer_loop.py), in plain words."""
    reason = (reason or "").strip()
    for rx, kind in _TRIPS:
        m = re.fullmatch(rx, reason)
        if not m:
            continue
        g = m.groupdict()
        if kind == "alt":
            a, lo, hi = float(g["a"]), float(g["lo"]), float(g["hi"])
            return (L(f"高度 {a:.2f} m，低于下限 {lo:g} m", f"altitude {a:.2f} m, below the {lo:g} m floor") if _below(a, lo, hi) else
                    L(f"高度 {a:.2f} m，高于上限 {hi:g} m", f"altitude {a:.2f} m, above the {hi:g} m ceiling"))
        if kind == "fence":
            return L(f"离中心 {float(g['r']):.2f} m、预计刹停在 {float(g['s']):.2f} m 处，超出 {float(g['f']):g} m 围栏",
                     f"{float(g['r']):.2f} m from the centre, predicted to stop at {float(g['s']):.2f} m: outside the "
                     f"{float(g['f']):g} m fence")
        if kind == "altstop":
            a, st, lo, hi = (float(g[k]) for k in ("a", "s", "lo", "hi"))
            return (L(f"高度 {a:.2f} m，预计刹停在 {st:.2f} m，低于下限 {lo:g} m",
                      f"altitude {a:.2f} m, predicted to stop at {st:.2f} m: below the {lo:g} m floor") if _below(st, lo, hi) else
                    L(f"高度 {a:.2f} m，预计刹停在 {st:.2f} m，高于上限 {hi:g} m",
                      f"altitude {a:.2f} m, predicted to stop at {st:.2f} m: above the {hi:g} m ceiling"))
        if kind == "rect":
            v = {k: float(x) for k, x in g.items()}
            area = f"x {v['x0']:g} … {v['x1']:g}, y {v['y0']:g} … {v['y1']:g} m"
            at, st = f"({v['ax']:.2f}, {v['ay']:.2f}) m", f"({v['sx']:.2f}, {v['sy']:.2f}) m"
            return L(f"位于 {at}，预计刹停在 {st}，超出矩形围栏的内边界（{area}）",
                     f"at {at}, predicted to stop at {st}: outside the inner edge of the rectangular fence ({area})")
        if kind == "track":
            return L(f"离参考点 {float(g['e']):.2f} m，超过上限 {float(g['l']):g} m",
                     f"{float(g['e']):.2f} m from the reference, over the {float(g['l']):g} m limit")
        if kind == "attnone":
            return L("还没有收到飞控姿态", "no attitude from the FC yet")
        if kind == "attold":
            return L(f"最新的飞控姿态已是 {float(g['s']):.3f} s 前的（上限 {float(g['l']):g} s）",
                     f"the newest attitude from the FC is {float(g['s']):.3f} s old (limit {float(g['l']):g} s)")
        if kind == "echo":
            return L(f"连续 {float(g['s']):.2f} s，飞控执行的目标与发出的指令对不上，指令没有到达",
                     f"for {float(g['s']):.2f} s the FC's target matched none of the commands sent: they do not arrive")
        if kind == "tilt":
            return L(f"倾角 {float(g['t']):.1f}°，超过上限 {float(g['m']):g}°", f"tilt {float(g['t']):.1f}°, over the {float(g['m']):g}° limit")
        if kind == "nonfinite":
            return L(f"控制律输出了非数值（{g['w']}）", f"the law returned a non-finite command ({g['w']})")
        if kind == "fault":
            return L(f"控制律出错：{g['w']}", f"the law failed: {g['w']}")
        if kind == "nostate":
            return L(f"{float(g['s']):.2f} s 没有收到飞控状态（链路中断）", f"no state from the FC for {float(g['s']):.2f} s (link lost)")
        if kind == "stall":
            return L(f"控制循环停顿了 {float(g['s']):.2f} s（上限 {float(g['l']):g} s）",
                     f"the control loop stood still for {float(g['s']):.2f} s (limit {float(g['l']):g} s)")
        if kind == "slow":
            return L(f"控制律这一步算了 {g['t']} ms，所用姿态已经过期，指令没有发出",
                     f"the law needed {g['t']} ms for this step; the attitude it used was too old by then and the command was not sent")
        if kind == "gap":
            return L(f"飞控状态中断了 {float(g['s']):.2f} s", f"a {float(g['s']):.2f} s gap in the FC's state samples")
        if kind == "badstate":
            return L(f"飞控状态里有非数值（{g['w']}）", f"the FC's state has a non-finite value ({g['w']})")
        if kind == "stale":
            return L(f"姿态数据已 {float(g['s']):.2f} s 没有更新", f"the attitude is {float(g['s']):.2f} s old")
        if kind == "left":
            return L(f"飞控被切到 {g['m']} 模式（不是外环发出的），外环让出控制", f"the FC was switched to {g['m']} (not by the outer loop), which then stands down")
        if kind == "mocapfault":
            return L(f"动捕数据出错：{g['w']}", f"motion capture failed: {g['w']}")
        if kind == "mocapnone":
            return L("还没有收到动捕数据", "no motion capture sample yet")
        if kind == "mocapold":
            return L(f"最新的动捕数据已是 {float(g['s']):.2f} s 前的（上限 {float(g['l']):g} s）",
                     f"the newest motion capture sample is {float(g['s']):.2f} s old (limit {float(g['l']):g} s)")
        if kind == "heading":
            return L(f"飞控航向与动捕航向之差偏离交接时的值 {float(g['d']):.1f}°（上限 {float(g['l']):g}°）",
                     f"FC heading minus mocap heading moved {float(g['d']):.1f}° from its handover value (limit {float(g['l']):g}°)")
    return same(reason or "?")


_REFUSALS = (                     # client/pipeline.handover_problems, runner/run.mocap_handover
    (r"mocap fault: (?P<a>.*)", L("动捕数据出错：{a}", "motion capture failed: {a}")),
    (r"too few mocap samples \((?P<a>\d+)\D.*", L("动捕样本太少（{a} 个）", "too few motion capture samples ({a})")),
    (r"newest mocap sample (?P<a>[\d.]+) (?P<u>m?s) old \(limit (?P<b>[\d.]+) m?s\)",
     L("最新的动捕数据已是 {a} {u} 前的（上限 {b} {u}）", "the newest motion capture sample is {a} {u} old (limit {b} {u})")),
    (r"attitude up to (?P<a>[\d.]+|inf|nan) ms old \(limit (?P<b>[\d.]+) ms\)",
     L("飞控姿态最旧 {a} ms（上限 {b} ms）", "attitude from the FC up to {a} ms old (limit {b} ms)")),
    (r"heading offset scatter (?P<a>[\d.]+) deg > (?P<b>[\d.]+)",
     L("航向偏差离散 {a}°（上限 {b}°）", "heading offset scatters by {a}° (limit {b}°)")),
    (r"heading offset (?P<a>[-\d.]+) deg, expected (?P<b>[-\d.]+)",
     L("飞控与动捕的航向偏差 {a}°，预期 {b}°", "FC heading minus mocap heading is {a}°, expected {b}°")),
    (r"vehicle moving at (?P<a>[\d.]+) m/s \(limit (?P<b>[\d.]+)\)",
     L("飞机还在以 {a} m/s 移动（上限 {b} m/s）", "the vehicle is still moving at {a} m/s (limit {b} m/s)")),
    (r"(?P<a>[\d.]+) m from the planned handover point \(limit (?P<b>[\d.]+) m\)",
     L("离计划交接点 {a} m（上限 {b} m）", "{a} m from the planned handover point (limit {b} m)")),
    (r"the task leaves the fence from here: margin (?P<a>[-\d.]+) m, with braking (?P<b>[-\d.]+) m",
     L("从当前位置开始，任务会超出围栏：余量 {a} m，计入刹停 {b} m", "from here the task leaves the fence: margin {a} m, with braking {b} m")),
    (r"the task leaves the height limits from here: margin (?P<a>[-\d.]+) m, with braking (?P<b>[-\d.]+) m",
     L("从当前位置开始，任务会超出高度范围：余量 {a} m，计入刹停 {b} m", "from here the task leaves the height limits: margin {a} m, with braking {b} m")),
    (r"the FC changed its mode during the window \(now (?P<a>\w+)\)",
     L("交接窗口内飞控换过模式（现在是 {a}）", "the FC changed its mode during the handover window (now {a})")),
    (r"the FC's mode is not known \(no heartbeat\)", L("不知道飞控处于什么模式（没有收到心跳）", "the FC's mode is not known (no heartbeat)")),
    (r"the FC is in (?P<a>\w+), not (?P<b>\w+)", L("飞控处于 {a} 模式，不是 {b}", "the FC is in {a}, not in {b}")),
    (r"no usable hover thrust from the FC.*", L("没有得到飞控的悬停推力", "no usable hover thrust from the FC")),
)
_HOVER = (                        # client/hover.estimate_hover
    (r"(?P<a>\d+) usable samples, (?P<b>\d+) needed(?: \(not used: (?P<c>[^)]*)\))?",
     L("可用样本 {a} 个，需要 {b} 个{c}", "{a} usable samples, {b} needed{c}")),
    (r"newest sample (?P<a>\d+) ms old \(limit (?P<b>\d+) ms\)",
     L("最新样本已是 {a} ms 前的（上限 {b} ms）", "the newest sample is {a} ms old (limit {b} ms)")),
    (r"(?P<a>\d+) ms without a sample \(limit (?P<b>\d+) ms\)",
     L("有 {a} ms 没有样本（上限 {b} ms）", "{a} ms without a sample (limit {b} ms)")),
    (r"scatter (?P<a>[\d.]+) > (?P<b>[\d.]+)", L("离散 {a}（上限 {b}）", "scatter {a} (limit {b})")),
    (r"(?P<a>\d+) of (?P<b>\d+) samples further than (?P<c>[\d.]+) from the median",
     L("{b} 个样本中有 {a} 个偏离中位数超过 {c}", "{a} of {b} samples more than {c} from the median")),
)
_HOVER_UNUSED = {"outside window": L("不在交接窗口内", "outside the window"), "repeated": L("重复", "repeated"),
                 "late": L("到得太晚", "too late"), "invalid": L("数值无效", "invalid"), "outlier": L("离群", "outliers")}


def hover_refusal_text(why: str) -> dict:
    """Why the hover thrust measured before handover was not believed, in plain words."""
    parts, rest = [], why
    while rest:
        hit = next(((m, t) for rx, t in _HOVER if (m := re.match(rx + r"(?:, |$)", rest))), None)
        if hit is None:
            parts.append(same(rest))
            break
        g = hit[0].groupdict()
        if "needed" in hit[1]["en"]:
            n = [x.split(" ", 1) for x in (g["c"] or "").split(", ") if x]
            g["c"] = fill(L("（未采用：{v}）", " (not used: {v})"),
                          v=join([fill(L("{w} {n} 个", "{n} {w}"), n=k, w=_HOVER_UNUSED.get(w, same(w))) for k, w in n], "，", ", ")) if n else L("", "")
        parts.append(fill(hit[1], **g))
        rest = rest[hit[0].end():]
    return join([L("交接前的悬停推力估计不可用", "no valid hover thrust estimate before handover"), join(parts, "，", ", ")], "：", ": ")


def refusal_text(reason: str | None) -> dict:
    """Why the law was not allowed to take over ("handover refused: a; b"), in plain words."""
    parts = []
    for r in re.sub(r"^handover refused:\s*", "", (reason or "").strip()).split("; "):
        if r.startswith("hover thrust estimate refused: "):
            parts.append(hover_refusal_text(r.partition(": ")[2]))
            continue
        hit = next(((m, t) for rx, t in _REFUSALS if (m := re.fullmatch(rx, r))), None)
        parts.append(fill(hit[1], **hit[0].groupdict()) if hit else same(r or "?"))
    return join(parts, "；", "; ")


_NO_RUN = {"planned, but there is no run folder": L("计划了，但没有这次飞行的文件夹", "planned, but there is no run folder"),
           "no manifest: the run did not finish": L("没有 manifest.json，运行没有结束", "no manifest.json: the run did not finish")}


def reason_text(reason: str | None) -> dict:
    """Why a run did not go to its end: a trip, a takeover, a refused handover, or the error as it is."""
    r = (reason or "").strip()
    if (m := re.match(r"computer too slow: (?P<w>.*) \(limit (?P<l>[\d.]+) ms\)", r)):     # runner/ground_run.GroundFlight.host
        w = re.sub(r"a step started (\d+) ms late", r"控制步最多迟到 \1 ms", m["w"])
        w = re.sub(r"the simulator paused for (\d+) ms", r"仿真器停顿 \1 ms", w).replace(", ", "，")
        return L(f"电脑来不及，这次飞行无效：{w}（上限 {m['l']} ms）", f"the computer was too slow, the run is void: {m['w']} (limit {m['l']} ms)")
    if "there is no weighing" in r:                      # client/laws.make_law
        return L("控制律需要起飞前称得的质量，但没有称重记录", "the law needs the mass weighed before take-off and there is no weighing")
    return _NO_RUN.get(r) or (refusal_text(r) if r.startswith("handover refused") else trip_text(r))


# What was at its limit when a run stopped early (analysis/diagnose.py: cause, cause_motor, first times)
LIMIT_CAUSES = {
    "motor_limit": L("电机输出到顶", "motor at its ceiling"),
    "law_limit": L("控制律推力到上限", "the law's thrust at its limit"),
    "motor_and_law_limit": L("电机输出和控制律推力都到上限", "motor and the law's thrust both at their limit"),
}


def cause_text(diag: dict | None) -> dict | None:
    """Why the vehicle could not stay inside the limits, in plain words; None without a diagnosed cause."""
    d = diag or {}
    cause, m = d.get("cause") or "", d.get("cause_motor") or 0
    if cause == "motor_limit":
        return L(f"{m} 号电机输出到顶，飞机没有更多推力", f"motor {m} at its ceiling: the vehicle had no more thrust")
    if cause == "law_limit":
        return L("控制律的推力指令停在它自己的上限，电机并未到顶", "the law's thrust command sat at its own limit; no motor was at its ceiling")
    if cause == "motor_and_law_limit":
        tm, tl = d.get("mot_sat_first_s"), d.get("law_lim_first_s")
        if is_num(tm) and is_num(tl):
            first = (L(f"电机先到（{tm:.1f} s，控制律 {tl:.1f} s）", f"the motor first ({tm:.1f} s, the law {tl:.1f} s)") if tm <= tl else
                     L(f"控制律先到（{tl:.1f} s，电机 {tm:.1f} s）", f"the law first ({tl:.1f} s, the motor {tm:.1f} s)"))
        else:
            first = L("先后不明", "order unknown")
        return fill(L(f"{m} 号电机输出到顶，控制律推力指令也到了上限，{{f}}", f"motor {m} at its ceiling and the law's thrust command at its limit, {{f}}"), f=first)
    return None


# ---------------------------------------------------------------- tasks

TASKS = {
    "hover_gust": L("阵风中悬停", "Hover in gusts"),
    "steps": L("阶跃响应", "Position steps"),
    "circle": L("圆轨迹跟踪", "Circle tracking"),
    "figure8": L("8 字轨迹跟踪", "Figure-8 tracking"),
    "push": L("推扰恢复", "Push recovery"),
    "motor_fault": L("电机部分失效", "Partial motor failure"),
    "derate_drop": L("飞行中推力下降", "In-flight thrust loss"),
    "indoor_hover": L("室内定点悬停", "Indoor hover"),
    "indoor_height": L("室内高度阶跃", "Indoor height step"),
    "indoor_circle": L("室内慢速圆轨迹", "Indoor slow circle"),
    "indoor_figure8": L("室内三维 8 字（两圈）", "Indoor 3D figure-eight (two laps)"),
    "t4_steps": L("阶跃响应（T4）", "Position steps (T4)"),
    "t4b_steps_flow": L("阶跃响应（T4-B）", "Position steps (T4-B)"),      # the sensors are a group attribute
    "t5_steps_wind": L("风中阶跃（T5）", "Position steps in wind (T5)"),
    "t6e_takeover": L("飞手接管（T6-E）", "Pilot takeover (T6-E)"),
}
_SHAPES = {"circle": L("圆", "circle"), "figure8": L("8 字", "figure-8")}
SENSORS = {"gps": L("GPS + 气压计", "GPS + baro"), "flow": L("光流 + 测距（无 GPS）", "optical flow + rangefinder (no GPS)")}


def _ms(v) -> str:
    return f"{v * 1e3:g} ms"


def _channel_text(c: dict) -> dict:
    """One direction of the emulated link."""
    zh, en = [f"延迟 {_ms(c['delay_s'])}"], [f"{_ms(c['delay_s'])} delay"]
    if c.get("jitter_s"):
        zh.append(f"平均抖动 {_ms(c['jitter_s'])}"); en.append(f"{_ms(c['jitter_s'])} mean jitter")
    loss = f"{c.get('drop_prob', 0) * 100:g}%"
    zh.append(f"丢包 {loss}"); en.append(f"{loss} loss")
    if c.get("burst_rate_hz"):
        every, long = f"{1 / c['burst_rate_hz']:g} s", f"{c['burst_mean_s']:g} s"
        zh.append(f"突发丢包 每 {every} 一次、平均 {long}"); en.append(f"a loss burst every {every}, {long} on average")
    return L("、".join(zh), ", ".join(en))


LINK_DIRS = {"up": L("上行", "uplink"), "down": L("下行", "downlink"), "both": L("双向", "both ways")}


def outages_text(outages) -> dict:
    """[[t_s, dur_s(, up | down | both)], ...]"""
    return join([fill(L("{t:g} s 起{d}中断 {n:g} s", "{d} out for {n:g} s from {t:g} s"), t=o[0], n=o[1],
                      d=LINK_DIRS[o[2]] if len(o) > 2 else L("", "samples")) for o in outages], "，", ", ")


def link_text(sc: dict) -> dict:
    """The telemetry link between the ground program and the FC (scenario link). Up: FC to ground."""
    k = sc.get("link") or {}
    if k.get("type", "direct") == "direct":
        return L("直连", "direct connection")
    if k["up"] == k["down"]:
        out = join([LINK_DIRS["both"], _channel_text(k["up"])], "", ": ")
    else:
        out = join([join([LINK_DIRS[d], _channel_text(k[d])], "", ": ") for d in ("up", "down")], "；", "; ")
    if k.get("reorder"):
        out = join([out, L("允许乱序", "frames may overtake")], "，", ", ")
    if k.get("outages"):
        out = join([out, outages_text(k["outages"])], "，", ", ")
    return out


def fence_text(sc: dict) -> dict:
    """Where the vehicle may be (scenario safety)."""
    s = sc["safety"]
    h = f"{s['alt_min_m']:g}–{s['alt_max_m']:g} m"
    if s.get("fence_type", "circle") != "rect":
        r = f"{s['fence_radius_m']:g} m"
        return L(f"以交接点为圆心、半径 {r}；高度 {h}", f"{r} around the handover point; height {h}")
    x0, x1, y0, y1 = s["fence_rect_m"]
    m, area = f"{s['body_radius_m'] + s['fence_margin_m']:g} m", f"x {x0:g} … {x1:g}, y {y0:g} … {y1:g} m"
    return L(f"场地矩形 {area}，机体中心离四边至少 {m}；高度 {h}", f"rectangle {area}, the vehicle's centre at least {m} inside it; height {h}")


def clock_text(sc: dict) -> dict:
    lo = sc.get("loop") or {}
    if lo.get("clock", "fc") == "ground":
        return L(f"地面电脑时钟，{lo['rate_hz']:g} Hz", f"the ground computer's clock, {lo['rate_hz']:g} Hz")
    return L("飞控的位置消息", "the FC's position messages")


def state_source_text(sc: dict) -> dict:
    """Where the outer loop's position and velocity come from (scenario state_source; older runs: the EKF)."""
    ss = sc.get("state_source") or {}
    if ss.get("type", "fc") != "mocap":
        return L("飞控 EKF", "the FC's EKF")
    mc = ss["mocap"]
    zh, en = [f"动捕 {mc['rate_hz']:g} Hz、延迟 {mc['delay_s'] * 1e3:g} ms"], [f"motion capture, {mc['rate_hz']:g} Hz, {mc['delay_s'] * 1e3:g} ms delay"]
    if mc.get("frame_yaw_deg"):                        # what sets mocap groups apart (defaults: none of it)
        zh.append(f"坐标系转 {mc['frame_yaw_deg']:g}°"); en.append(f"frame turned {mc['frame_yaw_deg']:g}°")
    if mc.get("align_heading") is False:
        zh.append("不对齐航向"); en.append("heading not aligned")
    if mc.get("drop_prob"):
        zh.append(f"丢帧 {mc['drop_prob'] * 100:g}%"); en.append(f"{mc['drop_prob'] * 100:g}% frames lost")
    if mc.get("burst_rate_hz"):
        zh.append(f"遮挡 每 {1 / mc['burst_rate_hz']:g} s 一次"); en.append(f"occlusion every {1 / mc['burst_rate_hz']:g} s")
    if mc.get("outages"):
        zh.append(f"中断 {len(mc['outages'])} 次"); en.append(f"{len(mc['outages'])} outage(s)")
    if mc.get("jitter_s"):
        zh.append(f"抖动 {_ms(mc['jitter_s'])}"); en.append(f"{_ms(mc['jitter_s'])} jitter")
    if mc.get("jumps"):
        zh.append(f"误识别 {len(mc['jumps'])} 次"); en.append(f"wrong body reported {len(mc['jumps'])} time(s)")
    if mc.get("yaw_err_deg"):
        zh.append(f"{mc['yaw_err_t_s']:g} s 起航向误差 {mc['yaw_err_deg']:g}°"); en.append(f"yaw error {mc['yaw_err_deg']:g}° from {mc['yaw_err_t_s']:g} s")
    return L("、".join(zh), ", ".join(en))


def task_title(name: str | None) -> dict:
    """Display name of a scenario; an unknown name is shown as it is."""
    return TASKS.get(name or "", same(name or "?"))


def wind_text(env: dict) -> dict:
    w, g = env.get("wind") or {}, env.get("gusts") or {}
    spd, sig, turb = w.get("speed_ms", 0), g.get("sigma_ms", 0), w.get("turbulence_ms", 0)
    parts = []
    if spd > 0:
        parts.append(fill(L("平均风 {s:g} m/s，来自{c}（{d:g}°）", "mean wind {s:g} m/s from {c} ({d:g}°)"),
                          s=spd, c=compass(w.get("dir_deg", 0)), d=w.get("dir_deg", 0)))
    if sig > 0:
        parts.append(L(f"低频阵风 σ {sig:g} m/s", f"low-frequency gusts σ {sig:g} m/s"))
    if turb > 0:
        parts.append(L(f"湍流 σ {turb:g} m/s", f"turbulence σ {turb:g} m/s"))
    return join(parts, "，", ", ") if parts else L("无风", "still air")


def task_text(sc: dict) -> dict:
    """What the reference does."""
    task = sc["task"]
    if task.get("type") == "trajectory":
        tj = task["trajectory"]
        circle = tj["shape"] == "circle"
        s = fill(L("沿水平{sh}轨迹飞 {c:g} 圈：{k} {r:g} m，每圈 {p:g} s", "Fly {c:g} laps of a horizontal {sh}: {k} {r:g} m, {p:g} s per lap"),
                 sh=_SHAPES.get(tj["shape"], same(tj["shape"])), c=tj["cycles"], r=tj["size_m"], p=tj["period_s"],
                 k=L("半径", "radius") if circle else L("半宽", "half-width"))
        if tj.get("vertical_m"):
            s = join([s, L(f"每圈高度起伏 {tj['vertical_m']:g} m", f"with a {tj['vertical_m']:g} m altitude excursion per lap")], "，", ", ")
    elif len(task["steps"]) > 1:
        st = task["steps"]
        moves = [move_text(*(a - b for a, b in zip(st[i][1:], st[i - 1][1:]))) or L("保持", "hold") for i in range(1, len(st))]
        s = join([L("依次阶跃：", "Position steps: "), join(moves, " → ", " → ")], "", "")
    else:
        s = L(f"定点悬停 {task['duration_s']:g} s", f"Hold position for {task['duration_s']:g} s")
    return s


def summary(sc: dict) -> dict:
    """What the scenario does, written from its values (so it cannot go out of date)."""
    task, env = sc["task"], sc["environment"]
    parts = [task_text(sc)]
    if (env.get("wind") or {}).get("speed_ms", 0) > 0 or (env.get("gusts") or {}).get("sigma_ms", 0) > 0:
        parts.append(wind_text(env))
    if env.get("sensors") == "flow":
        parts.append(L("用光流 + 测距定位（无 GPS）", "position from optical flow + rangefinder (no GPS)"))
    if (sc.get("state_source") or {}).get("type", "fc") == "mocap":
        parts.append(L("外环的位置和速度取自动捕", "the outer loop takes position and velocity from motion capture"))
    evs = sorted(task.get("events") or [], key=lambda e: e["t_s"])
    if evs:
        parts.append(join([fill(L("{t:g} s {e}", "{e} at {t:g} s"), t=e["t_s"], e=event_text(e)) for e in evs], "，", ", "))
    for p in task.get("pilot_modes") or []:
        parts.append(fill(L("{t:g} s {e}", "{e} at {t:g} s"), t=p["t_s"], e=pilot_text(p["mode"])))
    out = join(parts, "；", "; ")
    return {"zh": out["zh"] + "。", "en": out["en"] + "."}


def speed_text(run: dict) -> dict:
    s = run.get("speedup", 1.0)
    su = run.get("setup_speedup") or s
    return (L(f"全程 {s:g}× 仿真速度", f"{s:g}× sim speed throughout") if su == s else
            L(f"起降 {su:g}×、外环 {s:g}× 仿真速度", f"takeoff / landing at {su:g}×, outer loop at {s:g}×"))


def group_attrs(sc: dict) -> dict:
    """What a batch group is, besides its task and its theta point: the things two groups of the same task
    can differ in. group_titles() names a group by the ones that do differ."""
    env, ctl = sc["environment"], sc["controller"]
    return {"sensors": SENSORS.get(env["sensors"], same(str(env["sensors"]))), "wind": wind_text(env),
            "law": law_text(ctl["law"], ctl.get("args")), "speed": speed_text(sc["run"]),
            "prior": prior_text(ctl.get("hover_thrust", "fc")), "state": state_source_text(sc), "link": link_text(sc)}


def prior_text(hover_thrust) -> dict:
    """Where the law's hover thrust comes from. Per group, so a value set per vehicle point (a sweep's
    `points`) reads the same for the whole group; the value of a run is in facts()."""
    if hover_thrust == "fc_out":
        return L("悬停推力取自飞控交接前的实际推力", "hover thrust from the FC's actual thrust before handover")
    if hover_thrust == "fc":
        return L("悬停推力取自飞控参数", "hover thrust from the FC parameter")
    return L("悬停推力在场景里设定", "hover thrust set in the scenario")


ATTRS = {"sensors": L("定位传感器", "Sensors"), "wind": L("风", "Wind"), "law": L("控制律", "Control law"),
         "speed": L("仿真速度", "Sim speed"), "prior": L("告诉控制律的悬停推力", "Hover thrust given to the law"),
         "state": L("外环状态来源", "Outer-loop state source"),
         "link": L("遥测链路", "Telemetry link")}                  # names of the group_attrs() keys


def group_titles(groups: dict) -> dict:
    """{group label: display title}. groups: {label: {"name": scenario name, "attrs": group_attrs(...)}}.

    A task flown in one group is named by the task. Several groups of the same task (e.g. one per sensor
    profile) get the task name plus what differs between them ("… · optical flow + rangefinder").
    """
    by_task: dict = {}
    for label, g in groups.items():
        by_task.setdefault(g.get("name") or label, []).append(label)
    out = {}
    for name, labs in by_task.items():
        if len(labs) == 1:
            out[labs[0]] = task_title(name)
            continue
        keys = [k for k in groups[labs[0]]["attrs"]
                if len({json.dumps(groups[x]["attrs"].get(k), sort_keys=True) for x in labs}) > 1]
        for x in labs:
            extra = [groups[x]["attrs"][k] for k in keys] or [same(x)]
            out[x] = join([task_title(name)] + extra, " · ", " · ")
    return out


# Scenario keys in words: (name, unit, scale). For what sets runs apart (variant_texts) and for tables of a
# run's settings. Outages, wrong bodies, events and pilot modes have sentences of their own (setting_text).
SETTINGS = {
    "environment.sensors": (L("定位传感器", "sensors"), "", 1),
    "environment.wind.speed_ms": (L("平均风速", "mean wind"), "m/s", 1),
    "environment.wind.dir_deg": (L("风向（来向）", "wind from"), "°", 1),
    "environment.wind.turbulence_ms": (L("湍流 σ", "turbulence σ"), "m/s", 1),
    "environment.gusts.sigma_ms": (L("阵风 σ", "gust σ"), "m/s", 1),
    "controller.hover_thrust": (L("悬停推力先验", "hover-thrust prior"), "", 1),
    "preflight.weighed_mass.type": (L("起飞前称重", "weighing before take-off"), "", 1),
    "preflight.weighed_mass.value_kg": (L("称重读数", "reading of the scale"), "kg", 1),
    "preflight.weighed_mass.bias_kg": (L("称重偏差", "bias of the scale"), "kg", 1),
    "preflight.weighed_mass.sd_kg": (L("称重离散", "scatter of the scale"), "kg", 1),
    "preflight.weighed_mass.source": (L("称重来源", "weighed by"), "", 1),
    "preflight.weighed_mass.config_id": (L("称重时的构型", "configuration weighed"), "", 1),
    "task.alt_m": (L("交接高度", "handover height"), "m", 1),
    "task.settle_s": (L("交接前悬停", "hover before handover"), "s", 1),
    "task.handover_xy_m": (L("计划交接点", "planned handover point"), "m", 1),
    "task.handover_tol_m": (L("交接点允许偏差", "handover point tolerance"), "m", 1),
    "loop.clock": (L("外环节拍", "outer loop paced by"), "", 1),
    "loop.rate_hz": (L("外环频率", "outer-loop rate"), "Hz", 1),
    "loop.sync_window_s": (L("交接前对时窗口", "clock-sync window before handover"), "s", 1),
    "link.type": (L("遥测链路", "telemetry link"), "", 1),
    "link.reorder": (L("链路允许乱序", "frames may overtake"), "", 1),
    **{f"link.{d}.{k}": (join([LINK_DIRS[d], n], "", ", "), u, f) for d in ("up", "down") for k, n, u, f in (
        ("delay_s", L("固定延迟", "fixed delay"), "ms", 1e3), ("jitter_s", L("平均抖动", "mean jitter"), "ms", 1e3),
        ("drop_prob", L("丢包率", "loss"), "%", 100), ("burst_rate_hz", L("突发丢包频率", "loss bursts"), "1/s", 1),
        ("burst_mean_s", L("突发丢包平均时长", "mean burst length"), "s", 1))},
    "state_source.type": (L("外环状态来源", "outer-loop state source"), "", 1),
    **{f"state_source.mocap.{k}": (n, u, f) for k, n, u, f in (
        ("rate_hz", L("动捕帧率", "mocap frame rate"), "Hz", 1), ("delay_s", L("动捕延迟", "mocap delay"), "ms", 1e3),
        ("jitter_s", L("动捕平均抖动", "mocap mean jitter"), "ms", 1e3),
        ("reported_latency_s", L("动捕自报延迟", "latency the mocap reports"), "ms", 1e3),
        ("assumed_latency_s", L("动捕不报延迟时按", "mocap latency assumed without a report"), "ms", 1e3),
        ("max_jump_m", L("动捕跳变上限", "largest mocap jump accepted"), "m", 1),
        ("noise_pos_m", L("动捕位置噪声", "mocap position noise"), "mm", 1e3),
        ("noise_yaw_deg", L("动捕航向噪声", "mocap heading noise"), "°", 1),
        ("drop_prob", L("动捕丢帧率", "mocap frames lost"), "%", 100),
        ("burst_rate_hz", L("动捕遮挡频率", "mocap occlusions"), "1/s", 1),
        ("burst_mean_s", L("动捕遮挡平均时长", "mean occlusion length"), "s", 1),
        ("frame_yaw_deg", L("动捕坐标系转角", "mocap frame turned by"), "°", 1),
        ("yaw_err_deg", L("动捕航向误差", "mocap heading error"), "°", 1),
        ("yaw_err_t_s", L("动捕航向误差起始", "mocap heading error from"), "s", 1),
        ("home_xyz_m", L("起飞点在动捕系的位置", "take-off point in the mocap frame"), "m", 1),
        ("offset_expect_deg", L("预期航向偏差", "expected heading offset"), "°", 1),
        ("offset_tol_deg", L("航向偏差容许值", "heading offset tolerance"), "°", 1),
        ("align_heading", L("按航向偏差对齐", "heading aligned"), "", 1),
        ("align_window_s", L("航向偏差测量窗口", "heading offset window"), "s", 1),
        ("align_sd_max_deg", L("航向偏差离散上限", "heading offset scatter limit"), "°", 1),
        ("velocity", L("动捕速度来源", "mocap velocity from"), "", 1),
        ("vel_cutoff_hz", L("动捕速度滤波截止", "mocap velocity cutoff"), "Hz", 1),
        ("noise_vel_ms", L("动捕速度噪声", "mocap velocity noise"), "m/s", 1),
        ("extrapolate", L("动捕位置外推", "mocap position extrapolated"), "", 1))},
    **{f"safety.{k}": (n, u, f) for k, n, u, f in (
        ("max_tilt_deg", L("安全层倾角上限", "supervisor's tilt limit"), "°", 1),
        ("thrust_min", L("安全层推力下限", "supervisor's lowest thrust"), "", 1),
        ("thrust_max", L("安全层推力上限", "supervisor's highest thrust"), "", 1),
        ("max_att_deg", L("实测倾角上限", "limit on the measured tilt"), "°", 1),
        ("fence_type", L("围栏形状", "fence shape"), "", 1), ("fence_radius_m", L("围栏半径", "fence radius"), "m", 1),
        ("fence_rect_m", L("场地矩形 [x 下限, x 上限, y 下限, y 上限]", "site rectangle [x min, x max, y min, y max]"), "m", 1),
        ("body_radius_m", L("机体半径（含桨）", "vehicle radius, props included"), "m", 1),
        ("fence_margin_m", L("围栏额外余量", "extra margin to the fence"), "m", 1),
        ("alt_min_m", L("高度下限", "lowest height"), "m", 1), ("alt_max_m", L("高度上限", "greatest height"), "m", 1),
        ("alt_stop_check", L("检查预计刹停高度", "predicted stopping height checked"), "", 1),
        ("brake_accel", L("刹车模型加速度", "braking model, acceleration"), "m/s²", 1),
        ("brake_jerk", L("刹车模型加加速度", "braking model, jerk"), "m/s³", 1),
        ("brake_delay_s", L("刹车生效延迟", "delay until braking acts"), "ms", 1e3),
        ("track_err_max_m", L("跟踪误差上限", "tracking error limit"), "m", 1),
        ("state_timeout_s", L("飞控状态超时", "state timeout"), "ms", 1e3),
        ("att_timeout_s", L("姿态数据超时", "attitude timeout"), "ms", 1e3),
        ("mocap_timeout_s", L("动捕数据超时", "mocap timeout"), "ms", 1e3),
        ("echo_timeout_s", L("指令未到达超时", "command-arrival timeout"), "ms", 1e3),
        ("heading_drift_max_deg", L("航向漂移上限", "heading drift limit"), "°", 1))},
}
_WORDS = {"ground": L("地面电脑时钟", "the ground clock"), "fc": L("飞控", "the FC"), "mocap": L("动捕", "motion capture"),
          "direct": L("直连", "direct"), "emulated": L("仿真链路", "emulated"), "rect": L("矩形", "rectangle"),
          "circle": L("圆", "circle"), "diff_lpf": L("位置差分滤波", "filtered difference of positions"),
          "sdk": L("动捕软件", "the system itself"), True: L("是", "yes"), False: L("否", "no"), None: L("未设", "not set"),
          "fc_out": L("飞控交接前的实际推力", "the FC's thrust before handover"),
          "exact": L("与真实延迟相同（仿真的理想情况）", "the true delay (an ideal of the simulation)"),
          "none": L("没有", "none"), "ideal": L("无误差", "without error"), "error": L("有误差", "with an error"),
          "fixed": L("固定读数", "a fixed reading"), **SENSORS}


def setting_text(key: str, value) -> dict:
    """One scenario setting as "name value unit"; an unknown key as key=value."""
    if key == "state_source.mocap.outages":
        return join([L("动捕", "mocap"), outages_text(value)], " ", " ") if value else L("动捕无中断", "no mocap outage")
    if key == "link.outages":
        return join([L("链路", "link:"), outages_text(value)], " ", " ") if value else L("链路无中断", "no link outage")
    if key == "link.sync_outages":
        return (join([L("交接前（从对时开始计）链路", "before handover (counted from the clock sync) link:"), outages_text(value)], " ", " ") if value
                else L("交接前链路无中断", "no link outage before handover"))
    if key == "link.block_up":
        return (fill(L("链路不传 MAVLink 消息 {v}", "the link drops MAVLink messages {v}"), v=", ".join(map(str, value))) if value
                else L("链路不屏蔽消息", "no message blocked"))
    if key == "state_source.mocap.reported_latency_s" and value is None:
        return L("动捕不报告延迟", "the mocap reports no latency")
    if key == "state_source.mocap.jumps":
        return (join([L(f"{j[0]:g} s 起 {j[1]:g} s 内动捕报告的是别的刚体（偏 {math.hypot(*j[2:]):g} m）",
                        f"mocap reports another body for {j[1]:g} s from {j[0]:g} s ({math.hypot(*j[2:]):g} m away)") for j in value], "，", ", ")
                if value else L("动捕无误识别", "no wrong body"))
    if key in ("task.events", "task.pilot_modes"):
        if not value:
            return L("无扰动", "no disturbance") if key == "task.events" else L("飞手不接管", "no pilot takeover")
        return join([fill(L("{t:g} s {e}", "{e} at {t:g} s"), t=e["t_s"], e=pilot_text(e["mode"]) if "mode" in e else event_text(e))
                     for e in value], "，", ", ")
    if key not in SETTINGS:
        return same(f"{key}={json.dumps(value) if isinstance(value, (list, dict)) else value}")
    name, unit, scale = SETTINGS[key]
    if is_num(value):
        val = same(with_unit(f"{round(value * scale, 6):g}", unit))
    elif isinstance(value, (list, tuple)):
        val = same(with_unit("[" + ", ".join(f"{v:g}" if is_num(v) else str(v) for v in value) + "]", unit))
    else:
        val = _WORDS.get(value, same(str(value)))
    return join([name, val], " ", " ")


def flat(d: dict, pre: str = ""):
    """(dotted key, value) of every leaf of a nested dict."""
    for k, v in (d or {}).items():
        if isinstance(v, dict) and v:
            yield from flat(v, pre + k + ".")
        else:
            yield pre + k, v


_LINK_KEYS = tuple(k for k in SETTINGS if k.startswith(("link.up.", "link.down.")))
# no condition of a flight: names, noise, judgement, and what has a column of its own (vehicle, law)
_NO_CONDITION = ("name", "description", "run.", "pass", "metrics.", "vehicle.", "controller.law", "controller.args",
                 "controller.hover_estimate.")
_TASK_KEYS = ("task.type", "task.duration_s", "task.steps", "task.trajectory")      # said together, as task_text()


@functools.cache
def _defaults() -> dict:
    import yaml
    return yaml.safe_load((Path(__file__).resolve().parents[1] / "scenarios" / "defaults.yaml").read_text(encoding="utf-8"))


def _with_defaults(sc: dict, base: dict | None = None) -> dict:
    """An older run's scenario with the sections it was written without: what they say is how it was flown."""
    out = dict(_defaults() if base is None else base)
    for k, v in (sc or {}).items():
        out[k] = _with_defaults(v, out[k]) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


def variant_texts(scs: list[dict]) -> list[dict | None]:
    """What sets each of these scenarios apart from the others, None for "nothing". A setting is named where
    it differs from the most common value; the link's delay, jitter and loss are always given together, and so is
    the task if runs of one task name fly different ones."""
    raw, scs = scs, [_with_defaults(sc) if sc.get("task") and sc.get("safety") else sc for sc in scs]
    fs = [{k: v for k, v in flat(sc) if not k.startswith(_NO_CONDITION)} for sc in scs]
    moves = [json.dumps({k: v for k, v in f.items() if k.startswith(_TASK_KEYS)}, sort_keys=True) for f in fs]
    fs = [{k: v for k, v in f.items() if not k.startswith(_TASK_KEYS)} for f in fs]
    words = [task_text(sc) if len(set(moves)) > 1 and "steps" in (sc.get("task") or {}) else None for sc in scs]
    txt = [{k: json.dumps(v, sort_keys=True) for k, v in f.items()} for f in fs]
    keys = [k for k in dict.fromkeys(k for f in fs for k in f) if len({f[k] for f in txt if k in f}) > 1]
    link = any(k in _LINK_KEYS for k in keys)
    base = {}
    for k in keys:
        vals = [f[k] for f in txt if k in f]
        base[k] = max(dict.fromkeys(vals), key=vals.count)
    out = []
    for sc, f, t in zip(scs, fs, txt):
        parts = [link_text({"link": {**sc["link"], "outages": []}})] if link and "link" in sc else []
        parts = ([w] if (w := words[len(out)]) else []) + parts
        parts += [setting_text(k, f[k]) for k in keys if k in f and k not in _LINK_KEYS and t[k] != base[k]]
        out.append(join(parts, "；", "; ") if parts else None)
    return out


def latency_claim_text(mc: dict) -> dict:
    """What the motion capture says about its own latency (scenario state_source.mocap), beside the real one."""
    rep = mc.get("reported_latency_s")
    if rep is None:
        return L(f"不报告延迟，按 {_ms(mc.get('assumed_latency_s', 0.0))} 计", f"reports no latency, {_ms(mc.get('assumed_latency_s', 0.0))} assumed")
    return L("自报延迟准确", "reports its latency correctly") if rep == "exact" else L(f"自报延迟 {_ms(rep)}", f"reports {_ms(rep)}")


_INPUT_SOURCES = (                                        # runner/run.HOVER_SOURCE, runner/weighing.py
    ("ATTITUDE_TARGET.thrust", L("飞控交接前悬停时的推力指令", "the FC's thrust command in the hover before handover")),
    ("parameter MOT_THST_HOVER", L("飞控参数", "the FC parameter")), ("number set in the scenario", L("场景里指定", "set in the scenario")),
    ("simulated scale", L("仿真称重", "simulated scale")))


def input_source_text(source: str | None) -> dict:
    return next((t for k, t in _INPUT_SOURCES if (source or "").startswith(k)), same(source or "?"))


def weighing_text(w: dict | None) -> dict:
    """The weighing before take-off (scenario preflight.weighed_mass, or a record of a real one)."""
    if not w or w.get("type") == "none" or (w.get("value_kg") is None and w.get("type") in (None, "fixed")):
        return L("没有称重", "not weighed")
    t = w.get("type")
    if t in ("ideal", "error"):
        return L("仿真称重，无误差", "simulated scale without error") if t == "ideal" else \
            L(f"仿真称重，偏差 {w['bias_kg']:g} kg、离散 {w['sd_kg']:g} kg", f"simulated scale, bias {w['bias_kg']:g} kg, scatter {w['sd_kg']:g} kg")
    cfg = f"，构型 {w['config_id']}" if w.get("config_id") else "", f", configuration {w['config_id']}" if w.get("config_id") else ""
    return L(f"{w['value_kg']:.3f} kg（{w.get('source')}{cfg[0]}）", f"{w['value_kg']:.3f} kg ({w.get('source')}{cfg[1]})")


LAWS = {"pd": L("PD 测试控制律", "PD test law")}
BASELINES = {                                             # client/baselines.py, controller.args.name
    "pd_ff": L("PD，带前馈（基线）", "PD with feedforward (baseline)"), "pd_no_ff": L("PD，无前馈", "PD, no feedforward"),
    "pd_low": L("PD，低增益", "PD, low gains"), "pd_high": L("PD，高增益", "PD, high gains"),
    "pd_underdamped": L("PD，欠阻尼", "PD, underdamped"), "pd_int": L("PD，加水平积分", "PD with horizontal integrator"),
    "pd_wrong_prior": L("PD，悬停推力给错且无高度积分", "PD, wrong hover thrust and no height integrator"),
    "cascade_pi": L("串级 PI", "cascaded PI"), "pd_filtered": L("PD，指令低通", "PD, filtered command"),
    "pd_lead_drag": L("PD，补偿滞后和阻力", "PD with lag and drag compensation"),
    "observer_pd": L("PD，带扰动观测器", "PD with disturbance observer"),
    "lead_drag_stiff": L("PD，补偿滞后和阻力，高增益", "PD with lag and drag compensation, high gains"),
    "cascade_stiff": L("串级 PI，高增益", "cascaded PI, high gains"), "pd_stiff": L("PD，很高增益", "PD, very high gains"),
    "pd_too_stiff": L("PD，过高增益", "PD, gains too high"),
}


def law_text(law: str, args: dict | None) -> dict:
    """The law and the settings that differ between runs, in words; anything unknown as name=value."""
    args = json.loads(json.dumps(args or {}))           # deep copy
    if law == "client.baselines:Baseline" and args.get("name") in BASELINES:
        return BASELINES[args["name"]]
    parts = [LAWS.get(law, same(law))]
    if law == "pd":
        parts.append(L("带前馈", "with feedforward") if args.pop("feedforward", True) else L("无前馈", "no feedforward"))
        gains = args.pop("gains", None) or {}
        if "ki_xy" in gains:
            ki = gains.pop("ki_xy")
            parts.append(L(f"水平积分增益 {ki:g}", f"horizontal integrator gain {ki:g}") if ki else L("无水平积分", "no horizontal integrator"))
        if gains:
            args["gains"] = gains
        if "max_tilt_deg" in args:
            v = args.pop("max_tilt_deg")
            parts.append(L(f"最大倾角 {v:g}°", f"max tilt {v:g}°"))
        if "thrust_limits" in args:
            lo, hi = args.pop("thrust_limits")
            parts.append(L(f"推力范围 {lo:g}–{hi:g}", f"thrust range {lo:g}–{hi:g}"))
    parts += [same(f"{k}={v}") for k, v in flat(args)]
    return join(parts, "，", ", ")


# ---------------------------------------------------------------- metric catalogue

GROUPS = {
    "track": L("跟踪精度", "Tracking"),
    "step": L("阶跃响应", "Step response"),
    "event": L("扰动响应", "Disturbance response"),
    "est": L("状态估计（EKF 对真值）", "State estimate (EKF vs truth)"),
    "src": L("外环状态来源（动捕）", "Outer-loop state source (motion capture)"),
    "act": L("倾角与推力余量", "Tilt and thrust margin"),
    "link": L("指令链路", "Command link"),
    "ctl": L("控制输入", "Control input"),
    "run": L("运行", "Run"),
    "other": L("其他", "Other"),
}


@dataclass(frozen=True)
class Spec:
    rx: str                      # full-match pattern of the key; (?P<i>\d+) = segment / event index
    name: dict
    unit: str
    group: str
    help: dict                   # may use {band} (settling band [m]) and {win} (final window [s])
    scale: float = 1.0           # shown value = stored value * scale (fractions as %)
    kind: str = ""               # what a NaN means: "recover" | "rise" | "settle" | "never"; "flag" = yes / no;
                                 # "motor" = a motor number (0 = none)
    ctx: str = ""                # "seg" | "ev": the index names a segment / an event


_TRUE = L("真实位置", "true position")
SPECS = (
    Spec(r"iae_m_s", L("累计位置误差", "Integrated position error"), "m·s", "track",
         L("真实位置与目标的距离对时间的积分（IAE），全程", "integral over the run of the distance between true position and setpoint (IAE)")),
    Spec(r"iae_h_m_s", L("累计位置误差 · 水平", "Integrated position error, horizontal"), "m·s", "track",
         L("同上，只算水平分量", "the same for the horizontal part")),
    Spec(r"iae_v_m_s", L("累计位置误差 · 垂直", "Integrated position error, vertical"), "m·s", "track",
         L("同上，只算高度", "the same for the altitude")),
    Spec(r"hold_rms_h_m", L("定点保持误差 · 水平", "Hold error, horizontal"), "m", "track",
         L("每段最后 {win:g} s 内真实位置到目标的水平距离（RMS）", "horizontal distance from the setpoint over the last {win:g} s of every segment (RMS)")),
    Spec(r"hold_rms_v_m", L("定点保持误差 · 垂直", "Hold error, vertical"), "m", "track",
         L("每段最后 {win:g} s 内的高度误差（RMS）", "altitude error over the last {win:g} s of every segment (RMS)")),
    Spec(r"traj_rms_m", L("轨迹跟踪误差", "Tracking error"), "m", "track",
         L("运动期间真实位置到参考点的距离（RMS）", "distance from the moving reference during the motion (RMS)")),
    Spec(r"traj_rms_h_m", L("轨迹跟踪误差 · 水平", "Tracking error, horizontal"), "m", "track",
         L("同上，只算水平分量", "the same for the horizontal part")),
    Spec(r"traj_rms_v_m", L("轨迹跟踪误差 · 垂直", "Tracking error, vertical"), "m", "track",
         L("同上，只算高度", "the same for the altitude")),
    Spec(r"traj_max_m", L("轨迹跟踪最大误差", "Largest tracking error"), "m", "track",
         L("运动期间离参考点最远的一刻", "the farthest the vehicle got from the moving reference")),

    Spec(r"seg(?P<i>\d+)_final_err_m", L("稳态误差", "Final error"), "m", "step",
         L("该段最后 {win:g} s 的平均真实位置与目标的距离", "distance between the mean true position over the last {win:g} s and the setpoint"), ctx="seg"),
    Spec(r"seg(?P<i>\d+)_final_std_m", L("稳态抖动", "Final spread"), "m", "step",
         L("该段最后 {win:g} s 内真实位置的散布（标准差）", "spread of the true position over the last {win:g} s (standard deviation)"), ctx="seg"),
    Spec(r"seg(?P<i>\d+)_rise_s", L("上升时间", "Rise time"), "s", "step",
         L("从走完阶跃的 10 % 到 90 % 所用的时间", "time from 10 % to 90 % of the step"), kind="rise", ctx="seg"),
    Spec(r"seg(?P<i>\d+)_overshoot_pct", L("超调量", "Overshoot"), "%", "step",
         L("冲过目标的最大距离，占阶跃长度的百分比", "largest distance past the setpoint, in percent of the step length"), ctx="seg"),
    Spec(r"seg(?P<i>\d+)_settle_s", L("调节时间", "Settling time"), "s", "step",
         L("阶跃后最后一次离目标超过 {band:g} m 的时刻", "time after the step of the last sample farther than {band:g} m from the setpoint"),
         kind="settle", ctx="seg"),
    Spec(r"seg(?P<i>\d+)_settled", L("段末已稳定", "Settled at the end"), "", "step",
         L("段末是否在目标 ±{band:g} m 以内", "whether the segment ends within {band:g} m of the setpoint"), kind="flag", ctx="seg"),
    Spec(r"seg(?P<i>\d+)_cross_max_m", L("最大侧向偏离", "Largest cross-track error"), "m", "step",
         L("离阶跃起止点连线最远的距离", "largest distance from the straight line of the step"), ctx="seg"),

    Spec(r"ev(?P<i>\d+)_max_dev_m", L("最大偏离", "Largest deviation"), "m", "event",
         L("扰动后位置误差的最大变化，相对扰动前 1 s 的平均误差（原有的偏差不计入）",
           "largest change of the position error after the disturbance, relative to its mean over the second before (a standing offset is not counted)"),
         ctx="ev"),
    Spec(r"ev(?P<i>\d+)_recover_s", L("恢复时间", "Recovery time"), "s", "event",
         L("扰动后回到原位置 ±{band:g} m 以内并不再离开所用的时间", "time until the vehicle is back within {band:g} m of where it was, for good"),
         kind="recover", ctx="ev"),
    Spec(r"ev(?P<i>\d+)_margin_pwm", L("推力余量", "Thrust margin"), "µs", "event",
         L("扰动后最弱的电机还能比悬停输出高多少（PWM）；接近 0 或为负时保不住高度",
           "how far the weakest motor can still go above its hover output after the disturbance (PWM); near or below 0 the altitude cannot be held"),
         ctx="ev"),

    Spec(r"est_err_h_rms_m", L("EKF 水平位置误差", "EKF position error, horizontal"), "m", "est",
         L("飞控估计的位置与仿真真值的水平距离（RMS）", "horizontal distance between the FC's estimate and the simulator's truth (RMS)")),
    Spec(r"est_err_v_rms_m", L("EKF 高度误差", "EKF altitude error"), "m", "est",
         L("飞控估计的高度与真值之差（RMS）", "difference between estimated and true altitude (RMS)")),
    Spec(r"est_err_h_max_m", L("EKF 水平位置最大误差", "Largest EKF position error, horizontal"), "m", "est",
         L("估计位置离真值最远的一刻", "the farthest the estimate got from the truth")),
    Spec(r"est_drift_h_m", L("EKF 水平漂移", "EKF drift, horizontal"), "m", "est",
         L("估计误差从第 1 秒到最后 1 秒的变化；光流定位时会随时间增长", "change of the estimate's error from the first to the last second; grows with optical flow")),
    Spec(r"est_drift_v_m", L("EKF 高度漂移", "EKF drift, altitude"), "m", "est",
         L("高度估计误差从第 1 秒到最后 1 秒的变化", "change of the altitude estimate's error from the first to the last second")),

    Spec(r"state_err_h_rms_m", L("外环状态误差 · 水平", "Loop state error, horizontal"), "m", "src",
         L("控制律用的位置（动捕，外推到这一步）与真实位置的水平距离（RMS）",
           "horizontal distance between the position the law used (mocap, extrapolated to the step) and the true position (RMS)")),
    Spec(r"state_err_v_rms_m", L("外环状态误差 · 垂直", "Loop state error, vertical"), "m", "src",
         L("同上，高度（RMS）", "the same for the altitude (RMS)")),
    Spec(r"state_vel_err_rms_ms", L("外环速度误差", "Loop velocity error"), "m/s", "src",
         L("控制律用的速度（动捕位置差分滤波，或动捕软件给的速度）与真实速度之差（RMS）", "difference between the velocity the law used (filtered mocap difference, or the system's own velocity) and the true velocity (RMS)")),
    Spec(r"mocap_age_p50_ms", L("动捕数据时延 · 中位数", "Mocap sample age, median"), "ms", "src",
         L("每一步用的最新动捕样本距采集的时间（飞控时钟）", "time since capture of the newest mocap sample at each step (FC clock)")),
    Spec(r"mocap_age_max_ms", L("动捕数据时延 · 最大", "Mocap sample age, largest"), "ms", "src",
         L("同上，最旧的一次；超过动捕超时就中止", "the same, oldest; the loop stops above the mocap timeout")),
    Spec(r"mocap_drop_frac", L("动捕丢帧率", "Mocap frames lost"), "%", "src",
         L("外环期间丢失的动捕帧占比", "share of mocap frames lost during the outer loop"), scale=100),
    Spec(r"heading_offset_deg", L("航向偏差（交接时）", "Heading offset at handover"), "°", "src",
         L("交接前悬停时飞控航向减动捕航向的平均值；控制律按它把坐标轴转到动捕坐标系", "mean FC heading minus mocap heading in the hover before handover; the law's axes are turned by it into the mocap frame")),
    Spec(r"heading_align_sd_deg", L("航向偏差离散度", "Heading offset scatter"), "°", "src",
         L("测航向偏差时的圆标准差；过大不交接", "circular standard deviation while measuring the offset; no handover above the limit")),
    Spec(r"heading_drift_max_deg", L("航向偏差最大漂移", "Largest heading offset drift"), "°", "src",
         L("飞行中航向偏差离交接时的值最远的一次；超限就中止", "farthest the offset moved from its handover value in flight; the loop stops above the limit")),
    Spec(r"mocap_truth_err_h_rms_m", L("动捕仿真自检 · 水平", "Mocap emulator check, horizontal"), "m", "src",
         L("仿真动捕的无噪声样本与日志真值的水平差（RMS），应只有几毫米", "horizontal difference between the emulated mocap's noise-free samples and the logged truth (RMS); a few mm at most")),
    Spec(r"mocap_truth_err_max_m", L("动捕仿真自检 · 最大", "Mocap emulator check, largest"), "m", "src",
         L("同上，三维最大差", "the same, largest 3D difference")),
    Spec(r"mocap_stamp_mismatch", L("动捕仿真真值配对失败", "Mocap emulator, unpaired truth points"), "", "src",
         L("SIM_STATE 没能和同一轮的 LOCAL_POSITION_NED 配上的次数（这些真值点不用），应为 0", "passes whose SIM_STATE could not be paired with the LOCAL_POSITION_NED of the same pass (those truth points are not used); should be 0")),

    Spec(r"max_tilt_deg", L("最大倾角", "Largest tilt"), "°", "act",
         L("机体实际倾斜的最大角度（相对竖直）", "largest true tilt from the vertical")),
    Spec(r"clamped_frac", L("安全层限幅的时间占比", "Share of commands clamped by the supervisor"), "%", "act",
         L("控制律的输出超出倾角或推力限制、被安全层截断的步数占比；控制律自己的限幅不算在内",
           "share of control steps in which the supervisor had to limit tilt or thrust; the law's own limits are not counted"), scale=100),
    Spec(r"law_lim_frac", L("控制律推力到上限的时间占比", "Share of time the law's thrust is at its limit"), "%", "act",
         L("控制律输出的推力停在它自己的上下限（thrust_limits）的步数占比", "share of control steps whose thrust command sits at the law's own limits (thrust_limits)"), scale=100),
    Spec(r"law_lim_first_s", L("控制律推力首次到上限", "Law's thrust first at its limit"), "s", "act",
         L("控制律推力指令第一次在上限停留 0.5 s 的时刻（交接后）", "when the law's thrust command first stays at its limit for 0.5 s (after handover)"), kind="never"),
    Spec(r"mot_sat_frac", L("电机输出到顶的时间占比", "Share of time a motor is at its ceiling"), "%", "act",
         L("外环期间至少一个电机输出到达上限（MOT_SPIN_MAX）的时间占比", "share of outer-loop time with at least one motor output at its ceiling (MOT_SPIN_MAX)"), scale=100),
    Spec(r"mot_sat_motor", L("最常到顶的电机", "Motor most often at its ceiling"), "", "act",
         L("到顶次数最多的电机编号", "the motor at its ceiling most often"), kind="motor"),
    Spec(r"mot_sat_first_s", L("电机首次到顶", "Motor first at its ceiling"), "s", "act",
         L("第一次有电机在上限停留 0.5 s 的时刻（交接后）", "when a motor first stays at its ceiling for 0.5 s (after handover)"), kind="never"),
    Spec(r"fc_thrust_loss_s", L("飞控报告推力损失", "FC reports thrust loss"), "s", "act",
         L("飞控发出“Potential Thrust Loss”的时刻：电机到顶 1 s 而飞机仍在下降", "when the FC sent \"Potential Thrust Loss\": a motor at its ceiling for 1 s while the vehicle sinks"), kind="never"),
    Spec(r"thrust_p50", L("推力指令 · 中位数", "Thrust command, median"), "", "act",
         L("归一化总推力指令（0–1）的中位数，接近悬停所需推力", "median of the normalised collective thrust command (0–1), close to the hover thrust")),
    Spec(r"thrust_p99", L("推力指令 · 峰值（99 分位）", "Thrust command, peak (99th percentile)"), "", "act",
         L("归一化总推力指令（0–1）的 99 分位；越接近上限，余量越小", "99th percentile of the normalised thrust command (0–1); the closer to the limit, the less headroom")),

    Spec(r"lat_p50_ms", L("回路延迟 · 中位数", "Loop latency, median"), "ms", "link",
         L("从飞控发出状态到飞控执行对应指令的时间（飞控时钟）；地面时钟的外环按所用姿态的时刻算",
           "from the FC's state sample to the FC applying the command computed from it (FC clock); with the ground clock from the attitude that was used")),
    Spec(r"lat_p95_ms", L("回路延迟 · 95 分位", "Loop latency, 95th percentile"), "ms", "link",
         L("同上，95 % 的指令不超过这个延迟", "the same; 95 % of commands are faster")),
    Spec(r"lat_max_ms", L("回路延迟 · 最大", "Loop latency, largest"), "ms", "link", L("同上，最慢的一次", "the same, slowest command")),
    Spec(r"lat_matched_frac", L("可测延迟的指令占比", "Share of commands with a latency"), "%", "link",
         L("能在飞控日志里对上号的指令占比", "share of sent commands found again in the FC's log"), scale=100),
    Spec(r"cmd_rate_hz", L("指令频率", "Command rate"), "Hz", "link",
         L("飞控实际收到指令的频率（设计值 50 Hz）", "rate at which commands arrive at the FC (design: 50 Hz)")),
    Spec(r"cmd_gap_p99_ms", L("指令间隔 · 99 分位", "Command interval, 99th percentile"), "ms", "link",
         L("相邻两条指令到达飞控的间隔", "time between consecutive commands at the FC")),
    Spec(r"cmd_gap_max_ms", L("指令间隔 · 最大", "Command interval, largest"), "ms", "link",
         L("同上，最长的一次", "the same, longest gap")),
    Spec(r"client_ms_p50", L("控制律计算耗时 · 中位数", "Law computation time, median"), "ms", "link",
         L("每步在上位机上的处理时间（墙钟）", "wall time the client spends per control step")),
    Spec(r"client_ms_p99", L("控制律计算耗时 · 99 分位", "Law computation time, 99th percentile"), "ms", "link",
         L("同上", "the same")),
    Spec(r"state_gap_wall_max_ms", L("状态样本最大间隔", "Longest gap between state samples"), "ms", "link",
         L("上位机相邻两次收到飞控状态的最长间隔（墙钟）", "longest wall time between two state samples at the client")),

    Spec(r"t_end_s", L("外环运行时长", "Outer-loop time flown"), "s", "run",
         L("外环实际控制了多久；提前中止时短于计划时长", "how long the outer loop was in control; shorter than planned if it stopped early")),
    Spec(r"speedup_achieved", L("实际仿真倍速", "Achieved speedup"), "×", "run",
         L("仿真时间与墙钟时间之比", "simulated time over wall time")),
    Spec(r"speedup_fc_aspd", L("飞控报告的仿真倍速", "Speedup reported by the FC"), "×", "run",
         L("同上，取自飞控", "the same, as the FC reports it")),
)


# The metrics of analysis/episode.py (formulas there). Each of these exists for two windows, the key's prefix.
WINDOWS = {"run": L("全程", "whole run"), "move": L("运动段", "moving part")}
_WINDOWED = (
    ("rmse_m", L("三维 RMSE", "3D RMSE"), "m", "track", L("三维位置误差的均方根", "root mean square of the 3D position error"), 1),
    ("rmse_h_m", L("水平 RMSE", "Horizontal RMSE"), "m", "track", L("只算水平分量", "horizontal part only"), 1),
    ("rmse_v_m", L("垂直 RMSE", "Vertical RMSE"), "m", "track", L("只算高度", "altitude only"), 1),
    ("rmse_x_m", L("x 向 RMSE", "RMSE in x"), "m", "track", L("只算 x 分量", "x component only"), 1),
    ("rmse_y_m", L("y 向 RMSE", "RMSE in y"), "m", "track", L("只算 y 分量", "y component only"), 1),
    ("max_m", L("最大误差", "Largest error"), "m", "track", L("三维位置误差的最大值", "largest 3D position error"), 1),
    ("max_h_m", L("最大水平误差", "Largest horizontal error"), "m", "track", L("水平误差的最大值", "largest horizontal error"), 1),
    ("max_v_m", L("最大垂直误差", "Largest vertical error"), "m", "track", L("高度误差的最大值", "largest altitude error"), 1),
    ("iae_m_s", L("误差积分（IAE）", "Integrated error (IAE)"), "m·s", "track", L("三维误差对时间的积分", "time integral of the 3D error"), 1),
    ("cov", L("位置数据覆盖率", "Time with position data"), "%", "run",
     L("有位置样本的时间占比，超过 0.1 s 的空缺不补", "share of the time with position samples; gaps longer than 0.1 s are not bridged"), 100),
    ("thr_dev", L("推力偏离悬停值", "Thrust deviation from hover"), "", "ctl",
     L("推力指令与悬停推力之差的平均绝对值（归一化推力）", "mean absolute difference between thrust command and hover thrust (normalised)"), 1),
    ("tilt_rms_deg", L("指令倾角 RMS", "Commanded tilt, RMS"), "°", "ctl",
     L("指令总倾角的均方根", "root mean square of the commanded total tilt"), 1),
    ("tv_roll_dps", L("横滚指令变化率", "Roll command variation"), "°/s", "ctl",
     L("相邻两步横滚指令变化量之和除以时间", "total variation of the roll command per second"), 1),
    ("tv_pitch_dps", L("俯仰指令变化率", "Pitch command variation"), "°/s", "ctl",
     L("相邻两步俯仰指令变化量之和除以时间", "total variation of the pitch command per second"), 1),
    ("tv_thr_ps", L("推力指令变化率", "Thrust command variation"), "1/s", "ctl",
     L("相邻两步推力指令变化量之和除以时间", "total variation of the thrust command per second"), 1),
    ("sat_tilt_frac", L("倾角指令饱和占比", "Commands at the tilt limit"), "%", "ctl",
     L("指令总倾角达到上限的步数占比（控制律自己的上限和安全层的上限取较小者）",
       "share of commands at the tilt limit (the law's own or the supervisor's, the smaller one)"), 100),
    ("sat_thr_frac", L("推力指令饱和占比", "Commands at a thrust limit"), "%", "ctl",
     L("推力指令停在上限或下限的步数占比", "share of commands at the upper or the lower thrust limit"), 100),
)
SPECS += tuple(Spec(f"{w}_{k}", join([n, wn], " · ", ", "), u, g, join([wn, h], "，", ": "), f)
               for w, wn in WINDOWS.items() for k, n, u, g, h, f in _WINDOWED)
_QUANT = (("p50", L("中位数", "median")), ("p95", L("95 分位", "95th percentile")), ("max", L("最大", "largest")))
SPECS += (
    Spec(r"planned_s", L("计划时长", "Planned time"), "s", "run", L("参考的总时长", "length of the reference")),
    Spec(r"flown_s", L("控制时长", "Time in control"), "s", "run", L("外环实际控制了多久", "how long the outer loop was in control")),
    Spec(r"flown_frac", L("完成比例", "Share of the task flown"), "%", "run", L("控制时长除以计划时长", "time in control over planned time"), scale=100),
    Spec(r"n_trips", L("安全中止次数", "Safety stops"), "", "run", L("安全层中止外环的次数", "times the supervisor stopped the outer loop")),
    Spec(r"n_takeovers", L("飞手接管次数", "Pilot takeovers"), "", "run", L("飞控被别人切出 GUIDED 的次数", "times somebody else switched the FC out of GUIDED")),
    Spec(r"step_p50_ms", L("控制步长 · 中位数", "Control step, median"), "ms", "run", L("相邻两步的间隔", "time between two steps")),
    Spec(r"step_max_ms", L("控制步长 · 最大", "Control step, longest"), "ms", "run", L("同上，最长的一次", "the same, longest")),
    Spec(r"mocap_age_p95_ms", L("动捕数据时延 · 95 分位", "Mocap sample age, 95th percentile"), "ms", "src",
         L("95 % 的控制步不超过这个时延", "95 % of the steps are below it")),
    Spec(r"mocap_loss_frac", L("没用上的动捕帧", "Mocap frames not used"), "%", "src",
         L("丢失、挤在一起到达或被拒绝的动捕帧占比，按标称帧率算", "share of mocap frames lost, bunched on arrival or refused, against the nominal rate"), scale=100),
    Spec(r"mocap_none_frac", L("没有新动捕样本的步数占比", "Steps without a new mocap sample"), "%", "src",
         L("这些步用的是外推的位置", "these steps used the extrapolated position"), scale=100),
    Spec(r"mocap_rejected", L("被拒的动捕样本", "Mocap samples rejected"), "", "src",
         L("跳变过大而没有使用的样本数", "samples not used because they jumped too far")),
    *(Spec(f"{k}_{q}_ms", join([n, qn], " · ", ", "), "ms", "link", h) for k, n, h in (
        ("att_age", L("姿态数据时延", "Attitude age"),
         L("控制步用的姿态是多久前测的（地面时钟）", "time since the FC measured the attitude a step used (ground clock)")),
        ("cmd_echo", L("指令确认时延", "Command confirmation age"),
         L("最近一条已确认到达飞控的指令是多久前发出的；正常时约为一个往返",
           "time since the newest command known to have reached the FC was sent; about one round trip while they arrive")),
        ("rtt", L("往返时延", "Round trip"), L("地面与飞控对时消息的往返时间", "round trip of the clock-sync messages between ground and FC")),
        ("link_up", L("上行延迟", "Uplink delay"), L("飞控到地面的单程延迟，仿真链路逐帧记录", "FC to ground, one way, from the emulated link's log of every frame")),
        ("link_down", L("下行延迟", "Downlink delay"), L("地面到飞控的单程延迟，仿真链路逐帧记录", "ground to FC, one way, from the emulated link's log of every frame")))
      for q, qn in _QUANT),
    Spec(r"link_up_loss_frac", L("上行丢包率", "Uplink loss"), "%", "link", L("仿真链路丢掉的上行帧占比", "share of uplink frames the emulated link dropped"), scale=100),
    Spec(r"link_down_loss_frac", L("下行丢包率", "Downlink loss"), "%", "link", L("仿真链路丢掉的下行帧占比", "share of downlink frames the emulated link dropped"), scale=100),
    Spec(r"tel_loss_frac", L("遥测丢包率", "Telemetry loss"), "%", "link",
         L("按 MAVLink 序号算出的飞控消息丢失占比", "share of the FC's messages lost, from the MAVLink sequence numbers"), scale=100),
)

# ---------------------------------------------------------------- tables of runs (analysis/episode.py, report.py)

SOURCES = {"sitl": L("SITL 仿真", "SITL"), "model": L("快速模型", "Fast model"), "vehicle": L("实机", "Real vehicle"),
           "practice": L("地面程序自带的模拟飞机", "Simulated vehicle of the ground program")}
STATUS = {"completed": L("飞完", "completed"), "trip": L("安全中止", "stopped by the supervisor"),
          "takeover": L("飞手接管", "pilot took over"), "refused": L("交接被拒", "handover refused"),
          "shadow": L("只计算，未控制", "shadow, not in control"), "error": L("出错", "failed")}
BASES = {"truth": L("仿真真值", "simulator truth"),
         "mocap": L("动捕原始样本（按采集时刻对参考）", "raw mocap samples against the reference at their capture time"),
         "state": L("控制律使用的状态", "the state the law used")}
COLUMNS = {"law": L("控制律", "Controller"), "task": L("任务", "Task"), "mass": L("质量", "Mass"),
           "derate": L("可用推力", "Available thrust"), "source": L("数据来源", "Source"), "basis": L("误差基准", "Error measured against"),
           "variant": L("其余条件", "Other conditions"), "run": L("飞行", "Run"), "batch": L("批次", "Batch"), "seed": L("种子", "Seed"),
           "status": L("结果", "Result"), "reason": L("原因", "Reason"), "t_end": L("结束时刻", "Ended at"),
           "n": L("计划", "Planned"), "n_completed": L("飞完", "Completed"), "n_trip": L("安全中止", "Safety stop"),
           "n_takeover": L("飞手接管", "Taken over"), "n_other": L("未飞成", "Not flown"), "n_landed": L("落地", "Landed")}

FIG = {                                # words of analysis/figures.py; quantities with their unit
    "t": L("时间 [s]", "Time [s]"), "x": same("x [m]"), "y": same("y [m]"), "h": L("高度 [m]", "Height [m]"),
    "ex": L("x 误差 [m]", "x error [m]"), "ey": L("y 误差 [m]", "y error [m]"), "eh": L("高度误差 [m]", "Height error [m]"),
    "e3": L("三维误差 [m]", "3D error [m]"), "roll": L("横滚 [°]", "Roll [°]"), "pitch": L("俯仰 [°]", "Pitch [°]"),
    "thrust": L("推力（0–1）", "Thrust (0–1)"), "att_age": L("姿态时延\n[ms]", "Attitude\nage [ms]"),
    "mocap_age": L("动捕时延\n[ms]", "Mocap\nage [ms]"), "echo": L("指令确认\n[ms]", "Command\nconfirmed [ms]"),
    "cmd_unsent": L("算出的指令（未发送）", "Computed command (not sent)"), "other": L("实际轨迹（不由该控制律控制）", "Flown path (not under this law)"),
    "ref": L("参考", "Reference"), "flown": L("实际", "Flown"), "cmd": L("指令", "Command"), "actual": L("实际姿态", "Attitude"),
    "hover": L("悬停推力 {v}", "hover {v}"), "limit": L("上限 {v}", "limit {v}"), "start": L("起点", "Start"), "stop": L("中止处", "Stopped"),
    "top": L("俯视", "Top view"), "side": L("侧视", "Side view"), "fence": L("机体中心可用范围", "Area for the vehicle's centre"),
    "mean": L("均值", "Mean"), "one": L("单次飞行", "Single run"), "flown_of": L("{k}/{n} 飞完", "{k}/{n} completed"),
}


def metric_name(key: str) -> dict:
    """Display name without a scenario; a key the catalogue does not know as it is."""
    s, _ = find_spec(key)
    return s.name if s else same(key)


def metric_value(key: str, v) -> str:
    s, _ = find_spec(key)
    return with_unit(num(v * (s.scale if s else 1.0)), s.unit if s else "") if is_num(v) else "—"


def find_spec(key: str):
    """(Spec, index or None) for a metric key; (None, None) for a key the catalogue does not know."""
    for s in SPECS:
        m = re.fullmatch(s.rx, key)
        if m:
            i = m.groupdict().get("i")
            return s, (int(i) if i is not None else None)
    return None, None


class Context:
    """What the segment / event indices of one scenario mean (seg1 = "step 1 (1 m up)")."""

    def __init__(self, sc: dict):
        task = sc["task"]
        self.band = sc["metrics"]["band_m"]
        self.win = sc["metrics"]["final_window_s"]
        self.traj = task.get("type") == "trajectory"
        self.steps = [[0.0, 0.0, 0.0, 0.0]] if self.traj else task["steps"]
        self.events = sorted(task.get("events") or [], key=lambda e: e["t_s"])

    def seg(self, i: int) -> dict | None:
        if i == 0:
            if self.traj:
                return L("轨迹结束后", "after the trajectory")
            return L("起始悬停", "initial hold") if len(self.steps) > 1 else None
        if i >= len(self.steps):
            return L(f"第 {i} 段", f"segment {i}")
        mv = move_text(*(a - b for a, b in zip(self.steps[i][1:], self.steps[i - 1][1:])))
        return fill(L("阶跃 {i}（{mv}）", "step {i} ({mv})"), i=i, mv=mv) if mv else L(f"第 {i} 段", f"segment {i}")

    def ev(self, i: int) -> dict | None:
        if i >= len(self.events):
            return L(f"事件 {i + 1}", f"event {i + 1}")
        short = _event_short(self.events[i])
        if len(self.events) == 1:
            return short
        return {"zh": f"第 {i + 1} 次{short['zh']}", "en": f"#{i + 1} {short['en']}"}

    def name(self, key: str) -> dict:
        s, i = find_spec(key)
        if s is None:
            return same(key)
        c = (self.seg(i) if s.ctx == "seg" else self.ev(i) if s.ctx == "ev" else None) if i is not None else None
        return join([c, s.name], " · ", " · ") if c else s.name

    def help(self, key: str) -> dict:
        s, _ = find_spec(key)
        return fill(s.help, band=self.band, win=self.win) if s else L("名称表里还没有这个指标（analysis/labels.py）", "not in the name catalogue yet (analysis/labels.py)")

    def value(self, key: str, v) -> dict:
        s, _ = find_spec(key)
        if s is not None and s.kind == "flag":
            return L("—", "—") if not is_num(v) else L("是", "yes") if v else L("否", "no")
        if s is not None and s.kind == "motor":
            return L("—", "—") if not is_num(v) else L("无", "none") if v == 0 else L(f"{int(v)} 号", f"motor {int(v)}")
        if not is_num(v):
            return {"recover": L("未恢复", "not recovered"), "rise": L("未到达", "not reached"),
                    "settle": L("未稳定", "not settled"), "never": L("没有发生", "never")}.get(s.kind if s else "", L("—", "—"))
        return same(with_unit(num(v * (s.scale if s else 1.0)), s.unit if s else ""))

    def bound(self, key: str, ub) -> dict:
        s, _ = find_spec(key)
        return same("≤ " + with_unit(f"{ub * (s.scale if s else 1.0):g}", s.unit if s else ""))


def _probe(pattern: str) -> str:
    """A metric key matching an fnmatch pattern, for looking up its catalogue entry (ev*_x -> ev0_x)."""
    return re.sub(r"\*|\?|\[[^\]]*\]", "0", pattern)


def rule_name(ctx: Context, pattern: str) -> dict:
    """Name of a pass rule or headline pattern: a pattern over several segments / events is named by the
    quantity alone ("Recovery time"), a single key with its context ("motor fault · Recovery time")."""
    probe = _probe(pattern)
    s, _ = find_spec(probe)
    if s is None:
        return same(pattern)
    return s.name if probe != pattern else ctx.name(pattern)


def headline_info(sc: dict, pattern: str) -> dict:
    """The metric a batch shows per task (batch file: group `headline`), with what is needed to draw it."""
    ctx, probe = Context(sc), _probe(pattern)
    s, _ = find_spec(probe)
    name = rule_name(ctx, pattern)
    if s is not None and probe != pattern:
        name = join([name, L("（各次中最大）", " (largest of all)")], "", "")
    ub = (sc.get("pass") or {}).get(pattern)
    return {"pattern": pattern, "name": name, "help": ctx.help(probe), "unit": s.unit if s else "",
            "scale": s.scale if s else 1.0, "bound": ub, "bound_text": ctx.bound(probe, ub) if ub is not None else None}


def headline_value(metrics: dict, pattern: str):
    """The run's headline value: the largest of the matching metrics (as analysis/scorecard.py), None if
    any of them has no value or none matches."""
    vals = [metrics[k] for k in metrics if fnmatch.fnmatchcase(k, pattern)]
    if not vals or not all(is_num(v) for v in vals):
        return None
    return float(max(vals))


# ---------------------------------------------------------------- one run

def checks(sc: dict, metrics: dict, completed: bool, trip_t: float | None = None) -> list[dict]:
    """The scenario's pass bounds against this run, one row per metric (the rule of metrics.evaluate_pass).

    status: ok       the bound holds
            over     the value is over its bound
            unmet    there is no value because the thing never happened (never recovered, never reached)
            untested the metric does not exist for this run (the flight ended before it could be measured)
    """
    ctx, out = Context(sc), []
    for pat, ub in (sc.get("pass") or {}).items():
        keys = sorted(k for k in metrics if fnmatch.fnmatchcase(k, pat))
        rule = {"rule": pat, "rule_name": rule_name(ctx, pat)}
        if not keys:
            probe = _probe(pat)
            s, _ = find_spec(probe)
            out.append({**rule, "key": pat, "name": s.name if s else same(pat), "help": ctx.help(probe),
                        "value": L("未评估", "not evaluated"), "bound": ctx.bound(probe, ub), "status": "untested",
                        "ratio": None,
                        "note": L("本次运行没有这项指标", "this run has no such metric") if completed else
                        L("飞行在能测到它之前就结束了", "the flight ended before it could be measured")})
            continue
        for k in keys:
            v = metrics[k]
            s, i = find_spec(k)
            row = {**rule, "key": k, "name": ctx.name(k), "help": ctx.help(k), "value": ctx.value(k, v),
                   "bound": ctx.bound(k, ub), "note": None,
                   "ratio": round(v / ub, 4) if is_num(v) and ub else None}
            if is_num(v):
                row["status"] = "over" if v > ub else "ok"
            elif not completed and not (s and s.kind):      # e.g. a hold error when the flight ended before any hold
                row.update(status="untested", value=L("未评估", "not evaluated"),
                           note=L("飞行在能测到它之前就结束了", "the flight ended before it could be measured"))
            else:
                row["status"] = "unmet"
                kind = s.kind if s else ""
                if kind == "recover":
                    te = ctx.events[i]["t_s"] if i is not None and i < len(ctx.events) else None
                    if trip_t is not None and te is not None and not completed:
                        row["note"] = L(f"扰动后 {trip_t - te:.1f} s 飞行中止，此前没有回到 ±{ctx.band:g} m 以内",
                                        f"the flight stopped {trip_t - te:.1f} s after the disturbance without getting back within {ctx.band:g} m")
                    else:
                        row["note"] = L(f"直到下一个事件或飞行结束，都没有稳定回到 ±{ctx.band:g} m 以内",
                                        f"never back within {ctx.band:g} m for good before the next event or the end")
                elif kind == "rise":
                    row["note"] = L("没有走到阶跃的 90 %", "never reached 90 % of the step")
                elif kind == "settle":
                    row["note"] = L(f"段末仍在目标 ±{ctx.band:g} m 之外", f"still outside {ctx.band:g} m of the setpoint at the end")
                else:
                    row["note"] = L("算不出这个值", "no value could be computed")
            out.append(row)
    return out


def verdict(summ: dict, chk: list[dict], loop: dict | None, events: list[dict] | None = None,
            diag: dict | None = None) -> dict:
    """The run's result as one headline and one sentence.

    state: pass | fail (flew the whole run, a bound is not met) | trip (stopped early) | error
    """
    outcome, landed = summ.get("outcome"), summ.get("landed")
    bad = [c for c in chk if c["status"] != "ok"]
    n = len(chk)

    def rank(c):
        return c["ratio"] if c["ratio"] is not None else math.inf

    def cite(c):
        return fill(L("{n}：{v}（要求 {b}）", "{n}: {v} (required {b})"), n=c["name"], v=c["value"], b=c["bound"])
    if outcome == "ok" and summ.get("pass"):
        state, head = "pass", L("通过", "Passed")
        if n:
            tight = max(chk, key=rank)
            detail = fill(L("{n} 项要求全部满足。余量最小的一项：{c}。", "All {n} requirements met. Closest to its limit: {c}."), n=n, c=cite(tight))
        else:
            detail = L("飞完了全程；这个场景没有设要求。", "Flew the whole run; the scenario sets no requirements.")
    elif outcome == "ok":
        state, head = "fail", L("未达标", "Requirements not met")
        if bad:
            worst = max(bad, key=rank)
            detail = fill(L("飞完了全程，但 {n} 项要求中有 {k} 项未满足。差得最多的一项：{c}。",
                            "Flew the whole run, but {k} of {n} requirements are not met. Farthest off: {c}."), n=n, k=len(bad), c=cite(worst))
        else:
            detail = same(str(summ.get("pass_fails") or ""))
    elif outcome == "trip":
        state, head = "trip", L("提前中止", "Stopped early")
        loop = loop or {}
        t_trip, why = loop.get("trip_t"), trip_text(loop.get("trip") or summ.get("reason"))
        before = [e for e in events or [] if e.get("kind") in ("push", "param", "theta", "pilot") and t_trip is not None
                  and e["t"] <= t_trip]
        if t_trip is None:
            detail = fill(L("{w}，外环停止。", "{w}; the outer loop stopped."), w=why)
        elif before:
            e = before[-1]
            detail = fill(L("{te:.1f} s {e} → {tt:.1f} s {w}，外环停止。", "{te:.1f} s: {e} → {tt:.1f} s: {w}; the outer loop stopped."),
                          te=e["t"], e=e["label"], tt=t_trip, w=why)
        else:
            detail = fill(L("{tt:.1f} s {w}，外环停止。", "{tt:.1f} s: {w}; the outer loop stopped."), tt=t_trip, w=why)
        ct = cause_text(diag)
        if ct is not None:
            detail = join([detail, fill(L("原因：{c}。", "Cause: {c}."), c=ct)], "", " ")
    elif str(summ.get("reason") or "").startswith("handover refused"):
        state, head = "error", L("交接被拒", "Handover refused")
        detail = fill(L("交接前的检查没有通过，外环没有接手：{r}。", "A check before handover failed; the outer loop never took over: {r}."),
                      r=refusal_text(summ["reason"]))
    else:
        state, head = "error", L("运行出错", "Run failed")
        detail = fill(L("没有得到可用的飞行：{r}", "No usable flight: {r}"), r=str(summ.get("reason") or "?"))
    if landed is False or landed is None:
        detail = join([detail, L("没有确认降落。", "Landing was not confirmed.")], "", " ")
    return {"state": state, "headline": head, "detail": detail}


def _own_hover(ctl: dict) -> float | None:
    """The hover thrust a comparison law uses in place of the one it is told."""
    if ctl.get("law") != "client.baselines:Baseline":
        return None
    from client.baselines import LAWS as entries
    return entries.get((ctl.get("args") or {}).get("name"), (None,) * 3)[2]


def facts(sc: dict, hover_thrust=None, seed=None, speedup=None) -> list[dict]:
    """The conditions of the run as (name, value, raw) rows."""
    veh, env, ctl = sc["vehicle"], sc["environment"], sc["controller"]
    rows = [
        {"name": L("机体", "Vehicle"), "raw": f"vehicle.mass_kg={veh['mass_kg']:g}, vehicle.derate={veh['derate']:g}",
         "value": L(f"{veh['mass_kg']:g} kg，可用推力 {veh['derate'] * 100:g} %", f"{veh['mass_kg']:g} kg, {veh['derate'] * 100:g} % of max thrust")},
        {"name": L("定位传感器", "Sensors"), "raw": f"environment.sensors={env['sensors']}",
         "value": SENSORS.get(env["sensors"], same(str(env["sensors"])))},
        {"name": L("风", "Wind"), "raw": "environment.wind, environment.gusts", "value": wind_text(env)},
        {"name": L("控制律", "Control law"), "value": law_text(ctl["law"], ctl.get("args")),
         "raw": ctl["law"] + (" " + json.dumps(ctl["args"], separators=(",", ":")) if ctl.get("args") else "")},
    ]
    if is_num(hover_thrust):
        # "fc": MOT_THST_HOVER read at handover. The FC has not learned the hover thrust by then (it stays at
        # the parameter file's value at every vehicle point, results/suite_core), so it is not called learned.
        # "fc_out": the thrust the FC was using in the last second of its own hover (client/laws.py).
        src = {"fc": L("读自飞控参数 MOT_THST_HOVER", "read from the FC parameter MOT_THST_HOVER"),
               "fc_out": L("飞控交接前 1 秒的实际推力", "the FC's actual thrust in the second before handover")
               }.get(ctl.get("hover_thrust", "fc"), L("场景里指定", "set in the scenario"))
        own = _own_hover(ctl)
        rows.append({"name": L("告诉控制律的悬停推力", "Hover thrust given to the law"), "raw": f"controller.hover_thrust={ctl.get('hover_thrust', 'fc')}",
                     "value": fill(L("{v}（{s}）{o}", "{v} ({s}){o}"), v=f"{hover_thrust:.3f}", s=src, o=same("") if own is None else
                                   L(f"；控制律故意改用 {own:.3f}", f"; the law uses {own:.3f} instead, on purpose"))})
    weighed = (sc.get("preflight") or {}).get("weighed_mass") or {}
    if weighed.get("type", "none") != "none":
        rows.append({"name": L("起飞前称重", "Weighing before take-off"), "raw": "preflight.weighed_mass", "value": weighing_text(weighed)})
    if seed is not None:
        rows.append({"name": L("噪声种子", "Noise seed"), "raw": "run.seed", "value": same(str(seed))})
    if is_num(speedup):
        rows.append({"name": L("外环段仿真倍速", "Speedup during the outer loop"), "raw": "run.speedup", "value": same(f"{speedup:g}×")})
    ss = sc.get("state_source") or {}
    if ss.get("type", "fc") == "mocap":                 # last, and only for mocap runs
        mc = ss["mocap"]
        loss = []
        if mc["drop_prob"] > 0:
            loss.append(L(f"单帧丢失 {mc['drop_prob'] * 100:g} %", f"{mc['drop_prob'] * 100:g} % single frames lost"))
        if mc["burst_rate_hz"] > 0:
            loss.append(L(f"遮挡 {mc['burst_rate_hz']:g} 次/s、平均 {mc['burst_mean_s']:g} s", f"occlusions {mc['burst_rate_hz']:g}/s, {mc['burst_mean_s']:g} s on average"))
        if mc["outages"]:
            loss.append(L(f"计划中断 {len(mc['outages'])} 次", f"{len(mc['outages'])} scheduled outage(s)"))
        parts = [state_source_text(sc)] + ([latency_claim_text(mc)] if "reported_latency_s" in mc and (sc.get("loop") or {}).get("clock") == "ground" else []) + [
                 L(f"噪声 {mc['noise_pos_m'] * 1e3:g} mm", f"{mc['noise_pos_m'] * 1e3:g} mm noise"),
                 L(f"坐标系转 {mc['frame_yaw_deg']:g}°", f"frame rotated {mc['frame_yaw_deg']:g}°"),
                 L("按航向偏差对齐" if mc["align_heading"] else "不对齐航向",
                   "heading aligned" if mc["align_heading"] else "heading not aligned")] + loss
        rows.append({"name": L("外环状态来源", "Outer-loop state source"), "raw": "state_source.mocap",
                     "value": join(parts, "，", ", ")})
    if (sc.get("loop") or {}).get("clock") == "ground":
        s = sc["safety"]
        lim = [setting_text(f"safety.{k}", s[k]) for k in ("att_timeout_s", "mocap_timeout_s", "echo_timeout_s", "track_err_max_m")
               if s.get(k) is not None]
        rows += [{"name": L("外环节拍", "Outer loop paced by"), "raw": "loop.clock, loop.rate_hz", "value": clock_text(sc)},
                 {"name": L("遥测链路", "Telemetry link"), "raw": "link", "value": link_text(sc)},
                 {"name": L("活动范围", "Where the vehicle may be"), "raw": "safety.fence_*, safety.alt_*", "value": fence_text(sc)},
                 {"name": L("中止条件", "Stops when over"), "raw": "safety.*_timeout_s, safety.track_err_max_m",
                  "value": join(lim, "，", ", ") if lim else L("未设", "not set")}]
    return rows


def all_metrics(sc: dict, metrics: dict) -> list[dict]:
    """Every scalar metric of the run under its display name, grouped; unknown keys go to "other"."""
    ctx, by = Context(sc), {g: [] for g in GROUPS}
    order = {s.rx: n for n, s in enumerate(SPECS)}
    for k, v in metrics.items():
        if isinstance(v, (list, dict)):
            continue
        s, i = find_spec(k)
        # per segment / event first (all of step 1, then all of step 2), then the catalogue's order
        rank = (i if i is not None else -1, order[s.rx], k) if s else (0, 0, k)
        by[s.group if s else "other"].append(
            (rank, {"key": k, "name": ctx.name(k), "value": ctx.value(k, v), "help": ctx.help(k)}))
    return [{"group": g, "name": GROUPS[g], "items": [it for _, it in sorted(items, key=lambda x: x[0])]}
            for g, items in by.items() if items]


def causes(summ: dict, chk: list[dict], loop: dict | None, diag: dict | None = None) -> list[dict]:
    """Why a run did not pass, as countable categories: {"id", "name"}; [] for a passed run.

    A run that stopped early counts only its trip reason (the bounds it then misses follow from the
    stop); a run that flew to the end counts each requirement it did not meet, once per pass rule.
    """
    outcome = summ.get("outcome")
    if outcome == "ok" and summ.get("pass"):
        return []
    if outcome == "error":
        if str(summ.get("reason") or "").startswith("handover refused"):
            return [{"id": "refused", "name": L("交接被拒", "handover refused")}]
        return [{"id": "error", "name": L("运行出错", "run failed")}]
    if outcome == "trip":
        k = trip_kind((loop or {}).get("trip") or summ.get("reason"))
        c = (diag or {}).get("cause") or ""
        if c in LIMIT_CAUSES:
            return [{"id": f"trip:{k}:{c}", "name": fill(L("提前中止：{w}（{c}）", "stopped early: {w} ({c})"),
                                                         w=TRIP_KINDS[k], c=LIMIT_CAUSES[c])}]
        return [{"id": "trip:" + k, "name": fill(L("提前中止：{w}", "stopped early: {w}"), w=TRIP_KINDS[k])}]
    out, seen = [], set()
    for c in chk:
        if c["status"] != "ok" and c["rule"] not in seen:
            seen.add(c["rule"])
            out.append({"id": "req:" + c["rule"], "name": c["rule_name"]})
    return out or [{"id": "other", "name": L("其他原因", "other reason")}]


def run_text(sc: dict, summ: dict, metrics: dict, loop: dict | None = None, hover_thrust=None,
             events: list[dict] | None = None, diag: dict | None = None) -> dict:
    """Everything the viewer's info panel says about one run."""
    completed = bool(summ.get("completed", summ.get("outcome") == "ok"))
    chk = checks(sc, metrics, completed, (loop or {}).get("trip_t"))
    return {"title": task_title(sc.get("name")), "summary": summary(sc),
            "verdict": verdict(summ, chk, loop, events, diag), "checks": chk, "causes": causes(summ, chk, loop, diag),
            "facts": facts(sc, hover_thrust, sc["run"].get("seed"), sc["run"].get("speedup")),
            "groups": all_metrics(sc, metrics)}
