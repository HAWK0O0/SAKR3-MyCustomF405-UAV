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
import json
import math
import re
from dataclasses import dataclass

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


_TRIPS = (
    (r"altitude (?P<a>[-\d.]+) m outside \[(?P<lo>[-\d.]+), (?P<hi>[-\d.]+)\]", "alt"),
    (r"fence: at (?P<r>[-\d.]+) m, predicted stop (?P<s>[-\d.]+) m from centre > (?P<f>[-\d.]+) m", "fence"),
    (r"tilt (?P<t>[-\d.]+) deg > (?P<m>[-\d.]+)", "tilt"),
    (r"controller fault: non-finite command \((?P<w>.*)\)", "nonfinite"),
    (r"controller fault: (?P<w>.*)", "fault"),
    (r"no state for (?P<s>[-\d.]+) s wall.*", "nostate"),
    (r"state gap (?P<s>[-\d.]+) s \(FC time\)", "gap"),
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
    "fence": L("超出围栏", "outside the fence"),
    "tilt": L("倾角超限", "tilt over the limit"),
    "fault": L("控制律出错", "the law failed"),
    "link": L("飞控状态中断", "state from the FC lost"),
    "state": L("飞控状态数据异常", "bad state data from the FC"),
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
            return {"nonfinite": "fault", "nostate": "link", "gap": "link", "left": "takeover",
                    "badstate": "state", "stale": "state", "mocapfault": "mocap", "mocapnone": "mocap",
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
        if kind == "tilt":
            return L(f"倾角 {float(g['t']):.1f}°，超过上限 {float(g['m']):g}°", f"tilt {float(g['t']):.1f}°, over the {float(g['m']):g}° limit")
        if kind == "nonfinite":
            return L(f"控制律输出了非数值（{g['w']}）", f"the law returned a non-finite command ({g['w']})")
        if kind == "fault":
            return L(f"控制律出错：{g['w']}", f"the law failed: {g['w']}")
        if kind == "nostate":
            return L(f"{float(g['s']):.2f} s 没有收到飞控状态（链路中断）", f"no state from the FC for {float(g['s']):.2f} s (link lost)")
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
    "t4_steps": L("阶跃响应（T4）", "Position steps (T4)"),
    "t4b_steps_flow": L("阶跃响应（T4-B）", "Position steps (T4-B)"),      # the sensors are a group attribute
    "t5_steps_wind": L("风中阶跃（T5）", "Position steps in wind (T5)"),
    "t6e_takeover": L("飞手接管（T6-E）", "Pilot takeover (T6-E)"),
}
_SHAPES = {"circle": L("圆", "circle"), "figure8": L("8 字", "figure-8")}
SENSORS = {"gps": L("GPS + 气压计", "GPS + baro"), "flow": L("光流 + 测距（无 GPS）", "optical flow + rangefinder (no GPS)")}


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


def summary(sc: dict) -> dict:
    """What the scenario does, written from its values (so it cannot go out of date)."""
    task, env = sc["task"], sc["environment"]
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
    parts = [s]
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
            "prior": prior_text(ctl.get("hover_thrust", "fc")), "state": state_source_text(sc)}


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
         "state": L("外环状态来源", "Outer-loop state source")}   # names of the group_attrs() keys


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


LAWS = {"pd": L("PD 测试控制律", "PD test law")}


def law_text(law: str, args: dict | None) -> dict:
    """The law and the settings that differ between runs, in words; anything unknown as name=value."""
    args = json.loads(json.dumps(args or {}))           # deep copy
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

    def flat(d, pre=""):
        for k, v in d.items():
            if isinstance(v, dict):
                yield from flat(v, pre + k + ".")
            else:
                yield same(f"{pre}{k}={v}")
    parts += list(flat(args))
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
         L("从飞控发出状态到飞控执行对应指令的时间（飞控时钟）", "from the FC's state sample to the FC applying the command computed from it (FC clock)")),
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
        state, head = "error", L("动捕交接被拒", "Mocap handover refused")
        detail = fill(L("交接前的动捕检查没有通过，外环没有接手：{r}", "The mocap check before handover failed; the outer loop never took over: {r}"),
                      r=str(summ["reason"]))
    else:
        state, head = "error", L("运行出错", "Run failed")
        detail = fill(L("没有得到可用的飞行：{r}", "No usable flight: {r}"), r=str(summ.get("reason") or "?"))
    if landed is False or landed is None:
        detail = join([detail, L("没有确认降落。", "Landing was not confirmed.")], "", " ")
    return {"state": state, "headline": head, "detail": detail}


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
        rows.append({"name": L("告诉控制律的悬停推力", "Hover thrust given to the law"), "raw": f"controller.hover_thrust={ctl.get('hover_thrust', 'fc')}",
                     "value": fill(L("{v}（{s}）", "{v} ({s})"), v=f"{hover_thrust:.3f}", s=src)})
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
        parts = [state_source_text(sc),
                 L(f"噪声 {mc['noise_pos_m'] * 1e3:g} mm", f"{mc['noise_pos_m'] * 1e3:g} mm noise"),
                 L(f"坐标系转 {mc['frame_yaw_deg']:g}°", f"frame rotated {mc['frame_yaw_deg']:g}°"),
                 L("按航向偏差对齐" if mc["align_heading"] else "不对齐航向",
                   "heading aligned" if mc["align_heading"] else "heading not aligned")] + loss
        rows.append({"name": L("外环状态来源", "Outer-loop state source"), "raw": "state_source.mocap",
                     "value": join(parts, "，", ", ")})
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
            return [{"id": "refused", "name": L("动捕交接被拒", "mocap handover refused")}]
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
