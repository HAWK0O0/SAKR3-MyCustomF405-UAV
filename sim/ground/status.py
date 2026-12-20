"""How the links and the vehicle are doing, in numbers, and the warnings that follow from them.

Monitor.update(now) is called a few times per second. Rates, losses and round trips are over the last
WINDOW_S seconds. A warning is a text with the measured value and the limit, in English and Chinese; its
start and its end go into events.jsonl.
"""
from __future__ import annotations

import math
from collections import deque

from analysis.labels import L, refusal_text, trip_text
from client.mocap_io import RATE_TOL

WINDOW_S = 5.0
HEARTBEAT_S = 3.0                        # silence that counts if the FC sends nothing but its heartbeat
NOTICE_S = 10.0                          # something that happened once stays visible this long
NOTHING_YET = L("还没有测量", "nothing measured yet")      # core.Core.problems before the first window
LOGGED = ("limit", "takeover", "clock", "mocap")     # core.py has already written these into events.jsonl
REJECT_TEXT = {
    "bad_packet": L("无法解析", "unreadable"), "other_body": L("别的刚体", "another body"), "duplicate": L("重复", "repeated"),
    "out_of_order": L("迟到的旧帧", "older than one already used"), "untracked": L("刚体丢失", "marked as lost"),
    "nan": L("非数值", "NaN"), "zero": L("全零", "all zero"), "bad_quat": L("四元数无效", "bad quaternion"),
    "frozen": L("位姿一直不变", "frozen pose"), "out_of_range": L("位置过远（单位？）", "position out of range (unit?)"),
}


class Monitor:
    """fc, mocap: False if this input was switched off at the start; it is not missed then."""

    def __init__(self, core, fc: bool = True, mocap: bool = True):
        self.core, self.cfg = core, core.cfg
        self.fc, self.mocap = fc, mocap
        self.hist: deque = deque()               # (now, counters)
        self.warnings: list[dict] = []
        self.status: dict = {}
        self._on: dict[str, str] = {}
        self.late_ms = 0.0
        self.write_error: str | None = None      # why the recording stopped
        self.notices: deque = deque(maxlen=20)   # (until_ms, id, text)
        self._n_events = 0
        self._start: float | None = None

    # ------------------------------------------------------------------ numbers
    def _counters(self) -> dict:
        tel, mc = self.core.tel, self.core.mocap
        return {"att": tel.count["ATTITUDE"], "hb": tel.count["HEARTBEAT"], "seen": tel.seq_seen, "lost": tel.seq_lost,
                "mc": mc.count["received"], "used": mc.count["used"], "mc_lost": mc.count["lost"],
                **{f"r_{k}": mc.count[k] for k in REJECT_TEXT}}

    def update(self, now: float, late_ms: float = 0.0) -> None:
        core, tel, mc = self.core, self.core.tel, self.core.mocap
        self._start = now if self._start is None else self._start
        c = self._counters()
        self.hist.append((now, c))
        while now - self.hist[0][0] > WINDOW_S * 1e3 and len(self.hist) > 2:
            self.hist.popleft()
        t0, c0 = self.hist[0]
        dt, d = (now - t0) / 1e3, {k: c[k] - c0[k] for k in c}
        per_s = lambda k: d[k] / dt if dt > 0.5 else None                       # noqa: E731
        frac = lambda lost, ok: lost / (lost + ok) if lost + ok else None       # noqa: E731
        age = lambda ms: None if ms is None or not math.isfinite(ms) else ms    # noqa: E731
        clk, bat, row = tel.clock.status(), tel.battery or {}, core.row or {}
        self.late_ms = late_ms
        self.status = {
            "phase": core.phase, "mode": tel.mode, "armed": tel.armed if tel.mode is not None else None,
            "fc_age_ms": age(now - tel.last_rx_ms) if tel.last_rx_ms is not None else None,
            "hb_age_ms": age(now - tel.mode_rx_ms) if tel.mode_rx_ms is not None else None,
            "att_age_ms": age(tel.age_ms(tel.att, now)), "ekf_age_ms": age(tel.age_ms(tel.lpn, now)),
            "mc_age_ms": age(now - mc.last["t_ms"]) if mc.last else None,
            "mc_rx_age_ms": age(now - mc.rx_ms) if mc.rx_ms is not None else None,
            "att_hz": per_s("att"), "mc_hz": per_s("mc"), "mc_used_hz": per_s("used"),
            "loss": frac(d["lost"], d["seen"]), "mc_lost": frac(d["mc_lost"], d["used"]),
            "rtt_p50_ms": clk["rtt_p50_ms"], "rtt_p95_ms": clk["rtt_p95_ms"], "clock_unc_ms": age(clk["uncertainty_ms"]),
            "battery_v": bat.get("voltage_v"), "current_a": bat.get("current_a"),
            "delta0_deg": core.handover["delta0_deg"] if core.handover and core.handover["n"] else None,
            "late_ms": late_ms, "reason": row.get("reason") or None,
            "rejected": {k: d[f"r_{k}"] for k in REJECT_TEXT if d[f"r_{k}"]},
            "ready": not core.problems, "problems": [NOTHING_YET if p == NOTHING_YET["en"] else refusal_text(p) for p in core.problems],
        }
        self._judge(now)

    # ------------------------------------------------------------------ warnings
    def _judge(self, now: float) -> None:
        s, ck, sf = self.status, self.cfg["check"], self.cfg["safety"]
        core, out = self.core, {}
        waited = now - self._start > 2_000.0
        if self.write_error:
            out["recording"] = L(f"记录已停止，此后的数据没有保存：{self.write_error}", f"RECORDING STOPPED, nothing is saved from here on: {self.write_error}")
        fc, mc = s["fc_age_ms"], s["mc_rx_age_ms"]
        bare = core.tel.count["ATTITUDE"] == 0               # only what the FC sends unasked: a heartbeat per second
        silent_s = max(ck["warn_fc_silent_s"], HEARTBEAT_S if bare else 0.0)
        if not self.fc:
            pass
        elif fc is None:
            if waited:
                out["fc_silent"] = L("还没有收到飞控的任何消息", "nothing received from the flight controller yet")
        elif fc > silent_s * 1e3:
            out["fc_silent"] = L(f"飞控通信中断 {fc / 1e3:.1f} s（上限 {silent_s:g} s）",
                                 f"no message from the flight controller for {fc / 1e3:.1f} s (limit {silent_s:g} s)")
        elif bare:
            if waited:
                out["att_none"] = L("飞控在这条链路上不发姿态：没有人向它请求。用 --telemetry 启动，或在飞控参数里设置发送频率",
                                    "the FC sends no attitude on this link: nobody asked it to. Start with --telemetry, or set "
                                    "the stream rates in the FC's parameters")
        elif s["att_age_ms"] is None or s["att_age_ms"] > sf["att_timeout_s"] * 1e3:
            a = "—" if s["att_age_ms"] is None else f"{s['att_age_ms']:.0f}"
            out["att_old"] = L(f"飞控姿态已有 {a} ms（上限 {sf['att_timeout_s'] * 1e3:.0f} ms）",
                               f"attitude from the FC is {a} ms old (limit {sf['att_timeout_s'] * 1e3:.0f} ms)")
        lim = sf["mocap_timeout_s"] * 1e3
        why = core.mocap.reject
        if not self.mocap:
            pass
        elif mc is None:
            if waited:
                n, bodies = core.mocap.count["received"], core.mocap.bodies
                out["mc_silent"] = (L(f"收到 {n} 帧动捕数据，但没有要跟踪的刚体 {core.mocap.cfg['body_id']}（现有 {list(bodies)}）",
                                      f"{n} mocap frames received, none of body {core.mocap.cfg['body_id']} (there are {list(bodies)})")
                                    if n else L("还没有收到动捕数据", "nothing received from motion capture yet"))
        elif mc > lim:
            out["mc_silent"] = L(f"动捕数据中断 {mc / 1e3:.2f} s（上限 {lim / 1e3:g} s）",
                                 f"no mocap frame of the vehicle for {mc / 1e3:.2f} s (limit {lim / 1e3:g} s)")
        elif why and (s["mc_age_ms"] is None or s["mc_age_ms"] > lim):
            a = L("从未有效", "never valid so far") if s["mc_age_ms"] is None else L(
                f"最近一帧有效数据在 {s['mc_age_ms'] / 1e3:.2f} s 前", f"the last usable one is {s['mc_age_ms'] / 1e3:.2f} s old")
            r = REJECT_TEXT[why]
            out["mc_invalid"] = L(f"动捕数据无效：{r['zh']}，{a['zh']}", f"mocap frames arrive but cannot be used: {r['en']}; {a['en']}")
        rate = core.mocap.clock_rate
        if rate is not None and abs(rate - 1.0) > RATE_TOL and core.mocap.cfg["clock"] == "source":
            out["mc_clock"] = L(f"动捕时间戳的走速是本机时钟的 {rate:.4g} 倍：t_ms 不是毫秒，或者那边的时钟被调过。采样时刻不可信",
                                f"the mocap's time stamps run at {rate:.4g} times the speed of this computer's clock: t_ms is not in ms, or that "
                                "clock was set. The capture times are wrong")
        if s["loss"] is not None and s["loss"] > ck["loss_max"]:
            out["loss"] = L(f"飞控消息丢失 {s['loss']:.1%}（上限 {ck['loss_max']:.1%}，{WINDOW_S:g} s 内）",
                            f"{s['loss']:.1%} of the FC's messages lost (limit {ck['loss_max']:.1%}, over {WINDOW_S:g} s)")
        if s["rtt_p95_ms"] is not None and s["rtt_p95_ms"] > ck["rtt_p95_max_ms"]:
            out["rtt"] = L(f"往返时间 95% 分位 {s['rtt_p95_ms']:.0f} ms（上限 {ck['rtt_p95_max_ms']:g} ms）",
                           f"round trip {s['rtt_p95_ms']:.0f} ms at the 95th percentile (limit {ck['rtt_p95_max_ms']:g} ms)")
        v = s["battery_v"]
        if v is not None and v < ck["battery_min_v"]:
            out["battery"] = L(f"电池 {v:.2f} V（下限 {ck['battery_min_v']:g} V）", f"battery {v:.2f} V (limit {ck['battery_min_v']:g} V)")
        if s["late_ms"] > ck["late_max_ms"]:
            out["late"] = L(f"本机计算晚了 {s['late_ms']:.0f} ms（上限 {ck['late_max_ms']:g} ms）",
                            f"this computer was {s['late_ms']:.0f} ms late with a step (limit {ck['late_max_ms']:g} ms)")
        if core.laws is not None and s["reason"]:
            r = trip_text(s["reason"])
            out["limit"] = L(f"如果在控制，此刻会被中止：{r['zh']}", f"a law in control would be stopped here: {r['en']}")
        for ms, kind, text in core.events[self._n_events:]:      # things that happened once
            if kind == "mode" and "->" in text:
                a, b = text.split(",")[0].split(" -> ")
                self.notices.append((ms + NOTICE_S * 1e3, "takeover", L(
                    f"飞行模式由 {a} 变为 {b}，不是本程序改的", f"flight mode changed from {a} to {b}, not by this program")))
            elif kind in ("clock", "mocap"):
                self.notices.append((ms + NOTICE_S * 1e3, kind, L(
                    {"clock": "飞控重启过（时钟回退）", "mocap": "动捕源重启过，或动捕状态重新开始"}[kind], text)))
        self._n_events = len(core.events)
        for until, key, text in self.notices:
            if now < until:
                out[key] = text
        for key, text in out.items():
            if key not in self._on and key not in LOGGED:
                core.emit(now, "warn", text["en"])
        for key in self._on:
            if key not in out and key not in LOGGED:
                core.emit(now, "ok", f"over: {self._on[key]}")
        self._n_events = len(core.events)
        self._on = {k: v["en"] for k, v in out.items()}
        self.warnings = [{"id": k, **v} for k, v in out.items()]

    def line(self, t: float) -> str:
        """One line for the console."""
        s = self.status
        f = lambda v, n=0, u="": "-" if v is None else f"{v:.{n}f}{u}"          # noqa: E731
        loss = "-" if s["loss"] is None else f"{s['loss']:.1%}"
        arm = {None: "", True: " armed", False: " disarmed"}[s["armed"]]
        return (f"{t:7.1f} s  {s['phase']:6s} | FC {f(s['att_hz'])} Hz, {f(s['att_age_ms'])} ms old, loss {loss}, rtt "
                f"{f(s['rtt_p50_ms'], 0)} ms | mocap {f(s['mc_used_hz'])} Hz, {f(s['mc_age_ms'])} ms old | "
                f"{s['mode'] or 'no mode'}{arm} {f(s['battery_v'], 1, ' V')}"
                + "".join(f"\n            ! {w['en']}" for w in self.warnings))
