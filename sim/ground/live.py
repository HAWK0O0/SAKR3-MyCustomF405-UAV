"""The live program: receive, compute 50 times per second, record, show.

One thread does all of it in a fixed order, so that a session can be replayed exactly: everything received
is stamped when it is read, then given to core.py, and a step sees what was read before it began. Writing the
files (session.py) and serving the page (view.py) happen in threads of their own.
"""
from __future__ import annotations

import gc
import json
import sys
import time

from analysis.labels import refusal_text

from . import now_ms
from .core import Core, plan
from .link import NoLink, wait_readable
from .session import SessionWriter, anchor
from .status import Monitor

STATUS_MS, VIEW_MS, LINE_MS = 200.0, 40.0, 1_000.0


class RealClock:
    now = staticmethod(now_ms)

    def wait(self, due_ms: float, live) -> None:
        """Receive until the step is due."""
        while True:
            live.receive()
            left = (due_ms - now_ms()) / 1e3
            if left <= 0:
                return
            if left > 0.002:                              # the timers of Windows overshoot by up to 1 ms
                wait_readable(live.fds(), left - 0.0015)
            else:
                time.sleep(0.0003)


class FastClock:
    """Simulated time, as fast as the computer goes (tests, `sim --fast`)."""

    def __init__(self, t0_ms: float = 1_000.0):
        self.t = t0_ms

    def now(self) -> float:
        return self.t

    def wait(self, due_ms: float, live) -> None:
        self.t = max(self.t, due_ms)
        live.receive()


class Live:
    """link: link.MavLink, link.NoLink or simworld.SimLink. source: a client/mocap_io source, or None.
    folder: None records nothing. auto: engage as soon as a handover would be accepted, then go."""

    def __init__(self, cfg: dict, mode: str, link, source, *, folder=None, view=None, clock=None,
                 auto: bool = False, manifest: dict | None = None, log=print):
        from client.mocap_io import ReplaySource
        self.cfg, self.mode, self.link, self.view, self.log = cfg, mode, link, view, log
        self.source, self.has_mocap = source if source is not None else ReplaySource([]), source is not None
        self.clock, self.auto = clock or RealClock(), "engage" if auto and mode == "shadow" else None
        self.period = 1e3 / cfg["loop"]["rate_hz"]
        self.writer = None
        self.core = Core(cfg, mode, emit=self._event)     # first: a law that is refused leaves no empty session behind
        if folder is not None:
            self.writer = SessionWriter(folder, {
                "mode": mode, "tx_level": link.level, "fc": cfg["fc"]["address"] if link.opened or link.error is None else None,
                "site": cfg["site"]["name"], "law_names": list(cfg["laws"]["list"]) if mode == "shadow" else [],
                "clock_anchor": anchor(self.clock.now()), "config": cfg, **(manifest or {})})
        self.mon = Monitor(self.core, fc=not isinstance(link, NoLink), mocap=self.has_mocap)
        self.on_row = []                                  # called with every row (checks.py)
        self.stop = False
        self.late_max = 0.0
        self.skipped = 0
        self._late = self._view_ms = self._status_ms = self._line_ms = self._link_ms = -1e12
        self._seq0 = (0, 0)
        self._opened, self._link_error = link.opened, None
        # simulated inputs come with their time of arrival, real ones are stamped when read. Only with the
        # former can something have arrived before this step that has not been read yet
        self.stamped = hasattr(link, "command")
        self._hold_ms: float | None = None
        self._ready_ms: float | None = None

    # ------------------------------------------------------------------ in
    def _event(self, ms: float, kind: str, text: str) -> None:
        if self.writer:
            self.writer.event(ms, kind, text)
        if self.view:
            self.view.publish({"k": "ev", "ms": ms, "kind": kind, "text": text})
        if kind not in ("command",):
            short = text if kind != "handover" else _handover_line(json.loads(text))
            self.log(f"  [{kind}] {short}")

    def fds(self) -> list | None:
        """What to wait on; None if one of the inputs has to be asked again and again."""
        a, b = self.link.fds(), [self.source.fd] if self.has_mocap else []
        return None if a is None or None in b else a + b

    def receive(self, now: float | None = None) -> None:
        now = self.clock.now() if now is None else now
        for rx, kind, f in self.link.read(now, self.core.tel):
            if self.writer:
                self.writer.fc(rx, kind, f)
            self.core.on_fc(rx, kind, f)
        for rx, raw in self.source.read(now):
            if self.writer:
                self.writer.mocap(raw, rx)
            self.core.on_mocap(rx, raw)

    def command(self, now: float, text: str) -> None:
        ok, _ = self.core.command(now, text)
        if ok and hasattr(self.link, "command"):          # simulated vehicle only: it flies along
            self.link.command(now, text)

    def _automatic(self, now: float) -> None:
        """--auto: engage once a handover would have been accepted for 3 s, start the task after 2 s of hold."""
        c = self.core
        if c.problems or self._ready_ms is None:
            self._ready_ms = now
        if self.auto == "engage" and c.phase == "wait" and now - self._ready_ms > 3_000.0:
            self.auto, self._hold_ms = "go", None
            self.command(now, "engage")
        elif self.auto == "go" and c.phase == "wait":     # refused after all
            self.auto = "engage"
        elif self.auto == "go" and c.phase == "hold":
            self._hold_ms = now if self._hold_ms is None else self._hold_ms
            if now - self._hold_ms > 2_000.0:
                self.auto = None
                self.command(now, "go")

    # ------------------------------------------------------------------ loop
    def run(self, duration_s: float | None = None) -> None:
        was = gc.isenabled()
        gc.collect()
        gc.freeze()
        gc.disable()                                      # collected below, in steps that have time left
        switch = sys.getswitchinterval()
        sys.setswitchinterval(5e-4)                       # the writer's thread gives way within 0.5 ms
        try:
            with _fine_timers():
                self._run(duration_s)
        except KeyboardInterrupt:
            self.log("stopped from the keyboard")
        finally:
            sys.setswitchinterval(switch)
            if was:
                gc.enable()
            self.close()

    def _run(self, duration_s: float | None) -> None:
        core, clock = self.core, self.clock
        if not self.stamped:                              # what piled up while the program was starting has no time
            self.link.read(clock.now())
            self.source.read(clock.now())
        t0 = clock.now()
        core.start(t0)
        if self.view:
            self.view.publish(self.hello(t0))
        k = 0
        while not self.stop:
            due = t0 + k * self.period
            clock.wait(due, self)
            now = clock.now()
            if self.stamped:
                self.receive(now)
            late = now - due
            if late > self.period:                        # the computer was busy: the missed steps are not made up
                miss = int(late // self.period)
                self.skipped += miss
                k += miss
            k += 1
            t = (now - t0) / 1e3
            if duration_s is not None and t >= duration_s:
                self.tail_ms = late if late > self.period else 0.0            # a stall at the very end: no step follows to tell
                break
            if self.view:
                for text in self.view.take_commands():
                    self.command(now, text)
            if self.auto:
                self._automatic(now)
            row = core.tick(now)
            self.late_max, self._late = max(self.late_max, late), max(self._late, late)
            row["late_ms"] = late
            row["client_us"] = (clock.now() - now) * 1e3
            if self.writer:
                self.writer.tick(row)
            for fn in self.on_row:
                fn(now, row)
            self._upkeep(now, t)
            if k % 50 == 0 and clock.now() - now < 0.5 * self.period:
                gc.collect(0)

    def _upkeep(self, now: float, t: float) -> None:
        core, link, mon = self.core, self.link, self.mon
        link.upkeep(now, mon.status.get("att_hz"), core.params, core.firmware)
        if now - self._status_ms >= STATUS_MS:
            self._status_ms = now
            mon.write_error = self.writer.error if self.writer else None
            mon.update(now, self._late)
            self._late = 0.0
            if link.error != self._link_error:
                self._link_error = link.error
                if link.error:
                    core.emit(now, "link", link.error)
            if link.opened != self._opened:
                self._opened = link.opened
                core.emit(now, "link", f"{self.cfg['fc']['address']} open")
            if self.view:
                self.view.publish({"k": "st", "ms": now, **mon.status, "warnings": mon.warnings})
        if self.view and now - self._view_ms >= VIEW_MS - 1:
            self._view_ms = now
            for msg in sample(core, now):
                self.view.publish(msg)
        if now - self._link_ms >= 1_000.0:
            self._link_ms = now
            seen = (core.tel.seq_seen, core.tel.seq_lost)
            if self.writer and seen != self._seq0:
                self.writer.fc(now, "LINK", {"seen": seen[0], "lost": seen[1]})
            self._seq0 = seen
        if now - self._line_ms >= LINE_MS:
            self._line_ms = now
            self.log(mon.line(t))

    def hello(self, t0: float) -> dict:
        return hello(self.cfg, self.mode, self.link.level, t0, str(self.writer.dir) if self.writer else None)

    def close(self) -> None:
        self.link.close()
        self.source.close()
        if self.writer:
            self.writer.close(tx=self.link.tx(), summary=self.core.summary(), steps_skipped=self.skipped, tail_ms=self.tail_ms,
                              late_max_ms=self.late_max)
            self.log(f"session: {self.writer.dir}" + (f" is NOT COMPLETE, the recording stopped: {self.writer.error}" if self.writer.error else ""))


# ------------------------------------------------------------------ for the page
def hello(cfg: dict, mode: str, level: str, t0: float, folder: str | None, replay: bool = False) -> dict:
    sf = cfg["safety"]
    from client.supervisor import SafetyLimits
    lim = SafetyLimits(**sf)
    return {"k": "hello", "mode": mode, "tx": level, "t0": t0, "folder": folder, "replay": replay,
            "site": cfg["site"]["name"], "task": cfg["task"]["name"], "laws": list(cfg["laws"]["list"]) if mode == "shadow" else [],
            "fence": list(lim.fence_rect_m) if lim.fence_type == "rect" else None,
            "inner": list(lim.inner_rect()) if lim.fence_type == "rect" else None,
            "alt": [sf["alt_min_m"], sf["alt_max_m"]], "radius": sf["body_radius_m"],
            "limits": {"att": 1e3 * sf["att_timeout_s"], "mc": 1e3 * sf["mocap_timeout_s"], "loss": cfg["check"]["loss_max"],
                       "rtt": cfg["check"]["rtt_p95_max_ms"], "fc": 1e3 * cfg["check"]["warn_fc_silent_s"],
                       "battery": cfg["check"]["battery_min_v"]}}


def _num(v, nd: int = 4):
    return None if v is None or v != v or v in (float("inf"), float("-inf")) else round(float(v), nd)


def sample(core: Core, now: float) -> list[dict]:
    """What the page draws, 25 times per second; before the first one after engaging, the task's curve."""
    r = core.row
    out = {"k": "s", "ms": round(now, 1), "ph": r["phase"], "law": r["law"], "mode": r["fc_mode"], "armed": core.tel.armed,
           "p": [_num(r[c]) for c in "xyz"], "a": [_num(r[c]) for c in ("roll", "pitch", "yaw")],
           "sp": [_num(r[c]) for c in ("sp_x", "sp_y", "sp_z")], "c": [_num(r[c]) for c in ("cmd_roll", "cmd_pitch", "cmd_yaw", "cmd_thrust")],
           "age": [_num(r["att_age_ms"], 1), _num(r["mc_age_ms"], 1)], "why": r["reason"] or None}
    if core.laws is not None:
        out["sh"] = {n: [_num(r[f"shadow_{n}_{p}"]) for p in ("roll", "pitch", "yaw", "thrust")]
                     for n in core.law_names if n != r["law"]}
        if core.engaged and "plan" not in core.engaged:
            core.engaged["plan"] = True
            return [{"k": "plan", "ms": round(now, 1), "plan": plan(core)}, out]
    return [out]


def _handover_line(h: dict) -> str:
    m = h["margin"]
    bad = f"; a real handover would be refused: {refusal_text('; '.join(h['problems']))['en']}" if h["problems"] else ""
    return (f"engaged at ({', '.join(f'{v:.2f}' for v in h['origin'])}), hover thrust {h['hover_thrust']:.3f}, heading offset "
            f"{h['delta0_deg']:.1f} deg, smallest distance of {h['task']} to the fence {m['fence_stop_m']:.2f} m with braking{bad}")


class _fine_timers:
    """Windows: 1 ms timer resolution while the loop runs. Elsewhere nothing."""

    def __enter__(self):
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.winmm.timeBeginPeriod(1)

    def __exit__(self, *a):
        if sys.platform == "win32":
            import ctypes
            ctypes.windll.winmm.timeEndPeriod(1)
