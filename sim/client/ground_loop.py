"""The outer loop paced by the ground computer's clock (scenario loop.clock: ground).

client/outer_loop.py steps on every position message of the FC and takes that message's time as "now".
Behind a Wi-Fi bridge those messages come late and in bunches. Here a step runs every 1 / rate_hz on the
ground clock, whatever arrives when; client/pipeline.py does the step, this module owns the timing, the
sending and the end of the loop.

Who owns the vehicle is the same rule as in client/outer_loop.py, with the lost link added:
  trip           nothing more is sent by the law; the fallback mode (BRAKE) is commanded and repeated until
                 the FC reports it, because the first one can be lost. It is only sent on the strength of a
                 recent heartbeat that says GUIDED: after a gap in the link the next heartbeat is awaited
                 first, so that a pilot who took over meanwhile is not overruled. GUIDED is never commanded
  FC left GUIDED the pilot or a failsafe has it: nothing is sent from then on, no mode, no heartbeat change
  link dead      BRAKE is repeated all the same, but cannot arrive: the FC's own GUID_TIMEOUT and the
                 pilot are what is left. This program cannot stop a vehicle it cannot reach
"""
from __future__ import annotations

import gc

from . import mav
from .clock import ground_ms
from .fc_link import FcLink
from .outer_loop import LoopResult
from .pipeline import GroundPipeline

REPEAT_MS = 200.0          # the fallback command is repeated this often until it is confirmed
HB_FRESH_MS = 1500.0       # ... while the FC said GUIDED no longer ago than this. A pilot's switch in this
                           # window is not seen yet: FcLink.request_rates asks for heartbeats at 10 Hz (an FC
                           # sends 1 Hz by itself) to keep that window at ~0.1 s plus the link's delay


class GroundLoop:
    def __init__(self, link: FcLink, pipe: GroundPipeline, *, rate_hz: float = 50.0,
                 fallback_mode: str = "BRAKE", step_hook=None, drop_fn=None, log=print):
        self.link, self.pipe, self.log = link, pipe, log
        self.period = 1e3 / rate_hz
        self.fallback_mode = fallback_mode
        self.step_hook = step_hook                       # test-only event injection, once per step
        self.drop_fn = drop_fn or (lambda t: False)      # test-only: the law's commands are not sent
        self.late_max_ms = 0.0
        self.skipped = 0

    def run(self, duration_s: float) -> LoopResult:
        was = gc.isenabled()
        gc.collect()
        gc.disable()
        try:
            return self._run(duration_s)
        finally:
            if was:
                gc.enable()

    def _run(self, duration_s: float) -> LoopResult:
        link, tel, pipe, res = self.link, self.link.tel, self.pipe, LoopResult()
        link.drain()
        t0 = ground_ms()
        pipe.start(t0)
        res.t0_ms = t0                                   # ground clock; run.py replaces it by the FC's time
        n_text = len(tel.texts)
        k, hb, echo_rx = 0, -1e12, None
        while True:
            due = t0 + k * self.period
            link.pump_until(due)
            now = ground_ms()
            late = now - due
            self.late_max_ms = max(self.late_max_ms, late)
            if late > self.period:                       # the computer was busy: do not fire the missed steps
                miss = int(late // self.period)
                self.skipped += miss
                k += miss
            k += 1
            t = (now - t0) / 1e3
            if t > duration_s:
                res.end_reason = "duration"
                break
            dropping = self.drop_fn(t)
            tk = pipe.tick(now)
            row = tk.row
            row.update(late_ms=late, dropped=dropping, wall_s=t)
            if tk.reason is None and not dropping:
                mav.send_attitude_target(link.m, tk.cmd.roll, tk.cmd.pitch, tk.yaw_fc, tk.thrust,
                                         int(tel.clock.to_fc(now)))
                pipe.note_sent(tk)
                row["sent"] = True
            if tk.owner_mode is None and not dropping:
                if now - hb >= 1e3:
                    link.heartbeat()
                    hb = now
                link.timesync()
            row["client_us"] = (ground_ms() - now) * 1e3
            res.rows.append(row)
            if tel.echo is not None and tel.echo.rx_ms != echo_rx:
                echo_rx, e = tel.echo.rx_ms, tel.echo
                res.echo.append({"t_ms": e.fc_ms, "t": (tel.clock.to_ground(e.fc_ms) - t0) / 1e3, "roll": e.roll,
                                 "pitch": e.pitch, "yaw": e.yaw, "thrust": e.thrust})
            for _, txt in tel.texts[n_text:]:
                res.text.append(f"{t:7.2f} {txt}")
                self.log(f"FC: {txt}")
            n_text = len(tel.texts)
            if tk.reason:
                res.trip, res.trip_t = tk.reason, t
                res.fault = tk.reason if row["fault"] and "controller fault" in tk.reason else None
                if tk.owner_mode:
                    res.fc_owned, res.fc_mode, res.takeover_wall = True, tk.owner_mode, now / 1e3
                break
            if self.step_hook:
                self.step_hook(t)
        res.wall_s = res.fc_s = (ground_ms() - t0) / 1e3
        if res.trip:
            self.log(f"ground loop stopped at t={res.trip_t:.2f}: {res.trip}")
        return res

    # ------------------------------------------------------------------ after the loop
    def hold_fallback(self, seconds: float, t0_ms: float, hook=None) -> tuple[list[dict], str | None]:
        """After a trip: command the fallback mode until the FC confirms it, watch for `seconds`.
        Returns (rows like outer_loop.monitor, the mode if somebody else took over meanwhile)."""
        return self._command(self.fallback_mode, ("GUIDED",), seconds, t0_ms, hook)

    def land(self, seconds: float, t0_ms: float, hook=None) -> tuple[list[dict], str | None]:
        """After the loop: LAND until the FC confirms it, then until the vehicle is disarmed, `seconds` at most."""
        return self._command("LAND", ("GUIDED", self.fallback_mode), seconds, t0_ms, hook, until_disarmed=True)

    def _command(self, mode: str, ours: tuple[str, ...], seconds: float, t0_ms: float, hook,
                 until_disarmed: bool = False) -> tuple[list[dict], str | None]:
        """Command `mode` again and again until a heartbeat reports it: any single command can be lost. ours: the
        modes it may replace because this client set them; every other one is somebody else's, and nothing is sent."""
        rows, confirmed, last_cmd = [], False, -1e12
        link, tel = self.link, self.link.tel
        start = ground_ms()
        while (now := ground_ms()) < start + seconds * 1e3:
            if tel.mode not in (None, mode, *(() if confirmed else ours)):
                self.log(f"FC is in {tel.mode}: not commanded by this client")
                return rows, tel.mode
            if tel.mode == mode and not confirmed:
                confirmed = True
                self.log(f"{mode} confirmed after {(now - start) / 1e3:.2f} s")
            fresh = tel.mode_rx_ms is not None and now - tel.mode_rx_ms <= HB_FRESH_MS
            if not confirmed and fresh and now - last_cmd >= REPEAT_MS:
                link.m.set_mode(link.m.mode_mapping()[mode])
                last_cmd = now
            self._row(rows, now, t0_ms, hook)
            if until_disarmed and tel.mode_rx_ms is not None and not tel.armed:
                break
            link.pump_until(now + self.period)
        return rows, None

    def watch(self, seconds: float, t0_ms: float, hook=None, until_disarmed: bool = True) -> list[dict]:
        """Receive only, until the vehicle is disarmed or the time is up. Sends nothing."""
        rows, tel = [], self.link.tel
        end = ground_ms() + seconds * 1e3
        while (now := ground_ms()) < end:
            self._row(rows, now, t0_ms, hook)
            if until_disarmed and tel.mode_rx_ms is not None and not tel.armed:
                break
            self.link.pump_until(now + self.period)
        return rows

    def _row(self, rows: list, now: float, t0_ms: float, hook) -> None:
        tel = self.link.tel
        t = (now - t0_ms) / 1e3
        p = tel.lpn
        if p is not None:
            rows.append({"t": t, "x": p.pos[0], "y": p.pos[1], "z": p.pos[2], "vx": p.vel[0], "vy": p.vel[1],
                         "vz": p.vel[2], "mode": tel.mode, "armed": tel.armed,
                         "ekf_age_ms": tel.age_ms(p, now)})
        if hook:
            hook(t)
