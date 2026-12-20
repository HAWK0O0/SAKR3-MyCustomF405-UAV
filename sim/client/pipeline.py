"""One control step of the ground computer: state from mocap and telemetry -> checks -> law -> command.

GroundPipeline.tick(now_ms) does one step at the time now_ms of the ground clock (client/clock.py). It
reads no clock, opens no link and sends nothing, so the same inputs give the same output wherever it runs:

  runner/ground_run.py     SITL, commands are sent (client/ground_loop.GroundLoop)
  ground/                  the real site: live data, commands computed and logged but never sent
  replay                   a recorded session, stepped at the recorded times

Time. All ages are taken at now_ms: mocap = now - capture time, attitude = now - the FC's time stamp, both
on the ground clock. The mocap position is carried over its own age with the estimated velocity
(client/state_source.MocapState); the attitude is used as it is and judged by its age.

Checks, in this order: FC not in GUIDED (someone else has the vehicle: no command at all from here on),
attitude stale, mocap (stale / fault / heading drift), commands not arriving (echo), supervisor limits
(client/supervisor.py), then the law's own output. The first that fails is the reason of the step.
"""
from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass, field, replace

import numpy as np

from .controller import Command, State
from .hover import check_config, estimate_hover
from .state_source import MocapState, circular_stats, wrap_pi
from .supervisor import Supervisor, thrust_acceleration
from .telemetry import FcTelemetry

NAN = math.nan
ECHO_FRESH_MS = 300.0          # a thrust the FC reported longer ago says nothing about the acceleration now
MODE_AGE_MAX_MS = 1500.0       # an FC sends a heartbeat at 1 Hz at least


@dataclass
class Tick:
    t: float                         # loop time [s]
    now_ms: float                    # ground clock
    row: dict                        # everything seen and computed, one line of the log
    reason: str | None               # why this step must not be flown; None = all checks passed
    owner_mode: str | None = None    # the FC's mode if someone else has the vehicle
    cmd: Command | None = None       # the limited command, yaw in the state frame; None if the law failed
    yaw_fc: float = NAN              # the commanded yaw in the FC's heading
    thrust: float = NAN              # float32 value, what the FC will log


@dataclass
class EchoMonitor:
    """Do our commands arrive? The FC repeats its target in ATTITUDE_TARGET. Its attitude there is already
    shaped (ATC_INPUT_TC) and equals no command, but the thrust is the commanded value as received. The
    age returned counts from the sending of the newest command whose thrust the FC has repeated: it stays
    at about one round trip while commands arrive, and grows when the FC holds an old target, has fallen
    back to its own (GUID_TIMEOUT), or sends none.

    While the commanded thrust does not change (saturation) the FC's target cannot show whether the newest
    command arrived; it is taken to have. The FC's own GUID_TIMEOUT still applies."""
    keep_ms: float = 1500.0
    tol: float = 2e-5                                # float32 on the way
    sent: deque = field(default_factory=deque)       # (sending time, thrust)
    matched_ms: float | None = None
    first_sent_ms: float | None = None
    seen_rx_ms: float | None = None
    last_thrust: float | None = None

    def on_sent(self, now_ms: float, thrust: float) -> None:
        self.first_sent_ms = now_ms if self.first_sent_ms is None else self.first_sent_ms
        self.sent.append((now_ms, thrust))
        while self.sent and self.sent[0][0] < now_ms - self.keep_ms:
            self.sent.popleft()

    def check(self, now_ms: float, echo) -> float:
        """Age [ms] of the newest command known to have arrived (0 before the first one is sent)."""
        if self.first_sent_ms is None:
            return 0.0
        if echo is not None and echo.rx_ms != self.seen_rx_ms:
            self.seen_rx_ms = echo.rx_ms
            held, self.last_thrust = echo.thrust == self.last_thrust, echo.thrust
            near = lambda th: abs(echo.thrust - th) < self.tol            # noqa: E731
            if held:
                # A target that did not change only stands for commands that did not change either: whichever later
                # one happens to be near it proves nothing
                hit = None
                for ts, th in self.sent:
                    if ts > (self.matched_ms if self.matched_ms is not None else math.inf):
                        if not near(th):
                            break
                        hit = ts
            else:
                hit = next((ts for ts, th in reversed(self.sent) if near(th)), None)
            if hit is not None and (self.matched_ms is None or hit > self.matched_ms):
                self.matched_ms = hit
        return now_ms - (self.matched_ms if self.matched_ms is not None else self.first_sent_ms)


class GroundPipeline:
    def __init__(self, tel: FcTelemetry, state: MocapState, law, sup: Supervisor, setpoint_fn, *,
                 rate_hz: float = 50.0, yaw_offset: float = 0.0, delta0: float = 0.0,
                 require_mode: str | None = "GUIDED", hover: float | None = None):
        """hover: the hover command measured before handover, for the supervisor's stop prediction (not the law's)."""
        self.hover = hover
        self.tel, self.state, self.law, self.sup, self.setpoint_fn = tel, state, law, sup, setpoint_fn
        self.dt_nom = 1.0 / rate_hz
        self.yaw_offset, self.delta0 = yaw_offset, delta0
        self.require_mode = require_mode          # None: do not judge the mode (shadow operation)
        self.echo = EchoMonitor()
        self.t0_ms: float | None = None
        self._last_t: float | None = None

    def start(self, t0_ms: float) -> None:
        """Loop time 0. The law starts from reset()."""
        self.t0_ms, self._last_t = t0_ms, None
        self.echo = EchoMonitor()
        if hasattr(self.law, "reset"):
            self.law.reset()
        self.state.begin(t0_ms)

    def acceleration(self, s: State, now_ms: float) -> tuple | None:
        """What thrust and gravity do to the vehicle now, NED; None without a recent thrust, a hover command or an
        attitude that is a number (the supervisor trips on that)."""
        e = self.tel.echo
        if not self.hover or e is None or self.tel.age_ms(e, now_ms) > ECHO_FRESH_MS \
                or not all(map(math.isfinite, (e.thrust, s.roll, s.pitch, s.yaw))):
            return None
        return thrust_acceleration(s, e.thrust / self.hover)

    def note_sent(self, tk: Tick) -> None:
        self.echo.on_sent(tk.now_ms, tk.thrust)

    def tick(self, now_ms: float) -> Tick:
        if self.t0_ms is None:
            raise RuntimeError("start() first")
        tel, sup, lim = self.tel, self.sup, self.sup.lim
        t = (now_ms - self.t0_ms) / 1e3
        dt = self.dt_nom if self._last_t is None else min(max(t - self._last_t, 0.005), 0.1)
        self._last_t = t

        rd = self.state.step(now_ms)
        att = tel.att
        att_age = tel.age_ms(att, now_ms)
        drift = None
        if rd.n_new and rd.pos is not None and att is not None:
            drift = wrap_pi(wrap_pi(att.yaw - rd.yaw) - self.delta0)
        sp = self.setpoint_fn(t)
        echo_ms = self.echo.check(now_ms, tel.echo)

        owner = None
        reason = None
        if self.require_mode and tel.mode is not None and tel.mode != self.require_mode:
            owner = tel.mode
            reason = f"FC left {self.require_mode} ({tel.mode})"
        att_lim = lim.att_timeout_s if lim.att_timeout_s is not None else lim.state_timeout_s
        if reason is None and att is None:
            reason = "attitude stale: none received"
        if reason is None and att_age > att_lim * 1e3:
            reason = f"attitude stale: {att_age / 1e3:.3f} s old (limit {att_lim:g} s)"
        if reason is None:
            reason = sup.mocap_check(rd, drift)
        if reason is None and lim.echo_timeout_s is not None and echo_ms > lim.echo_timeout_s * 1e3:
            reason = f"commands not arriving: FC target unmatched for {echo_ms / 1e3:.3f} s"

        s = cmd = acc = None
        fault, clamped, compute_us = None, False, 0.0
        if att is not None and rd.pos is not None:
            s = State(t, rd.pos, rd.vel, att.roll, att.pitch, wrap_pi(att.yaw - self.yaw_offset), att.rate)
            acc = self.acceleration(s, now_ms)
            reason = reason or sup.check(s, sp, acc)
            c0 = time.perf_counter()
            try:
                cmd = self.law.step(replace(s), replace(sp), dt)       # copies: what a law does to them stays there
                fault = sup.command_fault(cmd)
            except Exception as e:                # noqa: BLE001 - the law failed: never sent, trips this step
                fault = f"controller fault: {e!r}"
            compute_us = (time.perf_counter() - c0) * 1e6
            if fault:
                cmd, reason = None, reason or fault
            else:
                cmd, clamped = sup.clamp(cmd)
        yaw_fc = NAN if cmd is None else wrap_pi(cmd.yaw + self.yaw_offset)
        thrust = NAN if cmd is None else float(np.float32(cmd.thrust))

        n3 = (NAN, NAN, NAN)
        pos, vel, rate = (s.pos, s.vel, s.rate) if s else (n3, n3, n3)
        lpn = tel.lpn
        ekf = (*lpn.pos, *lpn.vel) if lpn else (*n3, *n3)
        raw = rd.raw_pos or n3
        row = {
            "t": t, "ground_ms": now_ms, "att_age_ms": att_age, "att_fc_ms": att.fc_ms if att else NAN,
            "x": pos[0], "y": pos[1], "z": pos[2], "vx": vel[0], "vy": vel[1], "vz": vel[2],
            "roll": s.roll if s else NAN, "pitch": s.pitch if s else NAN, "yaw": s.yaw if s else NAN,
            "p": rate[0], "q": rate[1], "r": rate[2],
            "ax": acc[0] if acc else NAN, "ay": acc[1] if acc else NAN, "az": acc[2] if acc else NAN,
            "sp_x": sp.pos[0], "sp_y": sp.pos[1], "sp_z": sp.pos[2], "sp_yaw": sp.yaw,
            "sp_vx": sp.vel[0], "sp_vy": sp.vel[1], "sp_vz": sp.vel[2],
            "sp_ax": sp.acc[0], "sp_ay": sp.acc[1], "sp_az": sp.acc[2],
            "cmd_roll": cmd.roll if cmd else NAN, "cmd_pitch": cmd.pitch if cmd else NAN,
            "cmd_yaw": cmd.yaw if cmd else NAN, "cmd_thrust": thrust, "cmd_yaw_fc": yaw_fc,
            "clamped": clamped, "sent": False, "fault": fault is not None, "compute_us": compute_us,
            "reason": reason or "",
            "ekf_x": ekf[0], "ekf_y": ekf[1], "ekf_z": ekf[2], "ekf_vx": ekf[3], "ekf_vy": ekf[4], "ekf_vz": ekf[5],
            "ekf_age_ms": tel.age_ms(lpn, now_ms), "yaw_fc": att.yaw if att else NAN,
            "mc_x": raw[0], "mc_y": raw[1], "mc_z": raw[2], "mc_yaw": rd.yaw,
            "mc_t_ms": rd.sample_t_ms if rd.sample_t_ms is not None else NAN,
            "mc_age_ms": rd.age_s * 1e3, "mc_new": rd.n_new, "mc_rejected": self.state.rejected,
            "hdg_drift_deg": math.degrees(drift) if drift is not None else NAN,
            "echo_ms": echo_ms, "fc_mode": tel.mode or "",
        }
        return Tick(t, now_ms, row, reason, owner, cmd, yaw_fc, thrust)


class HandoverWindow:
    """What has to be known before the law may take over, gathered over a steady hover: the heading offset
    between FC and mocap, the hover command (client/hover.py, from the targets of this window only), how still
    the vehicle is and how old the data are. tick() at the control rate, then result().

    hover_cfg: thresholds of the hover estimate; echo_hz: the rate ATTITUDE_TARGET was asked for."""

    def __init__(self, tel: FcTelemetry, state: MocapState, max_rate: float = 0.2, hover_cfg: dict | None = None,
                 echo_hz: float = 50.0):
        self.tel, self.state, self.max_rate = tel, state, max_rate
        self.hover_cfg, self.echo_hz = check_config(hover_cfg or {}), echo_hz
        self.t0_ms = self.t1_ms = None
        self.modes = len(tel.mode_changes)
        self.pairs: list[float] = []
        self.pos: list[tuple] = []
        self.att_age: list[float] = []
        self.mc_age: list[float] = []
        self.reading = None

    def tick(self, now_ms: float) -> None:
        tel = self.tel
        self.t0_ms, self.t1_ms = now_ms if self.t0_ms is None else self.t0_ms, now_ms
        rd = self.reading = self.state.step(now_ms)
        self.att_age.append(tel.age_ms(tel.att, now_ms))
        self.mc_age.append(rd.age_s * 1e3)
        if rd.n_new and rd.pos is not None:
            self.pos.append(rd.raw_pos)
            if tel.att is not None and abs(tel.att.rate[2]) < self.max_rate:
                self.pairs.append(wrap_pi(tel.att.yaw - rd.yaw))

    def hover(self) -> dict:
        if self.t0_ms is None:
            return estimate_hover([], 0.0, 0.0, self.echo_hz, self.hover_cfg)
        to_ground = self.tel.clock.to_ground
        return estimate_hover([(e.fc_ms, to_ground(e.fc_ms), e.rx_ms, e.thrust) for e in self.tel.echoes],
                              self.t0_ms, self.t1_ms, self.echo_hz, self.hover_cfg)

    def result(self) -> dict:
        delta, sd = circular_stats(self.pairs)
        rd, n = self.reading, len(self.pos)
        p = np.asarray(self.pos, float).reshape(-1, 3)
        return {"delta0_deg": math.degrees(delta), "sd_deg": sd, "n": len(self.pairs), "n_ticks": len(self.mc_age),
                "fc_thrust": self.hover(),
                "pos_mean": p.mean(0).tolist() if n else None,
                "pos_spread_m": float(np.linalg.norm(p - p.mean(0), axis=1).max()) if n else None,
                "pos": None if rd is None or rd.pos is None else list(rd.pos),
                "vel": None if rd is None or rd.pos is None else list(rd.vel),
                "mocap_fault": None if rd is None else rd.fault,
                "mocap_age_ms": self.mc_age[-1] if self.mc_age else None,
                "att_age_max_ms": max(self.att_age) if self.att_age else None,
                "yaw_fc": self.tel.att.yaw if self.tel.att else None, "fc_mode": self.tel.mode,
                "mode_age_ms": None if self.tel.mode_rx_ms is None or self.t1_ms is None else self.t1_ms - self.tel.mode_rx_ms,
                "mode_changed": len(self.tel.mode_changes) > self.modes,
                "clock": self.tel.clock.status()}


def handover_problems(h: dict, mc: dict, sup: Supervisor, *, expect_deg: float | None = None,
                      planned_xy=None, tol_m: float | None = None, margin: dict | None = None,
                      max_speed_ms: float = 0.3, need_thrust: bool = True, need_mode: str | None = "GUIDED") -> list[str]:
    """Why the law must not take over now, [] if nothing speaks against it.

    h: HandoverWindow.result(); mc: state_source.mocap settings; planned_xy / tol_m: where the vehicle
    should be; margin: Supervisor.reference_margin() of the task from the measured position; need_thrust: the law
    is told the hover command measured here (controller.hover_thrust fc_out); need_mode: the FC's mode has to be
    this one (None: any, as long as it is known)."""
    lim, out = sup.lim, []
    if h["mocap_fault"]:
        out.append(f"mocap fault: {h['mocap_fault']}")
    if h["fc_mode"] is None or h["mode_age_ms"] is None or h["mode_age_ms"] > MODE_AGE_MAX_MS:
        out.append("the FC's mode is not known (no heartbeat)")       # then a pilot who takes over is not seen either
    elif need_mode and h["fc_mode"] != need_mode:
        out.append(f"the FC is in {h['fc_mode']}, not {need_mode}")
    if h["mode_changed"]:
        out.append(f"the FC changed its mode during the window (now {h['fc_mode']})")
    if need_thrust and not h["fc_thrust"]["ok"]:
        out.append("hover thrust estimate refused: " + ", ".join(h["fc_thrust"]["reasons"]))
    if h["pos"] is None or h["n"] < 0.5 * h["n_ticks"] * min(1.0, mc["rate_hz"] * mc["align_window_s"]
                                                              / max(h["n_ticks"], 1)):
        out.append(f"too few mocap samples ({h['n']} pairs in {h['n_ticks']} steps)")
    if h["pos"] is None:
        return out
    if h["mocap_age_ms"] > lim.mocap_timeout_s * 1e3:
        out.append(f"newest mocap sample {h['mocap_age_ms']:.0f} ms old (limit {lim.mocap_timeout_s * 1e3:.0f} ms)")
    att_lim = 1e3 * (lim.att_timeout_s if lim.att_timeout_s is not None else lim.state_timeout_s)
    if not h["att_age_max_ms"] <= att_lim:
        out.append(f"attitude up to {h['att_age_max_ms']:.0f} ms old (limit {att_lim:.0f} ms)")
    if h["n"] and h["sd_deg"] > mc["align_sd_max_deg"]:
        out.append(f"heading offset scatter {h['sd_deg']:.1f} deg > {mc['align_sd_max_deg']:g}")
    if expect_deg is not None and h["n"]:
        d = math.degrees(wrap_pi(math.radians(h["delta0_deg"] - expect_deg)))
        if abs(d) > mc["offset_tol_deg"]:
            out.append(f"heading offset {h['delta0_deg']:.1f} deg, expected {expect_deg:.1f}")
    if math.dist(h["vel"], (0, 0, 0)) > max_speed_ms:
        out.append(f"vehicle moving at {math.dist(h['vel'], (0, 0, 0)):.2f} m/s (limit {max_speed_ms:g})")
    if planned_xy is not None and tol_m is not None:
        d = math.hypot(h["pos"][0] - planned_xy[0], h["pos"][1] - planned_xy[1])
        if d > tol_m:
            out.append(f"{d:.2f} m from the planned handover point (limit {tol_m:g} m)")
    if margin is not None:
        if min(margin["fence_m"], margin["fence_stop_m"]) < 0:
            out.append(f"the task leaves the fence from here: margin {margin['fence_m']:.2f} m, "
                       f"with braking {margin['fence_stop_m']:.2f} m")
        if margin["alt_m"] < 0 or (lim.alt_stop_check and margin["alt_stop_m"] < 0):
            out.append(f"the task leaves the height limits from here: margin {margin['alt_m']:.2f} m, "
                       f"with braking {margin['alt_stop_m']:.2f} m")
    return out
