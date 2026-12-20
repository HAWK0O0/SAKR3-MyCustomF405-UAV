"""The ground loop flown in SITL: used by runner/run.py for scenarios with loop.clock: ground.

Between the FC's own takeoff and the landing this replaces the FC-paced loop:

  open()      telemetry link (direct or through runner/link_sim.py)
  handover()  at loop speed 1: the mocap stream, clock offset, heading offset, hover thrust, the checks of
              client/pipeline.handover_problems. Raises HandoverRefused with the reasons
  fly()       client/ground_loop.GroundLoop; bursts and outages of the link count from its start
  after()     BRAKE until confirmed and 4 s of hold after a trip; or watching, if someone else took over
  records()   what goes into the manifest; rows on the FC clock for the analysis

The same pipeline without the sending is what runs at the real site (ground/), and what replays a session.
"""
from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np

from client import mav
from client.clock import ground_ms
from client.controller import Command  # noqa: F401  (re-exported for tests)
from client.fc_link import FcLink
from client.ground_loop import GroundLoop
from client.pipeline import GroundPipeline, HandoverWindow, handover_problems
from client.state_source import MocapState, wrap_pi
from client.supervisor import SafetyLimits, Supervisor
from client.telemetry import FcTelemetry
from runner.link_sim import LinkEmulator
from runner.mocap_sim import GroundSitlMocapStream

TRUTH_PORT_OFFSET = 3          # SITL SERIAL2


class HandoverRefused(RuntimeError):
    """The handover check said no: outcome "error" with the reason as it is, never retried (the same seed
    would refuse again)."""


class GroundFlight:
    def __init__(self, sc: dict, sitl, seed: int, run_dir: Path, log=print):
        self.sc, self.sitl, self.seed, self.rd, self.log = sc, sitl, seed, Path(run_dir), log
        self.emu: LinkEmulator | None = None
        self.stream = self.mstate = self.link = self.loop = self.pipe = self.sup = None
        self.h = self.margin = self.link_stats = None
        self.messages: list[tuple] = []

    # ------------------------------------------------------------------ setup
    def open(self) -> str:
        """Address the client connects to."""
        cfg = self.sc["link"]
        if cfg["type"] == "direct":
            return self.sitl.connection
        self.emu = LinkEmulator(cfg, self.seed, self.sc["task"]["duration_s"], self.sitl.tcp_port,
                                self.rd / "link.csv").start()
        return self.emu.connection

    def handover(self, m, make_setpoint, hover_from) -> dict:
        """make_setpoint(origin, yaw) -> setpoint function; hover_from(fc_out) -> law, with the hover thrust
        measured here. Returns origin, yaw_ctl, yaw_fc, origin_ekf, fc_thrust."""
        sc, mc, lo = self.sc, self.sc["state_source"]["mocap"], self.sc["loop"]
        dur, rate = sc["task"]["duration_s"], lo["rate_hz"]
        mav.set_param(m, "SIM_SPEEDUP", 1.0)
        tel = FcTelemetry()
        self.link = FcLink(m, tel, "control", on_message=lambda k, f, rx: self.messages.append((rx, k, f)))
        self.link.request_rates(rate)
        self.stream = GroundSitlMocapStream(self.sitl.tcp_port + TRUTH_PORT_OFFSET, self.sitl.home, mc, self.seed, dur)
        self.mstate = MocapState(self.stream, mc, sc["safety"]["mocap_timeout_s"])
        self.stream.start()
        if self.emu is not None:                                   # the sync sees the link it will fly with
            self.emu.begin()
        period = 1e3 / rate
        t = ground_ms()
        for _ in range(int(lo["sync_window_s"] * rate)):           # clocks settle after the speed change
            t += period
            self.link.timesync(0.05)
            self.link.pump_until(t)
            self.mstate.step(ground_ms())
        win = HandoverWindow(tel, self.mstate, hover_cfg=sc["controller"]["hover_estimate"], echo_hz=rate)
        for _ in range(max(2, int(mc["align_window_s"] * rate))):
            t += period
            self.link.timesync(0.05)
            self.link.pump_until(t)
            win.tick(ground_ms())
        h = self.h = win.result()
        expect = mc["offset_expect_deg"] if mc["offset_expect_deg"] is not None else mc["frame_yaw_deg"]
        self.sup = Supervisor(SafetyLimits(**sc["safety"]), tuple(h["pos"][:2]) if h["pos"] else (0.0, 0.0))
        if h["pos"] is None:
            raise HandoverRefused("handover refused: " + "; ".join(handover_problems(h, mc, self.sup)))
        delta0 = math.radians(h["delta0_deg"])
        yaw_offset = delta0 if mc["align_heading"] else 0.0
        origin, yaw_ctl = tuple(h["pos"]), wrap_pi(h["yaw_fc"] - yaw_offset)
        sp_fn = make_setpoint(origin, yaw_ctl)
        self.margin = self.sup.reference_margin(sp_fn, dur)
        why = handover_problems(h, mc, self.sup, expect_deg=expect, planned_xy=sc["task"]["handover_xy_m"],
                                tol_m=sc["task"]["handover_tol_m"],
                                margin=self.margin if sc["safety"]["fence_type"] == "rect" else None,
                                need_thrust=sc["controller"]["hover_thrust"] == "fc_out")
        self.log(f"mocap: delta0 {h['delta0_deg']:+.2f} deg (sd {h['sd_deg']:.2f}, {h['n']} pairs); clock offset "
                 f"known to {h['clock']['uncertainty_ms']:.1f} ms" + (f"; refused: {'; '.join(why)}" if why else ""))
        if why:
            raise HandoverRefused("handover refused: " + "; ".join(why))
        law = hover_from(h["fc_thrust"])
        self.pipe = GroundPipeline(tel, self.mstate, law, self.sup, sp_fn, rate_hz=rate, yaw_offset=yaw_offset,
                                   delta0=delta0, hover=h["fc_thrust"]["mean"])
        return {"origin": origin, "yaw_ctl": yaw_ctl, "yaw_fc": h["yaw_fc"], "fc_thrust": h["fc_thrust"],
                "origin_ekf": tel.lpn.pos if tel.lpn else None}

    # ------------------------------------------------------------------ flight
    def fly(self, step_hook, duration_s: float):
        self.loop = GroundLoop(self.link, self.pipe, rate_hz=self.sc["loop"]["rate_hz"], step_hook=step_hook,
                               log=self.log)
        if self.emu is not None:
            self.emu.activate(ground_ms() / 1e3)
        self.res = self.loop.run(duration_s)
        self.t0_ground = self.res.t0_ms
        for row in self.res.rows:                                  # the analysis works on the FC clock
            row["t_ms"] = self.stream.fc_ms(row["ground_ms"])
        self.stream.offsets = self.stream.offsets[-1:]             # from here on the newest one
        self.res.t0_ms = self.stream.fc_ms(self.t0_ground)
        return self.res

    def after(self, watch) -> tuple[list[dict], str | None]:
        """After a trip: the fallback mode, or just watching if the FC is not ours any more."""
        if self.res.fc_owned:
            return [], self.res.fc_mode
        rows, mode = self.loop.hold_fallback(4.0, self.t0_ground, watch)
        return rows, mode

    def land(self, watch, speedup: float) -> tuple[list[dict], str | None]:
        """LAND, repeated until confirmed, at SITL speed `speedup`; also the mode of a pilot who takes over then."""
        n = len(self.messages)
        rows, mode = self.loop.land(60.0 / speedup + 10.0, self.t0_ground, watch)
        fc = [(rx, d["time_boot_ms"]) for rx, k, d in self.messages[n:] if k == "LOCAL_POSITION_NED"]
        if speedup != 1.0 and fc:                                  # the rows carry ground time; the FC's ran faster
            rx, ms = (np.array(c, float) for c in zip(*fc))
            for r in rows:
                r["t"] = float(np.interp(self.t0_ground + r["t"] * 1e3, rx, ms) - self.res.t0_ms) / 1e3
        return rows, mode

    def watch_until_disarmed(self, watch) -> list[dict]:
        return self.loop.watch(60.0, self.t0_ground, watch)

    # ------------------------------------------------------------------ records
    def close(self) -> None:
        if self.stream is not None:
            self.stream.close()
        if self.emu is not None:
            self.link_stats = self.emu.close()

    def save_messages(self) -> str | None:
        """Every telemetry message as received, one JSON list [rx_ms, kind, fields] per line."""
        if not self.messages:
            return None
        import gzip
        with gzip.open(self.rd / "telemetry.jsonl.gz", "wt", encoding="utf-8", compresslevel=3) as f:
            for rx, k, d in self.messages:
                f.write(json.dumps([round(rx, 3), k, d], separators=(",", ":")) + "\n")
        return "telemetry.jsonl.gz"

    def host(self) -> dict | None:
        """Was this computer fast enough (run.host_late_max_ms)? Steps that started late, or a simulator that
        paused, are faults of the computer and not of what is being tested."""
        lim = self.sc["run"]["host_late_max_ms"]
        if self.loop is None or lim is None:
            return None
        gap = ((self.link_stats or {}).get("up") or {}).get("source_gap_max_ms")
        out = {"late_max_ms": self.loop.late_max_ms, "skipped_steps": self.loop.skipped, "fc_gap_max_ms": gap, "limit_ms": lim}
        why = [f"a step started {out['late_max_ms']:.0f} ms late"] * (out["late_max_ms"] > lim)
        why += [f"the simulator paused for {gap:.0f} ms"] * (gap is not None and gap > lim + self.loop.period)
        return {**out, "problem": f"computer too slow: {', '.join(why)} (limit {lim:g} ms)" if why else None}

    def records(self) -> dict:
        return {"clock": "ground", "host": self.host(), "rate_hz": self.sc["loop"]["rate_hz"], "t0_ground_ms": getattr(self, "t0_ground", None),
                "handover_check": self.h, "reference_margin": self.margin,
                "late_max_ms": self.loop.late_max_ms if self.loop else None,
                "skipped_steps": self.loop.skipped if self.loop else None,
                "telemetry": self.link.tel.stats() if self.link else None,
                "tx": {"level": self.link.guard.level, "sent": self.link.guard.sent} if self.link else None,
                "link_emulator": self.link_stats, "mocap_rejected": self.mstate.rejected if self.mstate else None}
