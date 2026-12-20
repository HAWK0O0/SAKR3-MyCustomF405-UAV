"""SITL motion capture: the simulator's true pose with the errors of a mocap system (state_source: mocap).

Truth arrives live as MAVLink SIM_STATE, requested at the outer loop's state rate so that it shares one
rate bucket with ATTITUDE and LOCAL_POSITION_NED: ArduPilot sends a bucket in ascending message id
(ATTITUDE 3, SIM_STATE 34, LOCAL_POSITION 56; GCS_Common.cpp first_set), so each SIM_STATE comes between
the ATTITUDE and the LOCAL_POSITION_NED of the same pass. SIM_STATE has no timestamp; it is stamped with
that ATTITUDE's time_boot_ms (AP_HAL::millis(): SITL's clock stands still within a loop). A truth point
is used only once the LOCAL_POSITION_NED after it confirms the pass (stamped at most PAIR_MS later; a
bucket split over two loops is 2.5 ms); that happens before the loop's step on that LOCAL_POSITION_NED,
since pymavlink runs the hooks first. stats()["stamp_mismatch"] counts the passes without such a pair
(their truth points are dropped; metric mocap_stamp_mismatch), stats()["pair_gap_max_ms"] the largest
gap seen.

SIM_STATE's position is coarse: lat_int / lon_int in 1e-7 deg (1.11 cm north, 0.91 cm east at CMAC) and
the altitude in whole cm (Copter-4.7.3 SIM_Aircraft.cpp update_position truncates all three), so a raw
difference would show 0.5 m/s velocity spikes. lat_int / lon_int also pass through a double on the way
(SITL.cpp sim_state_send: int(lat * 1e-7 * 1e7)), which brings ~31 % of the integers back one step toward
zero (CMAC home's own longitude among them); unsent_latlon() undoes that as far as it can be undone.
Its velocity (vn, ve, vd) is a float, not quantized. What SIM_STATE carries is SITL's smoothed state
(multicopters switch smoothing on at ground contact, SIM_Aircraft.cpp fill_fdm), while the .BIN's SIM2
logs the raw physics state; in the check flights the two line up at 0 ms lag. The position is therefore
rebuilt by integrating the velocity and pulling it slowly (TRUTH_TAU_S) towards the coarse position:
~2-3 mm from SIM2 while moving; in a still hover it settles on a constant offset of up to one step
(5-6 mm RMS in the check flights), since nothing finer is sent. The check is the metric
mocap_truth_err_h_rms_m: the noise-free sample against the .BIN log's SIM2.

The mocap frame is SITL home NED rotated about the vertical by frame_yaw_deg (the bearing of the mocap +X
axis from true north): n' = cos(phi) n + sin(phi) e, e' = -sin(phi) n + cos(phi) e, yaw' = yaw - phi.
SITL home sits at home_xyz_m in that frame (0 by default: the origin is SITL home); indoors this places the
takeoff point in the site. The analysis rebuilds the same frame from SIM2 (analysis/truth.truth_frame_mocap,
which subtracts frame()["origin_ned"]).

Samples are made on a grid of capture times k / rate_hz (FC clock, k counted from boot), interpolated
between the two truth points around them (cubic Hermite with position and velocity), then:
  noise      white, per axis (noise_pos_m) and on the yaw (noise_yaw_deg); velocity: sdk adds noise_vel_ms
             to the true velocity
  delay      usable from capture + delay_s on
  dropouts   only once the outer loop has started (begin): single frames lost independently (drop_prob),
             occlusion bursts (Poisson, burst_rate_hz, exponential lengths burst_mean_s) and the scheduled
             outages, all in outer-loop time
  yaw error  yaw_err_deg added to the mocap yaw from loop time yaw_err_t_s on (SIM_VICON_YAWERR-like):
             the heading-drift trip's test
The bursts are drawn up front from the seed, so they depend only on the scenario; the per-frame draws
come in frame order from their own generators (MOCAP_SEED_TAG: independent of the gusts and of SITL).
"""
from __future__ import annotations

import math
from collections import deque

import numpy as np

from client import mav
from client.clock import OffsetFilter, ground_ms
from client.outer_loop import STATE_HZ, request_streams
from client.state_source import MocapSample, wrap_pi

MOCAP_SEED_TAG = 0x40CA
MIN_STEP_MS = 1.0               # client/mocap_io.DEFAULTS min_step_ms
TRUTH_TAU_S = 10.0                       # pull of the rebuilt position towards SIM_STATE's coarse one
LATLON_TO_M = 0.011131884502145034       # ArduPilot LOCATION_SCALING_FACTOR: m per 1e-7 deg latitude
PAIR_MS = 1.0                            # SIM_STATE stamp to LOCAL_POSITION_NED, at most (same loop)
LOG_COLUMNS = ("k", "t_cap_ms", "t_rel_ms", "x", "y", "z", "yaw", "tx", "ty", "tz", "tyaw", "dropped")
# x..yaw as measured; tx..tyaw without noise (tyaw includes yaw_err_deg, the deliberate error)


def unsent_latlon(v: int) -> float:
    """The integer SITL held, given the one SIM_STATE carries (int(x * 1e-7 * 1e7)): the mean of the
    integers that are sent as v (one, or two neighbours)."""
    c = [x for x in (v - 1, v, v + 1) if int(x * 1.0e-7 * 1.0e7) == v]
    return sum(c) / len(c) if c else float(v)


def home_ints(home: str) -> tuple[int, int, int]:
    """SITL home as SITL holds it: lat, lng [1e-7 deg], alt [cm], truncated like SITL_State::parse_home."""
    lat, lon, alt = (float(x) for x in home.split(",")[:3])
    return int(lat * 1e7), int(lon * 1e7), int(alt * 1e2)


def outage_intervals(cfg: dict, seed: int, duration_s: float) -> list[tuple[float, float]]:
    """Occlusion bursts (seeded) plus the scheduled outages: [(start, end)] in outer-loop time [s]."""
    rng = np.random.default_rng(np.random.SeedSequence([int(seed), MOCAP_SEED_TAG]).spawn(3)[0])
    out = []
    if cfg["burst_rate_hz"] > 0:
        t = 0.0
        while True:
            t += rng.exponential(1.0 / cfg["burst_rate_hz"])
            if t >= duration_s:
                break
            out.append((t, t + rng.exponential(cfg["burst_mean_s"])))
    out += [(float(a), float(a) + float(d)) for a, d in cfg["outages"]]
    return sorted(out)


class SitlMocapStream:
    """client.state_source.MocapStream for SITL. start() after connecting, close() before closing the link."""

    def __init__(self, m, home: str, cfg: dict, seed: int, duration_s: float):
        self.m, self.cfg = m, cfg
        self.lat_h, self.lon_h, self.alt_h = home_ints(home)
        self.period_ms = 1e3 / cfg["rate_hz"]
        self.delay_ms = cfg["delay_s"] * 1e3
        phi = math.radians(cfg["frame_yaw_deg"])
        self.phi, self.c, self.s = phi, math.cos(phi), math.sin(phi)
        self.x0, self.y0, self.h0 = cfg["home_xyz_m"]      # SITL home in the mocap frame: x, y, height
        self.sdk_vel = cfg["velocity"] == "sdk"
        self.outages = outage_intervals(cfg, seed, duration_s)
        _, ss_frame, ss_noise = np.random.SeedSequence([int(seed), MOCAP_SEED_TAG]).spawn(3)
        self.rng_frame, self.rng_noise = np.random.default_rng(ss_frame), np.random.default_rng(ss_noise)
        self._noise, self._ni = np.empty(0), 0
        self.truth: deque = deque(maxlen=8)               # (t_ms, pos, vel, yaw), rebuilt, SITL home NED
        self.pending: deque = deque(maxlen=int(5 * cfg["rate_hz"]) + 1)   # (release_ms, MocapSample)
        self.log: list[tuple] = []
        self.k_next: int | None = None
        self.t0_ms: int | None = None
        self.att_ms: int | None = None
        self.cand: tuple | None = None                    # truth point waiting for its LOCAL_POSITION_NED
        self.seen_sim = False
        self.pair_gap_max = 0.0
        self.fault: str | None = None
        self.n = {"truth": 0, "samples": 0, "dropped": 0, "lpn": 0, "stamp_mismatch": 0}
        self._hooked = False

    # ------------------------------------------------------------------ link
    def start(self) -> None:
        request_streams(self.m)                   # ATTITUDE / LOCAL_POSITION_NED at STATE_HZ (idempotent)
        mav.set_message_rate(self.m, mav.M.MAVLINK_MSG_ID_SIM_STATE, STATE_HZ)   # same bucket
        self.m.message_hooks.append(self._on_msg)
        self._hooked = True

    def close(self) -> None:
        if self._hooked and self._on_msg in self.m.message_hooks:
            self.m.message_hooks.remove(self._on_msg)
        self._hooked = False

    def _on_msg(self, _m, msg) -> None:
        """pymavlink message hook: sees every parsed message, whatever recv_match filters for. Must not
        raise (an exception would escape recv_match in the outer loop): a failure is kept in self.fault."""
        try:
            typ = msg.get_type()
            if typ == "ATTITUDE":
                self.att_ms = msg.time_boot_ms
            elif typ == "SIM_STATE":
                self._truth(msg)
            elif typ == "LOCAL_POSITION_NED":
                self.n["lpn"] += 1
                cand, self.cand = self.cand, None
                d = msg.time_boot_ms - cand[0] if cand is not None else None
                if d is not None and 0 <= d <= PAIR_MS:
                    self.pair_gap_max = max(self.pair_gap_max, d)
                    self._commit(cand)
                elif self.seen_sim:                  # no SIM_STATE in this pass, or one from another loop
                    self.n["stamp_mismatch"] += 1
                    if d is not None:
                        self.pair_gap_max = max(self.pair_gap_max, abs(d))
        except Exception as e:                    # noqa: BLE001
            if self.fault is None:
                self.fault = f"SITL mocap: {type(e).__name__}: {e}"

    # ------------------------------------------------------------------ truth
    def _truth(self, msg) -> None:
        """A SIM_STATE: a candidate truth point, used by _commit() once its LOCAL_POSITION_NED confirms it."""
        self.cand = None
        if self.att_ms is None:
            return
        self.seen_sim = True
        lat, lon = getattr(msg, "lat_int", None), getattr(msg, "lon_int", None)
        if not lat or not lon:      # MAVLink 1 frame: pymavlink (on the v2 dialect) gives 0, not a missing
            raise ValueError("SIM_STATE without lat_int / lon_int (MAVLink 1 frame?)")   # field
        lat, lon = unsent_latlon(int(lat)), unsent_latlon(int(lon))
        mid = math.radians((lat + self.lat_h) / 2 * 1e-7)
        alt_cm = round(msg.alt * 100)              # truncated toward zero: the true altitude is further out
        q = ((lat - self.lat_h) * LATLON_TO_M,
             (lon - self.lon_h) * LATLON_TO_M * max(math.cos(mid), 0.01),
             (self.alt_h - alt_cm) / 100 - 0.005 * float(np.sign(alt_cm)))
        self.cand = (float(self.att_ms), q, (float(msg.vn), float(msg.ve), float(msg.vd)), float(msg.yaw))

    def _commit(self, cand) -> None:
        t, q, v, yaw = cand
        if self.truth and t <= self.truth[-1][0]:
            return
        if not self.truth:
            p = q
        else:
            t0, p0, v0, _ = self.truth[-1]
            dt = (t - t0) / 1e3
            k = min(1.0, dt / TRUTH_TAU_S)
            p = tuple(a + 0.5 * (b + c) * dt for a, b, c in zip(p0, v, v0))
            p = tuple(a + k * (b - a) for a, b in zip(p, q))
        self.truth.append((t, p, v, yaw))
        self.n["truth"] += 1
        self._emit()

    # ------------------------------------------------------------------ samples
    def _normals(self, n: int) -> np.ndarray:
        if self._ni + n > len(self._noise):
            self._noise, self._ni = self.rng_noise.standard_normal(4096), 0
        out = self._noise[self._ni:self._ni + n]
        self._ni += n
        return out

    def _dropped(self, t_cap: float) -> bool:
        if self.t0_ms is None or t_cap < self.t0_ms:
            return False
        lt = (t_cap - self.t0_ms) / 1e3
        iid = self.cfg["drop_prob"] > 0 and self.rng_frame.random() < self.cfg["drop_prob"]
        return iid or any(a <= lt < b for a, b in self.outages)

    def _wrong_body(self, t_cap: float) -> tuple[float, float, float]:
        if self.t0_ms is not None:
            lt = (t_cap - self.t0_ms) / 1e3
            for t, dur, dx, dy, dz in self.cfg["jumps"]:
                if t <= lt < t + dur:
                    return dx, dy, dz
        return 0.0, 0.0, 0.0

    def _emit(self) -> None:
        if len(self.truth) < 2:
            return
        (t0, p0, v0, y0), (t1, p1, v1, y1) = self.truth[-2], self.truth[-1]
        if self.k_next is None:
            self.k_next = math.ceil(t0 / self.period_ms)
        h = (t1 - t0) / 1e3
        cfg = self.cfg
        while self.k_next * self.period_ms <= t1:
            k = self.k_next
            self.k_next += 1
            tc = k * self.period_ms
            if tc < t0:
                continue
            s = (tc - t0) / 1e3 / h
            h00, h10, h01, h11 = (2 * s**3 - 3 * s**2 + 1, s**3 - 2 * s**2 + s, -2 * s**3 + 3 * s**2, s**3 - s**2)
            n, e, d = (h00 * a + h10 * h * va + h01 * b + h11 * h * vb for a, va, b, vb in zip(p0, v0, p1, v1))
            vn, ve, vd = ((1 - s) * a + s * b for a, b in zip(v0, v1))
            yaw = y0 + wrap_pi(y1 - y0) * s
            # into the mocap frame
            tx, ty, tz = self.x0 + self.c * n + self.s * e, self.y0 - self.s * n + self.c * e, d - self.h0
            tyaw = wrap_pi(yaw - self.phi)
            if self.t0_ms is not None and tc >= self.t0_ms + cfg["yaw_err_t_s"] * 1e3:
                tyaw = wrap_pi(tyaw + math.radians(cfg["yaw_err_deg"]))
            z = self._normals(4)
            x, y, zz = tx + cfg["noise_pos_m"] * z[0], ty + cfg["noise_pos_m"] * z[1], tz + cfg["noise_pos_m"] * z[2]
            bx, by, bz = self._wrong_body(tc)              # another rigid body is reported (test)
            x, y, zz = x + bx, y + by, zz + bz
            myaw = wrap_pi(tyaw + math.radians(cfg["noise_yaw_deg"]) * z[3])
            vel = None
            if self.sdk_vel:
                zv = self._normals(3)
                vel = (self.c * vn + self.s * ve + cfg["noise_vel_ms"] * zv[0],
                       -self.s * vn + self.c * ve + cfg["noise_vel_ms"] * zv[1], vd + cfg["noise_vel_ms"] * zv[2])
            dropped = self._dropped(tc)
            rel = tc + self.delay_ms
            self.n["samples"] += 1
            if dropped:
                self.n["dropped"] += 1
            else:
                self.pending.append((rel, MocapSample(tc, (x, y, zz), myaw, vel)))
            self.log.append((k, tc, rel, x, y, zz, myaw, tx, ty, tz, tyaw, dropped))

    # ------------------------------------------------------------------ MocapStream
    def begin(self, t0_ms: int) -> None:
        self.t0_ms = t0_ms

    def poll(self, t_ms: int) -> list[MocapSample]:
        out = []
        while self.pending and self.pending[0][0] <= t_ms:
            out.append(self.pending.popleft()[1])
        return out

    # ------------------------------------------------------------------ records
    def frame(self) -> dict:
        # origin_ned: the mocap frame's origin relative to SITL home, NED (truth_frame_mocap subtracts it)
        o = (-(self.c * self.x0 - self.s * self.y0), -(self.s * self.x0 + self.c * self.y0), self.h0)
        return {"ref": "sitl_home", "origin_ned": [v + 0.0 for v in o], "yaw_deg": float(self.cfg["frame_yaw_deg"]),
                "home_int": [self.lat_h, self.lon_h, self.alt_h], "home_xyz_m": [self.x0, self.y0, self.h0]}

    def stats(self) -> dict:
        return {**self.n, "pair_gap_max_ms": self.pair_gap_max, "fault": self.fault,
                "outages": [list(o) for o in self.outages]}

    def table(self) -> dict[str, list]:
        """Every sample made (also the lost ones), for mocap.csv.gz: measured and noise-free (t*) values."""
        cols = list(zip(*self.log)) if self.log else [[] for _ in LOG_COLUMNS]
        return dict(zip(LOG_COLUMNS, (list(c) for c in cols)))


class GroundSitlMocapStream(SitlMocapStream):
    """The SITL mocap for the ground loop (loop.clock: ground): the same samples, on the ground clock.

    The truth comes over a link of its own (SITL SERIAL2, tcp 5763 + 10 I), as the mocap's cable is
    separate from the telemetry: delays and losses of the emulated telemetry link do not touch it. Truth
    arrives every 1000 / TRUTH_HZ ms, so a sample exists at most that much after its capture time; delay_s
    has to be at least this long to be emulated as set.

    A sample is received at  capture + delay_s + jitter (exponential, mean jitter_s), never before an
    earlier one, and is stamped like the real receiver does it: receive time minus the latency the system
    reports. What it reports (reported_latency_s) and what the way takes (delay_s, jitter_s) are two things:
      a number   the system's claim, right or wrong
      null       it reports nothing: the receiver subtracts its own assumption, assumed_latency_s
      exact      the claim is the true delay_s, an idealisation only a simulation can have
    The jitter is never part of the claim: it makes the sample look younger than it is.

    Start it at loop speed 1, shortly before handover: the ground clock is real time."""

    TRUTH_HZ = 200.0

    def __init__(self, port: int, home: str, cfg: dict, seed: int, duration_s: float):
        m = mav.mavutil.mavlink_connection(f"tcp:127.0.0.1:{port}", source_system=249)
        if m.wait_heartbeat(timeout=10) is None:
            raise TimeoutError("no heartbeat on SERIAL2 (truth link)")
        super().__init__(m, home, cfg, seed, duration_s)
        self.map = OffsetFilter(window_ms=3_000.0)           # FC time -> ground time on this direct link
        self.rng_jit = np.random.default_rng(np.random.SeedSequence([int(seed), MOCAP_SEED_TAG, 1]))
        self.jitter_ms = cfg["jitter_s"] * 1e3
        rep = cfg["reported_latency_s"]
        self.reported_ms = self.delay_ms if rep == "exact" else 1e3 * (cfg["assumed_latency_s"] if rep is None else rep)
        self._last_rx = -math.inf
        self.offsets: list[tuple[float, float]] = []          # (ground time, offset), once per control step
        self._queue: deque = deque()                          # (rx ground ms, MocapSample on the ground clock)

    def start(self) -> None:
        for mid in (mav.M.MAVLINK_MSG_ID_LOCAL_POSITION_NED, mav.M.MAVLINK_MSG_ID_ATTITUDE,
                    mav.M.MAVLINK_MSG_ID_SIM_STATE):
            mav.set_message_rate(self.m, mid, self.TRUTH_HZ)
        self._drain()

    def _drain(self) -> None:
        try:
            while (msg := self.m.recv_msg()) is not None:
                if msg.get_type() == "LOCAL_POSITION_NED":
                    self.map.update(msg.time_boot_ms, ground_ms())
                self._on_msg(self.m, msg)
        except Exception as e:                                # noqa: BLE001 - reported as a trip
            self.fault = self.fault or f"truth link: {type(e).__name__}: {e}"

    def fc_ms(self, g_ms: float) -> float:
        """FC time of a ground time, through the direct link: the reference the analysis uses. With the offset of
        that moment: the simulator's clock slips against real time by some ms when the computer is busy."""
        if not self.offsets:
            return g_ms - self.map.offset
        return g_ms - float(np.interp(g_ms, *zip(*self.offsets)))

    def begin(self, t0_ms: float) -> None:
        self.t0_ms = self.fc_ms(t0_ms)

    def poll(self, t_ms: float) -> list[MocapSample]:
        self._drain()
        if self.map.offset is None:
            return []
        self.offsets.append((t_ms, self.map.offset))
        while self.pending:
            rel_fc, smp = self.pending.popleft()
            rx = rel_fc + self.map.offset
            if self.jitter_ms > 0:
                rx += self.rng_jit.exponential(self.jitter_ms)
            rx = max(rx, self._last_rx)
            if rx - self._last_rx < MIN_STEP_MS:              # held up together: the newest one counts, as in MocapInput
                if not self._queue:
                    continue
                self._queue.pop()
            self._last_rx = rx
            self._queue.append((rx, MocapSample(rx - self.reported_ms, smp.pos, smp.yaw, smp.vel)))
        out = []
        while self._queue and self._queue[0][0] <= t_ms:
            out.append(self._queue.popleft()[1])
        return out

    def close(self) -> None:
        self.m.close()
