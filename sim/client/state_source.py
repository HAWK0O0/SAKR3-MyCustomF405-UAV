"""Position and velocity from motion capture instead of the FC's EKF (scenario state_source.type: mocap).

Decision B (README "Motion capture"): the law takes position and velocity from the mocap system and
attitude and body rates from the FC (ATTITUDE). Mocap is not fused into the FC: the FC's own EKF (optical
flow + rangefinder) keeps running underneath, and BRAKE / LAND fall back to it.

The same code runs in SITL and on the vehicle; only the stream differs:
  runner/mocap_sim.SitlMocapStream   SITL: the simulator's truth with the errors of a mocap system
  RealMocapStream                    the vehicle: TODO(mocap-real), the system is not known yet

Three things the FC's own state did not need:
  velocity   mocap gives positions; the velocity is their filtered difference (VelocityEstimator), the
             same code in SITL and on the vehicle (velocity: diff_lpf). A system that reports a velocity
             itself can be used instead (velocity: sdk)
  age        a sample is older than the FC's ATTITUDE (capture, processing, network). MocapState
             extrapolates the newest sample over its age with the estimated velocity and reports the age;
             the supervisor trips when it exceeds safety.mocap_timeout_s (markers lost, network down)
  heading    the FC's yaw (compass) and the mocap yaw differ by the bearing of the mocap +X axis plus the
             compass error. The offset delta0 = FC yaw - mocap yaw is measured in the hover before handover
             (measure_heading_offset). The law works in mocap axes (its yaw = FC yaw - delta0) and the
             command goes out in FC yaw (law yaw + delta0). If the offset later moves away from delta0 by
             more than safety.heading_drift_max_deg (compass disturbed, EKF yaw reset), the loop trips:
             the law's tilt directions would no longer match the mocap axes

Times are on the FC clock (time_boot_ms): a sample's t_ms is its capture time. In SITL that is exact; on
the vehicle the mocap clock has to be mapped to it (TODO(mocap-real) 3).
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Protocol


def wrap_pi(a: float) -> float:
    """Angle in [-pi, pi)."""
    return (a + math.pi) % (2 * math.pi) - math.pi


@dataclass
class MocapSample:
    t_ms: float                                      # capture time on the FC clock [ms]
    pos: tuple[float, float, float]                  # mocap frame with NED-aligned axes [m]
    yaw: float                                       # heading in the mocap frame [rad]
    vel: tuple[float, float, float] | None = None    # the system's own velocity, if it gives one [m/s]


class MocapStream(Protocol):
    fault: str | None                     # set when the stream itself failed; the loop trips on it

    def begin(self, t0_ms: int) -> None:  # the outer loop starts (SITL: dropouts apply from here on)
        ...

    def poll(self, t_ms: int) -> list[MocapSample]:   # samples usable at t_ms, oldest first; never blocks
        ...

    def close(self) -> None:
        ...


class RealMocapStream:
    """The real mocap system. Not written yet: the system is not known. What it has to do, and what to find out:

    TODO(mocap-real) 1  System, SDK / protocol: NatNet (OptiTrack), Vicon DataStream, VRPN, QTM RT, NOKOV
        (or libmotioncapture, which wraps several). Python binding and licence; wired LAN, unicast or
        multicast; a receiver thread that only queues samples, so poll() never blocks.
    TODO(mocap-real) 2  Frame rate -> state_source.mocap.rate_hz, safety.mocap_timeout_s, vel_cutoff_hz.
    TODO(mocap-real) 3  Latency and clock: map each frame's capture time onto the FC's time_boot_ms (the
        system's reported latency, or its timestamps with a minimum-offset filter like ArduPilot's
        JitterCorrection, AP_RTC/JitterCorrection.cpp). MocapSample.t_ms must be on the FC clock: the
        trip compares it with the FC time of the step.
    TODO(mocap-real) 4  Axes: up axis, handedness, origin. Convert to NED-aligned axes here, e.g. Z-up with
        Y left: (x, -y, -z), quaternion (w, x, -y, -z) (ArduPilot AP_DDS_External_Odom.cpp); Y-up
        (Motive default): (x, z, -y), confirm on the system. The bearing of +X from north goes to
        state_source.mocap.offset_expect_deg (expected FC yaw - mocap yaw).
    TODO(mocap-real) 5  Rigid body: pivot point vs the FC (lever arm: p - R r, v - R (w x r)), quaternion order,
        yaw extraction.
    TODO(mocap-real) 6  How a lost body is signalled (valid flag, NaN, zeros, a frozen pose, no packet): drop such
        frames here, never pass them on. Frame numbers to count lost frames.
    TODO(mocap-real) 7  Whether the system gives a velocity (state_source.mocap.velocity: sdk) and how it filters it.
    TODO(mocap-real) 8  Markers: count and placement on the SAKR3 frame.
    TODO(mocap-real) 9  Usable volume -> safety.fence_radius_m, alt_min_m / alt_max_m, task.alt_m. Below 2.5 m
        the EKF's in-flight yaw reset never fires (EK3_MAG_CAL 3), so the compass heading stays as it was.
    TODO(mocap-real) 10 Whether the IR strobes disturb the MTF-01P flow / ToF sensor (the FC's own fallback).
    TODO(mocap-real) 11 Where the client runs: a ground PC with a USB tether, or an onboard computer with mocap
        sent to it wirelessly. Neither fits the ELRS link (status document, section 三). If
        LOCAL_POSITION_NED must be dropped from the link, trigger the step on ATTITUDE instead.
    TODO(mocap-real) 12 The real handover runner (the pilot selects GUIDED). On a refused handover, leave the FC
        in its own hold and let the pilot land.
    TODO(mocap-real) 13 Threshold values: safety.mocap_timeout_s, heading_drift_max_deg, align_sd_max_deg,
        offset_tol_deg.
    TODO(mocap-real) 14 An EKF yaw reset (STATUSTEXT) mid-flight: trip (now, through the heading-drift check) or
        re-align delta0.
    """

    fault: str | None = None

    def __init__(self, cfg: dict):
        raise NotImplementedError("real motion capture: TODO(mocap-real), see RealMocapStream")

    def begin(self, t0_ms: int) -> None:
        raise NotImplementedError

    def poll(self, t_ms: int) -> list[MocapSample]:
        raise NotImplementedError

    def close(self) -> None:
        pass


class VelocityEstimator:
    """Velocity from positions: difference over the capture-time step, then a first-order low-pass.

    The step is the real one between consecutive samples, so a lost frame does not bias the estimate
    (the difference then spans two frames). The first difference is used as it is: no ramp from zero,
    since a zero velocity in flight would kick the law's damping term. After a gap longer than gap_s
    (the mocap timeout; the loop has usually tripped on it, unless the gap ended between two steps) the
    differencing restarts and the last velocity is kept. At 0.5 mm position noise,
    100 Hz and a 10 Hz cutoff the velocity noise is ~27 mm/s and the lag ~16 ms.
    """

    def __init__(self, cutoff_hz: float, gap_s: float = math.inf):
        self.wc = 2 * math.pi * cutoff_hz
        self.gap_s = gap_s
        self.t_ms: float | None = None
        self.pos: tuple | None = None
        self.vel: tuple | None = None

    def reset(self) -> None:
        self.t_ms = self.pos = self.vel = None

    def update(self, t_ms: float, pos) -> tuple | None:
        """The filtered velocity after this sample; None until two samples have been seen."""
        if self.t_ms is not None:
            dt = (t_ms - self.t_ms) / 1e3
            if dt <= 0:
                return self.vel
            if dt > self.gap_s:
                self.t_ms = self.pos = None       # restart the difference; keep the last velocity
            else:
                raw = tuple((a - b) / dt for a, b in zip(pos, self.pos))
                if self.vel is None:
                    self.vel = raw
                else:
                    k = 1.0 - math.exp(-self.wc * dt)
                    self.vel = tuple(v + k * (r - v) for v, r in zip(self.vel, raw))
        self.t_ms, self.pos = t_ms, tuple(pos)
        return self.vel


@dataclass
class Reading:
    """What the outer loop takes from mocap at one step."""
    pos: tuple | None            # newest sample extrapolated to the step time (mocap frame); None: no sample yet
    vel: tuple                   # estimated (or the system's) velocity
    yaw: float                   # newest sample's yaw, mocap frame (not extrapolated)
    age_s: float                 # step time - capture time of the newest sample (FC clock); inf without one
    n_new: int                   # samples taken in at this step
    sample_t_ms: float | None    # capture time of the newest sample
    raw_pos: tuple | None        # newest sample as received
    fault: str | None            # the stream or this class failed: the loop trips


FUTURE_TOL_S = 0.05      # a sample captured this far after the step's FC time: the clock mapping is wrong


class MocapState:
    """Turns a MocapStream into position / velocity / yaw for each control step. step() never raises and
    never returns a non-finite position or velocity: a failure is reported in Reading.fault instead,
    and the values stay at the last good ones (the step trips and sends nothing). A sample stamped more
    than FUTURE_TOL_S after the step is a fault too: every real sample after it would look older and be
    skipped, freezing the state with an age that never exceeds the timeout."""

    def __init__(self, stream: MocapStream, cfg: dict, timeout_s: float):
        self.stream = stream
        self.sdk_vel = cfg["velocity"] == "sdk"
        self.vel_est = VelocityEstimator(cfg["vel_cutoff_hz"], gap_s=timeout_s)
        self.extrapolate = bool(cfg["extrapolate"])
        self.timeout_s = timeout_s
        self.last: MocapSample | None = None
        self.vel = (0.0, 0.0, 0.0)
        self.fault: str | None = None
        self.taken = 0
        # a sample further than this from where the vehicle can be (another rigid body, swapped markers, a
        # ghost solution) is not used; if they keep coming the state goes stale and the mocap timeout trips
        self.max_jump_m = cfg.get("max_jump_m")
        self.rejected = 0

    def begin(self, t0_ms: int) -> None:
        try:
            self.stream.begin(t0_ms)
        except Exception as e:                      # noqa: BLE001 - reported as a trip, not raised
            self.fault = self.fault or f"begin: {e!r}"

    def _take(self, smp: MocapSample) -> bool:
        vals = (*smp.pos, smp.yaw) + (tuple(smp.vel) if self.sdk_vel and smp.vel is not None else ())
        if not all(math.isfinite(v) for v in vals):
            raise ValueError(f"non-finite sample at {smp.t_ms:.0f} ms")
        if self._jumped(smp):
            self.rejected += 1
            return False
        if self.sdk_vel:
            if smp.vel is None:
                raise ValueError("velocity: sdk, but the stream gives no velocity")
            v = tuple(smp.vel)
        else:
            v = self.vel_est.update(smp.t_ms, smp.pos)
        if v is not None:
            self.vel = v
        self.last = smp
        self.taken += 1
        return True

    def _jumped(self, smp: MocapSample) -> bool:
        """Distance from the last sample carried forward with its velocity, against max_jump_m plus what
        an acceleration of 1 g could add over the gap."""
        if self.max_jump_m is None or self.last is None:
            return False
        dt = (smp.t_ms - self.last.t_ms) / 1e3
        pred = [p + v * dt for p, v in zip(self.last.pos, self.vel)]
        return math.dist(pred, smp.pos) > self.max_jump_m + 0.5 * 9.81 * dt * dt

    def step(self, t_ms: float) -> Reading:
        n = 0
        if self.fault is None:
            try:
                for smp in self.stream.poll(t_ms):
                    if self.last is None or smp.t_ms > self.last.t_ms:
                        n += bool(self._take(smp))
            except Exception as e:                  # noqa: BLE001
                self.fault = f"{e!r}"
            sf = getattr(self.stream, "fault", None)
            if sf and self.fault is None:
                self.fault = str(sf)
        last = self.last
        if last is None:
            return Reading(None, self.vel, math.nan, math.inf, n, None, None, self.fault)
        age = (t_ms - last.t_ms) / 1e3
        if age < -FUTURE_TOL_S and self.fault is None:
            self.fault = f"sample stamped {-age:.3f} s after the FC time (clock mapping?)"
        h = min(max(age, 0.0), self.timeout_s) if self.extrapolate else 0.0
        pos = tuple(p + v * h for p, v in zip(last.pos, self.vel))
        return Reading(pos, self.vel, last.yaw, age, n, last.t_ms, tuple(last.pos), self.fault)


def circular_stats(angles: list[float]) -> tuple[float, float]:
    """Circular mean [rad] and circular standard deviation [deg] (sqrt(-2 ln R))."""
    if not angles:
        return math.nan, math.nan
    s, c = sum(math.sin(a) for a in angles), sum(math.cos(a) for a in angles)
    r = min(1.0, math.hypot(s, c) / len(angles))
    sd = math.degrees(math.sqrt(max(0.0, -2.0 * math.log(r)))) if r > 0 else math.inf
    return math.atan2(s, c), sd


def measure_heading_offset(m, state: MocapState, window_s: float, time_scale: float = 1.0,
                           max_rate: float = 0.2) -> dict:
    """delta0 = FC yaw - mocap yaw, over window_s of FC time of the hover before handover.

    Steps `state` at every LOCAL_POSITION_NED (so its velocity estimate stays current up to handover) and
    pairs each new mocap sample with the latest ATTITUDE while the vehicle is not turning (|yaw rate| <
    max_rate rad/s; the heading is held, so a 20 ms pairing error is ~0.1 deg). Returns delta [rad],
    sd_deg, n (pairs), reading (the last Reading: position at handover), yaw_fc (FC yaw at the end),
    ekf_ned (the FC's LOCAL_POSITION_NED of that last step: the same moment as reading, in its frame).
    """
    pairs, att, rd, first_ms, lpn = [], None, None, None, None
    end = time.monotonic() + window_s / time_scale + 10
    while time.monotonic() < end:
        msg = m.recv_match(type=["ATTITUDE", "LOCAL_POSITION_NED"], blocking=True, timeout=0.2)
        if msg is None:
            continue
        if msg.get_type() == "ATTITUDE":
            att = msg
            continue
        rd, lpn = state.step(msg.time_boot_ms), msg
        first_ms = msg.time_boot_ms if first_ms is None else first_ms
        if att is not None and rd.n_new and rd.pos is not None and abs(att.yawspeed) < max_rate:
            pairs.append(wrap_pi(att.yaw - rd.yaw))
        if (msg.time_boot_ms - first_ms) / 1e3 >= window_s:
            break
    delta, sd = circular_stats(pairs)
    return {"delta": delta, "sd_deg": sd, "n": len(pairs), "reading": rd,
            "yaw_fc": None if att is None else att.yaw,
            "ekf_ned": None if lpn is None else [float(lpn.x), float(lpn.y), float(lpn.z)]}
