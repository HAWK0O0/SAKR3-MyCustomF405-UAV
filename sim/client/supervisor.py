"""Client-side safety supervisor for the outer loop.

Three kinds of protection, all independent of the control law:
  fault : a command that is not a finite number in every field is a controller fault. It is never
          sent (not even in a "safe" substitute form: the law's state is unknown) and trips the loop
          in the same step
  clamp : every command is limited before it is sent: total tilt (angle between the thrust axis and
          the vertical, acos(cos roll * cos pitch), the same measure the trip uses) and thrust range
  trip  : the outer loop stops and hands the vehicle back to an FC mode (default BRAKE, which
          holds position without pilot input; then the test lands) when the state is not a finite
          number in every field, leaves the safe box, the measured tilt is excessive, state messages
          stop or the attitude goes stale (client/outer_loop.py), the controller faults, or the FC
          itself has left GUIDED (pilot or FC failsafe took over; then no mode is commanded). With
          motion capture as the state source (client/state_source.py) also when its newest sample is
          too old or the FC's heading drifts away from the mocap heading (mocap_check)

A non-finite state must be caught first: every comparison with NaN is False, so a NaN attitude
read as level (min(1.0, nan) is 1.0, tilt 0) and a NaN position as inside the fence.

The horizontal fence trips on the *predicted stopping point* of the fallback mode, not only on
the current position. ArduCopter 4.7 BRAKE (mode_brake.cpp -> AC_PosControl shape_vel_accel)
drives the velocity to zero with accel_target = -(jerk/accel_max) * v, i.e. time constant
BRAKE_MODE_DECEL_RATE / PSC_NE_JERK = 7.5 / 5 = 1.5 s, and changes the acceleration at most at
PSC_NE_JERK, starting from zero desired acceleration (NE_init_controller zeroes it).
brake_stop_point() integrates exactly that, plus a short delay for the switch and attitude lag.
Checked against two SITL BRAKE stops (T6, SAKR3 1.40 kg): 1.63 m/s -> predicted 6.72 / actual
6.54 m from centre, 3.01 m/s -> 6.84 / 6.72 m (both slightly conservative). Stopping distance is
~1.6 m at 1 m/s, ~3.4 m at 2 m/s, ~5.3 m at 3 m/s.

Indoors (fence_type: rect) the fence is a rectangle fixed in the state frame (the mocap frame of the
site), not a circle around the handover point: it stays where the net is wherever the vehicle took over.
Each side is moved inwards by body_radius_m + fence_margin_m, and both the position and the predicted
stopping point have to stay inside. With alt_stop_check the altitude limits apply to the predicted
stopping height as well: ArduCopter's BRAKE shapes the vertical velocity the same way (mode_brake.cpp:
D_set_pos_target_from_climb_rate_ms(0) with BRAKE_MODE_DECEL_RATE and PSC_D_JERK). These are models of a
working BRAKE, which needs a valid position estimate on the FC; they say nothing about a lost link.

The acceleration of the moment goes on until BRAKE acts, so it is carried through the delay (v + a * delay)
where the caller knows it (the ground loop: thrust_acceleration, from the measured attitude and the thrust the
FC reports). Left out, a vehicle that leans outwards or sinks with too little thrust goes further than
predicted. Against 34 stops logged in SITL, reached minus predicted: at most 1.05 m horizontally and 0.42 m in
height without it, 0.56 m and 0.13 m with it; on average the prediction is 0.25 m too far and 0.03 m too far.

The FC-side protections stay active underneath (GUID_TIMEOUT, ANGLE_MAX, failsafes).
"""
from __future__ import annotations

import math
import numbers
from dataclasses import dataclass

from .controller import Command, G, State


def thrust_acceleration(s: State, thrust_ratio: float) -> tuple[float, float, float]:
    """NED acceleration [m/s^2] from the thrust and gravity alone; thrust_ratio: thrust / hover thrust."""
    f, cr, cp = G * thrust_ratio, math.cos(s.roll), math.cos(s.pitch)
    sr, sp, cy, sy = math.sin(s.roll), math.sin(s.pitch), math.cos(s.yaw), math.sin(s.yaw)
    return -f * (cr * sp * cy + sr * sy), -f * (cr * sp * sy - sr * cy), G - f * cr * cp


def brake_stop_point(pos, vel, accel_max: float = 7.5, jerk_max: float = 5.0, delay_s: float = 0.1,
                     dt: float = 0.01, t_max: float = 10.0, acc=(0.0, 0.0)) -> tuple[float, float]:
    """Where BRAKE stops, horizontal NE [m]: jerk-limited first-order velocity shaping (see module doc).
    acc: the acceleration that goes on during delay_s."""
    pn, pe = (p + v * delay_s + 0.5 * a * delay_s ** 2 for p, v, a in zip(pos, vel, acc))
    vn, ve = (v + a * delay_s for v, a in zip(vel, acc))
    an, ae = 0.0, 0.0
    kpa = jerk_max / accel_max
    t = 0.0
    while t < t_max and math.hypot(vn, ve) > 0.02:
        tn, te = -kpa * vn, -kpa * ve
        h = math.hypot(tn, te)
        if h > accel_max:
            tn, te = tn * accel_max / h, te * accel_max / h
        dn, de = tn - an, te - ae
        d = math.hypot(dn, de)
        if d > jerk_max * dt:
            dn, de = dn * jerk_max * dt / d, de * jerk_max * dt / d
        an, ae = an + dn, ae + de
        vn, ve = vn + an * dt, ve + ae * dt
        pn, pe = pn + vn * dt, pe + ve * dt
        t += dt
    return pn, pe


def brake_stop_alt(alt: float, climb: float, accel_max: float = 7.5, jerk_max: float = 5.0,
                   delay_s: float = 0.1, acc: float = 0.0) -> float:
    """Where BRAKE stops vertically [m], climb rate and acceleration up-positive. Same shaping as the horizontal one."""
    return brake_stop_point((alt, 0.0), (climb, 0.0), accel_max, jerk_max, delay_s, acc=(acc, 0.0))[0]


FENCES = ("circle", "rect")


@dataclass
class SafetyLimits:
    max_tilt_deg: float = 25.0       # command clamp on the total tilt (not per axis)
    thrust_min: float = 0.05         # command clamp
    thrust_max: float = 0.95
    fence_radius_m: float = 15.0     # trip: horizontal distance of position or predicted stop point
    brake_accel: float = 7.5         # BRAKE_MODE_DECEL_RATE_MSS (ArduCopter config.h)
    brake_jerk: float = 5.0          # PSC_NE_JERK
    brake_delay_s: float = 0.1       # mode switch + attitude lag
    alt_min_m: float = 1.0           # trip: altitude above the state frame's zero (EKF origin / mocap)
    alt_max_m: float = 20.0
    max_att_deg: float = 45.0        # trip: measured tilt
    state_timeout_s: float = 0.3     # trip: a gap this long between state samples (FC time), or nothing
                                     # received for this long (wall time)
    mocap_timeout_s: float = 0.15    # trip (state_source mocap): newest mocap sample older than this
                                     # (FC time). TODO(mocap-real): 0.1-0.2 s once the frame rate is known
    heading_drift_max_deg: float = 10.0   # trip (mocap): FC yaw - mocap yaw moved this far from its value
                                          # at handover (ArduPilot's VISO pre-arm check also uses 10 deg)
    # --- indoor site (all off / neutral by default: the circular fence above as before)
    fence_type: str = "circle"       # circle: fence_radius_m around the handover point; rect: fence_rect_m
    fence_rect_m: tuple | None = None    # rect: [x_min, x_max, y_min, y_max] of the usable area, state frame
    body_radius_m: float = 0.0       # rect: centre of the vehicle to its outermost point, props included
    fence_margin_m: float = 0.0      # rect: further distance kept to every side (tracking error, model error)
    alt_stop_check: bool = False     # altitude limits also on the predicted stopping height
    track_err_max_m: float | None = None     # trip: distance to the reference; None = not checked
    att_timeout_s: float | None = None       # trip: attitude older than this; None = state_timeout_s
    echo_timeout_s: float | None = None      # trip (ground loop): the FC's active target has matched none of our
                                             # commands for this long: they do not arrive. None = not checked

    def __post_init__(self):
        if self.fence_type not in FENCES:
            raise ValueError(f"safety.fence_type {self.fence_type!r} not in {FENCES}")
        if self.fence_type == "rect":
            r = self.fence_rect_m
            if r is None or len(r) != 4:
                raise ValueError("safety.fence_rect_m: [x_min, x_max, y_min, y_max] needed with fence_type rect")
            self.fence_rect_m = tuple(float(v) for v in r)
            x0, x1, y0, y1 = self.inner_rect()
            if not (x0 < x1 and y0 < y1):
                raise ValueError("safety.fence_rect_m: nothing left inside body_radius_m + fence_margin_m")

    def inner_rect(self) -> tuple[float, float, float, float]:
        """The rectangle the vehicle's centre may use."""
        m = self.body_radius_m + self.fence_margin_m
        x0, x1, y0, y1 = self.fence_rect_m
        return x0 + m, x1 - m, y0 + m, y1 - m


class Supervisor:
    def __init__(self, limits: SafetyLimits, centre_ne: tuple[float, float]):
        self.lim = limits
        self.centre = centre_ne

    @staticmethod
    def command_fault(cmd: Command) -> str | None:
        """Reason if the command must not be sent at all (a non-finite field), else None."""
        bad = [f"{k}={v}" for k, v in (("roll", cmd.roll), ("pitch", cmd.pitch), ("yaw", cmd.yaw),
                                       ("thrust", cmd.thrust))
               if not isinstance(v, numbers.Real) or not math.isfinite(v)]   # Real: numpy scalars too
        return f"controller fault: non-finite command ({', '.join(bad)})" if bad else None

    def clamp(self, cmd: Command) -> tuple[Command, bool]:
        """Limit total tilt and thrust; returns (command, changed). Call command_fault() first."""
        fault = self.command_fault(cmd)
        if fault:
            raise ValueError(fault)
        lim = self.lim
        roll, pitch = cmd.roll, cmd.pitch
        # thrust axis in the yaw-aligned frame: forward sin(p)cos(r), right -sin(r), up cos(p)cos(r).
        # Over the limit, the axis is brought back onto the cone of max_tilt_deg in the same direction.
        fwd, right = math.sin(pitch) * math.cos(roll), -math.sin(roll)
        up = math.cos(pitch) * math.cos(roll)
        t_max = math.radians(lim.max_tilt_deg)
        if math.acos(max(-1.0, min(1.0, up))) > t_max:
            h = math.hypot(fwd, right)
            k = math.sin(t_max) / h if h > 1e-9 else 0.0      # inverted exactly: no direction, level
            roll = math.asin(max(-1.0, min(1.0, -right * k)))
            pitch = math.atan2(fwd * k, math.cos(t_max))
        thrust = min(max(cmd.thrust, lim.thrust_min), lim.thrust_max)
        out = Command(roll, pitch, cmd.yaw, thrust)
        return out, (roll, pitch, thrust) != (cmd.roll, cmd.pitch, cmd.thrust)

    @staticmethod
    def state_fault(s: State) -> str | None:
        """Reason if any field of the state is not a finite number, else None."""
        fields = (("x", s.pos[0]), ("y", s.pos[1]), ("z", s.pos[2]), ("vx", s.vel[0]), ("vy", s.vel[1]),
                  ("vz", s.vel[2]), ("roll", s.roll), ("pitch", s.pitch), ("yaw", s.yaw), ("p", s.rate[0]),
                  ("q", s.rate[1]), ("r", s.rate[2]))
        bad = [f"{k}={v}" for k, v in fields if not isinstance(v, numbers.Real) or not math.isfinite(v)]
        return f"state fault: non-finite state ({', '.join(bad)})" if bad else None

    def mocap_check(self, rd, drift: float | None) -> str | None:
        """Reason to trip on the mocap reading (client/state_source.Reading), else None. drift: FC yaw -
        mocap yaw minus its handover value [rad], for a step with a new sample (None otherwise)."""
        lim = self.lim
        if rd.fault:
            return f"mocap fault: {rd.fault}"
        if rd.pos is None:
            return "mocap lost: no sample"
        if rd.age_s > lim.mocap_timeout_s:
            return f"mocap lost: newest sample {rd.age_s:.3f} s old (limit {lim.mocap_timeout_s:g} s)"
        if drift is not None and abs(math.degrees(drift)) > lim.heading_drift_max_deg:
            return (f"heading drift {abs(math.degrees(drift)):.1f} deg > {lim.heading_drift_max_deg:g} "
                    f"(FC yaw vs mocap yaw)")
        return None

    def stop_point(self, pos, vel, acc=None) -> tuple[float, float, float]:
        """Where a BRAKE commanded now would stop: x, y (state frame) and altitude. acc: NED, None = not known."""
        b, a = (self.lim.brake_accel, self.lim.brake_jerk, self.lim.brake_delay_s), acc or (0.0, 0.0, 0.0)
        sx, sy = brake_stop_point(pos[:2], vel[:2], *b, acc=a[:2])
        return sx, sy, brake_stop_alt(-pos[2], -vel[2], *b, acc=-a[2])

    def fence_distance(self, x: float, y: float) -> float:
        """Distance of a point to the nearest side of the fence the vehicle's centre may use, > 0 inside."""
        lim = self.lim
        if lim.fence_type == "circle":
            return lim.fence_radius_m - math.hypot(x - self.centre[0], y - self.centre[1])
        x0, x1, y0, y1 = lim.inner_rect()
        return min(x - x0, x1 - x, y - y0, y1 - y)

    def reference_margin(self, setpoint_fn, duration_s: float, dt: float = 0.02) -> dict:
        """Smallest distances to the limits along the reference itself, flown without error: of its points
        and of the point where BRAKE would stop from there. Negative = the task does not fit. The vehicle's
        tracking error, the real stopping distance and a lost link come on top."""
        lim, n = self.lim, int(round(duration_s / dt))
        out = {"fence_m": math.inf, "fence_stop_m": math.inf, "alt_m": math.inf, "alt_stop_m": math.inf,
               "t_worst_s": 0.0}
        for i in range(n + 1):
            sp = setpoint_fn(i * dt)
            sx, sy, sa = self.stop_point(sp.pos, sp.vel, sp.acc)
            alt = -sp.pos[2]
            d = self.fence_distance(sx, sy)
            if d < out["fence_stop_m"]:
                out["fence_stop_m"], out["t_worst_s"] = d, i * dt
            out["fence_m"] = min(out["fence_m"], self.fence_distance(sp.pos[0], sp.pos[1]))
            out["alt_m"] = min(out["alt_m"], alt - lim.alt_min_m, lim.alt_max_m - alt)
            out["alt_stop_m"] = min(out["alt_stop_m"], sa - lim.alt_min_m, lim.alt_max_m - sa)
        return out

    def check(self, s: State, sp=None, acc=None) -> str | None:
        """Reason to trip on this state, else None. sp: the reference, for track_err_max_m; acc: the vehicle's
        acceleration NED, for the predicted stop (None: taken as zero)."""
        lim = self.lim
        fault = self.state_fault(s)
        if fault:
            return fault
        sn, se, a_stop = self.stop_point(s.pos, s.vel, acc)
        if lim.fence_type == "circle":
            r = math.hypot(s.pos[0] - self.centre[0], s.pos[1] - self.centre[1])
            r_stop = math.hypot(sn - self.centre[0], se - self.centre[1])
            if max(r, r_stop) > lim.fence_radius_m:
                return (f"fence: at {r:.2f} m, predicted stop {r_stop:.2f} m from centre "
                        f"> {lim.fence_radius_m} m")
        elif min(self.fence_distance(s.pos[0], s.pos[1]), self.fence_distance(sn, se)) < 0:
            x0, x1, y0, y1 = lim.inner_rect()
            return (f"fence: at ({s.pos[0]:.2f}, {s.pos[1]:.2f}) m, predicted stop ({sn:.2f}, {se:.2f}) m "
                    f"outside x [{x0:.2f}, {x1:.2f}], y [{y0:.2f}, {y1:.2f}]")
        if not lim.alt_min_m <= s.alt <= lim.alt_max_m:
            return f"altitude {s.alt:.2f} m outside [{lim.alt_min_m}, {lim.alt_max_m}]"
        if lim.alt_stop_check and not lim.alt_min_m <= a_stop <= lim.alt_max_m:
            return f"altitude {s.alt:.2f} m, predicted stop {a_stop:.2f} m outside [{lim.alt_min_m}, {lim.alt_max_m}]"
        if lim.track_err_max_m is not None and sp is not None:
            err = math.dist(s.pos, sp.pos)
            if err > lim.track_err_max_m:
                return f"tracking error {err:.2f} m > {lim.track_err_max_m:g} m"
        tilt = math.degrees(math.acos(max(-1.0, min(1.0, math.cos(s.roll) * math.cos(s.pitch)))))
        if tilt > lim.max_att_deg:
            return f"tilt {tilt:.1f} deg > {lim.max_att_deg}"
        return None
