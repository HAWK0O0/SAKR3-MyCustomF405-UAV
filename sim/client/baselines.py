"""Hand-written outer-loop laws to compare with the PD test controller, and a table of settings with names.

PDPositionController (client/controller.py) covers gains, integrators and feedforward. The four classes here
are structures it cannot express. LAWS names the settings used in comparisons, so that a batch can sweep over
them; a scenario flies one with

    controller: {law: "client.baselines:Baseline", args: {name: cascade_pi}}

and the manifest keeps the name and the hash of this file. The classes can be named directly as well
(controller.law: client.baselines:CascadePI, controller.args: its constructor arguments). Nothing here is
tuned for a vehicle: several entries are poor on purpose, so that the comparison has something to tell apart.
"""
from __future__ import annotations

import math

from .controller import Command, G, PDPositionController, Setpoint, State


LIMITS = {"tilt_deg": math.degrees(0.35), "thrust": [0.1, 0.9]}        # of tilt_command, for the evaluation only


def tilt_command(a_n: float, a_e: float, a_up: float, yaw: float, hover: float, max_tilt: float = 0.35) -> Command:
    """Demanded acceleration (north, east, up) -> attitude and thrust, height before horizontal force."""
    f_up = max(G + a_up, 0.3 * G)
    h, h_max = math.hypot(a_n, a_e), f_up * math.tan(max_tilt)
    k = h_max / h if h > h_max else 1.0
    c, s = math.cos(yaw), math.sin(yaw)
    fwd, right = k * (c * a_n + s * a_e), k * (c * a_e - s * a_n)
    f = math.sqrt(fwd * fwd + right * right + f_up * f_up)
    return Command(math.asin(right / f), math.atan2(-fwd, f_up), yaw, min(max(hover * f / G, 0.1), 0.9))


class CascadePI:
    """Position P -> velocity demand (limited) -> velocity PI -> acceleration, per axis, with feedforward."""

    limits = LIMITS

    def __init__(self, hover_thrust: float, kp: float = 1.0, kv: float = 2.2, ki: float = 0.8, kp_z: float = 1.5,
                 kv_z: float = 3.5, ki_z: float = 1.5, v_max: float = 1.0, i_max: float = 2.0):
        self.hover, self.kp, self.kv, self.ki = hover_thrust, (kp, kp, kp_z), (kv, kv, kv_z), (ki, ki, ki_z)
        self.v_max, self.i_max = v_max, i_max          # [m/s], [m/s^2]
        self.reset()

    def reset(self):
        self.i = [0.0, 0.0, 0.0]

    def step(self, s: State, sp: Setpoint, dt: float) -> Command:
        a = []
        for j in range(3):
            v = min(max(self.kp[j] * (sp.pos[j] - s.pos[j]), -self.v_max), self.v_max) + sp.vel[j]
            e = v - s.vel[j]
            self.i[j] = min(max(self.i[j] + self.ki[j] * e * dt, -self.i_max), self.i_max)
            a.append(self.kv[j] * e + self.i[j] + sp.acc[j])
        return tilt_command(a[0], a[1], -a[2], sp.yaw, self.hover)


class FilteredPD:
    """PD with feedforward whose demanded acceleration passes another first-order low-pass."""

    limits = LIMITS

    def __init__(self, hover_thrust: float, cutoff_hz: float = 0.8, kp: float = 1.0, kd: float = 1.6,
                 kp_z: float = 4.0, kd_z: float = 3.0, ki_z: float = 1.0):
        self.hover, self.w = hover_thrust, 2 * math.pi * cutoff_hz
        self.kp, self.kd, self.ki_z = (kp, kp, kp_z), (kd, kd, kd_z), ki_z
        self.reset()

    def reset(self):
        self.a, self.i_z = [0.0, 0.0, 0.0], 0.0

    def step(self, s: State, sp: Setpoint, dt: float) -> Command:
        self.i_z = min(max(self.i_z + self.ki_z * (sp.pos[2] - s.pos[2]) * dt, -2.0), 2.0)
        k = 1.0 - math.exp(-self.w * dt)
        for j in range(3):
            a = (self.kp[j] * (sp.pos[j] - s.pos[j]) + self.kd[j] * (sp.vel[j] - s.vel[j]) + sp.acc[j]
                 + (self.i_z if j == 2 else 0.0))
            self.a[j] += k * (a - self.a[j])
        return tilt_command(self.a[0], self.a[1], -self.a[2], sp.yaw, self.hover)


class LeadDragPD:
    """PD whose feedforward knows the vehicle: the reference acceleration is led by lead_s (through its change
    between steps), against the lag of the attitude, and drag_k [1/s] times the reference velocity is added."""

    limits = LIMITS

    def __init__(self, hover_thrust: float, lead_s: float = 0.25, drag_k: float = 0.27, kp: float = 1.0,
                 kd: float = 1.6, kp_z: float = 4.0, kd_z: float = 3.0, ki_z: float = 1.0):
        self.hover, self.lead, self.drag = hover_thrust, lead_s, drag_k
        self.kp, self.kd, self.ki_z = (kp, kp, kp_z), (kd, kd, kd_z), ki_z
        self.reset()

    def reset(self):
        self.i_z, self.last = 0.0, None

    def step(self, s: State, sp: Setpoint, dt: float) -> Command:
        last, self.last = self.last or sp.acc, sp.acc
        self.i_z = min(max(self.i_z + self.ki_z * (sp.pos[2] - s.pos[2]) * dt, -2.0), 2.0)
        a = [self.kp[j] * (sp.pos[j] - s.pos[j]) + self.kd[j] * (sp.vel[j] - s.vel[j]) + sp.acc[j]
             + (self.lead * (sp.acc[j] - last[j]) / dt + self.drag * sp.vel[j] if j < 2 else self.i_z)
             for j in range(3)]
        return tilt_command(a[0], a[1], -a[2], sp.yaw, self.hover)


class ObserverPD:
    """PD with feedforward and a disturbance observer in place of integrators. The velocity is predicted from
    the measured attitude and the last thrust command; what the prediction misses (drag, trim, a wrong hover
    thrust, wind) is the estimated disturbance and is taken off the demanded acceleration. bw [rad/s]: bandwidth
    of the observer (double pole)."""

    limits = LIMITS

    def __init__(self, hover_thrust: float, bw: float = 2.0, kp: float = 1.5, kd: float = 2.2, kp_z: float = 4.0,
                 kd_z: float = 3.0, d_max: float = 3.0):
        self.hover, self.bw, self.d_max = hover_thrust, bw, d_max
        self.kp, self.kd = (kp, kp, kp_z), (kd, kd, kd_z)
        self.reset()

    def reset(self):
        self.v, self.d, self.thrust = None, [0.0, 0.0, 0.0], self.hover

    def step(self, s: State, sp: Setpoint, dt: float) -> Command:
        if self.v is None:
            self.v = list(s.vel)
        f = self.thrust / self.hover * G                              # specific force [m/s^2], hover = 1 g
        cr, sr, cp, sn = math.cos(s.roll), math.sin(s.roll), math.cos(s.pitch), math.sin(s.pitch)
        cy, sy = math.cos(s.yaw), math.sin(s.yaw)
        model = (-f * (cr * sn * cy + sr * sy), -f * (cr * sn * sy - sr * cy), G - f * cr * cp)
        a = []
        for j in range(3):
            e = s.vel[j] - self.v[j]
            self.v[j] += (model[j] + self.d[j] + 2.0 * self.bw * e) * dt
            self.d[j] = min(max(self.d[j] + self.bw ** 2 * e * dt, -self.d_max), self.d_max)
            a.append(self.kp[j] * (sp.pos[j] - s.pos[j]) + self.kd[j] * (sp.vel[j] - s.vel[j]) + sp.acc[j] - self.d[j])
        c = tilt_command(a[0], a[1], -a[2], sp.yaw, self.hover)
        self.thrust = c.thrust
        return c


def _pd(feedforward: bool = True, **gains) -> tuple:
    return PDPositionController, {"feedforward": feedforward, "gains": gains}, None


# name -> (class, constructor arguments, hover thrust; None = the one measured before handover)
LAWS = {
    "pd_ff": _pd(),                                                    # the baseline law of the indoor tasks
    "pd_no_ff": _pd(feedforward=False),
    "pd_low": _pd(kp_xy=0.4, kd_xy=1.0, kp_z=1.5, kd_z=1.8),
    "pd_high": _pd(kp_xy=2.5, kd_xy=2.6, kp_z=8.0, kd_z=5.0),
    "pd_underdamped": _pd(kp_xy=2.0, kd_xy=0.5),
    "pd_int": _pd(ki_xy=0.3),
    "pd_wrong_prior": (PDPositionController, {"feedforward": True, "gains": {"ki_z": 0.0}}, 0.50),
    "cascade_pi": (CascadePI, {}, None),
    "pd_filtered": (FilteredPD, {"cutoff_hz": 0.3}, None),
    "pd_lead_drag": (LeadDragPD, {}, None),
    "observer_pd": (ObserverPD, {}, None),
    # close to where the lag of the attitude loop (about 0.2 s) ends the stability, and beyond it
    "lead_drag_stiff": (LeadDragPD, {"kp": 2.5, "kd": 2.6}, None),
    "cascade_stiff": (CascadePI, {"kp": 1.5, "kv": 3.0, "ki": 1.5}, None),
    "pd_stiff": _pd(kp_xy=6.0, kd_xy=3.5, kp_z=8.0, kd_z=5.0),
    "pd_too_stiff": _pd(kp_xy=6.0, kd_xy=4.5, kp_z=8.0, kd_z=5.0),
}


class Baseline:
    """Scenario name of an entry of LAWS; from_config returns the law itself."""

    @classmethod
    def from_config(cls, hover_thrust: float, name: str):
        if name not in LAWS:
            raise ValueError(f"no law named {name!r} in client/baselines.py; have {sorted(LAWS)}")
        law, args, hover = LAWS[name]
        out = getattr(law, "from_config", law)(hover_thrust if hover is None else hover, **args)
        out.hover_used = hover                       # for the record; None: the one it was given
        return out
