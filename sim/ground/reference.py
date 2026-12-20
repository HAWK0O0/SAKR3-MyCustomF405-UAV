"""The reference of the shadow mode: hold the point where it was engaged, fly the task once on request, hold
again. The curves are client/trajectory.py's, the same as in simulation."""
from __future__ import annotations

from client.controller import Setpoint
from client.trajectory import Trajectory


def task_fn(task: dict):
    """(offset(t) -> (pos, vel, acc) relative to the start point, duration [s]) of one entry of `tasks`."""
    cfg = dict(task)
    kind, dur = cfg.pop("type"), float(cfg.pop("duration_s"))
    if kind == "trajectory":
        traj = Trajectory.from_config(cfg)
        if traj.end_s > dur:
            raise ValueError(f"task: the motion ends at {traj.end_s:g} s, after duration_s {dur:g}")
        return traj.offset, dur
    if kind == "steps" and set(cfg) == {"steps"}:
        steps = [(float(s[0]), tuple(float(v) for v in s[1:4])) for s in cfg["steps"]]
        zero = (0.0, 0.0, 0.0)
        return lambda t: (next((o for ts, o in reversed(steps) if t >= ts), steps[0][1]), zero, zero), dur
    raise ValueError(f"task: type trajectory or steps expected, got {task}")


class Reference:
    """setpoint_fn of the pipeline. t is the pipeline's time (seconds since the session began)."""

    def __init__(self, origin, yaw: float, task: dict):
        self.origin, self.yaw = tuple(float(v) for v in origin), float(yaw)
        self.fn, self.duration = task_fn(task)
        self.t_go: float | None = None

    def go(self, t: float) -> None:
        self.t_go = t

    def stop(self) -> None:
        self.t_go = None

    def moving(self, t: float) -> bool:
        return self.t_go is not None and t - self.t_go < self.duration

    def at(self, t_task: float) -> Setpoint:
        p, v, a = self.fn(t_task)
        return Setpoint(tuple(float(o + d) for o, d in zip(self.origin, p)), self.yaw,
                        tuple(float(x) for x in v), tuple(float(x) for x in a))

    def __call__(self, t: float) -> Setpoint:
        return self.at(t - self.t_go) if self.moving(t) else Setpoint(self.origin, self.yaw)
