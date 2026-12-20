"""Several control laws behind the one interface: one is active, others may run along unused.

    laws = LawManager({"pd": pd, "candidate": law}, active="pd", shadow=("candidate",))
    cmd = laws.step(state, setpoint, dt)          # the active law's command
    laws.shadow_out                               # {"candidate": Command or the error as text}
    laws.select("candidate")                      # refused unless allow_switch is set by the caller

A law that has just been selected starts from reset(). With blend_s > 0 its command is faded in from the
previous law's, so the switch does not step the attitude target. Who may switch, and when, is decided by
the caller (allow_switch): on the ground, or while holding a position, never on a trajectory.
"""
from __future__ import annotations

import math
from dataclasses import replace

from .controller import Command
from .state_source import wrap_pi


class LawManager:
    def __init__(self, laws: dict, active: str, shadow: tuple = (), blend_s: float = 0.0):
        unknown = {active, *shadow} - set(laws)
        if unknown:
            raise ValueError(f"unknown laws {sorted(unknown)}; have {sorted(laws)}")
        self.laws, self.active = dict(laws), active
        self.shadow = tuple(n for n in shadow if n != active)
        self.blend_s = float(blend_s)
        self.allow_switch = False
        self.shadow_out: dict[str, Command | str] = {}
        self.switches: list[tuple[str, str]] = []
        self._from: Command | None = None
        self._last: Command | None = None
        self._since = math.inf

    def reset(self) -> None:
        for law in self.laws.values():
            if hasattr(law, "reset"):
                law.reset()
        self._from = self._last = None
        self._since = math.inf

    def select(self, name: str) -> tuple[bool, str]:
        """(done, reason if not)."""
        if name not in self.laws:
            return False, f"unknown law {name!r}"
        if name == self.active:
            return True, ""
        if not self.allow_switch:
            return False, "switching is locked"
        old, self.active = self.active, name
        self.shadow = tuple(n for n in self.shadow if n != name) + ((old,) if name in self.shadow else ())
        if hasattr(self.laws[name], "reset"):
            self.laws[name].reset()
        self._from, self._since = self._last, 0.0
        self.switches.append((old, name))
        return True, ""

    def step(self, state, setpoint, dt: float) -> Command:
        """Every law gets its own copy of state and setpoint. shadow_out: what the others computed in this step."""
        self.shadow_out = {}
        for n in self.shadow:                     # first: also computed when the active law fails
            try:
                self.shadow_out[n] = self.laws[n].step(replace(state), replace(setpoint), dt)
            except Exception as e:                # noqa: BLE001 - a failing shadow law must not touch the active one
                self.shadow_out[n] = repr(e)
        cmd = self.laws[self.active].step(replace(state), replace(setpoint), dt)
        if self._from is not None and self._since < self.blend_s:
            k, a = self._since / self.blend_s, self._from
            cmd = Command(*(p + k * (q - p) for p, q in ((a.roll, cmd.roll), (a.pitch, cmd.pitch))),
                          a.yaw + k * wrap_pi(cmd.yaw - a.yaw), a.thrust + k * (cmd.thrust - a.thrust))
        self._since += dt
        self._last = cmd
        return cmd
