"""Unit checks of the laws in client/baselines.py, no SITL.

    python sim/tests/test_unit_baselines.py

What they guard: every named law can be built from a scenario, starts afresh after reset(), holds still where
nothing is to be done, pushes the vehicle towards the reference, stays inside its limits, and the ones meant to
fly settle on a point mass with the lag of the attitude loop. The wrong hover thrust of pd_wrong_prior is used
as given, the others take the measured one.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))

import numpy as np  # noqa: E402

from client.baselines import LAWS, Baseline, ObserverPD, tilt_command  # noqa: E402
from client.controller import G, PDPositionController, Setpoint, State  # noqa: E402
from client.laws import make_law  # noqa: E402
from runner.scenario import expand_batch  # noqa: E402

HOVER, DT = 0.53, 0.02
CLOSE_TO_UNSTABLE = ("pd_too_stiff",)


def build(name: str, hover: float = HOVER):
    return make_law({"law": "client.baselines:Baseline", "args": {"name": name}}, hover)[0]


def state(t=0.0, pos=(0.0, 0.0, -1.0), vel=(0.0, 0.0, 0.0), roll=0.0, pitch=0.0, yaw=0.0):
    return State(t, tuple(pos), tuple(vel), roll, pitch, yaw, (0.0, 0.0, 0.0))


def commands(law, n: int = 200, seed: int = 3) -> np.ndarray:
    """The law on a made-up history, no loop closed."""
    rng, out = np.random.default_rng(seed), []
    for k in range(n):
        w = 0.8 * k * DT
        s = state(k * DT, (0.5 * math.sin(w), 0.3 * math.cos(w), -1.0 + 0.1 * math.sin(2 * w)), rng.normal(0, 0.2, 3),
                  *rng.normal(0, 0.05, 2), 0.3)
        sp = Setpoint((0.4 * math.sin(w + 0.1), 0.2, -1.1), 0.3, (0.3 * math.cos(w), 0.0, 0.0), (-0.2 * math.sin(w), 0.0, 0.0))
        c = law.step(s, sp, DT)
        out.append((c.roll, c.pitch, c.yaw, c.thrust))
    return np.array(out)


def test_every_law_builds_and_stays_within_limits():
    for name in LAWS:
        law, info = make_law({"law": "client.baselines:Baseline", "args": {"name": name}}, HOVER)
        assert info["args"] == {"name": name} and info["source"].endswith("baselines.py") and not info["wants"]
        c = commands(law)
        assert np.isfinite(c).all() and (c[:, 3] >= 0.1).all() and (c[:, 3] <= 0.9).all(), name
        tilt = np.degrees(np.arccos(np.cos(c[:, 0]) * np.cos(c[:, 1])))
        assert tilt.max() < 20.1, (name, tilt.max())
        assert (c[:, 2] == 0.3).all(), name                      # the heading is passed on
    try:
        Baseline.from_config(HOVER, name="none_such")
    except ValueError as e:
        assert "none_such" in str(e)
    else:
        raise AssertionError("accepted an unknown name")


def test_reset_starts_afresh():
    for name in LAWS:
        law = build(name)
        a = commands(law)
        law.reset()
        assert (a == commands(law)).all(), name
        assert (a == commands(build(name))).all(), name


def test_the_laws_differ():
    c = {n: commands(build(n)) for n in LAWS}
    for a in LAWS:
        for b in LAWS:
            assert a == b or np.abs(c[a] - c[b]).max() > 1e-3, (a, b)


def test_still_at_the_reference():
    for name in LAWS:
        law, hover = build(name), LAWS[name][2] or HOVER
        c = [law.step(state(k * DT), Setpoint((0.0, 0.0, -1.0), 0.0), DT) for k in range(100)][-1]
        assert abs(c.roll) < 1e-9 and abs(c.pitch) < 1e-9 and abs(c.thrust - hover) < 1e-9, (name, c)


def test_signs():
    for name in LAWS:                                           # reference ahead, to the right, above; heading east
        law = build(name)
        for _ in range(50):
            c = law.step(state(yaw=math.pi / 2), Setpoint((-0.2, 0.3, -1.1), math.pi / 2), DT)
        assert c.pitch < 0 and c.roll > 0 and c.thrust > (LAWS[name][2] or HOVER), (name, c)


def test_tilt_command_keeps_the_height():
    c = tilt_command(50.0, 0.0, 0.0, 0.0, HOVER)                 # far beyond the tilt limit
    assert abs(math.degrees(math.atan(math.tan(0.35))) + math.degrees(c.pitch)) < 1e-6
    assert abs(c.thrust * math.cos(c.pitch) - HOVER) < 1e-12     # the vertical part stays the weight


def fly(law, wind_acc=(0.0, 0.0, 0.0), thrust_gain: float = 1.0, duration_s: float = 30.0) -> np.ndarray:
    """Point mass whose tilt follows the command through a critically damped lag of 0.1 s; 0.3 m to the north."""
    p, v, a, ad = np.array([0.0, 0.0, -1.0]), np.zeros(3), np.zeros(2), np.zeros(2)
    sp, out = Setpoint((0.3, 0.0, -1.0), 0.0), []
    for k in range(int(duration_s / DT)):
        c = law.step(state(k * DT, p, v, *a), sp, DT)
        for _ in range(5):
            h = DT / 5
            ad += (100.0 * (np.array([c.roll, c.pitch]) - a) - 20.0 * ad) * h
            a = a + ad * h
            f = c.thrust / HOVER * G * thrust_gain
            acc = np.array([-f * math.cos(a[0]) * math.sin(a[1]), f * math.sin(a[0]), G - f * math.cos(a[0]) * math.cos(a[1])])
            v = v + (acc + wind_acc) * h
            p = p + v * h
        out.append(p)
    return np.array(out) - np.array(sp.pos)


def test_the_flyable_ones_settle():
    for name in LAWS:
        if name in CLOSE_TO_UNSTABLE:
            continue
        e = np.linalg.norm(fly(build(name))[-100:], axis=1).max()
        # pd_wrong_prior: 6 % too little thrust / kp_z = 0.15 m. pd_underdamped: still swinging, but less than at first
        assert e < {"pd_wrong_prior": 0.25, "pd_underdamped": 0.15}.get(name, 0.02), (name, e)


def test_the_observer_removes_constant_errors():
    wind, off = (0.3, -0.2, 0.0), {}
    for name in ("pd_ff", "observer_pd"):
        off[name] = np.abs(fly(build(name), wind, thrust_gain=0.95)[-1])
    assert off["pd_ff"][0] > 0.25 and (off["observer_pd"] < 0.005).all(), off
    slow = np.abs(fly(ObserverPD(HOVER, bw=0.5), wind, duration_s=4.0)[-1])
    assert (slow > np.abs(fly(ObserverPD(HOVER, bw=3.0), wind, duration_s=4.0)[-1])).any()


def test_wrong_prior_ignores_the_measurement():
    assert build("pd_wrong_prior", 0.61).hover_thrust == 0.50
    assert build("pd_ff", 0.61).hover_thrust == 0.61 and isinstance(build("pd_ff"), PDPositionController)


def test_the_batch_names_only_known_laws():
    meta, specs = expand_batch(SIM / "scenarios/batches/indoor_laws.yaml")
    names = {s.scenario["controller"]["args"]["name"] for s in specs}
    assert names == set(LAWS) and all(set(s.scenario["controller"]["args"]) == {"name"} for s in specs)
    assert len({s.run_id for s in specs}) == len(specs)


def test_the_laws_of_the_extra_batch_fly():
    """Every setting can be built as a scenario builds it; the well-tuned ones settle on the point mass."""
    meta, specs = expand_batch(SIM / "scenarios/batches/indoor_laws_extra.yaml")
    assert len({s.run_id for s in specs}) == len(specs) == 45
    for s in (s for s in specs if s.scenario["run"]["seed"] == 1):
        law, info = make_law(s.scenario["controller"], HOVER)
        assert not info["wants"] and np.isfinite(commands(law)).all(), s.run_id
        if s.run_id.startswith("t4_tuned."):
            law.reset()
            assert np.linalg.norm(fly(law)[-100:], axis=1).max() < 0.02, s.run_id


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for f in fns:
        f()
        print("ok  ", f.__name__)
    print(f"{len(fns)} passed")
