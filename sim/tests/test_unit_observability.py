"""What a control law can know, checked without SITL: the inputs it is built with, the hover command estimate,
and that nothing hidden, nothing later and nothing meant for scoring reaches it.

    python sim/tests/test_unit_observability.py

The method of the replay checks: the same visible initial values, past measurements and reference, and other
hidden parameters, later packets or monitoring fields. Every input of the law and every command up to the cut
has to be bit for bit the same.
"""
from __future__ import annotations

import copy
import dataclasses as dc
import math
import sys
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))

import numpy as np  # noqa: E402

from client.controller import Command, PDPositionController, Setpoint, State  # noqa: E402
from client.hover import DEFAULTS, estimate_hover  # noqa: E402
from client.law_manager import LawManager  # noqa: E402
from client.laws import make_law  # noqa: E402
from client.pipeline import GroundPipeline, HandoverWindow, handover_problems  # noqa: E402
from client.state_source import MocapSample, MocapState  # noqa: E402
from client.supervisor import SafetyLimits, Supervisor  # noqa: E402
from client.telemetry import FcTelemetry  # noqa: E402
from runner.ground_run import HandoverRefused  # noqa: E402
from runner.run import law_for  # noqa: E402
from runner.scenario import apply, expand_batch, load_scenario, set_dotted, validate  # noqa: E402
from runner.weighing import weigh  # noqa: E402

SITE = SIM / "scenarios" / "indoor"
ME = __name__
SCALE = {"value_kg": 1.30, "source": "scale, 2026-12-05", "config_id": "3S 4200"}


def refused(exc, fn, *a, text="", **k):
    try:
        fn(*a, **k)
    except exc as e:
        assert text in str(e), e
        return
    raise AssertionError(f"accepted: {a} {k}")


# ---------------------------------------------------------------- laws used here
class Recorder(PDPositionController):
    """The PD law, keeping everything it is given."""
    def __init__(self, hover_thrust, *a, **k):
        super().__init__(hover_thrust, *a, **k)
        self.seen = []

    def step(self, s, sp, dt):
        for x in (s, sp):                                           # nothing rides along outside the declared fields
            assert set(vars(x)) == {f.name for f in dc.fields(x)}, vars(x)
        self.seen.append((dc.astuple(s), dc.astuple(sp), dt))
        return super().step(s, sp, dt)


class NeedsMass(Recorder):
    WANTS = ("mass_kg",)

    def __init__(self, hover_thrust, *a, mass_kg=None, **k):
        super().__init__(hover_thrust, *a, **k)
        self.mass_kg = mass_kg

    def step(self, s, sp, dt):
        c = super().step(s, sp, dt)
        return Command(c.roll, c.pitch, c.yaw, c.thrust + 0.001 * self.mass_kg)


class TakesMassSilently(Recorder):
    """Has a parameter for the mass and does not declare that it wants it."""
    def __init__(self, hover_thrust, *a, mass_kg=None, **k):
        super().__init__(hover_thrust, *a, **k)
        self.mass_kg = mass_kg


class Swallows:
    """Takes any keyword and declares none."""
    def __init__(self, hover_thrust, **anything):
        self.got = anything


class SwallowsMass(Swallows):
    WANTS = ("mass_kg",)


class AsksTruth(Swallows):
    WANTS = ("derate",)


class DeclaresTruth(Swallows):
    CONSTANTS = ("derate", "gain")


# ---------------------------------------------------------------- inputs at construction
def test_constants_are_declared_plain_and_never_a_measurement_or_a_truth():
    law, info = make_law({"law": "pd", "args": {"gains": {"kp_xy": 1.2}, "feedforward": True}}, 0.5)
    assert law.g.kp_xy == 1.2 and info["args"] == {"gains": {"kp_xy": 1.2}, "feedforward": True}
    law, info = make_law({"law": f"{ME}:SwallowsMass"}, 0.5, SCALE)
    assert law.got == {"mass_kg": 1.30} and info["inputs"]["mass_kg"]["source"] == "scale, 2026-12-05"
    assert info["args"] == {}                                       # the weighing is an input, not a constant
    no = lambda law, args, text, w=SCALE: refused(ValueError, make_law, {"law": f"{ME}:{law}", "args": args},  # noqa: E731
                                                  0.5, w, text=text)
    no("SwallowsMass", {"mass_kg": 9.99}, "measured before the flight")
    no("Swallows", {"mass_kg": 9.99}, "measured before the flight")
    no("Swallows", {"hover_thrust": 0.6}, "measured before the flight")
    no("Swallows", {"derate": 0.85}, "fact of the simulation")
    no("DeclaresTruth", {"derate": 0.85}, "fact of the simulation")         # declaring it does not help
    no("DeclaresTruth", {"gain": {"a": {"seed": 3}}}, "fact of the simulation")
    no("DeclaresTruth", {"gain": load_scenario(SITE / "t1_hover.yaml")}, "controller.args")
    no("DeclaresTruth", {"gain": object()}, "not a plain design constant")
    no("DeclaresTruth", {"gain": math.nan}, "not finite")
    no("Swallows", {"gain": 1.0}, "not declared")                          # **kwargs is not a declaration
    no("AsksTruth", {}, "asks for")


def test_a_missing_weighing_is_reported_and_never_replaced():
    cfg = {"law": f"{ME}:NeedsMass"}
    refused(ValueError, make_law, cfg, 0.5, text="there is no weighing")
    refused(ValueError, make_law, cfg, 0.5, 1.30, text="a bare number")
    refused(ValueError, make_law, cfg, 0.5, {"value_kg": math.nan, "source": "x"}, text="value_kg")
    sc = load_scenario(SITE / "t1_hover.yaml")
    assert sc["preflight"]["weighed_mass"]["type"] == "none" and sc["vehicle"]["mass_kg"] == 1.30
    set_dotted(sc, "controller.law", f"{ME}:NeedsMass")
    refused(ValueError, law_for, sc, 0.53, {"mean": 0.5}, 1, text="there is no weighing")
    for law in ("pd", f"{ME}:TakesMassSilently"):                   # a law that does not ask is told nothing
        got, info = make_law({"law": law}, 0.5, SCALE)
        assert set(info["inputs"]) == {"hover_thrust"} and getattr(got, "mass_kg", None) is None


def test_the_scale_is_not_the_simulated_mass():
    w = {"type": "ideal", "value_kg": None, "bias_kg": 0.0, "sd_kg": 0.0, "source": None, "config_id": "A"}
    assert weigh({**w, "type": "none"}, 1.5, 1) is None
    assert weigh(w, 1.5, 1)["value_kg"] == 1.5 and weigh(w, 1.5, 1)["simulated"] is True
    e = {**w, "type": "error", "bias_kg": 0.02, "sd_kg": 0.01}
    v = [weigh(e, 1.5, s)["value_kg"] for s in range(400)]
    assert weigh(e, 1.5, 7) == weigh(e, 1.5, 7) and abs(np.mean(v) - 1.52) < 2e-3 and 0.008 < np.std(v) < 0.012
    f = {**w, "type": "fixed", "value_kg": 1.3, "source": "scale"}
    assert weigh(f, 1.2, 1) == weigh(f, 1.6, 2)                     # the reading does not follow the vehicle
    sc = load_scenario(SITE / "t1_hover.yaml")
    for bad in ({"type": "fixed"}, {"type": "fixed", "value_kg": 1.3}, {"type": "ideal", "value_kg": 1.3}):
        s = copy.deepcopy(sc)
        s["preflight"]["weighed_mass"].update(bad)
        refused(AssertionError, validate, s, text="weighed_mass")


def test_a_batch_may_not_tune_constants_per_vehicle():
    import yaml
    p = SIM / "scenarios" / "batches" / "_unit_tmp.yaml"
    light, heavy = {"vehicle.mass_kg": 1.2}, {"vehicle.mass_kg": 1.6}
    k3, k5 = ({"controller.args": {"gains": {"kp_z": k}}} for k in (3.0, 5.0))
    point = lambda *pts, **k: {"groups": [{"label": "a", "points": list(pts), **k}]}                 # noqa: E731
    group = lambda **sets: {"groups": [{"label": n, "set": s} for n, s in sets.items()]}              # noqa: E731
    def check(b, **top):
        p.write_text(yaml.safe_dump({"name": "x", "base": "../indoor/t1_hover.yaml", **b, **top}))
        return expand_batch(p)
    try:
        for b in (point({**light, **k3}, {**heavy, **k5}), group(a={**light, **k3}, b={**heavy, **k5}),
                  point({"vehicle": {**sc_vehicle(), "mass_kg": 1.2}, **k3}, {"vehicle": {**sc_vehicle(), "mass_kg": 1.6}, **k5}),
                  point({**light, "controller.hover_thrust": 0.48}, {**heavy, "controller.hover_thrust": 0.65})):
            refused(ValueError, check, b, text="same for every vehicle")
            assert len(check(b, per_vehicle_settings="to see what it would be worth")[1]) == 2
        for b in (group(a={**light, **k3}, b={**heavy, **k3}),                    # the same law for both
                  {"groups": [{"label": "a", "sweep": {"vehicle.mass_kg": [1.2, 1.6], "controller.args.gains.kp_z": [3.0, 5.0]}}]},
                  group(a={**light, **k3}, b={**light, **k5}, c={**heavy, **k3})):       # fewer of them on one vehicle
            check(b)
    finally:
        p.unlink(missing_ok=True)


def sc_vehicle():
    return load_scenario(SITE / "t1_hover.yaml")["vehicle"]


def test_another_law_starts_without_the_constants_of_the_first():
    other = {"law": "client.baselines:Baseline", "args": {"name": "cascade_pi"}}
    sc = load_scenario(SITE / "t1_hover.yaml")
    assert sc["controller"]["args"].get("gains")                    # the default law has some
    both = {**sc, "controller": other}
    assert load_scenario(both)["controller"]["args"] == {"name": "cascade_pi"}
    assert apply(copy.deepcopy(sc), {"controller.law": "client.baselines:CascadePI"})["controller"]["args"] == {}
    assert apply(copy.deepcopy(sc), {"controller.args.name": "cascade_pi", "controller.law": other["law"]})["controller"]["args"] == other["args"]
    refused(ValueError, load_scenario, {"controller": {"args": {"kp": 1.0}}}, text="not declared")        # found before SITL starts


def test_a_law_that_ignores_the_measured_hover_thrust_says_so():
    _, info = make_law({"law": "client.baselines:Baseline", "args": {"name": "pd_wrong_prior"}}, 0.526)
    assert info["inputs"]["hover_thrust"]["value"] == 0.526 and info["inputs"]["hover_thrust"]["law_uses"] == 0.50
    _, info = make_law({"law": "client.baselines:Baseline", "args": {"name": "pd_ff"}}, 0.526)
    assert "law_uses" not in info["inputs"]["hover_thrust"]


# ---------------------------------------------------------------- hover command estimate
def samples(n=50, t0=0.0, step=20.0, th=0.5, delay=12.0):
    return [(i, t0 + i * step, t0 + i * step + delay, th + 0.001 * (i % 2)) for i in range(n)]


def est(s, t1=1000.0, **cfg):
    return estimate_hover(s, 0.0, t1, 50.0, cfg)


def test_hover_estimate_takes_a_good_window_and_refuses_the_others():
    good = samples()
    r = est(good)
    assert r["ok"] and r["n"] == 50 and abs(r["mean"] - 0.5005) < 1e-9 and not any(r["rejected"].values())
    cases = {
        "nothing": ([], "0 usable samples"),
        "old buffer only": ([(1, -3000.0, -2990.0, 0.64)], "outside window"),
        "old, received now": ([(1, -3000.0, 10.0, 0.64)], "outside window"),
        "one frame": (good[:1], "1 usable samples"),
        "the same frame again": ([good[10]] * 50, "repeated"),
        "half the window": (good[:26], "newest sample"),
        "starts late": (good[24:], "without a sample"),
        "a hole": (good[:15] + good[28:], "without a sample"),
        "late": ([(i, m, m + 400, th) for i, m, _, th in good[:29]], "late"),
        "not finite": ([(i, m, rx, math.nan) for i, m, rx, _ in good], "invalid"),
        "not a hover": ([(i, m, rx, 0.0) for i, m, rx, _ in good], "invalid"),
        "unsteady": ([(i, m, rx, 0.5 + 0.04 * math.sin(i)) for i, m, rx, _ in good], "scatter"),
        "two levels": ([(i, m, rx, 0.5 if i % 3 else 0.7) for i, m, rx, _ in good], "from the median"),
    }
    for name, (s, text) in cases.items():
        r = est(s)
        assert not r["ok"] and r["mean"] is None, (name, r)
        assert text in ", ".join(r["reasons"]), (name, r["reasons"])
    one_off = [list(s) for s in good]
    one_off[20][3] = 0.8                                            # a single wild value is left out
    r = est([tuple(s) for s in one_off])
    assert r["ok"] and r["rejected"]["outlier"] == 1 and r["mean"] < 0.502
    assert est(good, gap_max_s=0.015)["ok"] is False                # thresholds are settings
    refused(ValueError, estimate_hover, good, 0, 1, 50, {"gap": 1}, text="unknown keys")
    assert set(DEFAULTS) == set(load_scenario(SITE / "t1_hover.yaml")["controller"]["hover_estimate"])


class Frames:
    """Mocap frames given as a list of (receive time, sample)."""
    fault = None

    def __init__(self, frames):
        self.q = list(frames)

    def begin(self, t0_ms):
        pass

    def poll(self, t_ms):
        out = [f for rx, f in self.q if rx <= t_ms]
        self.q = [(rx, f) for rx, f in self.q if rx > t_ms]
        return out


def site():
    sc = load_scenario(SITE / "t3_circle.yaml")
    return sc, sc["state_source"]["mocap"], Supervisor(SafetyLimits(**sc["safety"]), (0.0, 0.0))


def window(echoes, mode_change=False):
    """HandoverWindow over 4000..4980 ms with fresh attitude and mocap; echoes: (stamp, rx, thrust)."""
    _, mc, sup = site()
    tel = FcTelemetry()
    st = MocapState(Frames([(t + 10, MocapSample(t, (0.0, 0.0, -1.0), 0.1, None)) for t in range(3900, 5000, 10)]),
                    mc, 0.15)
    tel.feed("HEARTBEAT", {"mode": "GUIDED", "armed": True}, 3900)
    ev = [(rx, "ATTITUDE_TARGET", dict(time_boot_ms=s, q=[1.0, 0, 0, 0], thrust=th)) for s, rx, th in echoes]
    ev += [(t + 2, "ATTITUDE", dict(time_boot_ms=t, roll=0.0, pitch=0.0, yaw=0.1, rollspeed=0.0, pitchspeed=0.0,
                                    yawspeed=0.0)) for t in range(0, 5000, 20)]
    if mode_change:
        ev.append((4500, "HEARTBEAT", {"mode": "LOITER", "armed": True}))
    ev.sort(key=lambda e: e[0])
    win = HandoverWindow(tel, st)
    for now in range(4000, 5000, 20):
        while ev and ev[0][0] <= now:
            rx, k, f = ev.pop(0)
            tel.feed(k, f, rx)
        win.tick(now)
    h = win.result()
    return h, " | ".join(handover_problems(h, mc, sup))


def test_handover_uses_only_this_window():
    good = [(t, t + 2, 0.46) for t in range(0, 5000, 20)]
    h, why = window(good)
    assert why == "" and h["fc_thrust"]["n"] == 49 and abs(h["fc_thrust"]["mean"] - 0.46) < 1e-12
    old = [(t, rx, 0.64) for t, rx, _ in good if t < 1000]
    for name, e in {"old buffer": old, "old one, then one": old + [(4002, 4004, 0.46)], "none": [],
                    "0.9 s old on arrival": [(t, t + 900, 0.64) for t in range(2900, 4080, 20)],
                    "stops half way": [x for x in good if x[0] < 4500]}.items():
        h, why = window(e)
        assert "hover thrust estimate refused" in why and h["fc_thrust"]["mean"] is None, (name, why)
    h, why = window(old + [x for x in good if x[0] >= 3990])        # old values do not shift a good window
    assert why == "" and abs(h["fc_thrust"]["mean"] - 0.46) < 1e-12
    assert "changed its mode" in window(good, mode_change=True)[1]


def test_a_refused_estimate_is_not_filled_in():
    sc = load_scenario(SITE / "t1_hover.yaml")
    bad = {"mean": None, "reasons": ["0 usable samples, 25 needed"]}
    refused(HandoverRefused, law_for, sc, 0.53, bad, 1, text="0 usable samples")
    sc["controller"]["hover_thrust"] = "fc"                         # another source, chosen on purpose: allowed
    law, info, hover = law_for(sc, 0.53, bad, 1)
    assert hover == 0.53 and "MOT_THST_HOVER" in info["inputs"]["hover_thrust"]["source"]


# ---------------------------------------------------------------- nothing hidden, nothing later
def packets(seed=1, n=150):
    """One recording: (receive time, kind, fields) of the FC and (receive time, sample) of the mocap, with
    delays, jitter and losses. The numbers describe no flight; they only have to look like one."""
    rng = np.random.default_rng(seed)
    fc, mc = [], []
    for i in range(n):
        t = 20 * i
        rx = t + 8 + rng.exponential(4)
        if rng.random() > 0.03:
            a = 0.02 * np.sin(0.1 * i + np.arange(3))
            fc.append((rx, "ATTITUDE", dict(time_boot_ms=t, roll=a[0], pitch=a[1], yaw=0.1 + 0.01 * a[2],
                                            rollspeed=a[1], pitchspeed=a[2], yawspeed=0.0)))
        fc.append((rx + 1, "ATTITUDE_TARGET", dict(time_boot_ms=t, q=[1.0, 0, 0, 0], thrust=0.5 + 0.01 * rng.random())))
        fc.append((rx + 1, "LOCAL_POSITION_NED", dict(time_boot_ms=t, x=0.1, y=0.2, z=-1.0, vx=0.0, vy=0.0, vz=0.0)))
        fc.append((rx + 2, "SYS_STATUS", dict(voltage_battery=12000, current_battery=900, battery_remaining=80)))
    for i in range(2 * n):
        t = 10.0 * i
        if rng.random() > 0.02:
            p = (0.05 * math.sin(0.02 * i), 0.03 * math.sin(0.03 * i), -1.0 + 0.01 * math.sin(0.05 * i))
            mc.append((t + 12 + rng.exponential(1), MocapSample(t, p, 0.1, None)))
    return sorted(fc, key=lambda e: e[0]), mc


def replay(fc, mc, law, until=2900, start=200, sc=None):
    """The pipeline over a recording, built from the scenario `sc`. -> what the law was given and what it
    commanded, per step."""
    sc = sc or site()[0]
    cfg, sup = sc["state_source"]["mocap"], Supervisor(SafetyLimits(**sc["safety"]), (0.0, 0.0))
    sup.lim.echo_timeout_s = None
    tel, q = FcTelemetry(), list(fc)
    p = GroundPipeline(tel, MocapState(Frames(mc), cfg, 0.15), law, sup,
                       lambda t: Setpoint((0.01 * t, 0.0, -1.0), 0.1, (0.01, 0.0, 0.0)), require_mode=None)
    law.seen = []
    out = []
    for now in range(start - 100, until, 20):
        while q and q[0][0] <= now:
            rx, k, f = q.pop(0)
            tel.feed(k, f, rx)
        if now == start:
            p.start(now)
        if now >= start:
            tk = p.tick(now)
            out.append((now, dc.astuple(tk.cmd) if tk.cmd else None, tk.reason))
    return list(law.seen), out


def test_packets_after_the_cut_change_nothing_before_it():
    fc, mc = packets()
    cut = 1500
    other_fc, other_mc = packets(seed=99)
    fc2 = [e for e in fc if e[0] <= cut] + [e for e in other_fc if e[0] > cut]
    mc2 = [(rx, s) for rx, s in mc if rx <= cut] + [
        (rx, MocapSample(s.t_ms, tuple(1.0 + v for v in s.pos), s.yaw, None)) for rx, s in other_mc if rx > cut]
    a, b = replay(fc, mc, Recorder(0.5)), replay(fc2, mc2, Recorder(0.5))
    k = sum(now <= cut for now, _, _ in a[1])
    assert k > 60 and a[0][:k] == b[0][:k] and a[1][:k] == b[1][:k]
    assert a[0][k:] != b[0][k:]                                      # and they do matter afterwards
    for s, sp, dt in a[0]:
        assert len(s) == len(dc.fields(State)) and len(sp) == 4 and 0.005 <= dt <= 0.1


def test_hidden_parameters_reach_neither_the_law_nor_its_commands():
    fc, mc = packets()
    base = load_scenario(SITE / "t3_circle.yaml")
    base["controller"]["law"] = f"{ME}:NeedsMass"
    base["preflight"]["weighed_mass"].update(type="fixed", value_kg=1.30, source="scale", config_id="A")
    hidden = {"state_source.mocap.jitter_s": 0.004, "state_source.mocap.drop_prob": 0.1, "state_source.mocap.outages": [[3.0, 0.1]],
              "state_source.mocap.home_xyz_m": [0.2, 0.1, 0.0], "link.down.drop_prob": 0.1, "environment.gusts.sigma_ms": 1.0,
              "vehicle.mass_kg": 1.6, "vehicle.derate": 0.85, "environment.wind.speed_ms": 4.0, "run.seed": 77,
              "link.up.delay_s": 0.05, "link.outages": [[9.0, 1.0, "both"]],
              "state_source.mocap.delay_s": 0.03, "state_source.mocap.noise_pos_m": 0.002,
              "task.events": [{"t_s": 20.0, "derate": 0.8}], "pass": {"traj_rms_m": 9.0}, "name": "other"}
    ref_law, ref_info, _ = law_for(base, 0.53, {"mean": 0.5}, 1)
    ref = replay(fc, mc, ref_law)
    for k, v in hidden.items():
        sc = copy.deepcopy(base)
        set_dotted(sc, k, v)
        law, info, _ = law_for(validate(sc), 0.53, {"mean": 0.5}, sc["run"]["seed"])
        assert info["inputs"] == ref_info["inputs"] and info["args"] == ref_info["args"], k
        assert replay(fc, mc, law, sc=sc) == ref, k              # state source, limits and pipeline from it as well
    sc = copy.deepcopy(base)                                         # control: the visible weighing does matter
    sc["preflight"]["weighed_mass"]["value_kg"] = 1.4
    assert replay(fc, mc, law_for(sc, 0.53, {"mean": 0.5}, 1)[0])[1] != ref[1]


def test_ekf_battery_and_later_thrust_reports_do_not_matter():
    fc, mc = packets()
    ref = replay(fc, mc, Recorder(0.5))
    changed = []
    for rx, k, f in fc:
        if k == "LOCAL_POSITION_NED":
            f = {**f, "x": 77.0, "vx": 99.0}
        elif k == "SYS_STATUS":
            f = {**f, "voltage_battery": 9000, "battery_remaining": 5}
        elif k == "ATTITUDE_TARGET":
            f = {**f, "thrust": 0.9}
        changed.append((rx, k, f))
    assert replay(changed, mc, Recorder(0.5)) == ref


def test_old_and_repeated_packets_are_not_used():
    fc, mc = packets()
    ref = replay(fc, mc, Recorder(0.5))
    old = [(rx + 60, k, {**f, "roll": 0.5}) for rx, k, f in fc if k == "ATTITUDE"][::7]     # 60 ms late, wrong
    newest = {}
    old += [(rx + d, k, {**f, "roll": 0.5}) for d, (rx, k, f) in zip((1100, 1500, 2200), [e for e in fc if e[1] == "ATTITUDE"][5::11])]
    dup_fc = sorted(fc + old, key=lambda e: e[0])
    late = 0
    for rx, k, f in dup_fc:
        if k == "ATTITUDE":
            late += f["time_boot_ms"] <= newest.get(k, -1)
            newest[k] = max(newest.get(k, -1), f["time_boot_ms"])
    assert late == len(old)                                          # every one is behind a newer message
    dup_mc = sorted(mc + [(rx + 25, MocapSample(s.t_ms, tuple(v + 0.05 for v in s.pos), s.yaw, None)) for rx, s in mc[::9]],
                    key=lambda e: e[0])
    assert replay(dup_fc, dup_mc, Recorder(0.5)) == ref


def test_lost_packets_expire_and_stop_the_flight():
    fc, mc = packets()
    for name, f, m, text in (("mocap", fc, [x for x in mc if x[0] < 1500], "mocap lost"),
                             ("attitude", [e for e in fc if e[1] != "ATTITUDE" or e[0] < 1500], mc, "attitude stale")):
        _, out = replay(f, m, Recorder(0.5))
        first = next(now for now, _, why in out if why)
        assert 1600 < first < 1720 and text in next(w for _, _, w in out if w), (name, first)


def test_every_flight_starts_from_the_same_memory():
    fc, mc = packets()
    law = Recorder(0.5)
    first = replay(fc, mc, law)
    assert law.i_z != 0.0                                            # it has a memory ...
    assert replay(fc, mc, law) == first                              # ... and the next flight does not see it


def test_a_law_gets_copies():
    class Spoils(Recorder):
        def step(self, s, sp, dt):
            c = super().step(s, sp, dt)
            s.pos, sp.pos = (99.0, 99.0, 99.0), (99.0, 99.0, 99.0)
            return c
    fc, mc = packets()
    sc, cfg, sup = site()
    tel = FcTelemetry()
    sp = Setpoint((0.0, 0.0, -1.0), 0.1)
    p = GroundPipeline(tel, MocapState(Frames(mc), cfg, 0.15), Spoils(0.5), sup, lambda t: sp, require_mode=None)
    for rx, k, f in fc[:40]:
        tel.feed(k, f, rx)
    p.start(200)
    tk = p.tick(200)
    assert abs(tk.row["x"]) < 0.1 and sp.pos == (0.0, 0.0, -1.0)
    # the old loop, and laws that run side by side
    s = State(0.0, (0.5, 0.0, -1.0), (0.0, 0.0, 0.0), 0.0, 0.0, 0.0, (0.0, 0.0, 0.0))
    ref = PDPositionController(0.5).step(s, sp, 0.02)
    for first, other in (("bad", "pd"), ("pd", "bad")):
        mg = LawManager({"bad": Spoils(0.5), "pd": PDPositionController(0.5)}, first, shadow=(other,))
        out = {first: mg.step(s, sp, 0.02), **mg.shadow_out}
        assert out["pd"] == ref and s.pos == (0.5, 0.0, -1.0) and sp.pos == (0.0, 0.0, -1.0)
    src = (SIM / "client" / "outer_loop.py").read_text(encoding="utf-8")
    assert "law.step(replace(s), replace(sp), dt)" in src


def test_a_failing_active_law_leaves_no_old_command_of_the_others():
    class Fails(PDPositionController):
        def step(self, s, sp, dt):
            raise ValueError("no")
    s = State(0.0, (0.5, 0.0, -1.0), (0.0, 0.0, 0.0), 0.0, 0.0, 0.0, (0.0, 0.0, 0.0))
    mg = LawManager({"a": Fails(0.5), "b": PDPositionController(0.5)}, "a", shadow=("b",))
    for x in (0.1, 0.4):
        refused(ValueError, mg.step, s, Setpoint((x, 0.0, -1.0), 0.0), 0.02, text="no")
        assert mg.shadow_out["b"] == PDPositionController(0.5).step(s, Setpoint((x, 0.0, -1.0), 0.0), 0.02)


if __name__ == "__main__":
    tests = [(k, f) for k, f in sorted(globals().items()) if k.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok  {name}")
        except Exception as e:                                       # noqa: BLE001
            import traceback
            failed += 1
            print(f"FAIL {name}: {e!r}")
            traceback.print_exc()
    print(f"{len(tests) - failed} passed" + (f", {failed} failed" if failed else ""))
    sys.exit(bool(failed))
