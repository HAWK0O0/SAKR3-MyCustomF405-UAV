"""Unit checks of the ground program (ground/) and of the mocap input (client/mocap_io.py), no SITL and no
hardware: frame conversion, bad mocap data, session files and a crash, exact replay, that nothing can be
transmitted, status and checklist, the simulated hardware end to end.

    python sim/tests/test_unit_groundapp.py            Linux or Windows; without pymavlink some tests are skipped
"""
from __future__ import annotations

import ast
import json
import math
import os
import re
import shutil
import socket
import subprocess
import sys
import time
from pathlib import Path
from unittest import SkipTest as Skip

SIM = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(SIM), str(SIM / "tests")]

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from client.controller import Command  # noqa: E402
from client.mocap_io import (FrameMap, MocapInput, ReplaySource, SimSource, UdpSource, euler_to_quat,  # noqa: E402
                             parse_frame, quat_rotate)
from client.state_source import MocapState  # noqa: E402
from client.telemetry import quat_to_euler  # noqa: E402
from ground import bridge_nokov, cli, config, now_ms, session, simworld  # noqa: E402
from ground.checks import Collector, _quietest, evaluate  # noqa: E402
from ground.link import LEVELS, MavLink, WireLock, WriteRefused, load  # noqa: E402
from ground.live import FastClock, Live  # noqa: E402
from ground.replay import compare, law_difference, messages, replay  # noqa: E402
from ground.status import Monitor  # noqa: E402

TMP = SIM / "_tmp" / f"test_groundapp_{os.getpid()}"
GROUND = SIM / "ground"


def raises(exc, fn, *a, text="", **k):
    try:
        fn(*a, **k)
    except exc as e:
        assert text in str(e), e
        return
    raise AssertionError(f"{exc.__name__} not raised")


def folder(name: str) -> Path:
    shutil.rmtree(TMP / name, ignore_errors=True)
    TMP.mkdir(parents=True, exist_ok=True)
    return TMP / name


# ---------------------------------------------------------------- rotations
def R(q) -> np.ndarray:
    return np.array([quat_rotate(q, e) for e in np.eye(3)]).T


def Rz(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1]])


def Rx(deg):
    a = math.radians(deg)
    return np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])


def Ry(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])


def quat_of(m) -> tuple:
    """Rotation matrix to quaternion, independent of the code under test (trace form, w > 0)."""
    w = math.sqrt(max(0.0, 1 + np.trace(m))) / 2
    return (w, (m[2, 1] - m[1, 2]) / (4 * w), (m[0, 2] - m[2, 0]) / (4 * w), (m[1, 0] - m[0, 1]) / (4 * w))


def test_conversion_of_poses_one_can_picture():
    """Z-up mocap, body created level with the nose along +X. Mocap rotations are right-handed about its
    axes; ours about x forward, y right, z down."""
    f = FrameMap()
    deg = lambda q: [round(math.degrees(v), 6) for v in quat_to_euler(q)]                      # noqa: E731
    p, q = f.pose((1.0, 2.0, 3.0), (1.0, 0.0, 0.0, 0.0))
    assert p == (1.0, -2.0, -3.0) and deg(q) == [0, 0, 0]
    assert deg(f.pose((0, 0, 0), quat_of(Rz(90)))[1]) == [0, 0, -90]        # seen from above to the left: yaw falls
    assert deg(f.pose((0, 0, 0), quat_of(Rx(20)))[1]) == [20, 0, 0]         # left side up = right side down: roll +
    assert deg(f.pose((0, 0, 0), quat_of(Ry(-15)))[1]) == [0, 15, 0]        # about +Y (left), -15: nose up = pitch +
    # nose along mocap +Y when the body was created: its identity pose is a vehicle that looks to the left
    g = FrameMap(body_yaw_deg=-90)
    assert deg(g.pose((0, 0, 0), (1.0, 0.0, 0.0, 0.0))[1]) == [0, 0, -90]
    # markers 0.1 m above the centre, vehicle rolled right by 90: the centre lies to the left of the markers
    h = FrameMap(marker_to_centre_m=(0.0, 0.0, 0.1))
    assert np.allclose(h.pose((0, 0, 1.0), quat_of(Rx(90)))[0], (0.0, -0.1, -1.0))
    raises(ValueError, FrameMap, ("x", "y", "-z"), text="left-handed")
    raises(ValueError, FrameMap, ("x", "x", "z"), text="not a rotation")
    raises(ValueError, FrameMap, ("x", "-y", "up"), text="is not one of")


def test_conversion_against_composed_matrices():
    rng = np.random.default_rng(3)
    for axes, A in ((("x", "-y", "-z"), np.diag([1, -1, -1])), (("x", "z", "-y"), np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0]])),
                    (("-y", "-x", "-z"), np.array([[0, -1, 0], [-1, 0, 0], [0, 0, -1]]))):
        for _ in range(50):
            yaw0, lever, origin = rng.uniform(-180, 180), rng.uniform(-0.2, 0.2, 3), rng.uniform(-2, 2, 3)
            f = FrameMap(axes, origin, yaw0, lever)
            rpy = rng.uniform((-1.0, -1.0, -3.1), (1.0, 1.0, 3.1))
            veh = Rz(math.degrees(rpy[2])) @ Ry(math.degrees(rpy[1])) @ Rx(math.degrees(rpy[0]))      # body -> loop
            pos = rng.uniform(-3, 3, 3)
            body = veh @ Rz(yaw0).T                               # rigid body -> loop
            raw_r = A.T @ body @ A                                # what the mocap reports, body axes = mocap axes at creation
            if 1 + np.trace(raw_r) < 1e-3:
                continue
            raw_p = A.T @ (pos - veh @ lever) + origin
            p, q = f.pose(tuple(raw_p), quat_of(raw_r))
            assert np.allclose(p, pos) and np.allclose(quat_to_euler(q), rpy) and np.allclose(R(q), veh)
            p2, q2 = f.raw(tuple(pos), q)                         # and back
            assert np.allclose(p2, raw_p) and np.allclose(R(q2), raw_r)


# ---------------------------------------------------------------- mocap input
def packet(k, **over):
    return {"frame": k, "t_ms": 1e4 + 10.0 * k, "latency_ms": 5.0, "id": 1, "name": "SAKR3", "tracked": True,
            "pos_mm": [100.0 + 0.1 * k, 0.0, 1000.0], "quat_xyzw": [0.0, 0.0, 0.0, 1.0], **over}


def test_units_orders_and_unreadable_frames():
    a = parse_frame(packet(1), 0.0)
    b = {**packet(1), "pos_m": [0.1001, 0.0, 1.0], "quat_wxyz": [1.0, 0.0, 0.0, 0.0], "vel_m_s": [0.1, 0.2, 0.3]}
    del b["pos_mm"], b["quat_xyzw"]
    assert np.allclose(a.pos, parse_frame(b, 0.0).pos) and a.quat == parse_frame(b, 0.0).quat == (1.0, 0.0, 0.0, 0.0)
    assert parse_frame(b, 0.0).vel == (0.1, 0.2, 0.3) and parse_frame(packet(1, vel_mm_s=[1e3, 0, 0]), 0.0).vel[0] == 1.0
    assert math.isnan(parse_frame(packet(1, pos_mm=[None, 0, 0]), 0.0).pos[0])
    for bad in (math.nan, math.inf):                             # no time and no latency, not a broken clock for the whole session
        a = parse_frame(packet(1, t_ms=bad, latency_ms=bad), 0.0)
        assert a.src_ms is None and a.latency_ms is None
        m = MocapInput({"body_id": 1})
        m.feed(packet(1, t_ms=bad), 1e5), m.feed(packet(2), 1e5 + 10)
        assert all(math.isfinite(s.t_ms) for _, s in m._queue) and m.count["used"] == 2
    m = MocapInput({"body_id": 1})
    for bad in ("{not json", "[1, 2]", {"frame": 1}, packet(1, pos_mm=[1, 2]), packet(1, pos_m=[0, 0, 1]), packet(1, quat_xyzw="abc"),
                {**packet(1), "frame": "x"}, 7, packet(1, id=["SAKR3"]), packet(1, id={"n": 1}), "[" * 200_000):
        assert m.feed(bad, 1.0) is None
    assert m.count["bad_packet"] == 11 and m.count["used"] == 0
    raises(ValueError, MocapInput, {"bodyid": 1}, text="unknown")
    raises(ValueError, MocapInput, {"clock": "gps"}, text="clock")


def test_every_kind_of_bad_frame_is_refused_and_counted():
    m = MocapInput({"body_id": 1})
    feed = lambda k, **o: m.feed(packet(k, **o), 1e5 + 10.0 * k)                                # noqa: E731
    assert feed(1) and feed(2)
    cases = [("duplicate", 2, {}), ("out_of_order", 1, {}), ("untracked", 3, {"tracked": False}), ("nan", 4, {"pos_mm": [math.nan, 0, 0]}),
             ("nan", 5, {"quat_xyzw": [None, 0, 0, 1]}), ("zero", 6, {"pos_mm": [0, 0, 0]}), ("bad_quat", 7, {"quat_xyzw": [0, 0, 0, 0]}),
             ("other_body", 8, {"id": 2, "name": "wand"}), ("out_of_range", 9, {"pos_mm": [4e5, 0, 0]})]
    for why, k, over in cases:
        n = m.count[why]
        assert feed(k, **over) is None and m.count[why] == n + 1, why
    assert feed(10) and m.count["lost"] == 1                     # number 8 was never seen of our body
    assert feed(14) and m.count["lost"] == 4 and m.bodies == {1: "SAKR3", 2: "wand"}
    same = [feed(20 + i, pos_mm=[1.0, 2.0, 3.0]) for i in range(15)]           # the last pose sent again and again
    assert all(same[:10]) and not any(same[10:]) and m.count["frozen"] == 5 and m.reject == "frozen"
    assert feed(40) and m.reject is None
    assert len(m.poll(1e9)) == m.count["used"] == 2 + 2 + 10 + 1


def test_a_restarted_source_is_noticed_and_followed():
    for old, new, t_new in ((5000, 1, 0.0), (50, 1, 1e4 - 2e3), (50, 1, None)):     # far back; time back; only a little back
        m = MocapInput({"body_id": 1})
        for k in range(old - 30, old):
            m.feed(packet(k), 1e5 + 10.0 * k)
        rx0, used = 1e5 + 10.0 * old, m.count["used"]
        for i in range(40):
            p = packet(new + i)
            p["t_ms"] = None if t_new is None else t_new + 10.0 * i
            m.feed(p, rx0 + 10.0 * i)
        assert m.count["source_resets"] == 1 and m.count["used"] - used >= 30, (old, dict(m.count))
        assert abs(m.last["t_ms"] - (rx0 + 390 - 5)) < 1e-6      # the new clock is mapped, not the old one


def test_capture_time_from_the_source_survives_late_and_bunched_frames():
    rng = np.random.default_rng(1)
    err, vel = {}, {}
    for clock in ("source", "latency"):
        m = MocapInput({"body_id": 1, "clock": clock})
        st = MocapState(m, {"velocity": "diff_lpf", "vel_cutoff_hz": 10.0, "extrapolate": True, "max_jump_m": 0.15}, 0.15)
        rng, e, v, last = np.random.default_rng(1), [], [], 0.0
        for k in range(600):
            t = 2e5 + 10.0 * k                                   # true capture; 0.7 m/s along x
            rx = max(t + 5 + rng.exponential(1.0), last)
            if 300 <= k < 304:                                   # this computer was busy: four frames read in one go
                rx = 2e5 + 3040 + 5.0 + 0.01 * (k - 300)
            last = rx
            smp = m.feed(packet(k, pos_mm=[7.0 * k, 0.0, 1000.0]), rx)
            e.append(smp.t_ms - t)
            if k not in (300, 301, 302):                         # no step in between: they are all there at the next one
                rd = st.step(rx)
                if k > 200:
                    v.append(rd.vel[0] - 0.7)
        err[clock], vel[clock] = max(e[100:]) - min(e[100:]), max(map(abs, v))
    assert err["source"] < 0.1 < 1.0 < err["latency"] and vel["source"] < 0.005 and vel["latency"] < 0.5, (err, vel)
    late = MocapInput({"body_id": 1, "clock": "latency"})        # several frames with one stamp: only the newest counts
    for k in range(5):
        late.feed(packet(k), 3e5 + 0.02 * k)
    assert [round(s.pos[0], 4) for s in late.poll(1e9)] == [0.1004] and late.count["bunched"] == 4
    m = MocapInput({"body_id": 1, "default_latency_ms": 8.0})
    assert m.feed(packet(1, latency_ms=None), 1e5).t_ms == 1e5 - 8 and m.count["no_latency"] == 1


def test_a_time_stamp_that_is_not_in_ms_is_noticed():
    def run(unit, pause=False, seconds=21):
        rng, m, last = np.random.default_rng(1), MocapInput({"body_id": 1, "clock": "source"}), 0.0
        for k in range(100 * seconds):
            if k % 50 == 7:                                      # some are lost
                continue
            rx = max(2e5 + 10.0 * k + 5 + rng.exponential(6.0), last)
            if pause and 490 <= k < 590:                         # this computer stood still for a second
                rx = 2e5 + 5_905.0
            last = rx
            m.feed(packet(k, t_ms=unit * (1e4 + 10.0 * k)), rx)
        return m
    for unit in (1.0, 1.0001):                                   # clocks of two computers differ by far less than 0.01 %
        for pause in (False, True):
            m = run(unit, pause)
            assert abs(m.clock_rate - unit) < 2e-3 and m.count["clock_off"] == 0, (unit, pause, m.clock_rate)
    for unit in (1e3, 1e4, 1e-3, 1.03):                          # us, 100 ns, s, frames counted at the wrong rate
        m = run(unit)
        assert abs(m.clock_rate / unit - 1) < 2e-3 and m.count["clock_off"] >= 2, (unit, m.clock_rate)
    assert run(1e3, seconds=9).clock_rate is None


def test_udp_replay_and_the_nokov_skeleton():
    src = UdpSource(0, now_ms)
    out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    out.sendto(json.dumps(packet(1)).encode() + b"\n" + json.dumps(packet(2)).encode() + b"\n", src.address)
    out.sendto(b"garbage {\n", src.address)
    t0, got = time.perf_counter(), []
    while len(got) < 3 and time.perf_counter() - t0 < 2:
        got += src.read(now_ms())
    assert [g[1] if isinstance(g[1], str) else g[1]["frame"] for g in got] == [1, 2, "garbage {"] and got[0][0] <= now_ms()
    out.sendto(b"[" * 60_000, src.address)                       # nested too deep for the parser
    t0 = time.perf_counter()
    while not (got := src.read(now_ms())) and time.perf_counter() - t0 < 2:
        pass
    assert len(got) == 1 and got[0][1] == "[" * 500
    src.close()
    r = ReplaySource([[10.0, packet(1)], [20.0, packet(2)], [30.0, packet(3)]])
    assert len(r.read(5.0)) == 0 and len(r.read(20.0)) == 2 and len(r.read(99.0)) == 1
    raises(NotImplementedError, bridge_nokov.NokovClient, "10.1.1.198", text="not written yet")
    assert bridge_nokov.main(["--to", "127.0.0.1:1"]) == 2
    raw = json.loads(bridge_nokov.line(7, 1.5, 4.0, 3, "SAKR3", (1, 2, 3), (0, 0, 0, 1), True, (4, 5, 6)))
    fr = parse_frame(raw, 0.0)
    assert (fr.frame, fr.body, fr.pos, fr.vel) == (7, 3, (0.001, 0.002, 0.003), (0.004, 0.005, 0.006))


# ---------------------------------------------------------------- settings
def test_settings_are_strict_and_agree_with_the_simulation():
    cfg = config.load()
    for s, text in (("safety.fence=1", "unknown setting"), ("mocap.rate_hz=fast", "does not fit"), ("fc.source_system=255", "never")[:2], ("fc.system_id=255", "254"),
                    ("mocap.axes=[x, y, -z]", "left-handed"), ("laws.active=x", "laws.active"), ("task.name=x", "task.name"),
                    ("safety.fence_rect_m=[-1, 1, -0.3, 0.3]", "nothing left"), ("tasks.figure8={type: trajectory, duration_s: 20.0}", "duration_s"),
                    *((f"laws.hover_thrust={v}", "between 0 and 1") for v in ("0", "1", "1.2", "-0.5", "52", ".nan", "true", "null", "fc", "[0.5]"))):
        raises((ValueError, KeyError), config.load, None, [s], text="255" if "255" in s else text)
    assert config.load(None, ["laws.hover_thrust=0.52"])["laws"]["hover_thrust"] == 0.52
    assert config.load(None, ["mocap.body_id=7", "check.duration_s=5"])["mocap"]["body_id"] == 7
    load = lambda f: yaml.safe_load((SIM / "scenarios" / "indoor" / f).read_text(encoding="utf-8"))          # noqa: E731
    site = load("_site.yaml")
    for k, v in site["safety"].items():
        assert cfg["safety"][k] == v, k
    for name, f in (("hover", "t1_hover"), ("height", "t2_height"), ("circle", "t3_circle"), ("figure8", "t4_figure8")):
        t, mine = load(f + ".yaml")["task"], cfg["tasks"][name]
        assert mine["duration_s"] == t["duration_s"], name
        for k, v in (t.get("trajectory") or {"steps": t.get("steps")}).items():
            assert mine.get(k, 0.0) == v, (name, k)
    assert cfg["laws"]["hover_estimate"] == yaml.safe_load((SIM / "scenarios/defaults.yaml").read_text(encoding="utf-8"))["controller"]["hover_estimate"]
    parm = dict(line.split()[:2] for line in (SIM / "params" / "outer_loop.parm").read_text(encoding="utf-8").splitlines()
                if line.strip() and not line.startswith("#"))
    assert {k: float(v) for k, v in parm.items()} == {k: float(v) for k, v in cfg["fc"]["params"].items()}


def test_placeholders_are_marked_in_both_places():
    """The list at the end of site.yaml against the word PLACEHOLDER in the comments next to the values."""
    marked, section, last = set(), None, None
    for line in (GROUND / "site.yaml").read_text(encoding="utf-8").splitlines():
        if m := re.match(r"(\w+):", line):
            section, last = m.group(1), None
        elif m := re.match(r"  (\w+):", line):
            last = m.group(1)
        if "PLACEHOLDER" in line and last:
            marked.add(f"{section}.{last}")
    assert marked == set(config.load()["placeholders"]), marked ^ set(config.load()["placeholders"])


# ---------------------------------------------------------------- simulated flights
class Script:
    """In the place of the page: presses buttons at given times [(t_s, text)]. got: what the page received."""

    def __init__(self, presses):
        self.todo, self.n, self.got = list(presses), 0, []

    def publish(self, msg):
        self.got.append(json.loads(json.dumps(msg, allow_nan=False)))

    def take_commands(self):
        self.n += 1
        out = [text for t, text in self.todo if t <= (self.n - 1) * 0.02]
        self.todo = self.todo[len(out):]
        return out


class Altered:
    """A mocap source whose frames are changed on the way: change(raw) -> raw."""
    fd = None

    def __init__(self, src, change):
        self.src, self.change, self.close = src, change, src.close

    def read(self, now_ms):
        return [(rx, self.change(raw)) for rx, raw in self.src.read(now_ms)]


def fly(name, seconds, mode="shadow", faults="typical", sets=(), auto=True, bench=False, seed=1, sim_sets=(), hook=None, presses=(), change=None,
        save=True):
    cfg = config.load(None, sets)
    clk = FastClock(5_000.0)
    _, link, src = simworld.make(config.load(None, sim_sets), clk.now(), faults, seed, bench)
    src = Altered(src, change) if change else src
    f = folder(name)
    lv = Live(cfg, mode, link, src, folder=f if save else None, view=Script(presses), clock=clk, auto=auto, log=lambda s: None)
    if hook:
        lv.on_row.append(lambda now, row: hook(lv, now, row))
    lv.run(seconds)
    return lv, f


def test_simulated_flight_end_to_end_and_exact_replay():
    lv, f = fly("fly", 75, faults="demo")
    ses = session.read(f)
    ticks, man = ses["ticks"], ses["manifest"]
    assert man["closed"] and not ses["damaged"] and man["counts"] == {"ticks": len(ticks), "fc": len(ses["fc"]),
                                                                      "mocap": len(ses["mocap"]), "events": len(ses["events"])}
    assert [p for p in dict.fromkeys(r["phase"] for r in ticks)] == ["wait", "align", "hold", "run"]
    run = [r for r in ticks if r["phase"] == "run"]
    err = [math.dist((r["x"], r["y"], r["z"]), (r["sp_x"], r["sp_y"], r["sp_z"])) for r in run if r["mc_age_ms"] < 50]
    assert len(run) == 2600 and np.median(err) < 0.1
    assert not any(r["sent"] for r in ticks) and all(math.isnan(r["cmd_thrust"]) for r in ticks if r["phase"] in ("wait", "align"))
    assert all(0.3 < r["shadow_pd_noff_thrust"] < 0.8 for r in run) and all(r["law"] == "pd" for r in run)
    assert all(math.isnan(r["shadow_pd_thrust"]) for r in run)                # the active law is in cmd_*
    s = man["summary"]["mocap"]
    assert s["source_resets"] == 1 and all(s[k] > 0 for k in ("bad_packet", "other_body", "duplicate", "out_of_order", "untracked", "nan", "zero", "frozen"))
    said = [t for _, kind, t in ses["events"] if kind in ("warn", "mode", "limit")]
    for text in ("no message from the flight controller", "cannot be used: marked as lost", "cannot be used: all zero", "LOITER -> ALT_HOLD, not by this program",
                 "a law in control would be stopped here"):
        assert any(text in t for t in said), text
    core, rows = replay(ses)
    c = compare(ticks, rows)
    assert c["max_diff"] == 0.0 and c["differing_rows"] == 0, c
    bad = [dict(r) for r in rows]
    bad[100]["cmd_roll"] = bad[100]["x"] = 1.0
    assert compare(ticks, bad)["differing_rows"] == 1                         # the comparison does see a difference
    _, other = replay(ses, law="pd_noff")
    d = law_difference(other, ticks)
    assert d["cmd_roll"]["max"] > 1.0 and any(r["law"] == "pd_noff" for r in other)
    run2 = [r for r in other if r["phase"] == "run"]
    assert max(abs(a["cmd_thrust"] - b["shadow_pd_noff_thrust"]) for a, b in zip(run2[50:], run[50:])) < 1e-7     # the same law (as float32)
    msgs = messages(ses)
    assert msgs[0]["k"] == "hello" and msgs[0]["replay"] and sum(m["k"] == "s" for m in msgs) == len(ticks) // 2 + len(ticks) % 2
    assert sum(m["k"] == "plan" for m in msgs) == 1 and json.dumps(msgs, allow_nan=False)


def test_laws_are_switched_only_while_holding():
    _, f = fly("switch", 24, auto=False, presses=((2, "go"), (12, "engage"), (14, "select pd_noff"), (14.5, "select nothing"), (15, "go"),
                                                  (20, "select pd"), (21, "stop"), (22, "jump"), (22, "mark a note")))
    ses = session.read(f)
    asked, no = ([t for _, k, t in ses["events"] if k == kind] for kind in ("command", "refused"))
    assert len(asked) == 9 and len(no) == 4
    for a, b in zip(no, ("go: only from hold", "select nothing: unknown", "select pd: switching is locked while the reference moves", "jump: unknown")):
        assert a.startswith(b), a
    laws = list(dict.fromkeys(r["law"] for r in ses["ticks"]))
    assert laws == ["", "pd", "pd_noff"] and compare(ses["ticks"], replay(ses)[1])["max_diff"] == 0.0
    ticks = ses["ticks"]
    i = next(i for i, r in enumerate(ticks) if r["law"] == "pd_noff")
    assert abs(ticks[i]["cmd_roll"] - ticks[i - 1]["cmd_roll"]) < math.radians(0.5)      # faded in


def test_the_weighed_mass_reaches_only_a_law_that_asks():
    entry = "laws.list={pd: {law: pd}, heavy: {law: 'test_unit_groundapp:_Heavy'}}"
    raises(ValueError, fly, "mass", 1, sets=[entry], text="needs the weighed mass")                  # nobody has weighed it yet
    assert not (TMP / "mass").exists()
    weighed = "vehicle.weighed_mass={value_kg: 1.42, source: 'scale, 2027-01-10'}"
    lv, _ = fly("mass", 1, sets=[entry, weighed])
    assert lv.core.law_info["heavy"]["inputs"]["mass_kg"]["value_kg"] == 1.42 and "mass_kg" not in lv.core.law_info["pd"]["inputs"]
    raises(ValueError, config.load, None, [weighed, "vehicle.weighed_mass.value_kg=1.5"], text="source")            # not with the old source
    raises(ValueError, config.load, None, ["vehicle.weighed_mass.source=scale"], text="value_kg is missing")
    raises(KeyError, config.load, None, ["vehicle.weighed_mass.kg=1.5"], text="unknown setting")


class _Heavy:
    WANTS = ("mass_kg",)

    def __init__(self, hover_thrust, mass_kg):
        self.u = Command(0.0, 0.0, 0.0, hover_thrust)

    def step(self, state, setpoint, dt):
        return self.u


class _Fails(_Heavy):
    WANTS = ()

    def __init__(self, hover_thrust):
        super().__init__(hover_thrust, None)
        self.n = 0

    def step(self, state, setpoint, dt):
        self.n += 1
        return self.u if self.n <= 100 else 1 / 0


def test_no_command_of_a_law_that_was_not_run_is_recorded():
    lv, f = fly("fails", 22, sets=["laws.active=bad", "laws.list={bad: {law: 'test_unit_groundapp:_Fails'}, pd: {law: pd}}"])
    rows = [r for r in session.read(f)["ticks"] if r["fault"]]
    assert len(rows) > 200 and all(math.isnan(r["cmd_thrust"]) for r in rows)
    assert len({r["shadow_pd_roll"] for r in rows}) > 0.9 * len(rows)         # the other law goes on, nothing old is repeated
    row = lv.core.tick(lv.core.row["ground_ms"] + 20)
    assert math.isfinite(row["shadow_pd_roll"])
    lv.core.tel.att = None                                                    # the FC was restarted: no state, no law is run
    assert math.isnan(lv.core.tick(row["ground_ms"] + 20)["shadow_pd_roll"])


def test_engaging_without_what_a_law_needs_is_refused():
    press = [(1.5, "engage")]                                                 # on the floor, motors off: no hover thrust
    lv, _ = fly("refuse", 4, auto=False, presses=press)
    assert lv.core.phase == "wait" and any(k == "refused" and "hover thrust" in t for _, k, t in lv.core.events)
    lv, _ = fly("bench", 4, auto=False, presses=press, sets=["laws.hover_thrust=0.52"], bench=True)
    assert lv.core.phase == "hold" and any("leaves the height limits" in p for p in lv.core.engaged["problems"])


# ---------------------------------------------------------------- session files
def test_a_killed_program_loses_at_most_a_second():
    f = folder("crash")
    p = subprocess.Popen([sys.executable, "-m", "ground", "sim", "--out", str(f), "--no-view", "--quiet", "--duration", "60"], cwd=SIM,
                         stdout=subprocess.DEVNULL)
    t0 = time.perf_counter()
    while not (f / "ticks.csv.gz").exists() and time.perf_counter() - t0 < 30:
        time.sleep(0.05)
    time.sleep(4.0)
    end = now_ms()                                                            # the same clock in every process
    p.kill()
    p.wait()
    ses = session.read(f)
    assert not ses["manifest"]["closed"] and len(ses["ticks"]) > 100
    for k, ms in (("ticks", ses["ticks"][-1]["ground_ms"]), ("fc", ses["fc"][-1][0]), ("mocap", ses["mocap"][-1][0])):
        assert end - ms < 1_000.0, (k, end - ms)
    assert compare(ses["ticks"], replay(ses)[1])["max_diff"] == 0.0
    import gzip
    assert len(gzip.open(f / "ticks.csv.gz", "rt").readlines()) == len(ses["ticks"]) + 1     # any gzip reader takes it
    with open(f / "fc.jsonl.gz", "r+b") as g:                                  # a power cut in the middle of a write
        g.truncate((f / "fc.jsonl.gz").stat().st_size - 40)
    cut = session.read(f)
    assert cut["damaged"] == ["fc.jsonl.gz"] and 0 < len(ses["fc"]) - len(cut["fc"]) < 170


def test_inputs_are_written_before_the_steps_made_of_them():
    w = session.SessionWriter(folder("order"), {"mode": "record"})
    w._f["mocap"].close()                                                     # the program ends at this file
    w.fc(1.0, "HEARTBEAT", {}), w.mocap({}, 2.0), w.tick({"ground_ms": 3.0})
    w.close()
    s = session.read(w.dir)
    assert w.error and not s["manifest"]["closed"] and len(s["fc"]) == 1 and not s["ticks"]


def test_a_disk_that_takes_only_a_part_ends_the_recording():
    class Full:
        def __init__(self, f):
            self.f, self.fileno, self.close = f, f.fileno, f.close

        def write(self, raw):
            return self.f.write(raw[:len(raw) // 2])
    w = session.SessionWriter(folder("part"), {"mode": "record"})
    w._f["mocap"] = Full(w._f["mocap"])
    w.fc(1.0, "HEARTBEAT", {}), w.mocap({}, 2.0), w.tick({"ground_ms": 3.0})
    w.close()
    s = session.read(w.dir)
    assert "No space" in w.error and not s["manifest"]["closed"] and len(s["fc"]) == 1 and not s["ticks"]


def test_a_recording_that_stops_is_shown_and_ends_with_an_error():
    said = []

    def hook(lv, now, row):
        lv.log = said.append
        if len(lv.view.got) and lv.core.row["t"] >= 2 and not lv.writer.error:
            lv.writer._f["fc"].close()                                        # in the place of a full disk
            while not lv.writer.error:
                time.sleep(0.01)
    lv, f = fly("full", 6, mode="record", hook=hook)
    states = [m for m in lv.view.got if m["k"] == "st"]
    assert all(any(w["id"] == "recording" for w in m["warnings"]) for m in states[-15:]) and not states[0]["warnings"]
    assert any(m["k"] == "ev" and "RECORDING STOPPED" in m["text"] for m in lv.view.got)
    assert any(s.startswith("  [") and "RECORDING STOPPED" in s for s in said) and "NOT COMPLETE" in said[-1]     # shown with --quiet as well
    man = session.read(f)["manifest"]
    assert not man["closed"] and "closed file" in man["write_error"] and lv.writer._q.empty()
    old, args = session.SessionWriter._csv, ["sim", "--fast", "--duration", "2", "--no-view", "--quiet", "--out"]
    assert cli.main([*args, str(folder("full2"))]) == 0

    def full(self, rows):
        raise OSError(28, "No space left on device")
    try:
        session.SessionWriter._csv = full
        assert cli.main([*args, str(folder("full3"))]) == 1
    finally:
        session.SessionWriter._csv = old


def test_numbers_come_back_bit_by_bit():
    w = session.SessionWriter(folder("bits"), {"mode": "record"})
    vals = {"a": 0.1 + 0.2, "b": math.nan, "c": math.inf, "d": np.float64(1 / 3), "n": 3, "reason": "x, \"y\"\nz", "fault": True}
    w.tick(dict(vals))
    w.event(1 / 3, "mark", "Zeile\u2028 zwei, \u4e2d\u6587")
    w.mocap("{garbage", 2 / 3)
    w.close()
    s = session.read(w.dir)
    r = s["ticks"][0]
    assert (r["a"], r["c"], r["d"], r["n"], r["reason"], r["fault"]) == (0.1 + 0.2, math.inf, 1 / 3, 3, vals["reason"], True) and math.isnan(r["b"])
    assert s["events"] == [[1 / 3, "mark", "Zeile\u2028 zwei, \u4e2d\u6587"]] and s["mocap"] == [[2 / 3, "{garbage"]]
    raises(FileNotFoundError, session.read, TMP, text="not a session folder")


# ---------------------------------------------------------------- nothing can be transmitted
WORDS = ("set_attitude_target", "set_position_target", "set_mode", "arducopter_arm", "param_set", "set_actuator", "manual_control", "rc_channels_override",
         "mission_", "takeoff", "motors_armed", "set_servo", "reboot_autopilot")
COMMANDERS = ("client/mav.py", "client/ground_loop.py", "client/outer_loop.py", "ground/bridge_sitl.py", "sakr3.py")
SENDERS = {                                                                   # the only files that may call a ..._send, and which
    "ground/link.py": {"heartbeat_send", "timesync_send", "command_long_send", "param_request_read_send"},
    "client/fc_link.py": {"heartbeat_send", "timesync_send", "command_long_send"},                          # command_long: message rates
    "ground/simworld.py": {"heartbeat_send", "attitude_send", "local_position_ned_send", "attitude_target_send", "sys_status_send", "statustext_send",
                           "timesync_send", "param_value_send", "autopilot_version_send"}}                  # what the simulated FC reports


def commands_in(name: str, source) -> list[str]:
    """What a python file (path below sim/, text) has to command a vehicle with. tools/make_package.py packs no such file."""
    nodes = list(ast.walk(ast.parse(source)))
    names = {n.attr for n in nodes if isinstance(n, ast.Attribute)} | {n.id for n in nodes if isinstance(n, ast.Name)}
    mods = {a.name for n in nodes if isinstance(n, ast.Import) for a in n.names}
    for n in nodes:
        if isinstance(n, ast.ImportFrom):
            base = ".".join(filter(None, [*Path(name).parts[:-1][:1 if n.level else 0], n.module]))
            mods |= {base, *(f"{base}.{a.name}" for a in n.names)}
    return sorted({n for n in names if any(w in n.lower() for w in WORDS)} | mods & {c[:-3].replace("/", ".") for c in COMMANDERS}
                  | {n for n in names if n.endswith("_send") and n != "_send"} - SENDERS.get(name, set()))


def test_no_code_for_commands_exists_in_the_program():
    """Nothing in ground/ names a way to command the vehicle, and running it loads no module that has one. The package
    for the site (tools/make_package.py) has no such file at all."""
    packed = not (SIM / "client/mav.py").exists()
    for p in sorted(p for d in (("ground", "client", "analysis", "runner") if packed else ("ground",)) for p in (SIM / d).glob("*.py")):
        name = p.relative_to(SIM).as_posix()
        if name not in COMMANDERS:                                            # bridge_sitl.py: a test tool for SITL, a process of its own
            source = p.read_text(encoding="utf-8")
            assert not commands_in(name, source), (name, commands_in(name, source))
            assert packed or not re.search(r"^\s*(from|import) runner", source, re.M), name
    code = ("import sys; from ground.cli import main; main(['sim','--fast','--duration','3','--no-view','--quiet','--out',r'%s']); "
            "print([m for m in ('client.mav','client.ground_loop','client.outer_loop','runner.run') if m in sys.modules])" % folder("modules"))
    out = subprocess.run([sys.executable, "-c", code], cwd=SIM, capture_output=True, text=True, check=True).stdout
    assert out.strip().splitlines()[-1] == "[]", out
    assert LEVELS == ("silent", "telemetry")
    for level in ("control", "all", ""):
        raises(ValueError, MavLink, config.load()["fc"], level, text="only receives")
        raises(ValueError, WireLock, None, level)
    subs = next(a for a in cli._parser()._actions if a.dest == "cmd").choices
    offered = {str(w) for p in subs.values() for a in p._actions for w in [*a.option_strings, *(a.choices or ())]} | set(subs)
    assert "--telemetry" in offered and not [w for w in offered if re.search("control|arm|send|tx|land|fly|param(?!s)", w)], offered


def test_the_package_holds_nothing_that_commands_the_vehicle():
    if not (SIM / "tools/make_package.py").exists():
        raise Skip("this is the package")
    from tools import make_package as mp
    for name in COMMANDERS:
        assert commands_in(name, (SIM / name).read_text(encoding="utf-8")), name
        raises(SystemExit, mp.refuse_commands, {"ground/core.py": b"x = 1", name: (SIM / name).read_bytes()}, text=name)
    raises(SystemExit, mp.refuse_commands, {"client/new.py": b"def f(m):\n    m.mav.command_long_send(1, 1, 400, 0, 1, 0, 0, 0, 0, 0, 0)"}, text="client/new.py")
    try:
        data = mp.files()
    except (OSError, subprocess.CalledProcessError) as e:
        raise Skip(f"no git here: {e}")
    assert "ground/link.py" in data and "client/fc_link.py" in data and not set(COMMANDERS) & set(data)
    mp.refuse_commands(data)


def test_every_message_of_the_dialect_is_refused_except_requests_for_data():
    try:
        mavutil = load()
    except ImportError:
        raise Skip("no pymavlink")
    from client.fc_link import TxBlocked
    M = mavutil.mavlink
    ears = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    ears.bind(("127.0.0.1", 0))
    ears.settimeout(0.3)
    fc = {**config.load()["fc"], "address": f"udpout:127.0.0.1:{ears.getsockname()[1]}"}

    def blank(cls):
        """A message of this class with zeros in every field."""
        import inspect
        args = []
        for name in list(inspect.signature(cls.__init__).parameters)[1:]:
            i = cls.fieldnames.index(name)
            kind, n = cls.fieldtypes[i], cls.array_lengths[cls.ordered_fieldnames.index(name)]
            args.append((b"" if n else b"\0") if kind == "char" else [0] * n if n else 0)
        return cls(*args)

    def through(link):
        ok, total = set(), 0
        for mid, cls in sorted(M.mavlink_map.items()):
            msg = blank(cls)
            buf = msg.pack(M.MAVLink(None, srcSystem=245))
            total += 1
            for send in (lambda: link.m.mav.send(msg), lambda: link.m.write(buf)):     # pymavlink's way, and straight to the port
                try:
                    send()
                    ok.add(cls.msgname)
                except (TxBlocked, WriteRefused):
                    pass
        for cmd in range(0, 65535, 1 if link.level == "telemetry" else 97):
            buf = M.MAVLink_command_long_message(1, 1, cmd, 0, 0, 0, 0, 0, 0, 0, 0).pack(M.MAVLink(None, srcSystem=245))
            if link.lock.allows(buf):
                ok.add(cmd)
        return ok, total

    for level, params, expect in (("silent", False, set()), ("telemetry", False, {"HEARTBEAT", "TIMESYNC", 511}),
                                  ("telemetry", True, {"HEARTBEAT", "TIMESYNC", "PARAM_REQUEST_READ", 511, 512})):
        link = MavLink(fc, level, params, m=mavutil.mavlink_connection(fc["address"], source_system=fc["source_system"]))
        ok, total = through(link)
        assert total == len(M.mavlink_map) > 300 and ok == expect, (level, ok, total)
        for call in (lambda: link.m.mav.set_attitude_target_send(0, 1, 1, 0, [1, 0, 0, 0], 0, 0, 0, 0.5), lambda: link.m.set_mode(17),
                     lambda: link.m.arducopter_arm(), lambda: link.m.param_set_send("X", 1.0)):
            raises((TxBlocked, WriteRefused), call)
        n = 0
        while True:                                                           # what really left
            try:
                d = ears.recv(2048)
            except socket.timeout:
                break
            n += 1
            assert level == "telemetry" and d[5] == 245                       # our system id, never 255
        assert n == {0: 0, 3: 4, 5: 6}[len(expect)], (level, n)
        for k in range(200):
            link.upkeep(1e6 + 20.0 * k)
        heard = {}
        while True:
            try:
                d = ears.recv(2048)
            except socket.timeout:
                break
            mid = int.from_bytes(d[7:10], "little")
            heard[mid] = heard.get(mid, 0) + 1
        assert set(heard) == {0: set(), 3: {0, 76, 111}, 5: {0, 20, 76, 111}}[len(expect)], heard
        link.close()
    # a connection opened for MAVLink 1 that then hears MAVLink 2 gets a new, unguarded sender from pymavlink
    link = MavLink(fc, "telemetry", m=mavutil.mavlink_connection(fc["address"], source_system=fc["source_system"]))
    old, link.m.WIRE_PROTOCOL_VERSION = link.m.mav, "1.0"
    ears.sendto(M.MAVLink_heartbeat_message(2, 3, 81, 0, 4, 3).pack(M.MAVLink(None, srcSystem=1, srcComponent=1)), _address_of(link, ears))
    t0 = time.perf_counter()
    while not (got := link.read(now_ms())) and time.perf_counter() - t0 < 2:
        time.sleep(0.01)
    assert got[0][1] == "HEARTBEAT" and link.m.mav is not old
    raises(TxBlocked, link.m.mav.set_attitude_target_send, 0, 1, 1, 0, [1, 0, 0, 0], 0, 0, 0, 0.5)
    assert link.tx()["refused"] == {"SET_ATTITUDE_TARGET": 1, "at_the_wire": 0}
    link.close()
    ears.close()


def _address_of(link, ears):
    """Where the link's socket is bound: the first thing it sends tells."""
    link.upkeep(0.0)
    addr = ears.recvfrom(2048)[1]
    try:
        while True:
            ears.recv(2048)
    except socket.timeout:
        return addr


def test_a_connection_reset_while_sending_is_opened_again():
    try:
        load()
    except ImportError:
        raise Skip("no pymavlink")
    import struct
    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.bind(("127.0.0.1", 0))
    srv.listen(2)
    link = MavLink({**config.load()["fc"], "address": f"tcp:127.0.0.1:{srv.getsockname()[1]}"}, "telemetry")

    def opened(n):
        t0 = time.perf_counter()
        while link.opened < n and time.perf_counter() - t0 < 5:
            link.read(now_ms())
            time.sleep(0.01)
        return link.opened == n
    assert opened(1)
    peer = srv.accept()[0]
    link.upkeep(1.0)
    peer.settimeout(2)
    assert peer.recv(2048)[5] == 245                                          # opened by the program itself: our system id, not the default 255
    peer.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
    peer.close()                                                              # a reset, not seen by any read()
    time.sleep(0.1)
    for k in range(5):
        link.upkeep(1e6 + 1_000.0 * k)
    assert link.m is None and "tcp:" in link.error
    assert opened(2) and link.error is None
    link.close()
    srv.close()


def test_the_simulated_fc_talks_mavlink_to_another_process():
    try:
        load()
    except ImportError:
        raise Skip("no pymavlink")
    ears = [socket.socket(socket.AF_INET, socket.SOCK_DGRAM) for _ in range(2)]
    for s in ears:
        s.bind(("127.0.0.1", 0))
        s.settimeout(0.5)
    said = []
    simworld.serve(config.load(), 0.5, "none", 1, f"udpout:127.0.0.1:{ears[0].getsockname()[1]}", ears[1].getsockname(), now_ms, time.sleep, log=said.append)
    assert ears[0].recv(2048)[:1] == b"\xfd" and json.loads(ears[1].recv(2048))["id"] == 1 and "only requests" in said[-1]
    raises(ValueError, simworld.serve, config.load(), 0.5, "none", 1, "udpout:192.0.2.1:14550", ("127.0.0.1", 9), now_ms, time.sleep, text="this computer only")
    for s in ears:
        s.close()


def test_status_of_a_link_that_sends_only_heartbeats():
    from ground.core import Core
    said = []
    core = Core(config.load(), "record", emit=lambda ms, kind, text: said.append(text))
    mon = Monitor(core, mocap=False)
    core.start(0.0)
    for k in range(1000):
        now = 20.0 * k
        if k % 50 == 0 and k < 700:
            core.on_fc(now, "HEARTBEAT", {"mode": "LOITER", "armed": False})
        core.tick(now)
        if k % 10 == 0:
            mon.update(now)
    warned = [t for t in said if "over:" not in t and "LOITER" not in t and t != "start"]
    assert len(warned) == 2 and "nobody asked" in warned[0] and "no message from the flight controller for 3" in warned[1], warned
    why = mon.status["problems"]                                              # the page shows them in both languages
    assert any(p["en"] == "the FC's mode is not known (no heartbeat)" for p in why) and all(re.search("[\u4e00-\u9fff]", p["zh"]) for p in why), why


# ---------------------------------------------------------------- checklist
def test_checklist_passes_a_good_bench_and_names_wrong_axes():
    def bench(name, **k):
        found = []

        def hook(lv, now, row):
            if not found:
                found.append(Collector(lv.core))
                found[0].ask_moves(lambda s: None)
            found[0].on_row(now, row)
        lv, _ = fly(name, 42, mode="record", bench=True, hook=hook, **k)
        return {i.name: i for i in evaluate(lv.core, found[0])}
    good = bench("bench_ok")
    assert {i.verdict for i in good.values()} == {"ok"}, [i for i in good.values() if i.verdict != "ok"]
    assert good["FC messages lost"].placeholder and not good["FC attitude rate"].placeholder and not good["Battery"].placeholder
    up = bench("bench_yup", sim_sets=["mocap.axes=[x, z, -y]"])                 # calibrated with Y up, site.yaml says Z up
    assert up["Move by hand: forward"].verdict == "ok" and up["Move by hand: up"].verdict == "fail" == up["Move by hand: right"].verdict
    # the whole frame turned by 90 degrees: the moves are consistent in themselves, only the expected heading tells
    turned = bench("bench_turn", sim_sets=["mocap.axes=[-y, -x, -z]", "mocap.body_yaw_deg=-90.0"], sets=["mocap.offset_expect_deg=12.0"])
    assert turned["Move by hand: forward"].verdict == "ok" and turned["Heading FC - mocap"].verdict == "fail"
    nose = bench("bench_nose", sim_sets=["mocap.body_yaw_deg=90.0"])            # the body was created with the nose elsewhere
    assert nose["Move by hand: forward"].verdict == "fail" and "right or left" in nose["Move by hand: forward"].hint
    assert nose["Roll and pitch, FC and mocap"].verdict == "fail"
    nose = bench("bench_nose", sim_sets=["mocap.body_yaw_deg=25.0"])            # too little for the moves, not for the tilt
    assert nose["Move by hand: forward"].verdict == "ok" and nose["Roll and pitch, FC and mocap"].verdict == "fail"
    wrong = bench("bench_body", sets=["mocap.body_id=9"])
    assert wrong["Mocap body"].verdict == "fail" and wrong["Move by hand: up"].verdict == "not measured"


def checked(name, seconds, faults="none", asked=None, hook=None, **k):
    """(live, collector, checklist()) of a short time on the bench, not saved. asked: list that gets what the person is told."""
    box = []

    def on_row(lv, now, row):
        if not box:
            box.append(Collector(lv.core))
            if asked is not None:
                box[0].ask_moves(asked.append)
        box[0].on_row(now, row)
        if hook:
            hook(lv, now, row)
    simworld.FAULTS["own"] = {**simworld.FAULTS["none"], "events": faults} if isinstance(faults, list) else simworld.FAULTS[faults]
    try:
        lv, _ = fly(name, seconds, mode="record", faults="own", bench=True, hook=on_row, save=False, **k)
    finally:
        del simworld.FAULTS["own"]
    return lv, box[0], lambda: {i.name: i for i in evaluate(lv.core, box[0])}


def test_checklist_knows_every_id_the_fc_takes_for_a_ground_station():
    lv, _, items = checked("gcs", 2)
    for lo, hi, verdict in ((255, 0, "ok"), (245, 0, "fail"), (240, 255, "fail"), (240, 244, "ok"), (250, 255, "ok"), (240, 0, "ok"),
                            (245, None, "fail"), (240, None, "not measured"), (None, None, "not measured")):
        lv.core.params = {k: float(v) for k, v in (("MAV_GCS_SYSID", lo), ("MAV_GCS_SYSID_HI", hi)) if v is not None}
        assert items()["Not the FC's ground station"].verdict == verdict, (lo, hi)
    assert "MAV_GCS_SYSID_HI" in config.load()["fc"]["params_info"]           # otherwise it is never read


def test_checklist_judges_roll_and_pitch_each_where_it_is_tilted():
    lv, col, items = checked("tilt", 2)
    a = math.radians(20)
    right, up, up_mirrored, right_mirrored = (a, 0.0, a, 0.0), (0.0, a, 0.0, a), (0.0, a, 0.0, -a), (a, 0.0, -a, 0.0)
    for tilt, verdict in (([right] * 150 + [up] * 100, "ok"), ([right] * 150 + [up_mirrored] * 100, "fail"), ([right_mirrored] * 50 + [up] * 100, "fail"),
                          ([(a, 0.0, 0.87 * a, 0.48 * a)] * 50 + [up] * 100, "fail"), ([right] * 100 + [(0.0, a, -0.48 * a, 0.87 * a)] * 50, "fail"),   # nose 30 deg off
                          ([right] * 150, "not measured"), ([right] * 150 + [up_mirrored] * 5, "not measured"), ([right_mirrored] * 50, "fail"), ([], "not measured")):
        col.tilt = tilt
        assert items()["Roll and pitch, FC and mocap"].verdict == verdict, (verdict, items()["Roll and pitch, FC and mocap"])


def test_checklist_sees_time_stamps_and_latencies_that_cannot_be_right():
    name = "Mocap latency reported"
    for k, (change, verdict) in enumerate(((lambda r: r, "ok"), (lambda r: {**r, "latency_ms": 0.005}, "fail"), (lambda r: {**r, "latency_ms": 0}, "fail"),
                                           (lambda r: {**r, "latency_ms": -5.0}, "fail"), (lambda r: {**r, "latency_ms": None if r["frame"] % 10 == 0 else 5.0}, "fail"),
                                           (lambda r: {**r, "latency_ms": None}, "not measured"))):
        _, _, items = checked("latency", 3, change=change)
        assert items()[name].verdict == verdict, (k, items()[name])
    lv, _, items = checked("us", 16, faults="typical", change=lambda r: {**r, "t_ms": 1e3 * r["t_ms"]})
    got = items()
    assert got["Mocap clock"].verdict == "fail" and abs(lv.core.mocap.clock_rate - 1e3) < 2 and got["Mocap delay not reported"].verdict == "not measured"
    assert any(kind == "warn" and "not in ms" in text for _, kind, text in lv.core.events)
    _, _, items = checked("us", 16, change=lambda r: {**r, "t_ms": 1e3 * r["t_ms"]}, sets=["mocap.clock=latency"])
    assert items()["Mocap clock"].verdict == "warn"                           # not used then


def test_checklist_sees_silence_at_either_end():
    for faults, verdict in (([[5, 99, "outage", None]], "fail"), ([[0, 8, "outage", None]], "fail"), ([[0, 3, "outage", None]], "ok"), ([], "ok")):
        assert checked("silent", 12, faults=faults)[2]()["FC longest gap"].verdict == verdict, faults


def test_nobody_is_asked_to_carry_an_armed_vehicle():
    def hook(lv, now, row):
        lv.link.w.armed = row["t"] < 6
    said = []
    _, _, items = checked("armed", 10, asked=said, hook=hook)
    assert "motors are armed" in said[0] and said[1].startswith("now move it forward") and len(said) == 2, said
    assert items()["FC mode"].verdict == "fail" and "armed for a time" in items()["FC mode"].measured
    said.clear()
    checked("armed", 33, asked=said, hook=lambda lv, now, row: setattr(lv.link.w, "armed", row["t"] > 31))     # while it is tilted, after the moves
    assert "all three moves seen" in said[-2] and "motors are armed" in said[-1], said
    said.clear()
    _, _, items = checked("armed", 5, asked=said, hook=lambda lv, now, row: setattr(lv.link.w, "armed", True))
    assert len(said) == 1 and items()["FC mode"].verdict == "fail" and items()["Move by hand: forward"].verdict == "not measured"
    assert checked("armed", 2, hook=lambda lv, now, row: setattr(lv.link.w, "armed", True))[2]()["FC mode"].verdict == "ok"      # nobody carries it


def test_nobody_is_asked_to_carry_a_vehicle_that_may_have_been_armed():
    def hook(lv, now, row):
        lv.link.w.armed = row["t"] > 4                                        # not heard: the telemetry is gone since 3 s
        first.setdefault(len(said), row["t"])
    said, first = [], {}
    _, _, items = checked("silent", 20, faults=[[3, 99, "outage", None]], asked=said, hook=hook)
    assert said[-1].startswith("the flight controller is silent") and first[len(said)] < 7 and len(said) == 2, (said, first)
    assert items()["FC mode"].verdict == "not measured" and "silent for" in items()["FC mode"].measured
    said.clear()
    checked("silent", 12, faults=[[3, 5, "outage", None]], asked=said)          # heard again: it starts over
    assert said[0] == said[-1] and said[0].startswith("now move it forward") and len(said) == 3, said


def test_checklist_does_not_blame_a_good_link_for_a_late_start():
    for wait, verdict in ((3.2, "ok"), (5.2, "ok"), (7.0, "fail")):
        got = checked("late", 20, faults=[[0, wait, "outage", None]])[2]()
        assert got["FC attitude rate"].verdict == got["FC longest gap"].verdict == verdict, (wait, got["FC attitude rate"])


def test_checklist_needs_frame_numbers_to_judge_losses():
    n = iter(range(10**6))
    drop = lambda r: {**r, "frame": None, "tracked": next(n) % 25 > 0}         # noqa: E731
    got = checked("numbers", 5, change=drop)[2]()["Mocap frames lost"]
    assert got.verdict == "not measured" and "without a number" in got.measured and "frame number" in got.hint
    assert checked("numbers", 5)[2]()["Mocap frames lost"].verdict == "ok"


def test_checklist_sees_a_computer_that_stood_still():
    _, col, items = checked("slow", 12)
    for r in col.rows:
        r["late_ms"] = 0.2
    assert items()["This computer"].verdict == "ok"
    col.rows[300]["late_ms"] = 300.0                                          # 15 steps left out of 600
    assert items()["This computer"].verdict == "fail"


def test_a_stall_at_the_very_end_is_seen_live_and_in_the_recording():
    class Sleeps(FastClock):                                                  # 2 s too long when the time is nearly over
        def wait(self, due, live):
            super().wait(due + 2_000.0 if 5_000.0 + 11_500.0 <= due < 5_000.0 + 11_530.0 else due, live)
    f = folder("tail")
    cfg, clk = config.load(), Sleeps(5_000.0)
    _, link, src = simworld.make(config.load(), clk.now(), "none", 1, True)
    lv = Live(cfg, "record", link, src, folder=f, view=None, clock=clk, auto=False, log=lambda s: None)
    col = Collector(lv.core)
    lv.on_row.append(col.on_row)
    lv.run(12.0)
    col.tail_ms = lv.tail_ms
    got = {i.name: i for i in evaluate(lv.core, col)}
    assert got["This computer"].verdict == "fail" and 1_900 < lv.tail_ms < 2_100
    assert got["Mocap frame rate"].verdict == "ok", got["Mocap frame rate"]
    assert cli.main(["check", "--session", str(f)]) == 1
    again = {i["name"]: i["verdict"] for i in json.loads((f / "check.json").read_bytes())}
    assert again["This computer"] == "fail" and again["Mocap frame rate"] == "ok"


def test_a_recorded_flight_is_not_taken_for_moves_by_hand():
    def judge(f, *more):
        code = cli.main(["check", "--session", str(f), *more])
        return code, {i["name"]: i["verdict"] for i in json.loads((f / "check.json").read_bytes())}
    _, f = fly("pilot", 20, mode="record", faults="none", sets=["task.name=hover"])
    code, got = judge(f)
    assert code == 0 and {got[f"Move by hand: {n}"] for n in ("forward", "right", "up")} == {"not measured"} == {got["Mocap noise at rest"]}, got
    code, got = judge(f, "--axes")                                            # nor when asked to look for them: the motors were armed
    assert code == 1 and got["FC mode"] == "fail" and got["Move by hand: up"] == "not measured"
    f = folder("carried")
    assert cli.main(["sim", "--fast", "--bench", "--mode", "check", "--no-view", "--quiet", "--out", str(f)]) == 0
    code, got = judge(f)
    assert code == 0 and {got[f"Move by hand: {n}"] for n in ("forward", "right", "up")} == {"ok"} == {got["Mocap noise at rest"]}, got
    still = [(10.0 * k, 0.001 * (k % 2), 0.0, -1.0, 0.0, 0.0, 0.0, 0.0, 700 < k) for k in range(1600)]
    assert _quietest(still) and _quietest(still[:700]) and _quietest(still[700:]) is None and _quietest(still[300:]) is None


def test_checklist_sees_bad_links_and_parameters():
    def hook(lv, now, row):
        box[0] = box[0] or Collector(lv.core)
        box[0].on_row(now, row)
    simworld.FAULTS["bad"] = {"link": (0.04, 0.02, 0.08), "mocap": (0.04, 0.01, 0.05), "events": [[5, 0.3, "outage", None]]}
    box = [None]
    try:
        lv, f = fly("bad", 15, mode="record", faults="bad", bench=True, hook=hook, sim_sets=["fc.params={GUID_OPTIONS: 0, GUID_TIMEOUT: 3.0}"])
    finally:
        del simworld.FAULTS["bad"]
    got = {i.name: i.verdict for i in evaluate(lv.core, box[0])}
    for name in ("FC longest gap", "FC messages lost", "Round trip", "FC clock", "Attitude age at a step", "Mocap frames lost", "Mocap latency reported",
                 "Mocap delay not reported", "Parameter GUID_OPTIONS", "Parameter GUID_TIMEOUT"):
        assert got[name] == "fail", (name, got[name])
    assert got["Parameter ATC_ANGLE_BOOST"] == got["FC mode"] == "ok" and got["Move by hand: up"] == "not measured"
    ses = session.read(f)
    assert compare(ses["ticks"], replay(ses)[1])["max_diff"] == 0.0


def test_the_page_gets_the_session_and_its_buttons_only_reach_the_program():
    from urllib import error, request

    from ground.view import View
    v = View(0)
    try:
        v.publish({"k": "hello", "x": 1})
        v.publish({"k": "s", "ms": 1.0})
        page = request.urlopen(v.url + "/").read().decode()
        assert "three.min.js" in page and "http://" not in page.replace("http://localhost", "") and "https://" not in page       # nothing from outside
        assert len(request.urlopen(v.url + "/three.min.js").read()) > 1e5
        raises(error.HTTPError, request.urlopen, request.Request(v.url + "/command", b"go"), text="403")
        request.urlopen(request.Request(v.url + "/command", b"engage", {"X-Ground": "1"}))
        assert v.take_commands() == ["engage"] and v.take_commands() == []
        with request.urlopen(v.url + "/stream") as s:
            got = b""
            while b"ready" not in got:
                got += s.readline()
        assert b'data: {"k":"hello","x":1}' in got and b'"ms":1.0' in got
    finally:
        v.close()


def test_the_page_gets_the_beginning_of_a_long_session():
    from ground import replay as rp
    from ground import view
    first = [{"k": "hello"}, {"k": "ev", "ms": 1.0}, {"k": "plan", "ms": 2.0, "plan": []}]
    samples = [{"k": "s", "ms": float(i)} for i in range(300)]
    keep, n = view.KEEP, rp.PAGE_SAMPLES
    assert n == int(re.search(r"const MAX = (\d+)", view.PAGE.read_text(encoding="utf-8")).group(1))
    _, f = fly("long", 24)
    ses = session.read(f)
    try:
        view.KEEP, rp.PAGE_SAMPLES = 100, 250
        for history, expect in ((first + samples, 300), (None, 100)):
            v = view.View(0, history)
            for m in first + samples if history is None else ():
                v.publish(m)
            got = [json.loads(m) for m in v.join()[0]]
            v.close()
            assert got[:3] == first and got[3:] == samples[-expect:]
        short = messages(ses)                                                 # 1200 steps, 600 samples: every third is sent
    finally:
        view.KEEP, rp.PAGE_SAMPLES = keep, n
    full, pick = messages(ses), lambda ms, *k: [m for m in ms if m["k"] in k]
    assert len(pick(full, "s")) == 600 and 150 < len(pick(short, "s")) <= 250 and len(pick(short, "st")) <= 250 / 4
    assert pick(short, "s")[0] == pick(full, "s")[0] and pick(full, "s")[-1]["ms"] - pick(short, "s")[-1]["ms"] < 200
    assert pick(short, "ev") == pick(full, "ev") and pick(short, "plan")[0]["plan"] == pick(full, "plan")[0]["plan"]


def test_two_programs_do_not_share_one_port():
    from ground.view import View
    v = View(0)
    try:
        raises(OSError, View, v.httpd.server_port)
    finally:
        v.close()
    View(v.httpd.server_port).close()                                         # free again at once


if __name__ == "__main__":
    tests = [(k, f) for k, f in sorted(globals().items()) if k.startswith("test_") and callable(f)]
    if len(sys.argv) > 1:                                                     # 1/3: every third test, to run parts side by side
        i, n = map(int, sys.argv[1].split("/"))
        tests = tests[i - 1::n]
    failed = skipped = 0
    for name, fn in tests:
        t = time.perf_counter()
        try:
            fn()
            print(f"ok  {name}  ({time.perf_counter() - t:.1f} s)", flush=True)
        except Skip as e:
            skipped += 1
            print(f"--  {name}: skipped, {e}")
        except Exception as e:                                                # noqa: BLE001
            import traceback
            failed += 1
            print(f"FAIL {name}: {e!r}")
            traceback.print_exc()
    shutil.rmtree(TMP, ignore_errors=True)
    print(f"{len(tests) - failed - skipped} passed" + (f", {skipped} skipped" if skipped else "") + (f", {failed} failed" if failed else ""))
    sys.exit(bool(failed))
