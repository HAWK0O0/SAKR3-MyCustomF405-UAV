"""Unit checks of the ground program (ground/) and of the mocap input (client/mocap_io.py), no SITL and no
hardware: frame conversion, bad mocap data, session files and a crash, exact replay, that nothing can be
transmitted, status and checklist, the simulated hardware end to end.

    python sim/tests/test_unit_groundapp.py            Linux or Windows; without pymavlink two tests are skipped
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
from ground.checks import Collector, evaluate  # noqa: E402
from ground.link import LEVELS, MavLink, WireLock, WriteRefused, load  # noqa: E402
from ground.live import FastClock, Live  # noqa: E402
from ground.replay import compare, law_difference, messages, replay  # noqa: E402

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
    m = MocapInput({"body_id": 1})
    for bad in ("{not json", "[1, 2]", {"frame": 1}, packet(1, pos_mm=[1, 2]), packet(1, pos_m=[0, 0, 1]), packet(1, quat_xyzw="abc"),
                {**packet(1), "frame": "x"}, 7):
        assert m.feed(bad, 1.0) is None
    assert m.count["bad_packet"] == 8 and m.count["used"] == 0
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


def test_udp_replay_and_the_nokov_skeleton():
    src = UdpSource(0, now_ms)
    out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    out.sendto(json.dumps(packet(1)).encode() + b"\n" + json.dumps(packet(2)).encode() + b"\n", src.address)
    out.sendto(b"garbage {\n", src.address)
    t0, got = time.perf_counter(), []
    while len(got) < 3 and time.perf_counter() - t0 < 2:
        got += src.read(now_ms())
    assert [g[1] if isinstance(g[1], str) else g[1]["frame"] for g in got] == [1, 2, "garbage {"] and got[0][0] <= now_ms()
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
    for s, text in (("safety.fence=1", "unknown setting"), ("mocap.rate_hz=fast", "does not fit"), ("fc.source_system=255", "never")[:2],
                    ("mocap.axes=[x, y, -z]", "left-handed"), ("laws.active=x", "laws.active"), ("task.name=x", "task.name"),
                    ("safety.fence_rect_m=[-1, 1, -0.3, 0.3]", "nothing left"), ("tasks.figure8={type: trajectory, duration_s: 20.0}", "duration_s")):
        raises((ValueError, KeyError), config.load, None, [s], text="255" if "255" in s else text)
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
    """In the place of the page: presses buttons at given times [(t_s, text)]."""

    def __init__(self, presses):
        self.todo, self.n = list(presses), 0

    def publish(self, msg):
        json.dumps(msg, allow_nan=False)

    def take_commands(self):
        self.n += 1
        out = [text for t, text in self.todo if t <= (self.n - 1) * 0.02]
        self.todo = self.todo[len(out):]
        return out


def fly(name, seconds, mode="shadow", faults="typical", sets=(), auto=True, bench=False, seed=1, sim_sets=(), hook=None, presses=()):
    cfg = config.load(None, sets)
    clk = FastClock(5_000.0)
    _, link, src = simworld.make(config.load(None, sim_sets), clk.now(), faults, seed, bench)
    f = folder(name)
    lv = Live(cfg, mode, link, src, folder=f, view=Script(presses), clock=clk, auto=auto, log=lambda s: None)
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
    assert any("plan" in m for m in msgs) and json.dumps(msgs, allow_nan=False)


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
    lv, _ = fly("mass", 1, sets=[entry])
    assert lv.core.law_info["heavy"]["inputs"]["mass_kg"]["value_kg"] == 1.30 and "mass_kg" not in lv.core.law_info["pd"]["inputs"]
    raises(ValueError, fly, "mass", 1, sets=[entry, "vehicle.weighed_mass.value_kg=null"], text="needs the weighed mass")
    raises(ValueError, config.load, None, ["vehicle.weighed_mass.source=null"], text="source")


class _Heavy:
    WANTS = ("mass_kg",)

    def __init__(self, hover_thrust, mass_kg):
        self.u = Command(0.0, 0.0, 0.0, hover_thrust)

    def step(self, state, setpoint, dt):
        return self.u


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
def test_no_code_for_commands_exists_in_the_program():
    """Nothing in ground/ names a way to command the vehicle, and running it loads no module that has one."""
    words = ("set_attitude_target", "set_position_target", "set_mode", "arducopter_arm", "param_set", "set_actuator", "manual_control", "rc_channels_override",
             "mission_", "takeoff", "motors_armed", "set_servo", "reboot_autopilot")
    for p in sorted(GROUND.glob("*.py")):
        if p.name == "bridge_sitl.py":                                        # a test tool for SITL, a process of its own
            continue
        tree = ast.parse(p.read_text(encoding="utf-8"))
        names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute)} | {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)}
        mods = {a.name for n in ast.walk(tree) if isinstance(n, ast.Import) for a in n.names} | {n.module or "" for n in ast.walk(tree) if isinstance(n, ast.ImportFrom)}
        assert not [n for n in names if any(w in n.lower() for w in words)], p.name
        assert not mods & {"client.mav", "client.ground_loop", "client.outer_loop", "ground.bridge_sitl"} and not any(m.startswith("runner") for m in mods), p.name
        sends = {n for n in names if n.endswith("_send") and n != "_send"}
        allowed = {"heartbeat_send", "timesync_send", "command_long_send", "param_request_read_send"} if p.name == "link.py" else (
            {"heartbeat_send", "attitude_send", "local_position_ned_send", "attitude_target_send", "sys_status_send", "statustext_send", "timesync_send",
             "param_value_send", "autopilot_version_send"} if p.name == "simworld.py" else set())      # what the simulated FC reports
        assert sends <= allowed, (p.name, sends - allowed)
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


def test_status_of_a_link_that_sends_only_heartbeats():
    from ground.core import Core
    from ground.status import Monitor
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
    wrong = bench("bench_body", sets=["mocap.body_id=9"])
    assert wrong["Mocap body"].verdict == "fail" and wrong["Move by hand: up"].verdict == "not measured"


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
