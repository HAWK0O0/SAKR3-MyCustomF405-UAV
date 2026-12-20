"""Unit checks of the motion-capture state source, no SITL: velocity filter, MocapState, the SITL emulator
fed with SIM_STATE quantized as SITL does it, the outer loop with a mocap state on a fake link, the trips,
the handover decision, scenario validation, truth frame, metrics and labels.

    python -m pytest sim/tests/test_unit_mocap.py        or        python sim/tests/test_unit_mocap.py
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from types import SimpleNamespace

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(SIM / "tests"))

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import yaml  # noqa: E402

from analysis import labels  # noqa: E402
from analysis.metrics import mocap_metrics  # noqa: E402
from analysis.truth import truth_frame_mocap  # noqa: E402
from client import mav  # noqa: E402
from runner import mocap_sim  # noqa: E402
from client.controller import Command, Setpoint  # noqa: E402
from client.outer_loop import OuterLoop  # noqa: E402
from client.state_source import (MocapSample, MocapState, Reading, VelocityEstimator,  # noqa: E402
                                 circular_stats, wrap_pi)
from client.supervisor import SafetyLimits, Supervisor  # noqa: E402
from runner.mocap_sim import LATLON_TO_M, SitlMocapStream, home_ints, outage_intervals  # noqa: E402
from runner.run import mocap_handover  # noqa: E402
from runner.scenario import load_scenario  # noqa: E402
from test_unit import FakeLink, _msg  # noqa: E402

MC = yaml.safe_load((SIM / "scenarios/defaults.yaml").read_text(encoding="utf-8"))["state_source"]["mocap"]
HOME = "-35.363261,149.165230,584,353"


def cfg(**over) -> dict:
    return {**copy.deepcopy(MC), **over}


# ---------------------------------------------------------------- velocity estimator

def test_velocity_from_positions_ramp_gap_sine_and_noise():
    ve = VelocityEstimator(10.0, gap_s=0.15)
    assert ve.update(0.0, (0.0, 0.0, 0.0)) is None                # one sample: no velocity yet
    for t in (10, 20, 40, 50):                                    # frame at 30 ms lost: same slope
        v = ve.update(float(t), (1.5 * t / 1e3, -0.5 * t / 1e3, 0.0))
        assert np.allclose(v, (1.5, -0.5, 0.0)), v                # first difference taken as it is, no ramp
    assert ve.update(50.0, (9.0, 9.0, 9.0)) == v                  # same time again: ignored
    assert ve.update(300.0, (5.0, 5.0, 5.0)) == v                 # after a gap: restart, keep the velocity
    k = 1 - math.exp(-2 * math.pi * 10.0 * 0.01)                  # filtered from the kept value
    assert np.allclose(ve.update(310.0, (5.01, 5.0, 5.0)), [a + k * (b - a) for a, b in zip(v, (1.0, 0.0, 0.0))])
    # sine at 1 Hz: lag ~16 ms, amplitude kept
    ve, w = VelocityEstimator(10.0), 2 * math.pi
    t = np.arange(0, 5, 0.01)
    est = np.array([ve.update(ti * 1e3, (math.sin(w * ti), 0, 0)) or (0, 0, 0) for ti in t])[:, 0]
    k = t > 2
    lag = 0.0114 + 0.005                    # discrete filter exp(-wc dt) / k * dt + half the difference step
    assert np.abs(est[k] - w * np.cos(w * (t[k] - lag))).max() < 0.05
    # white position noise 0.5 mm at 100 Hz -> velocity noise of tens of mm/s, not the raw ~100 mm/s
    rng = np.random.default_rng(1)
    ve = VelocityEstimator(10.0)
    v = [ve.update(i * 10.0, tuple(rng.normal(0, 5e-4, 3))) for i in range(20000)]
    sd = np.std([x[0] for x in v[100:]])
    assert 0.015 < sd < 0.04, sd


def test_circular_stats_across_the_wrap():
    mean, sd = circular_stats([math.pi - 0.01, -math.pi + 0.01, math.pi])
    assert abs(wrap_pi(mean - math.pi)) < 1e-9 and sd < 1.0
    assert wrap_pi(3 * math.pi) == -math.pi and abs(wrap_pi(-0.1) + 0.1) < 1e-12
    _, sd = circular_stats(list(np.radians([0, 90, 180, 270])))   # no mean direction
    assert sd > 100


# ---------------------------------------------------------------- MocapState

class ScriptStream:
    """A MocapStream that hands out prepared samples by release time (t_ms + delay)."""
    def __init__(self, samples, delay_ms=10.0, fail_at=None):
        self.q, self.delay, self.fail_at, self.fault, self.t0 = list(samples), delay_ms, fail_at, None, None

    def begin(self, t0_ms):
        self.t0 = t0_ms

    def poll(self, t_ms):
        if self.fail_at is not None and t_ms >= self.fail_at:
            raise ConnectionError("receiver died")
        out = [s for s in self.q if s.t_ms + self.delay <= t_ms]
        self.q = [s for s in self.q if s.t_ms + self.delay > t_ms]
        return out

    def close(self):
        pass


def _moving(t0=1000.0, n=40, v=(1.0, 0.0, 0.0), period=10.0):
    return [MocapSample(t0 + i * period, tuple(c * i * period / 1e3 for c in v), 0.1) for i in range(n)]


def test_mocap_state_extrapolates_by_the_age_and_never_raises():
    st = MocapState(ScriptStream(_moving()), cfg(), timeout_s=0.15)
    rd = st.step(1000.0)                                          # nothing released yet (10 ms delay)
    assert rd.pos is None and rd.age_s == math.inf and rd.fault is None
    rd = st.step(1200.0)
    assert rd.n_new == 20 and rd.sample_t_ms == 1190.0 and abs(rd.age_s - 0.010) < 1e-9
    assert abs(rd.raw_pos[0] - 0.19) < 1e-9 and abs(rd.vel[0] - 1.0) < 1e-9
    assert abs(rd.pos[0] - 0.20) < 1e-9                           # newest + v * age: no latency lag
    rd = st.step(1400.0)                                          # no new sample past 1390: still extrapolated
    rd = st.step(1600.0)
    assert rd.n_new == 0 and abs(rd.age_s - 0.21) < 1e-9 and abs(rd.pos[0] - (0.39 + 0.15)) < 1e-9   # capped
    assert MocapState(ScriptStream(_moving()), cfg(extrapolate=False), 0.15).step(1200.0).pos[0] == 0.19
    # the receiver fails: fault, last good values, no exception
    st = MocapState(ScriptStream(_moving(), fail_at=1300.0), cfg(), 0.15)
    good = st.step(1200.0)
    rd = st.step(1300.0)
    assert "receiver died" in rd.fault and rd.raw_pos == good.raw_pos and all(map(math.isfinite, rd.pos))
    # a non-finite sample, and velocity: sdk without a velocity, are faults too
    bad = _moving(n=3) + [MocapSample(1030.0, (math.nan, 0.0, 0.0), 0.0)]
    assert "non-finite" in MocapState(ScriptStream(bad), cfg(), 0.15).step(1200.0).fault
    assert "sdk" in MocapState(ScriptStream(_moving()), cfg(velocity="sdk"), 0.15).step(1200.0).fault
    # a sample stamped in the future (clock mapping wrong) would hide every real one after it: a fault
    arrivals = [_moving(n=5), [MocapSample(6000.0, (0.0, 0.0, 0.0), 0.0)], _moving(t0=1050.0, n=3)]
    st = MocapState(SimpleNamespace(poll=lambda t: arrivals.pop(0), fault=None), cfg(), 0.15)   # as they arrive
    assert st.step(1040.0).fault is None
    rd = st.step(1100.0)
    assert rd.fault == "sample stamped 4.900 s after the FC time (clock mapping?)", rd.fault


# ---------------------------------------------------------------- SITL emulator on SIM_STATE quantized as SITL does

INV = 1.0 / LATLON_TO_M


class FakeSitl:
    """SITL's position bookkeeping (Copter-4.7.3 SIM_Aircraft.cpp update_position, Location::offset_latlng,
    SITL.cpp sim_state_send): integer lat/lng from an origin re-based once a second, truncated altitude in
    cm, the double round trip of lat/lng, the exact float velocity."""

    def __init__(self, home=HOME):
        self.lat_h, self.lng_h, self.alt_h = home_ints(home)
        self.o_lat, self.o_lng, self.o_off = self.lat_h, self.lng_h, np.zeros(2)
        self.last_rebase = 0

    def location(self, p):
        rel = p[:2] - self.o_off                                  # position relative to SITL's origin
        dlat = int(rel[0] * INV)
        lat = self.o_lat + dlat
        dlng = int(rel[1] * INV / math.cos(math.radians((self.o_lat + dlat / 2) * 1e-7)))
        return lat, self.o_lng + dlng, int(self.alt_h - p[2] * 100)

    def step(self, t_ms, p, v, yaw):
        lat, lng, alt = self.location(p)
        if t_ms - self.last_rebase >= 1000:                       # origin moves to the current location
            self.last_rebase = t_ms
            mid = math.radians((self.o_lat + lat) / 2 * 1e-7)
            self.o_off = self.o_off + ((lat - self.o_lat) * LATLON_TO_M, (lng - self.o_lng) * LATLON_TO_M * math.cos(mid))
            self.o_lat, self.o_lng = lat, lng
        lat_i, lng_i = int(lat * 1.0e-7 * 1.0e7), int(lng * 1.0e-7 * 1.0e7)   # state.latitude round trip
        return [_msg("ATTITUDE", time_boot_ms=t_ms),
                _msg("SIM_STATE", lat_int=lat_i, lon_int=lng_i, alt=float(np.float32(alt * 0.01)),
                     vn=float(np.float32(v[0])), ve=float(np.float32(v[1])), vd=float(np.float32(v[2])), yaw=yaw),
                _msg("LOCAL_POSITION_NED", time_boot_ms=t_ms)]


P0 = np.array([0.0037, -0.0052, -2.0037])     # hover point, off SITL's 1e-7 deg / 1 cm grid


def _truth(t):
    """Hover near home 2 m up for 20 s, then a 1.5 m circle at 1 m/s."""
    if t < 20:
        return P0.copy(), np.zeros(3)
    w, r = 1.0 / 1.5, 1.5
    a = w * (t - 20)
    return (P0 + (r * math.sin(a), r * (1 - math.cos(a)), 0.0),
            np.array([r * w * math.cos(a), r * w * math.sin(a), 0.0]))


def _feed(stream, t_end_ms=40000, yaw=0.2, t0_ms=None, lose_every=None):
    sitl = FakeSitl()
    for i, t_ms in enumerate(range(20, t_end_ms, 20)):
        if t0_ms is not None and t_ms == t0_ms:
            stream.begin(t0_ms)
        p, v = _truth(t_ms / 1e3)
        msgs = sitl.step(t_ms, p, v, yaw)
        if lose_every and i % lose_every == 0:
            msgs = [msgs[0], msgs[2]]                             # this pass without its SIM_STATE
        for m in msgs:
            stream._on_msg(None, m)


def test_emulator_rebuilds_truth_from_quantized_sim_state():
    s = SitlMocapStream(None, HOME, cfg(noise_pos_m=0.0, noise_yaw_deg=0.0, frame_yaw_deg=30.0), seed=1,
                        duration_s=30)
    _feed(s)
    assert s.fault is None and s.n["stamp_mismatch"] == 0 and s.n["truth"] == 1999
    log = pd.DataFrame(s.table())
    assert np.allclose(np.diff(log.t_cap_ms), 10.0) and np.allclose(log.t_rel_ms - log.t_cap_ms, 10.0)
    fly = log[log.t_cap_ms > 21000]                               # moving: hover error is up to one step
    tru = np.array([_truth(t / 1e3)[0] for t in fly.t_cap_ms])
    phi = math.radians(30)
    tn, te = math.cos(phi) * tru[:, 0] + math.sin(phi) * tru[:, 1], -math.sin(phi) * tru[:, 0] + math.cos(phi) * tru[:, 1]
    eh = np.hypot(fly.tx - tn, fly.ty - te)
    ev = np.abs(fly.tz - tru[:, 2])
    assert np.sqrt((eh ** 2).mean()) < 0.005 and eh.max() < 0.012, (np.sqrt((eh ** 2).mean()), eh.max())
    assert ev.max() < 0.006, ev.max()
    assert np.allclose(fly.tyaw, wrap_pi(0.2 - phi))              # yaw in the mocap frame
    fr = s.frame()
    assert fr["yaw_deg"] == 30.0 and fr["home_int"] == list(home_ints(HOME))
    # a pass without SIM_STATE is counted, and a MAVLink 1 SIM_STATE is a fault, not an exception
    s2 = SitlMocapStream(None, HOME, cfg(), 1, 30)
    _feed(s2, t_end_ms=2000, lose_every=10)
    assert s2.n["stamp_mismatch"] == 9                            # 10 lost, the first before any SIM_STATE
    s3 = SitlMocapStream(None, HOME, cfg(), 1, 30)
    s3._on_msg(None, _msg("ATTITUDE", time_boot_ms=20))
    s3._on_msg(None, _msg("SIM_STATE", alt=584.0, vn=0.0, ve=0.0, vd=0.0, yaw=0.0))
    assert "lat_int" in s3.fault
    # a SIM_STATE whose LOCAL_POSITION_NED came a loop later is counted and its truth point not used
    s4 = SitlMocapStream(None, HOME, cfg(), 1, 30)
    sitl = FakeSitl()
    for t_ms, lpn_ms in ((20, 20), (40, 40), (60, 63), (80, 80)):
        a, sim, lpn = sitl.step(t_ms, P0, np.zeros(3), 0.0)
        for msg in (a, sim, _msg("LOCAL_POSITION_NED", time_boot_ms=lpn_ms)):
            s4._on_msg(None, msg)
    assert s4.n["truth"] == 3 and s4.n["stamp_mismatch"] == 1 and s4.stats()["pair_gap_max_ms"] == 3
    assert [t for t, *_ in s4.truth] == [20.0, 40.0, 80.0]


def test_emulator_faults_on_a_mavlink1_sim_state_as_pymavlink_decodes_it():
    try:
        from pymavlink.dialects.v10 import ardupilotmega as v1
        from pymavlink.dialects.v20 import ardupilotmega as v2
    except ImportError:                                           # pymavlink only in the SITL venv
        print("   (skipped: no pymavlink)")
        return
    enc = v1.MAVLink(None, srcSystem=1, srcComponent=1)
    buf = v1.MAVLink_sim_state_message(1, 0, 0, 0,  0, 0, 0,  0, 0, 0,  0, 0, 0,  -35.36, 149.16, 586.0,
                                        0, 0,  0, 0, 0).pack(enc)   # q, rpy, acc, gyro, lat lon alt, sd, v
    dec = v2.MAVLink(None)
    dec.parse_char(bytes(v2.MAVLink_attitude_message(20, 0, 0, 0, 0, 0, 0).pack(v2.MAVLink(None))))
    msg = dec.parse_char(bytes(buf))                              # the v2 parser takes v1 frames too
    assert msg is not None and msg.get_type() == "SIM_STATE" and msg.lat_int == 0
    s = SitlMocapStream(None, HOME, cfg(), 1, 30)
    s._on_msg(None, _msg("ATTITUDE", time_boot_ms=20))
    s._on_msg(None, msg)
    assert "MAVLink 1" in s.fault, s.fault


def test_the_ground_stream_stamps_with_what_is_claimed_not_with_the_truth():
    from runner.mocap_sim import GroundSitlMocapStream
    link = SimpleNamespace(wait_heartbeat=lambda timeout: True, recv_msg=lambda: link.q.pop(0) if link.q else None, q=[])
    real, mocap_sim.mav.mavutil.mavlink_connection = mocap_sim.mav.mavutil.mavlink_connection, lambda *a, **k: link
    clock = [0.0]
    real_ms, mocap_sim.ground_ms = mocap_sim.ground_ms, lambda: clock[0]
    try:
        for rep, assumed, want in ((None, 0.007, 7.0), (0.010, 0.007, 10.0), ("exact", 0.007, 30.0)):
            c = cfg(delay_s=0.030, jitter_s=0.0, reported_latency_s=rep, assumed_latency_s=assumed)
            s, sitl, out = GroundSitlMocapStream(0, HOME, c, 1, 30), FakeSitl(), []
            for t in range(20, 1000, 5):                          # the FC's clock is 5000 ms behind
                a, sim, lpn = sitl.step(t, P0, np.zeros(3), 0.0)
                link.q, clock[0] = [a, sim, lpn], t + 5000.0
                got = s.poll(clock[0])
                out += [(clock[0], g) for g in got]
            caps = {k * s.period_ms + 5000.0 for k in range(200)}
            assert len(out) > 80
            for now, g in out:
                rx = g.t_ms + want                                # received = stamp + what is subtracted
                assert min(abs(rx - 30.0 - k) for k in caps) < 1e-6, (rep, rx)      # ... = capture + the true delay
                assert rx <= now + 1e-9                           # and never handed over before that
        c = cfg(delay_s=0.010, jitter_s=0.010, reported_latency_s=0.010, assumed_latency_s=0.0)      # held-up frames: the newest counts
        s, sitl, got = GroundSitlMocapStream(0, HOME, c, 1, 30), FakeSitl(), []
        for t in range(20, 3000, 5):
            a, sim, lpn = sitl.step(t, np.array([t * 1e-3, 0.0, -1.0]), np.array([1.0, 0.0, 0.0]), 0.0)
            link.q, clock[0] = [a, sim, lpn], t + 5000.0
            got += s.poll(clock[0])
        t = np.array([g.t_ms for g in got])
        assert (np.diff(t) >= mocap_sim.MIN_STEP_MS - 1e-9).all()
        cap = 1e3 * np.array([g.pos[0] for g in got])            # x is the capture time here
        jit = np.random.default_rng(np.random.SeedSequence([1, mocap_sim.MOCAP_SEED_TAG, 1])).exponential(10.0, 400)
        arr = {round(c): c + 10.0 + j for c, j in zip(s.period_ms * np.arange(math.ceil(20 / s.period_ms), 300), jit)}
        newer = [arr.get(round(c) + 10, math.inf) < x + 10.0 for c, x in zip(cap, t)]         # frames passed over: stamp + 10 = receive time
        assert np.mean(newer) < 0.03, np.mean(newer)
    finally:
        mocap_sim.mav.mavutil.mavlink_connection, mocap_sim.ground_ms = real, real_ms


def test_emulator_delay_dropouts_and_seeds():
    c = cfg(outages=[[1.0, 0.5]], drop_prob=0.1)
    s = SitlMocapStream(None, HOME, c, seed=3, duration_s=10)
    _feed(s, t_end_ms=26000, t0_ms=21000)
    log = pd.DataFrame(s.table())
    before, loop = log[log.t_cap_ms < 21000], log[log.t_cap_ms >= 21000]
    assert not before.dropped.any()                               # nothing lost before the loop
    out = loop[(loop.t_cap_ms >= 22000) & (loop.t_cap_ms < 22500)]
    assert len(out) == 50 and out.dropped.all()                   # the scheduled outage
    rest = loop[(loop.t_cap_ms < 22000) | (loop.t_cap_ms >= 22500)]
    assert 0.05 < rest.dropped.mean() < 0.15                      # single frames at 10 %
    # poll releases capture + delay, oldest first, never a lost one
    got = s.poll(25000)
    assert got and all(g.t_ms + 10 <= 25000 for g in got) and all(np.diff([g.t_ms for g in got]) > 0)
    assert not set(g.t_ms for g in got) & set(log.t_cap_ms[log.dropped])
    # same seed, same messages: same samples; another seed: other noise and other bursts
    again = SitlMocapStream(None, HOME, c, seed=3, duration_s=10)
    _feed(again, t_end_ms=26000, t0_ms=21000)
    other = SitlMocapStream(None, HOME, c, seed=4, duration_s=10)
    _feed(other, t_end_ms=26000, t0_ms=21000)
    assert pd.DataFrame(again.table()).equals(log) and not pd.DataFrame(other.table()).equals(log)
    b = cfg(burst_rate_hz=2.0, burst_mean_s=0.1)
    assert outage_intervals(b, 7, 30) == outage_intervals(b, 7, 30) != outage_intervals(b, 8, 30)
    assert 30 < len(outage_intervals(b, 7, 30)) < 90 and outage_intervals(cfg(), 7, 30) == []
    # losses do not shift the noise: the same seed without any loss gives the same measured samples
    clean = SitlMocapStream(None, HOME, cfg(), seed=3, duration_s=10)
    _feed(clean, t_end_ms=26000, t0_ms=21000)
    lc, kept = pd.DataFrame(clean.table()), ~log.dropped.astype(bool)
    assert not lc.dropped.any() and len(lc) == len(log)
    assert np.array_equal(lc.loc[kept, ["x", "y", "z", "yaw"]].to_numpy(), log.loc[kept, ["x", "y", "z", "yaw"]].to_numpy())
    # a yaw error from loop time 2 s on (drift-trip test)
    y = SitlMocapStream(None, HOME, cfg(noise_yaw_deg=0.0, yaw_err_deg=15.0, yaw_err_t_s=2.0), 1, 10)
    _feed(y, t_end_ms=26000, t0_ms=21000)
    ly = pd.DataFrame(y.table())
    assert np.allclose(ly.tyaw[ly.t_cap_ms < 23000], 0.2) and np.allclose(ly.tyaw[ly.t_cap_ms >= 23000], 0.2 + math.radians(15))


# ---------------------------------------------------------------- outer loop with a mocap state

class FakeState:
    """Scripted MocapState: reading(t_ms) -> Reading."""
    def __init__(self, reading):
        self.reading, self.t0 = reading, None

    def begin(self, t0_ms):
        self.t0 = t0_ms

    def step(self, t_ms):
        return self.reading(t_ms)


def _rd(pos=(0.1, 0.2, -5.0), yaw=0.0, age=0.012, n=1, fault=None, vel=(0.0, 0.0, 0.0)):
    return Reading(pos, vel, yaw, age, n, 0.0, pos, fault)


class QuatLink(FakeLink):
    def __init__(self, msgs):
        super().__init__(msgs)
        self.mav.set_attitude_target_send = lambda *a: self.sent.append(("attitude_target", a[-1], a[4]))


class SeeLaw:
    def __init__(self):
        self.seen = []

    def step(self, s, sp, dt):
        self.seen.append(s)
        return Command(0.0, 0.0, sp.yaw, 0.5)


def _stream(n, yaw=0.5, start=1000):
    return [m for i in range(n) for m in (_msg("ATTITUDE", time_boot_ms=start + 20 * i, roll=0.0, pitch=0.0, yaw=yaw,
                                               rollspeed=0.0, pitchspeed=0.0, yawspeed=0.0),
                                          _msg("LOCAL_POSITION_NED", time_boot_ms=start + 20 * i, x=7.0, y=8.0, z=-5.0,
                                               vx=0.0, vy=0.0, vz=0.0))]


def _mloop(link, law, reading, offset=0.0, delta0=0.0, sp_yaw=0.0):
    sup = Supervisor(SafetyLimits(), (0.0, 0.0))
    return OuterLoop(link, law, sup, lambda t: Setpoint((0.1, 0.2, -5.0), sp_yaw), log=lambda s: None,
                     state=FakeState(reading) if reading else None, yaw_offset=offset, delta0=delta0)


def test_loop_flies_on_mocap_in_its_axes_and_commands_fc_yaw():
    law, link = SeeLaw(), QuatLink(_stream(10, yaw=0.5))
    res = _mloop(link, law, lambda t: _rd(yaw=0.2), offset=0.3, delta0=0.3, sp_yaw=0.2).run(0.1)
    assert res.trip is None and res.end_reason == "duration"
    s = law.seen[0]
    assert s.pos == (0.1, 0.2, -5.0) and abs(s.yaw - 0.2) < 1e-12           # mocap position, FC yaw - offset
    sent = link.kinds("attitude_target")
    assert len(sent) == 6 and all(abs(mav.quat_to_euler(q)[2] - 0.5) < 1e-9 for _, _, q in sent)   # back in FC yaw
    r = res.rows[0]
    assert (r["x"], r["ekf_x"], r["yaw"], r["yaw_fc"]) == (0.1, 7.0, s.yaw, 0.5)
    assert abs(r["hdg_drift_deg"]) < 1e-9 and abs(r["cmd_yaw_fc"] - 0.5) < 1e-9 and abs(r["mc_age_ms"] - 12) < 1e-9
    # without a state: the same keys as before this change, and the FC's yaw goes straight through
    plain = _mloop(QuatLink(_stream(10, yaw=0.5)), SeeLaw(), None, sp_yaw=0.5).run(0.1)
    assert not any(k.startswith(("ekf_", "mc_")) or k in ("yaw_fc", "cmd_yaw_fc", "hdg_drift_deg") for k in plain.rows[0])
    assert set(res.rows[0]) - set(plain.rows[0]) == {"ekf_x", "ekf_y", "ekf_z", "ekf_vx", "ekf_vy", "ekf_vz", "yaw_fc",
                                                     "cmd_yaw_fc", "mc_x", "mc_y", "mc_z", "mc_yaw", "mc_t_ms",
                                                     "mc_age_ms", "mc_new", "hdg_drift_deg"}


def test_mocap_trips_send_nothing_in_that_step_and_brake():
    y = 0.5 - 0.3                                                 # mocap yaw that matches FC yaw 0.5, delta0 0.3
    cases = [
        (lambda t: _rd(yaw=y, age=0.012 if t < 1100 else 0.2), "mocap lost: newest sample 0.200 s old (limit 0.15 s)", 5),
        (lambda t: _rd(yaw=y if t < 1100 else y - 0.2), "heading drift 11.5 deg > 10 (FC yaw vs mocap yaw)", 5),
        (lambda t: _rd(pos=None) if t >= 1100 else _rd(yaw=y), "mocap lost: no sample", 5),
        (lambda t: _rd(fault="ConnectionError('gone')") if t >= 1100 else _rd(yaw=y), "mocap fault: ConnectionError('gone')", 5),
    ]
    for reading, why, n_ok in cases:
        link = QuatLink(_stream(20, yaw=0.5))
        res = _mloop(link, SeeLaw(), reading, offset=0.3, delta0=0.3).run(1.0)
        assert res.trip == why, res.trip
        assert [r["sent"] for r in res.rows] == [True] * n_ok + [False] and res.fault is None
        assert len(link.kinds("attitude_target")) == n_ok and link.kinds("mode") == [("mode", 17)]
        assert labels.trip_kind(why) in ("mocap", "heading") and labels.trip_text(why)["zh"] != why
        nan_row = why == "mocap lost: no sample"                  # no mocap state: x..vz are not the EKF's
        assert all(math.isnan(res.rows[-1][k]) == nan_row for k in ("x", "y", "z", "vx", "vy", "vz"))
    # drift is only judged on a new sample; an old one keeps flying (its age has its own trip)
    link = QuatLink(_stream(10, yaw=0.5))
    res = _mloop(link, SeeLaw(), lambda t: _rd(yaw=-1.0, n=0), delta0=0.3).run(0.1)
    assert res.trip is None
    # MocapState raising anyway (it should not): a mocap fault trip, the law never blamed
    def boom(t):
        raise RuntimeError("bug")
    res = _mloop(QuatLink(_stream(5)), SeeLaw(), boom).run(1.0)
    assert res.trip == "mocap fault: RuntimeError('bug')" and res.fault is None and not res.rows[0]["sent"]


# ---------------------------------------------------------------- handover decision

class StepState:
    """MocapState stand-in for measure_heading_offset: one new sample per step, mocap yaw = FC yaw - delta."""
    def __init__(self, delta, jitter=0.0):
        self.delta, self.jitter, self.k = delta, jitter, 0

    def step(self, t_ms):
        self.k += 1
        j = self.jitter * (1 if self.k % 2 else -1)
        return _rd(yaw=wrap_pi(0.5 - self.delta + j))


def _hand(state, c, expect=30.0, n=60):
    return mocap_handover(FakeLink(_stream(n, yaw=0.5)), state, c, expect, 0.15, 1.0, log=lambda s: None)


def test_handover_measures_delta0_and_refuses_when_it_must():
    c = cfg(frame_yaw_deg=30.0, align_window_s=1.0)
    info, rd, why = _hand(StepState(math.radians(30.4)), c)
    assert why is None and abs(info["delta0_deg"] - 30.4) < 1e-9 and info["n"] == 51 and info["sd_deg"] < 1e-6
    assert info["expected_deg"] == 30.0 and rd.pos == (0.1, 0.2, -5.0)
    assert info["ekf_ned"] == [7.0, 8.0, -5.0]                   # the EKF at the same (last) step
    _, _, why = _hand(StepState(math.radians(45)), c)
    assert why == "handover refused: heading offset 45.0 deg, expected 30.0"
    assert _hand(StepState(math.radians(45)), c, expect=None)[2] is None      # no expected value: not checked
    _, _, why = _hand(StepState(math.radians(30), jitter=math.radians(5)), c)
    assert why == "handover refused: heading offset scatter 5.0 deg > 2"
    assert _hand(StepState(math.radians(-170)), c, expect=-178.0)[2] is None   # 8 deg apart across the wrap
    _, _, why = _hand(SimpleNamespace(step=lambda t: _rd(pos=None, n=0)), c)
    assert why == "handover refused: too few mocap samples (0 in 1 s)"
    # enough pairs, but the stream stopped before the end of the window: the handover point is stale
    stale = SimpleNamespace(step=lambda t: _rd(yaw=0.5 - math.radians(30), n=1 if t < 1600 else 0,
                                               age=0.012 if t < 1600 else (t - 1580) / 1e3))
    _, _, why = _hand(stale, c)
    assert why == "handover refused: newest mocap sample 0.420 s old (limit 0.15 s)", why
    _, _, why = _hand(SimpleNamespace(step=lambda t: _rd(yaw=0.5 - math.radians(30), fault="ValueError('x')")), c)
    assert why == "handover refused: mocap fault: ValueError('x')"


# ---------------------------------------------------------------- scenario, truth frame, metrics, labels

def test_scenario_state_source_validation():
    sc = load_scenario({"state_source": {"type": "mocap"}})
    assert load_scenario({"state_source": {"type": "mocap", "mocap": {"frame_yaw_deg": -330.0, "align_heading": False}}})
    assert sc["state_source"]["mocap"]["rate_hz"] == 100.0 and sc["safety"]["mocap_timeout_s"] == 0.15
    assert load_scenario({})["state_source"]["type"] == "fc"
    bad = [({"state_source": {"type": "vicon"}}, AssertionError),
           ({"state_source": {"mocap": {"rate": 100}}}, KeyError),
           ({"state_source": {"type": "mocap"}, "safety": {"mocap_timeout_s": 0.02}}, AssertionError),
           ({"state_source": {"mocap": {"outages": [[40.0, 1.0]]}}}, AssertionError),
           ({"state_source": {"mocap": {"drop_prob": 1.0}}}, AssertionError),
           ({"state_source": {"mocap": {"velocity": "kalman"}}}, AssertionError),
           ({"state_source": {"type": "mocap", "mocap": {"noise_yaw_deg": 3.0}}}, AssertionError),    # drift trip on noise
           ({"state_source": {"type": "mocap", "mocap": {"align_sd_max_deg": 0.25}}}, AssertionError),
           ({"state_source": {"type": "mocap", "mocap": {"frame_yaw_deg": 90.0, "align_heading": False}}}, AssertionError)]
    for over, err in bad:
        try:
            load_scenario(over)
        except err:
            continue
        raise AssertionError(f"accepted {over}")


def test_truth_frame_mocap_rotates_sim2():
    t = np.arange(0, 1e6, 1e4)
    msgs = {"SIM2": pd.DataFrame({"TimeUS": t, "PN": 1.0, "PE": 0.0, "PD": -2.0, "VN": 1.0, "VE": 0.0, "VD": 0.0,
                                  "ASpdU": 1.0}),
            "SIM": pd.DataFrame({"TimeUS": t, "Roll": 0.0, "Pitch": 0.0, "Yaw": 100.0})}
    tr = truth_frame_mocap(msgs, {"yaw_deg": 90.0, "origin_ned": [0, 0, 0]})
    assert np.allclose(tr.n, 0) and np.allclose(tr.e, -1) and np.allclose(tr.d, -2)   # north is -Y of a frame at 90 deg
    assert np.allclose(tr.ve, -1) and np.allclose(tr.yaw, math.radians(10))


def test_mocap_metrics():
    n = 100
    rows = pd.DataFrame({"t": np.arange(n) * 0.02, "t_ms": 1000 + np.arange(n) * 20, "x": 0.003, "y": 0.004, "z": -5.0,
                         "vx": 0.02, "vy": 0.0, "vz": 0.0, "t_n": 0.0, "t_e": 0.0, "t_d": -5.0, "t_vn": 0.0, "t_ve": 0.0,
                         "t_vd": 0.0, "mc_age_ms": np.r_[np.full(n - 1, 12.0), 40.0], "hdg_drift_deg": -0.5})
    mlog = pd.DataFrame({"t_cap_ms": 990 + np.arange(2 * n) * 10.0, "dropped": np.arange(2 * n) % 10 == 0,
                         "tx": 0.001, "ty": 0.0, "tz": -5.0})
    truth = pd.DataFrame({"TimeUS": np.arange(0, 4e6, 1e4), "n": 0.0, "e": 0.0, "d": -5.0})
    rows.loc[n - 1, ["x", "y", "z", "vx", "vy", "vz"]] = math.nan   # the trip step without a mocap state
    m = mocap_metrics(rows, mlog, truth, {"heading": {"delta0_deg": 30.2, "sd_deg": 0.1},
                                          "stats": {"stamp_mismatch": 2}}, 1000)
    assert m["mocap_stamp_mismatch"] == 2
    assert abs(m["state_err_h_rms_m"] - 0.005) < 1e-12 and m["state_err_v_rms_m"] == 0
    assert abs(m["state_vel_err_rms_ms"] - 0.02) < 1e-12
    assert m["mocap_age_p50_ms"] == 12 and m["mocap_age_max_ms"] == 40 and m["heading_drift_max_deg"] == 0.5
    assert m["heading_offset_deg"] == 30.2 and abs(m["mocap_drop_frac"] - 0.1) < 0.02
    assert abs(m["mocap_truth_err_h_rms_m"] - 0.001) < 1e-12
    for k in m:
        assert labels.find_spec(k)[0] is not None and labels.find_spec(k)[0].group == "src", k


def test_labels_name_the_mocap_runs():
    fc = load_scenario({})
    mc = load_scenario({"state_source": {"type": "mocap", "mocap": {"frame_yaw_deg": 30.0, "drop_prob": 0.01}}})
    assert labels.group_attrs(fc)["state"]["zh"] == "飞控 EKF"
    assert labels.group_attrs(mc)["state"]["en"] == "motion capture, 100 Hz, 10 ms delay, frame turned 30°, 1% frames lost"
    assert "动捕" in labels.summary(mc)["zh"] and "动捕" not in labels.summary(fc)["zh"]
    last = labels.facts(mc)[-1]
    assert last["raw"] == "state_source.mocap" and "30°" in last["value"]["zh"] and "1 %" in last["value"]["zh"]
    assert all(f["raw"] != "state_source.mocap" for f in labels.facts(fc))
    older = {k: v for k, v in fc.items() if k != "state_source"}   # runs flown before the key existed
    assert labels.state_source_text(older)["en"] == "the FC's EKF"
    # the variants a check batch flies get different titles
    vs = [{}, {"align_heading": False}, {"outages": [[10.0, 0.5]]}, {"yaw_err_deg": 15.0, "yaw_err_t_s": 8.0}]
    texts = [labels.state_source_text(load_scenario({"state_source": {"type": "mocap", "mocap": {"frame_yaw_deg": 30.0, **v}}}))
             for v in vs]
    assert len({t["zh"] for t in texts}) == 4 and len({t["en"] for t in texts}) == 4
    assert texts[0]["zh"] == "动捕 100 Hz、延迟 10 ms、坐标系转 30°", texts[0]
    assert texts[3]["en"] == "motion capture, 100 Hz, 10 ms delay, frame turned 30°, yaw error 15° from 8 s"
    # a refused handover is its own cause, not "run failed"
    summ = {"outcome": "error", "reason": "handover refused: heading offset 45.0 deg, expected 30.0"}
    assert labels.causes(summ, [], None) == [{"id": "refused", "name": labels.L("交接被拒", "handover refused")}]
    assert labels.causes({"outcome": "error", "reason": "x"}, [], None)[0]["id"] == "error"


if __name__ == "__main__":
    tests = [(k, f) for k, f in sorted(globals().items()) if k.startswith("test_") and callable(f)]
    for name, fn in tests:
        fn()
        print(f"ok  {name}")
    print(f"{len(tests)} passed")
