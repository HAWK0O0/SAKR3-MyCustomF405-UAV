"""Unit checks of the ground loop's parts, no SITL: clocks, telemetry, the echo check, the pipeline on
synthetic data, the handover checks, the rectangular fence and predicted stops, the emulated link, the
transmit guard, switching between laws, the scenario checks of the indoor site.

    python sim/tests/test_unit_ground.py
"""
from __future__ import annotations

import copy
import math
import sys
from pathlib import Path
from types import SimpleNamespace

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))

import numpy as np  # noqa: E402

from analysis import labels  # noqa: E402
from client.clock import WRAP_MS, FcClock, OffsetFilter  # noqa: E402
from client.controller import Command, PDPositionController, Setpoint, State  # noqa: E402
from client.law_manager import LawManager  # noqa: E402
from client.pipeline import EchoMonitor, GroundPipeline, HandoverWindow, handover_problems  # noqa: E402
from client.state_source import MocapSample, MocapState  # noqa: E402
from client.supervisor import SafetyLimits, Supervisor, brake_stop_alt, brake_stop_point, thrust_acceleration  # noqa: E402
from client.telemetry import FcTelemetry  # noqa: E402
from runner.link_sim import Channel, msg_id, split_frames  # noqa: E402
from runner.scenario import load_scenario  # noqa: E402

SITE = SIM / "scenarios" / "indoor"
OFF = 123_456.0                       # ground - FC [ms] of the synthetic flights


def raises(exc, fn, *a, text="", **k):
    try:
        fn(*a, **k)
    except exc as e:
        assert text in str(e), e
        return
    raise AssertionError(f"{exc.__name__} not raised")


# ---------------------------------------------------------------- clocks
def test_offset_filter_takes_the_fastest_packet_and_survives_wrap_and_reboot():
    rng, f = np.random.default_rng(1), OffsetFilter()
    for i in range(500):
        f.update(i * 20.0, i * 20.0 + OFF + 8 + rng.exponential(5))
    assert 8.0 <= f.offset - OFF < 8.5
    g = OffsetFilter()
    for i in range(100):                                   # time_boot_ms is a uint32
        t = WRAP_MS - 1000 + 20 * i
        g.update(t % WRAP_MS, t + 50)
    assert abs(g.offset - 50) < 1e-6 and g.resets == 0
    for i in range(3):                                     # one late datagram with three messages
        f.update(100.0 + i, 20_000.0 + OFF + i)
    assert f.resets == 0 and f.offset - OFF < 8.5
    for i in range(20):                                    # the FC restarted
        f.update(200.0 + 20 * i, 20_100.0 + 20 * i + OFF)
    assert f.resets == 1 and abs(f.offset - (19_900 + OFF)) < 1e-6


def test_timesync_beats_one_way_and_ignores_useless_answers():
    c, rng = FcClock(), np.random.default_rng(2)
    for i in range(300):
        t = i * 20.0
        c.on_stamp(t, t + OFF + 12 + rng.exponential(4))
    assert c.offset - OFF >= 12 and math.isinf(c.uncertainty_ms)
    for i in range(50):
        up, down = 10 + rng.exponential(4), 10 + rng.exponential(4)
        ts1 = 1000 + i * 100 + OFF
        assert c.on_timesync(ts1, ts1 + down - OFF, ts1 + down + up)
    assert abs(c.offset - OFF) <= c.uncertainty_ms < 13
    assert not c.on_timesync(5000.0, 0.0, 5010.0) and not c.on_timesync(5000.0, 1.0, 4000.0)


# ---------------------------------------------------------------- synthetic telemetry
def feed_att(tel, fc_ms, delay=10.0, yaw=0.1, kind="ATTITUDE", thrust=0.52):
    if kind == "ATTITUDE":
        f = dict(time_boot_ms=fc_ms, roll=0.0, pitch=0.0, yaw=yaw, rollspeed=0.0, pitchspeed=0.0, yawspeed=0.0)
    else:
        f = dict(time_boot_ms=fc_ms, q=[1.0, 0.0, 0.0, 0.0], thrust=thrust)
    return tel.feed(kind, f, fc_ms + OFF + delay)


def test_telemetry_ignores_old_messages_and_counts_losses():
    tel = FcTelemetry()
    assert feed_att(tel, 100) and feed_att(tel, 120)
    assert not feed_att(tel, 100, delay=80) and tel.att.fc_ms == 120 and tel.stale["ATTITUDE"] == 1
    assert abs(tel.age_ms(tel.att, 120 + OFF + 30) - 20) < 1e-6        # one-way only: 10 ms too young
    for s in (250, 251, 254, 255, 0, 3):
        tel.on_seq((1, 1), s)
    assert tel.seq_lost == 2 + 2 and tel.seq_seen == 6
    feed_att(tel, 130_000)
    for k in range(16):                                                # an old datagram is not a reboot, 0.3 s of them are
        assert tel.clock.resets == 0 and tel.att.fc_ms == 130_000
        tel.feed("ATTITUDE", dict(time_boot_ms=50 + 20 * k, roll=0, pitch=0, yaw=0, rollspeed=0, pitchspeed=0, yawspeed=0),
                 130_100 + 20 * k + OFF)
    assert tel.clock.resets == 1 and tel.att.fc_ms == 50 + 300          # after a reboot the old data are gone


def count(msgs, stamp_every=4):
    """FcTelemetry after messages [(number sent, sender)], 160 per s; every stamp_every-th of sender 1 has a time stamp."""
    tel = FcTelemetry()
    for i, who in msgs:
        tel.on_seq((1, who), i % 256, 6.25 * i if who == 1 and i % stamp_every == 0 else None)
    return tel


def test_losses_in_one_block_and_overtaken_messages():
    stream = lambda *parts: [(i, 1) for a, b in parts for i in range(a, b)]            # noqa: E731
    for gap in (0, 1, 127, 128, 200, 223, 224, 255, 256, 257, 300, 480, 900, 9600):    # the number goes round after 1.6 s
        assert abs(count(stream((0, 1000), (1000 + gap, 3000 + gap))).seq_lost - gap) <= 1, gap
        # the computer stood still: the receive buffer kept the beginning, the rest is lost
        assert abs(count(stream((0, 1100), (1100 + gap, 1150 + gap), (1150 + gap, 3000 + gap))).seq_lost - gap) <= 1, gap
    two = count(stream((0, 1000), (1480, 2000), (2600, 3000)))
    assert two.seq_lost == 480 + 600
    for late in (1, 3, 6, 30):                                         # the first one after an outage is an old one
        assert abs(count([*stream((0, 1000)), (999 - late, 1), *stream((1480, 2000))]).seq_lost - 480) <= 1, late
    tel = FcTelemetry()
    for i in (0, 1, 3, 2, 4, 6, 7, 5, 8):                              # overtaken, not lost
        tel.on_seq((1, 1), i)
    assert tel.seq_lost == 0
    assert count([(i, 1) for i in (*range(1000), 1001, 1000, 1004, 1003, 1002, *range(1005, 1100))]).seq_lost == 0
    assert count([(i, 1) for i in (*range(1000), 999, 999, *range(1000, 1100))]).seq_lost == 0        # sent twice


def test_losses_with_a_second_component_on_the_link():
    """A gimbal or the Wi-Fi bridge counts its own messages; the outage of the first is judged without them."""
    rng = np.random.default_rng(1)
    for every in (3, 16, 32, 160):
        for gap in (480, 620):
            first = int(rng.integers(0, every))
            msgs = [(i, 1) for i in (*range(2000), *range(2000 + gap, 4000))]
            other = {i: i // every for i in range(first, 4000, every)}
            both = [m for i, _ in msgs for m in ([(i, 1), (other[i], 2)] if i in other else [(i, 1)])]
            seen = sum(w == 2 for _, w in both)
            assert count(both).seq_lost == gap + (len(other) - seen) % 256, (every, gap)


def test_no_loss_is_invented():
    flat = [(i, 1) for i in range(20_000)]
    tel = FcTelemetry()                                                # a minute without a time stamp, everything received
    for i, _ in flat:
        tel.on_seq((1, 1), i % 256, 6.25 * i if i % 4 == 0 and not 5000 < i < 15_000 else None)
    assert tel.seq_lost == 0
    tel = FcTelemetry()                                                # the FC restarts: its numbers and its clock begin again
    for i in range(1000):
        tel.on_seq((1, 1), i % 256, 60_000 + 6.25 * i if i % 4 == 0 else None)
    for i in range(1000):
        tel.on_seq((1, 1), i % 256, 900 + 6.25 * i if i % 4 == 0 else None)
    assert tel.seq_lost == 0
    tel = FcTelemetry()                                                # the uint32 of the clock goes round
    for i in range(2000):
        tel.on_seq((1, 1), i % 256, (WRAP_MS - 6000 + 6.25 * i) % WRAP_MS if i % 4 == 0 else None)
    assert tel.seq_lost == 0
    tel = FcTelemetry()                                                # few messages at first, then the rate asked for
    n = 0
    for t in range(0, 20_000, 10):
        for _ in range(2 if t > 5000 else t % 1000 == 0):
            tel.on_seq((1, 1), n % 256, float(t))
            n += 1
    assert tel.seq_lost == 0


def test_telemetry_goes_on_when_the_fc_clock_goes_round():
    tel, w = FcTelemetry(), WRAP_MS
    n = sum(tel.feed("ATTITUDE", dict(time_boot_ms=t % w, roll=0, pitch=0, yaw=0, rollspeed=0, pitchspeed=0, yawspeed=0),
                     t - w + OFF + 10) for t in np.arange(w - 1000, w + 1000, 20.0))
    assert n == 100 and abs(tel.age_ms(tel.att, 980 + OFF + 30) - 20) < 1e-3, (n, tel.age_ms(tel.att, 980 + OFF + 30))


def test_a_held_target_proves_no_newer_command():
    ec = lambda rx, th: SimpleNamespace(rx_ms=rx, thrust=th)           # noqa: E731
    e = EchoMonitor()
    for i in range(60):                                                # commands scatter; some equal the one held since 400 ms
        e.on_sent(i * 20.0, 0.5 + (0.0 if i % 7 == 6 else 1e-3 * (i % 5 + 1)))
        age = e.check(i * 20.0 + 1, ec(i * 20.0, 0.5 + (0.0 if min(i, 20) % 7 == 6 else 1e-3 * (min(i, 20) % 5 + 1))))
    assert age > 700, age
    e = EchoMonitor()
    for i in range(100):                                               # the law's thrust does not change: nothing to object to
        e.on_sent(i * 20.0, 0.9)
        assert e.check(i * 20.0 + 1, ec(i * 20.0, 0.9)) <= 21


def test_echo_age_counts_from_the_command_the_fc_repeats():
    e = EchoMonitor()
    assert e.check(0.0, None) == 0.0
    for i in range(50):
        e.on_sent(i * 20.0, 0.5 + 1e-3 * i)
    ec = lambda rx, th: SimpleNamespace(rx_ms=rx, thrust=th)           # noqa: E731
    assert e.check(990.0, ec(985.0, 0.5 + 1e-3 * 47)) == 990 - 940     # command 47, sent at 940
    assert e.check(1400.0, ec(1399.0, 0.5 + 1e-3 * 47)) == 460         # the FC still repeats it: 460 ms old
    assert e.check(1500.0, ec(1499.0, 0.123)) == 560                   # a target that was never ours


# ---------------------------------------------------------------- pipeline
class Stream:
    """100 Hz mocap frames of a body at rest, on the ground clock."""
    def __init__(self, pos=(0.0, 0.0, -1.0), yaw=0.05, latency=10.0, stop_ms=math.inf):
        self.pos, self.yaw, self.lat, self.stop, self.n = pos, yaw, latency, stop_ms, 0

    def begin(self, t0_ms):
        pass

    def poll(self, t_ms):
        out = []
        while (t := self.n * 10.0 + OFF) + self.lat <= t_ms:
            self.n += 1
            if t < self.stop:
                out.append(MocapSample(t, self.pos, self.yaw, None))
        return out


def site():
    sc = load_scenario(SITE / "t1_hover.yaml")
    return sc, Supervisor(SafetyLimits(**sc["safety"]), (0.0, 0.0))


def flight(n=200, stream=None, att_until=math.inf, echo_until=math.inf, law=None, mode="GUIDED", seed=0):
    """n steps of the pipeline on synthetic data, commands repeated by the FC 40 ms later."""
    sc, sup = site()
    tel, rng = FcTelemetry(), np.random.default_rng(seed)
    st = MocapState(stream or Stream(), sc["state_source"]["mocap"], 0.15)
    p = GroundPipeline(tel, st, law or PDPositionController(0.52), sup, lambda t: Setpoint((0.0, 0.0, -1.0), 0.05),
                       delta0=0.05)
    tel.feed("HEARTBEAT", {"mode": mode, "armed": True}, 100 + OFF)
    for i in range(6):
        feed_att(tel, i * 20)
    p.start(110 + OFF)
    ticks, sent = [], []
    for i in range(n):
        fc = 120 + 20 * i
        if fc < att_until:
            feed_att(tel, fc, delay=8 + rng.exponential(2))
        if len(sent) > 2 and fc < echo_until:
            feed_att(tel, fc, kind="ATTITUDE_TARGET", thrust=sent[-3])
        tk = p.tick(130 + OFF + 20 * i)
        ticks.append(tk)
        if tk.reason:
            break
        p.note_sent(tk)
        sent.append(tk.thrust)
    return ticks


def test_an_attitude_that_is_no_number_trips_and_raises_nothing():
    sc, sup = site()
    for field in ("roll", "pitch", "yaw"):
        for v in (math.inf, -math.inf, math.nan):
            tel = FcTelemetry()
            p = GroundPipeline(tel, MocapState(Stream(), sc["state_source"]["mocap"], 0.15), PDPositionController(0.52), sup,
                               lambda t: Setpoint((0.0, 0.0, -1.0), 0.05), delta0=0.05, hover=0.52)
            tel.feed("HEARTBEAT", {"mode": "GUIDED", "armed": True}, 100 + OFF)
            for i in range(6):
                feed_att(tel, i * 20), feed_att(tel, i * 20, kind="ATTITUDE_TARGET")
            p.start(110 + OFF)
            f = dict(time_boot_ms=120, roll=0.0, pitch=0.0, yaw=0.0, rollspeed=0.0, pitchspeed=0.0, yawspeed=0.0)
            tel.feed("ATTITUDE", {**f, field: v}, 128 + OFF)
            assert p.tick(130 + OFF).reason.startswith("state fault: non-finite state"), (field, v)


def test_pipeline_runs_is_repeatable_and_trips_for_the_right_reason():
    a, b = flight(), flight()
    assert len(a) == 200 and all(t.reason is None for t in a)
    assert [t.cmd for t in a] == [t.cmd for t in b]                    # a pure function of its inputs
    t = flight(stream=Stream(stop_ms=2000 + OFF))[-1]
    assert "mocap lost" in t.reason and 2.0 < t.t < 2.1
    t = flight(att_until=2000)[-1]
    assert "attitude stale" in t.reason and 2.0 < t.t < 2.1
    t = flight(mode="LOITER")[-1]
    assert t.reason == "FC left GUIDED (LOITER)" and t.owner_mode == "LOITER"

    class Bad:
        def step(self, s, sp, dt):
            return Command(0.0, 0.0, math.nan, 0.5)
    t = flight(law=Bad())[-1]
    assert "controller fault" in t.reason and t.cmd is None


def test_pipeline_notices_commands_that_do_not_arrive():
    class Dither(PDPositionController):                                # thrust differs from step to step
        k = 0

        def step(self, s, sp, dt):
            self.k += 1
            c = super().step(s, sp, dt)
            return Command(c.roll, c.pitch, c.yaw, c.thrust + 1e-3 * (self.k % 97))
    assert flight(law=Dither(0.52))[-1].reason is None
    t = flight(law=Dither(0.52), echo_until=2000)[-1]
    assert "commands not arriving" in t.reason and 2.2 < t.t < 2.5


class FakeLink:
    """An FC that changes its mode on command, except for the commands that get lost. Time is made up."""
    def __init__(self, lost=0, pilot=None, mode="GUIDED", lands_after_ms=3000.0, silent=(0.0, 0.0)):
        self.silent = silent
        self.now, self.lost, self.pilot, self.mode, self.lands = 1000.0, lost, pilot, mode, lands_after_ms
        self.tel, self.cmds, self.landing = FcTelemetry(), [], None
        self.m = self
        self._heartbeat()

    def mode_mapping(self):
        return {"BRAKE": "BRAKE", "LAND": "LAND"}

    def set_mode(self, mode):
        self.cmds.append((self.now, mode))
        if len(self.cmds) > self.lost:
            self.mode = mode

    def _heartbeat(self):
        if self.pilot and self.now >= self.pilot[0]:
            self.mode = self.pilot[1]
        if self.mode == "LAND" and self.landing is None:
            self.landing = self.now
        armed = self.landing is None or self.now - self.landing < self.lands
        if not self.silent[0] < self.now < self.silent[1]:
            self.tel.feed("HEARTBEAT", {"mode": self.mode, "armed": armed}, self.now)

    def pump_until(self, t):
        self.now = t
        self._heartbeat()


def test_brake_and_land_are_repeated_until_confirmed_and_yield_to_a_pilot():
    from client import ground_loop as gl
    real = gl.ground_ms
    try:
        def after(what, secs, **k):
            link = FakeLink(**k)
            gl.ground_ms = lambda: link.now
            loop = gl.GroundLoop(link, None, log=lambda s: None)
            return link, *getattr(loop, what)(secs, 0.0)
        link, _, mode = after("hold_fallback", 4.0, lost=3)
        assert mode is None and link.mode == "BRAKE" and [c for _, c in link.cmds] == ["BRAKE"] * 4
        link, _, mode = after("land", 60.0, lost=3, mode="BRAKE")             # a single LAND could get lost
        assert mode is None and [c for _, c in link.cmds] == ["LAND"] * 4 and not link.tel.armed
        assert link.now < 1000 + 4 * gl.REPEAT_MS + 3500                      # and it stops watching once disarmed
        link, _, mode = after("land", 60.0, lost=99, mode="BRAKE", pilot=(1500.0, "LOITER"))
        assert mode == "LOITER" and max(t for t, _ in link.cmds) < 1500       # the pilot's from then on
        link, _, mode = after("land", 60.0, mode="BRAKE", pilot=(2000.0, "BRAKE"))
        assert mode == "BRAKE" and len(link.cmds) == 1                        # also back to a mode that was ours
        # the link is gone for 10 s, meanwhile the pilot takes over: nothing is sent into the dark, nothing afterwards
        link, rows, mode = after("hold_fallback", 4.0, lost=99, silent=(1000.0, 11_000.0), pilot=(5000.0, "LOITER"))
        assert mode == "LOITER" and max(t for t, _ in link.cmds) <= 1000 + gl.HB_FRESH_MS
        # gone, and nobody took over: BRAKE as soon as it is back, held 4 s from then on
        link, rows, mode = after("hold_fallback", 4.0, lost=2, silent=(1000.0, 11_000.0))
        assert mode is None and link.mode == "BRAKE" and 15_000 < link.now < 15_600
    finally:
        gl.ground_ms = real


def test_a_slow_law_and_a_stall_at_the_end_are_no_completion():
    from client import ground_loop as gl
    real = (gl.ground_ms, gl.mav.send_attitude_target)
    sent = []
    try:
        def fly(step_ms, duration=2.0, stall=None, wait=None, age=20.0):
            link = FakeLink()
            link.drain = link.heartbeat = link.timesync = lambda *a: None
            gl.ground_ms, gl.mav.send_attitude_target = (lambda: link.now), (lambda *a: sent.append(a[1:5]))
            link.tel.feed("ATTITUDE", dict(time_boot_ms=0, roll=0.1, pitch=0, yaw=0.7, rollspeed=0, pitchspeed=0, yawspeed=0), 1000.0)
            def tick(now):
                t = now - 1000.0
                link.now += stall[1] if stall and t >= stall[0] and not done.append(1) and len(done) == 1 else step_ms
                return SimpleNamespace(row={"att_age_ms": age, "reason": "", "fault": False}, reason=None, owner_mode=None,
                                       cmd=Command(0, 0, 0, 0.5), yaw_fc=0.0, thrust=0.5)
            done = []
            link.tel.clock.on_stamp(0.0, 1000.0)
            pipe = SimpleNamespace(start=lambda t: None, tick=tick, note_sent=lambda tk: None, sup=site()[1], hover=0.6)
            keep = link.pump_until
            late = [wait] if wait else []                          # the computer sleeps between two steps
            link.pump_until = lambda t: keep(max(t, link.now) + (late.pop()[1] if late and t - 1000.0 >= late[0][0] else 0.0))
            return gl.GroundLoop(link, pipe, log=lambda s: None).run(duration)
        sent.clear()
        assert fly(1.0).end_reason == "duration" and len(sent) == 101
        r = fly(1.0, age=149.7)                                        # the link's fault, not that of a law which took 1 ms
        assert r.trip == "attitude stale: 0.151 s old (limit 0.15 s)" and labels.trip_kind(r.trip) != "fault", r.trip
        sent.clear()
        r = fly(250.0)
        assert r.trip == "controller fault: the step took 250 ms"
        assert sent == [(0.0, 0.0, 0.7, 0.6)]                          # not the law's: level, hover thrust, ahead of BRAKE
        r = fly(1.0, stall=(1900.0, 400.0))
        assert r.trip and "stalled" in r.trip or "the step took" in r.trip
        assert fly(1.0, wait=(1900.0, 400.0)).trip.startswith("loop stalled: no step for 0.4")       # not a completed run
        assert labels.trip_kind("loop stalled: no step for 3.99 s (limit 0.3 s)") == "stall" and labels.trip_kind(r.trip) == "fault"
    finally:
        gl.ground_ms, gl.mav.send_attitude_target = real


def test_a_run_on_a_computer_that_was_too_slow_is_void():
    from runner.ground_run import GroundFlight
    from runner.run import _flight_outcome
    gf = GroundFlight.__new__(GroundFlight)
    def outcome(late, gap, limit=40.0, trip=None):
        gf.sc = {"run": {"host_late_max_ms": limit}}
        gf.loop = SimpleNamespace(late_max_ms=late, skipped=0, period=20.0)
        gf.link_stats = {"up": {"source_gap_max_ms": gap}}
        return _flight_outcome(None, {"trip": trip}, gf.host())
    assert outcome(39, 59) == ("ok", "") and outcome(500, 500, None) == ("ok", "")
    for a in ((130, 30, 40.0, "attitude stale: 0.160 s old (limit 0.15 s)"), (130, 30), (3, 75)):
        o, why = outcome(*a)
        assert o == "error" and why.startswith("computer too slow"), (a, o, why)
    assert "电脑来不及" in labels.reason_text(outcome(130, 75)[1])["zh"] and "sim" not in labels.reason_text(outcome(130, 75)[1])["zh"]


def test_handover_window_and_its_refusals():
    sc, sup = site()
    mc = sc["state_source"]["mocap"]

    def window(stream=None, echo=True, mode="GUIDED"):
        tel = FcTelemetry()
        beat = lambda t: mode and tel.feed("HEARTBEAT", {"mode": mode, "armed": True}, t + OFF)       # noqa: E731
        beat(-100)
        w = HandoverWindow(tel, MocapState(stream or Stream(), mc, 0.15))
        for i in range(50):
            feed_att(tel, i * 20)
            if i % 5 == 0:
                beat(i * 20)
            if echo:
                feed_att(tel, i * 20, kind="ATTITUDE_TARGET", thrust=0.50 + 0.001 * (i % 2))
            w.tick(i * 20 + OFF + 12)
        return w.result()
    h = window()
    assert abs(h["delta0_deg"] - math.degrees(0.05)) < 0.01 and abs(h["fc_thrust"]["mean"] - 0.5005) < 1e-4
    margin = sup.reference_margin(lambda t: Setpoint((0.0, 0.0, -1.0), 0.0), 2.0)
    ok = dict(expect_deg=2.9, planned_xy=(0.0, 0.0), tol_m=0.3, margin=margin)
    assert handover_problems(h, mc, sup, **ok) == []
    has = lambda w, **k: " | ".join(handover_problems(w, mc, sup, **{**ok, **k}))       # noqa: E731
    assert "heading offset" in has(h, expect_deg=40.0)
    assert "planned handover point" in has(h, planned_xy=(1.0, 0.0))
    assert "leaves the fence" in has(h, margin={**margin, "fence_stop_m": -0.1})
    assert "hover thrust estimate refused" in has(window(echo=False))
    assert handover_problems(window(echo=False), mc, sup, **ok, need_thrust=False) == []     # not used, not needed
    assert "too few mocap samples" in has(window(Stream(stop_ms=-1e9)))
    assert "mode is not known" in has(window(mode=None))               # then a pilot's takeover would not be seen either
    assert "the FC is in LOITER, not GUIDED" in has(window(mode="LOITER"))
    assert handover_problems(window(mode="LOITER"), mc, sup, **ok, need_mode=None) == []       # only watching


# ---------------------------------------------------------------- fence
def test_rect_fence_and_predicted_stops():
    sc, sup = site()
    assert sup.lim.inner_rect() == (-2.55, 2.55, -1.55, 1.55)
    st = lambda x, y, z, v: State(0.0, (x, y, z), v, 0.0, 0.0, 0.0, (0.0, 0.0, 0.0))     # noqa: E731
    assert sup.check(st(2.5, 1.5, -1.0, (0, 0, 0))) is None
    assert "fence" in sup.check(st(0, 1.6, -1.0, (0, 0, 0)))
    assert "fence" in sup.check(st(0, 1.0, -1.0, (0, 0.6, 0)))         # stops outside
    assert sup.check(st(0, 1.0, -1.0, (0, -0.6, 0))) is None           # flies inwards
    assert "altitude" in sup.check(st(0, 0, -1.5, (0, 0, -0.4)))       # climbs into the limit
    assert "tracking error" in sup.check(st(0.9, 0, -1.0, (0, 0, 0)), Setpoint((0.0, 0.0, -1.0), 0.0))
    x, _ = brake_stop_point((0, 0), (1.0, 0))
    assert 1.4 < x < 1.8 and abs(brake_stop_alt(1.0, -0.5) - (1.0 - brake_stop_point((0, 0), (0.5, 0))[0])) < 1e-9
    lean = State(0.0, (0, 0, -1.0), (0, 0.5, 0), math.radians(20), 0.0, 0.0, (0.0, 0.0, 0.0))        # right wing down: to +y
    a = thrust_acceleration(lean, 1.0)
    assert abs(a[0]) < 1e-9 and 3.0 < a[1] < 3.7 and 0 < a[2] < 1.0
    assert sup.stop_point(lean.pos, lean.vel, a)[1] > sup.stop_point(lean.pos, lean.vel)[1] + 0.4
    sink = st(0, 0, -0.9, (0, 0, 0.2))                                 # 20 % too little thrust: it will not stop in time
    assert sup.check(sink) is None and "predicted stop" in sup.check(sink, None, thrust_acceleration(sink, 0.8))
    raises(ValueError, SafetyLimits, fence_type="rect", text="fence_rect_m")
    raises(ValueError, SafetyLimits, fence_type="rect", fence_rect_m=[-1, 1, -0.3, 0.3], body_radius_m=0.35,
           text="nothing left")


def test_scenarios_of_the_site_fit_and_unfit_ones_are_refused():
    for f in ("t1_hover", "t2_height", "t3_circle", "t4_figure8"):
        sc = load_scenario(SITE / f"{f}.yaml")
        assert sc["loop"]["clock"] == "ground" and sc["state_source"]["type"] == "mocap"
    big = {**copy.deepcopy(load_scenario(SITE / "t4_figure8.yaml"))}
    big["task"]["trajectory"]["size_m"] = 2.4
    raises(AssertionError, load_scenario, big, text="does not fit the fence")
    late = copy.deepcopy(load_scenario(SITE / "t1_hover.yaml"))
    late["run"]["speedup"] = 5.0
    raises(AssertionError, load_scenario, late)
    assert load_scenario(SIM / "scenarios" / "t4_steps.yaml")["loop"]["clock"] == "fc"      # the old ones as before


# ---------------------------------------------------------------- link emulator
def test_frames_are_cut_and_the_channel_delays_and_drops():
    v2 = bytes([0xFD, 2, 0, 0, 7, 1, 1, 30, 0, 0, 9, 9, 1, 2])
    v1 = bytes([0xFE, 1, 8, 1, 1, 0, 5, 3, 4])
    signed = bytes([0xFD, 1, 1, 0, 7, 1, 1, 82, 0, 0, 9, 3, 4]) + bytes(13)
    buf = bytearray(v2 + v1 + signed + v2[:6])
    fr = split_frames(buf)
    assert [len(f) for f in fr] == [14, 9, 26] and bytes(buf) == v2[:6]
    assert [msg_id(f) for f in fr] == [30, 0, 82]
    cfg = {"delay_s": 0.02, "jitter_s": 0.005, "drop_prob": 0.1, "burst_rate_hz": 0.0, "burst_mean_s": 0.1}
    ch = Channel(cfg, [(5.0, 6.0)], np.random.SeedSequence(3), 10.0, False)
    assert ch.release(1.0, None, None) == 1.0 and ch.n == 0            # not started: passed on
    before = [ch.release(0.01 * i, 0.01 * i, None) for i in range(2000)]   # sync window: delayed and dropped too
    ok = [x for x in before if x is not None]
    assert 0.07 < 1 - len(ok) / 2000 < 0.13 and all(b >= a for a, b in zip(ok, ok[1:]))
    assert min(x - 0.01 * i for i, x in enumerate(before) if x is not None) >= 0.02
    assert all(ch.release(30 + t, 30 + t, t) is None for t in (5.0, 5.5, 5.99))
    assert any(ch.release(40 + t, 40 + t, t) is not None for t in (6.0, 6.1, 6.2))
    sy = Channel({**cfg, "drop_prob": 0.0}, [], np.random.SeedSequence(3), 10.0, False, [(2.0, 2.5)])
    assert sy.release(1.0, 1.9, None) is not None and sy.release(1.1, 2.2, None) is None


# ---------------------------------------------------------------- transmit guard and laws
def test_tx_guard_lets_through_only_its_level():
    from pymavlink import mavutil

    from client.fc_link import FcLink, TxBlocked
    M, out = mavutil.mavlink, []
    mav = M.MAVLink(SimpleNamespace(write=out.append), srcSystem=250)
    m = SimpleNamespace(mav=mav, target_system=1, target_component=1, recv_msg=lambda: None, fd=None)
    link = FcLink(m, FcTelemetry(), "telemetry")
    link.heartbeat()
    link.timesync(0)
    link.request_rates(50)
    n = len(out)
    assert n == 7
    for send in (lambda: mav.set_attitude_target_send(0, 1, 1, 0, [1, 0, 0, 0], 0, 0, 0, 0.5),
                 lambda: mav.command_long_send(1, 1, M.MAV_CMD_COMPONENT_ARM_DISARM, 0, 1, 0, 0, 0, 0, 0, 0),
                 lambda: mav.set_mode_send(1, 1, 17),
                 lambda: mav.param_set_send(1, 1, b"X", 1.0, 9)):
        raises(TxBlocked, send)
    link.guard.lower("silent")
    raises(TxBlocked, link.heartbeat)
    raises(ValueError, link.guard.lower, "control")
    assert len(out) == n and sum(link.guard.blocked.values()) == 5     # nothing reached the port


ST, SP = State(0.0, (0.0, 0.0, -1.0), (0.0, 0.0, 0.0), 0.0, 0.0, 0.0, (0.0, 0.0, 0.0)), Setpoint((0.0, 0.0, -1.0), 0.0)


def test_law_manager_switches_only_when_allowed_and_blends():
    class Fixed:
        def __init__(self, th):
            self.th, self.resets = th, 0

        def reset(self):
            self.resets += 1

        def step(self, s, sp, dt):
            return Command(0.0, 0.0, 0.0, self.th)
    a, b = Fixed(0.4), Fixed(0.6)
    mg = LawManager({"a": a, "b": b}, "a", shadow=("b",), blend_s=0.1)
    assert mg.step(ST, SP, 0.02).thrust == 0.4 and mg.shadow_out["b"].thrust == 0.6
    assert mg.select("b") == (False, "switching is locked") and mg.active == "a"
    mg.allow_switch = True
    assert mg.select("b")[0] and b.resets == 1
    th = [mg.step(ST, SP, 0.02).thrust for _ in range(8)]
    assert 0.4 <= th[0] < 0.6 and th == sorted(th) and th[-1] == 0.6 and mg.switches == [("a", "b")]


if __name__ == "__main__":
    tests = [(k, f) for k, f in sorted(globals().items()) if k.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"ok  {name}")
        except Exception as e:                                         # noqa: BLE001
            import traceback
            failed += 1
            print(f"FAIL {name}: {e!r}")
            traceback.print_exc()
    print(f"{len(tests) - failed} passed" + (f", {failed} failed" if failed else ""))
    sys.exit(bool(failed))
