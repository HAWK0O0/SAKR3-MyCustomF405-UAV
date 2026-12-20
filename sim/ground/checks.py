"""The pre-flight checklist as a program: what was received, measured against the limits of site.yaml.

    Collector   takes every row and the state of the core while data come in (live or replayed)
    evaluate()  -> [Item]: what was measured, the limit, the verdict

Nothing is asked of the vehicle. An item that could not be measured says so and is not a pass. `placeholder`
marks a limit that nobody has confirmed by a measurement: such a pass means "as assumed", not "safe".

Moving the vehicle by hand, propellers off (`ground check --axes`): the program asks for three moves, forward,
right and up, each about half a metre and then still, and finds out along which axis the mocap saw the vehicle
go, in the vehicle's own directions (through its mocap heading). While the motors are armed, or the flight
controller has gone silent and may have been armed since, it asks for none. Tilting it by more than 10 degrees at
any time compares the roll and pitch of mocap and flight controller: both angles, each way it is tilted. Tilted to
the right only, a mocap body whose nose points elsewhere shows a pitch that the flight controller does not see.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from client.mocap_io import RATE_TOL
from client.state_source import circular_stats, wrap_pi

MOVES = (("forward", 0, 1.0), ("right", 1, 1.0), ("up", 2, -1.0))       # name, vehicle axis (z down), sign
MOVE_M, STILL_M, STILL_S, TILT_DEG = 0.3, 0.02, 1.0, 10.0               # what counts as a move, still, tilted
HEARTBEAT_MS = 3000.0       # one comes every second: an older one does not tell whether the motors are armed now
CONNECT_S = 6.0             # a first attitude up to this late is no gap: a heartbeat, then the request, perhaps a second one
LATENCY_MIN_MS = 0.5        # a camera system needs longer: the field is not filled, or not in ms
NO_LATENCY_MAX = 0.02       # share of the frames used without a believable latency


@dataclass
class Item:
    name: str
    verdict: str                     # ok | fail | warn | not measured
    measured: str
    limit: str = ""
    placeholder: bool = False
    hint: str = ""


class Collector:
    """The rows of the check and the few things they do not contain."""

    def __init__(self, core):
        self.core = core
        self.rows: list[dict] = []
        self.mocap: list[tuple] = []                    # used frames: capture time, x, y, z, roll, pitch, yaw, late_ms, motors armed
        self.latency: list[float] = []                  # as reported, one per used frame
        self.tilt: list[tuple] = []                     # tilted: FC roll, pitch, mocap roll, pitch [rad]
        self.moves: dict[str, tuple] = {}               # name -> displacement in vehicle axes [m]
        self.todo: list = []                            # moves still asked for
        self.base = None
        self.axes = self.was_armed = False
        self._warned = None                             # why it stopped asking: armed, silent
        self._last = None
        self.tail_ms = 0.0                              # how late the computer was when the time was over
        self.say = lambda text: None

    def ask_moves(self, say) -> None:
        self.todo, self.say, self.axes = list(MOVES), say, True

    def on_row(self, now: float, row: dict) -> None:
        self.rows.append(row)
        last, tel = self.core.mocap.last, self.core.tel
        self.was_armed |= tel.armed
        if last and last is not self._last:             # at most one per step: enough for noise and axes
            self._last = last
            self.mocap.append((last["t_ms"], *last["pos"], *last["rpy"], last["late_ms"], tel.armed))
            if last["latency_ms"] is not None:
                self.latency.append(last["latency_ms"])
            att = tel.att
            if att and max(abs(att.roll), abs(att.pitch)) > math.radians(TILT_DEG) and math.hypot(*att.rate) < 1.0:
                self.tilt.append((att.roll, att.pitch, last["rpy"][0], last["rpy"][1]))
        why = "armed" if tel.armed else "silent" if tel.mode_rx_ms is not None and now - tel.mode_rx_ms > HEARTBEAT_MS else None
        if self.axes and why:
            if self._warned != why:
                self.say("the motors are armed, keep away from the vehicle: disarm first" if why == "armed" else
                         "the flight controller is silent: nobody knows whether the motors are armed, keep away from the vehicle")
            self._warned, self.base = why, None
        elif self.todo and (tel.mode is not None or now - self.rows[0]["ground_ms"] > 5e3):     # the first heartbeat tells whether it is armed
            self._warned = None
            self._move()

    def _still(self):
        """Mean position and heading of the last second if the vehicle did not move in it."""
        if not self.mocap:
            return None
        t1, part = self.mocap[-1][0], []
        for m in reversed(self.mocap):
            part.append(m)
            if t1 - m[0] > 1e3 * STILL_S:
                break
        a = np.array([m[1:4] for m in part])
        if len(a) < 10 or t1 - part[-1][0] < 1e3 * STILL_S or np.ptp(a, axis=0).max() > STILL_M:
            return None
        return a.mean(0), circular_stats([m[6] for m in part])[0]

    def _move(self) -> None:
        got = self._still()
        if got is None:
            return
        name = self.todo[0][0]
        if self.base is None:
            self.base = got
            self.say(f"now move it {name} by about half a metre (forward = where the nose points), then hold it still")
            return
        d = got[0] - self.base[0]
        if np.linalg.norm(d) < MOVE_M:
            return
        c, s = math.cos(self.base[1]), math.sin(self.base[1])
        v = self.moves[name] = (float(c * d[0] + s * d[1]), float(-s * d[0] + c * d[1]), float(d[2]))
        self.say(f"seen: {v[0]:+.2f} m forward, {v[1]:+.2f} m right, {-v[2]:+.2f} m up")
        self.todo.pop(0)
        self.base = got
        self.say(f"now move it {self.todo[0][0]}, the same way" if self.todo else "all three moves seen. Now tilt it slowly by "
                 "15 degrees or more to the right, hold it for 2 s, and then the same nose up, to compare roll and pitch")


def _p(v, q) -> float:
    return float(np.percentile(v, q))


class _List:
    def __init__(self, placeholders):
        self.items: list[Item] = []
        self.placeholders = set(placeholders)

    def add(self, name, good, measured, limit="", key=None, hint="", bad="fail") -> None:
        """good: True, False or None (not measured). key: the setting the limit comes from."""
        self.items.append(Item(name, "not measured" if good is None else "ok" if good else bad, measured, limit,
                               key in self.placeholders, "" if good else hint))


def evaluate(core, col: Collector) -> list[Item]:
    out = _List(core.cfg["placeholders"])
    rows = col.rows
    if not rows:
        return [Item("Check", "not measured", "not a single step was made")]
    secs = (max(rows[-1]["ground_ms"], core.tel.last_rx_ms or 0.0) - rows[0]["ground_ms"]) / 1e3     # what came after the last step counts too
    _fc(out.add, core, rows, secs)
    _mocap(out.add, core, col, secs)
    _together(out.add, core, col)
    _vehicle(out.add, core, col)
    return out.items


def _fc(add, core, rows, secs) -> None:
    tel, cfg, ck, sf = core.tel, core.cfg, core.cfg["check"], core.cfg["safety"]
    n = tel.count["ATTITUDE"]
    if not n:
        return add("FC link", None, "no attitude received", hint="check the address, the cable or bridge, and the MAVLink setting of that port")
    t0, t1 = rows[0]["ground_ms"], rows[-1]["ground_ms"]                    # silence at either end counts as well
    wait = next((r["ground_ms"] for r in rows if math.isfinite(r["att_age_ms"])), t1) - t0
    on = secs - (wait / 1e3 if wait <= 1e3 * CONNECT_S else 0.0)            # connecting is not part of the rate
    hz, least = n / on if on > 0 else 0.0, ck["fc_rate_min"] * cfg["fc"]["rate_hz"]
    add("FC attitude rate", hz >= least, f"{hz:.1f} per s", f"at least {least:g}",
        hint="--telemetry lets this program ask for the rate; otherwise set the stream rates of that port on the FC")
    gap = max(tel.gaps.get("ATTITUDE", math.inf), t1 - (tel.att.rx_ms if tel.att else t0), wait if wait > 1e3 * CONNECT_S else 0.0) / 1e3
    add("FC longest gap", gap <= ck["fc_gap_max_s"], f"{gap:.3f} s", f"{ck['fc_gap_max_s']:g} s", hint="a law in control would be stopped by such a gap")
    st = tel.stats()
    if tel.seq_seen:
        add("FC messages lost", st["loss_frac"] <= ck["loss_max"], f"{st['loss_frac']:.2%} ({st['lost']})", f"{ck['loss_max']:.0%}", "check.loss_max")
    else:
        add("FC messages lost", None, "not counted")
    clk = st["clock"]
    if clk["n_sync"]:
        add("Round trip", clk["rtt_p95_ms"] <= ck["rtt_p95_max_ms"], f"{clk['rtt_p50_ms']:.1f} ms median, {clk['rtt_p95_ms']:.1f} ms at 95 %, "
            f"{clk['rtt_max_ms']:.1f} ms longest", f"{ck['rtt_p95_max_ms']:g} ms at 95 %", "check.rtt_p95_max_ms")
        add("FC clock", clk["uncertainty_ms"] <= ck["clock_unc_max_ms"], f"offset {clk['offset_ms']:.1f} ms, known to {clk['uncertainty_ms']:.1f} ms",
            f"{ck['clock_unc_max_ms']:g} ms", "check.clock_unc_max_ms")
    else:
        add("Round trip", None, "no answer to a clock request", hint="needs --telemetry: this program has to ask")
        add("FC clock", None, f"offset {clk['offset_ms']:.1f} ms from one-way stamps, too large by the smallest delay of the link", hint="needs --telemetry")
    add("FC restarts", tel.clock.resets == 0, str(tel.clock.resets), "0")
    ages = [r["att_age_ms"] for r in rows if math.isfinite(r["att_age_ms"])]
    if ages:
        lim = 1e3 * sf["att_timeout_s"]
        add("Attitude age at a step", _p(ages, 99) <= lim, f"{_p(ages, 50):.0f} ms median, {_p(ages, 99):.0f} ms at 99 %", f"{lim:.0f} ms")


def _mocap(add, core, col, secs) -> None:
    mc, cfg, ck, sf = core.mocap, core.cfg["mocap"], core.cfg["check"], core.cfg["safety"]
    s = mc.stats()
    if not s["received"]:
        return add("Mocap", None, "nothing received", hint=f"is the bridge running and sending to udp {cfg['host']}:{cfg['port']}?")
    others = [f"{k} ({v})" if v else k for k, v in s["bodies"].items() if k != str(mc.body)]
    add("Mocap body", s["used"] > 0, f"body {mc.body}: {s['used']} frames used" + (f"; also seen: {', '.join(others)}" if others else ""),
        "the configured body", "mocap.body_id", hint="no usable frame of it. Set mocap.body_id to the vehicle's")
    ours = s["received"] - s["other_body"] - s["bad_packet"]
    hz = (ours - s["duplicate"] + s["lost"]) / secs if secs else 0.0
    add("Mocap frame rate", abs(hz / cfg["rate_hz"] - 1) <= ck["mocap_rate_tol"], f"{hz:.1f} per s", f"{cfg['rate_hz']:g} within {ck['mocap_rate_tol']:.0%}",
        "mocap.rate_hz", hint="set mocap.rate_hz to the rate of the mocap software")
    add("Mocap frames lost", None if s["no_number"] else s["lost_frac"] <= ck["mocap_lost_max"],
        f"{s['no_number']} frames without a number" if s["no_number"] else f"{s['lost_frac']:.2%} ({s['lost']})", f"{ck['mocap_lost_max']:.0%}",
        "check.mocap_lost_max", hint="losses show only in the numbers: the bridge has to send the frame number of the mocap software" if s["no_number"] else "")
    rej = {k: s[k] for k in ("bad_packet", "duplicate", "out_of_order", "untracked", "nan", "zero", "bad_quat", "frozen", "out_of_range") if s[k]}
    add("Mocap frames not usable", sum(rej.values()) <= ck["mocap_lost_max"] * max(ours, 1), ", ".join(f"{k} {v}" for k, v in rej.items()) or "none",
        f"{ck['mocap_lost_max']:.0%}", "check.mocap_lost_max", hint="markers covered, reflections, or the body's definition")
    add("Mocap restarts", s["source_resets"] == 0, str(s["source_resets"]), "0")
    ages = [r["mc_age_ms"] for r in col.rows if math.isfinite(r["mc_age_ms"])]
    if ages:
        lim = 1e3 * sf["mocap_timeout_s"]
        add("Mocap age at a step", max(ages) <= lim, f"{_p(ages, 50):.0f} ms median, {max(ages):.0f} ms at most", f"{lim:.0f} ms", "safety.mocap_timeout_s")
    if col.latency:
        mid, high, none = _p(col.latency, 50), _p(col.latency, 95), s["no_latency"] / max(s["used"], 1)
        add("Mocap latency reported", mid >= LATENCY_MIN_MS and high <= ck["mocap_latency_max_ms"] and none <= NO_LATENCY_MAX,
            f"{mid:.1f} ms median, {high:.1f} ms at 95 %" + (f", missing or impossible in {none:.0%} of the frames" if none else ""),
            f"{LATENCY_MIN_MS:g} to {ck['mocap_latency_max_ms']:g} ms", "check.mocap_latency_max_ms",
            hint="too low or impossible: the field is not filled by the system, has another unit (ms needed) or the wrong sign. The capture time is wrong by it")
    else:
        add("Mocap latency reported", None, "the frames carry none", hint="the capture time is then a guess: set mocap.default_latency_ms")
    late, rate, own = [m[7] for m in col.mocap if m[7] is not None], mc.clock_rate, cfg["clock"] == "source"
    if rate is None:
        add("Mocap clock", None, "compared over 10 s, not enough frames with t_ms" if late else "the frames carry no t_ms",
            hint="let it run longer" if late else "without t_ms the capture time is receive time - latency")
    else:
        add("Mocap clock", not s["clock_off"], f"t_ms runs at {rate:.4g} times this computer's clock" + (f", wrong in {s['clock_off']} stretches of 5 s" if s["clock_off"] else ""),
            f"1 within {RATE_TOL:.0%}", hint="t_ms is not in ms: convert it in the bridge. Or the mocap computer's clock was set meanwhile", bad="fail" if own else "warn")
    if late and s["clock_off"]:
        add("Mocap delay not reported", None, "needs a t_ms in ms", hint="see Mocap clock")
    elif late:
        add("Mocap delay not reported", _p(late, 95) <= ck["mocap_jitter_max_ms"], f"{_p(late, 50):.1f} ms median, {_p(late, 95):.1f} ms at 95 %, after the fastest frame",
            f"{ck['mocap_jitter_max_ms']:g} ms", "check.mocap_jitter_max_ms", hint="use mocap.clock: source if the system's time stamps are evenly spaced" if not own else
            "t_ms is not the capture time, or the network is slow: without this fixed use mocap.clock: latency",
            bad="fail" if own else "warn")
    rest = _quietest(col.mocap)
    if rest is None:
        return add("Mocap noise at rest", None, "never still for 5 s with the motors off", hint="let the vehicle stand still for 5 s or more, disarmed")
    sd, yaw_sd = rest
    add("Mocap noise at rest", 1e3 * max(sd) <= ck["noise_max_mm"], "standard deviation " + " / ".join(f"{1e3 * v:.2f}" for v in sd)
        + f" mm in x / y / z, {yaw_sd:.2f} deg in yaw", f"{ck['noise_max_mm']:g} mm", "check.noise_max_mm")


def _together(add, core, col) -> None:
    cfg, ck = core.cfg["mocap"], core.cfg["check"]
    d = [wrap_pi(r["yaw_fc"] - r["mc_yaw"]) for r in col.rows
         if r["mc_new"] and r["mc_age_ms"] < 100 and abs(r["r"]) < 0.2 and math.isfinite(r["yaw_fc"]) and math.isfinite(r["mc_yaw"])]
    if len(d) < 50:
        add("Heading FC - mocap", None, f"only {len(d)} pairs of samples", hint="needs both streams and a vehicle that does not turn")
    else:
        m, sd = circular_stats(d)
        exp = cfg["offset_expect_deg"]
        near = exp is None or abs(math.degrees(wrap_pi(m - math.radians(exp)))) <= cfg["offset_tol_deg"]
        add("Heading FC - mocap", sd <= cfg["align_sd_max_deg"] and near, f"{math.degrees(m):+.1f} deg, scatter {sd:.2f} deg",
            f"scatter {cfg['align_sd_max_deg']:g} deg" + ("; no expected value set" if exp is None else f", {exp:g} +- {cfg['offset_tol_deg']:g} deg"),
            "mocap.align_sd_max_deg", hint="compass disturbed, or the nose of the mocap body points elsewhere: mocap.body_yaw_deg")
    t, said, bad, missing = np.degrees(np.array(col.tilt, float).reshape(-1, 4)), [], False, []
    for k, name, how in ((0, "to the right", "to the right"), (1, "nose up", "nose up")):      # both angles, each way the FC sees it tilted
        u = t[np.abs(t[:, k]) > TILT_DEG]
        if len(u) < 10:
            said.append(f"not tilted {name}")
            missing.append(how)
            continue
        d = np.median(np.abs(u[:, :2] - u[:, 2:]), axis=0)
        said.append(f"tilted {name} by up to {np.abs(u[:, k]).max():.0f} deg: roll differs by {d[0]:.1f} deg, pitch by {d[1]:.1f} deg (median)")
        bad |= d.max() > ck["tilt_diff_max_deg"]
    add("Roll and pitch, FC and mocap", False if bad else None if missing else True, ", ".join(said), f"{ck['tilt_diff_max_deg']:g} deg", "check.tilt_diff_max_deg",
        hint="wrong sign or exchanged axes: mocap.axes; or the mocap body was created tilted or turned: mocap.body_yaw_deg" if bad else
        f"tilt it by hand by 15 degrees or more {' and '.join(missing)}, hold it for 2 s")
    for name, axis, sign in MOVES:
        if name not in col.moves:
            add(f"Move by hand: {name}", None, "not done", hint="ground check --axes")
            continue
        v = col.moves[name]
        most = ("forward or back", "right or left", "up or down")[int(np.argmax(np.abs(v)))]
        add(f"Move by hand: {name}", sign * v[axis] / math.hypot(*v) > 0.8, f"seen {v[0]:+.2f} m forward, {v[1]:+.2f} m right, {-v[2]:+.2f} m up",
            f"more than 80 % {name}", hint=f"it went mostly {most}: mocap.axes or mocap.body_yaw_deg is wrong")


def _vehicle(add, core, col) -> None:
    tel, cfg, ck, tk, rows = core.tel, core.cfg, core.cfg["check"], core.cfg["task"], col.rows
    if tel.mode is not None and rows[-1]["ground_ms"] - tel.mode_rx_ms > HEARTBEAT_MS and not (col.axes and col.was_armed):
        add("FC mode", None, f"silent for {(rows[-1]['ground_ms'] - tel.mode_rx_ms) / 1e3:.1f} s, before that {tel.mode}, {'armed' if tel.armed else 'disarmed'}",
            hint="whether the motors are armed is not known")
    elif tel.mode is not None:
        add("FC mode", not (col.axes and col.was_armed), f"{tel.mode}, {'armed' if tel.armed else 'armed for a time' if col.was_armed else 'disarmed'}",
            "disarmed" if col.axes else "", hint="it must not be moved by hand with armed motors: disarm, take the propellers off, check again")
    v = (tel.battery or {}).get("voltage_v")
    add("Battery", None if v is None else v >= ck["battery_min_v"], "not reported" if v is None else f"{v:.2f} V", f"{ck['battery_min_v']:g} V")
    for name, want in cfg["fc"]["params"].items():
        got = core.params.get(name)
        add(f"Parameter {name}", None if got is None else math.isclose(got, want, abs_tol=1e-4), "not read" if got is None else f"{got:g}", f"{want:g}",
            hint="--read-params, or look it up in the ground station" if got is None else "params/outer_loop.parm has the right value")
    me, lo, hi = cfg["fc"]["source_system"], core.params.get("MAV_GCS_SYSID"), core.params.get("MAV_GCS_SYSID_HI")
    num = lambda v: "not read" if v is None else f"{v:g}"                            # noqa: E731
    add("Not the FC's ground station", False if me == lo else None if None in (lo, hi) else not lo <= me <= hi,
        f"MAV_GCS_SYSID {num(lo)}, MAV_GCS_SYSID_HI {num(hi)}, this program is {me}", "outside their range",
        hint="--read-params, or look them up in the ground station" if me != lo and None in (lo, hi) else
        "the FC takes this program for a ground station, its failsafe for a lost one would not act: change fc.source_system or MAV_GCS_SYSID_HI")
    m = core.task_margin.at((*tk["handover_xy_m"], -tk["height_m"]))
    add(f"Task {tk['name']} fits the site", min(m["fence_stop_m"], m["alt_stop_m"]) > 0, f"from the planned point, with braking: {m['fence_stop_m']:.2f} m to the "
        f"inner fence, {m['alt_stop_m']:.2f} m to the height limits", "more than 0 m", "safety.fence_rect_m", hint="a smaller or slower task, or another handover point")
    pos = [(r["x"], r["y"]) for r in rows if math.isfinite(r["x"])]
    if pos:
        f = min(core.sup.fence_distance(x, y) for x, y in pos)
        add("Position inside the fence", f > 0, f"at least {f:.2f} m inside" if f > 0 else f"up to {-f:.2f} m outside", "inside", "safety.fence_rect_m",
            hint="fine if it was carried there; otherwise mocap.origin_m or safety.fence_rect_m", bad="warn")
    late = [r["late_ms"] for r in rows if math.isfinite(r.get("late_ms", math.nan))]
    if late and col.tail_ms:
        late.append(col.tail_ms)
    if late:                                              # a step that came n periods late stands for the n that were left out
        late = np.repeat(late, 1 + (np.maximum(late, 0.0) * cfg["loop"]["rate_hz"] / 1e3).astype(int))
        add("This computer", _p(late, 99) <= ck["late_max_ms"], f"steps late by {_p(late, 50):.1f} ms median, {_p(late, 99):.1f} ms at 99 %, {max(late):.1f} ms at most",
            f"{ck['late_max_ms']:g} ms at 99 %", hint="close other programs, use mains power")


def _quietest(mocap: list[tuple], seconds: float = 5.0):
    """(sd x, y, z [m]), sd yaw [deg] of the stillest stretch with the motors off; None if there is none."""
    if len(mocap) < 50:
        return None
    a, armed = np.array([m[:7] for m in mocap], float), np.array([m[8] for m in mocap])
    best = None
    for i in range(0, len(a), 25):
        j = int(np.searchsorted(a[:, 0], a[i, 0] + 1e3 * seconds))
        if j >= len(a):
            break
        p = a[i:j, 1:4]
        if len(p) > 20 and not armed[i:j].any() and (best is None or np.ptp(p, axis=0).max() < best[0]):
            best = (np.ptp(p, axis=0).max(), p.std(0), circular_stats(list(a[i:j, 6]))[1])
    return None if best is None or best[0] > STILL_M else (best[1], best[2])


def table(items: list[Item]) -> str:
    mark = {"ok": "ok  ", "fail": "FAIL", "warn": "warn", "not measured": "--  "}
    w = max(len(i.name) for i in items)
    out = []
    for i in items:
        lim = f"   [limit {i.limit}{', placeholder' if i.placeholder else ''}]" if i.limit else ""
        out.append(f"{mark[i.verdict]} {i.name:{w}s}  {i.measured}{lim}" + (f"\n     {'':{w}s}  -> {i.hint}" if i.hint else ""))
    n = {v: sum(i.verdict == v for i in items) for v in mark}
    out.append(f"\n{n['ok']} ok, {n['fail']} failed, {n['warn']} to look at, {n['not measured']} not measured; "
               f"{sum(i.placeholder for i in items)} of the limits are placeholders that nobody has measured yet")
    out.append("This list is no clearance to fly.")
    return "\n".join(out)


def as_json(items: list[Item]) -> list[dict]:
    return [asdict(i) for i in items]
