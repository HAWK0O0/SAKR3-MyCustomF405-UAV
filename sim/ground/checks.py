"""The pre-flight checklist as a program: what was received, measured against the limits of site.yaml.

    Collector   takes every row and the state of the core while data come in (live or replayed)
    evaluate()  -> [Item]: what was measured, the limit, the verdict

Nothing is asked of the vehicle. An item that could not be measured says so and is not a pass. `placeholder`
marks a limit that nobody has confirmed by a measurement: such a pass means "as assumed", not "safe".

Moving the vehicle by hand, propellers off (`ground check --axes`): the program asks for three moves, forward,
right and up, each about half a metre and then still, and finds out along which axis the mocap saw the vehicle
go, in the vehicle's own directions (through its mocap heading). Tilting it by more than 10 degrees at any
time compares the roll and pitch of mocap and flight controller.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np

from client.state_source import circular_stats, wrap_pi

MOVES = (("forward", 0, 1.0), ("right", 1, 1.0), ("up", 2, -1.0))       # name, vehicle axis (z down), sign
MOVE_M, STILL_M, STILL_S, TILT_DEG = 0.3, 0.02, 1.0, 10.0               # what counts as a move, still, tilted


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
        self.mocap: list[tuple] = []                    # used frames: capture time, x, y, z, roll, pitch, yaw, late_ms
        self.latency: list[float] = []                  # as reported, one per used frame
        self.tilt: list[tuple] = []                     # tilted: FC roll, pitch, mocap roll, pitch [rad]
        self.moves: dict[str, tuple] = {}               # name -> displacement in vehicle axes [m]
        self.todo: list = []                            # moves still asked for
        self.base = None
        self._last = None
        self.say = lambda text: None

    def ask_moves(self, say) -> None:
        self.todo, self.say = list(MOVES), say

    def on_row(self, now: float, row: dict) -> None:
        self.rows.append(row)
        last = self.core.mocap.last
        if last and last is not self._last:             # at most one per step: enough for noise and axes
            self._last = last
            self.mocap.append((last["t_ms"], *last["pos"], *last["rpy"], last["late_ms"]))
            if last["latency_ms"] is not None:
                self.latency.append(last["latency_ms"])
            att = self.core.tel.att
            if att and max(abs(att.roll), abs(att.pitch)) > math.radians(TILT_DEG) and math.hypot(*att.rate) < 1.0:
                self.tilt.append((att.roll, att.pitch, last["rpy"][0], last["rpy"][1]))
        if self.todo:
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
                 "15 degrees or more, to the right and then nose up, to compare roll and pitch")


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
    secs = (rows[-1]["ground_ms"] - rows[0]["ground_ms"]) / 1e3 if len(rows) > 1 else 0.0
    _fc(out.add, core, rows, secs)
    _mocap(out.add, core, col, secs)
    _together(out.add, core, col)
    _vehicle(out.add, core, rows)
    return out.items


def _fc(add, core, rows, secs) -> None:
    tel, cfg, ck, sf = core.tel, core.cfg, core.cfg["check"], core.cfg["safety"]
    n = tel.count["ATTITUDE"]
    if not n:
        return add("FC link", None, "no attitude received", hint="check the address, the cable or bridge, and the MAVLink setting of that port")
    hz, least = n / secs if secs else 0.0, ck["fc_rate_min"] * cfg["fc"]["rate_hz"]
    add("FC attitude rate", hz >= least, f"{hz:.1f} per s", f"at least {least:g}",
        hint="--telemetry lets this program ask for the rate; otherwise set the stream rates of that port on the FC")
    gap = tel.gaps.get("ATTITUDE", math.inf) / 1e3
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
    add("Mocap frames lost", s["lost_frac"] <= ck["mocap_lost_max"], f"{s['lost_frac']:.2%} ({s['lost']})", f"{ck['mocap_lost_max']:.0%}", "check.mocap_lost_max")
    rej = {k: s[k] for k in ("bad_packet", "duplicate", "out_of_order", "untracked", "nan", "zero", "bad_quat", "frozen", "out_of_range") if s[k]}
    add("Mocap frames not usable", sum(rej.values()) <= ck["mocap_lost_max"] * max(ours, 1), ", ".join(f"{k} {v}" for k, v in rej.items()) or "none",
        f"{ck['mocap_lost_max']:.0%}", "check.mocap_lost_max", hint="markers covered, reflections, or the body's definition")
    add("Mocap restarts", s["source_resets"] == 0, str(s["source_resets"]), "0")
    ages = [r["mc_age_ms"] for r in col.rows if math.isfinite(r["mc_age_ms"])]
    if ages:
        lim = 1e3 * sf["mocap_timeout_s"]
        add("Mocap age at a step", max(ages) <= lim, f"{_p(ages, 50):.0f} ms median, {max(ages):.0f} ms at most", f"{lim:.0f} ms", "safety.mocap_timeout_s")
    if col.latency:
        add("Mocap latency reported", _p(col.latency, 95) <= ck["mocap_latency_max_ms"], f"{_p(col.latency, 50):.1f} ms median, {_p(col.latency, 95):.1f} ms at 95 %",
            f"{ck['mocap_latency_max_ms']:g} ms", "check.mocap_latency_max_ms")
    else:
        add("Mocap latency reported", None, "the frames carry none", hint="the capture time is then a guess: set mocap.default_latency_ms")
    late = [m[7] for m in col.mocap if m[7] is not None]
    if late:
        add("Mocap delay not reported", _p(late, 95) <= ck["mocap_jitter_max_ms"], f"{_p(late, 50):.1f} ms median, {_p(late, 95):.1f} ms at 95 %, after the fastest frame",
            f"{ck['mocap_jitter_max_ms']:g} ms", "check.mocap_jitter_max_ms", hint="use mocap.clock: source if the system's time stamps are evenly spaced" if cfg["clock"] == "latency" else
            "t_ms is not the capture time in ms, or the network is slow: without this fixed use mocap.clock: latency",
            bad="warn" if cfg["clock"] == "latency" else "fail")
    rest = _quietest(col.mocap)
    if rest is None:
        return add("Mocap noise at rest", None, "never still for 5 s", hint="let the vehicle stand still for 5 s or more")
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
    if len(col.tilt) < 10:
        add("Roll and pitch, FC and mocap", None, "not tilted", hint="tilt it by hand by 15 degrees or more, to the right and nose up")
    else:
        t = np.degrees(np.array(col.tilt))
        dr, dp = np.median(np.abs(t[:, 0] - t[:, 2])), np.median(np.abs(t[:, 1] - t[:, 3]))
        add("Roll and pitch, FC and mocap", max(dr, dp) <= ck["tilt_diff_max_deg"], f"differ by {dr:.1f} / {dp:.1f} deg (median) while tilted, up to "
            f"{np.abs(t[:, :2]).max():.0f} deg", f"{ck['tilt_diff_max_deg']:g} deg", "check.tilt_diff_max_deg",
            hint="wrong sign or exchanged axes: mocap.axes; or the mocap body was created tilted")
    for name, axis, sign in MOVES:
        if name not in col.moves:
            add(f"Move by hand: {name}", None, "not done", hint="ground check --axes")
            continue
        v = col.moves[name]
        most = ("forward or back", "right or left", "up or down")[int(np.argmax(np.abs(v)))]
        add(f"Move by hand: {name}", sign * v[axis] / math.hypot(*v) > 0.8, f"seen {v[0]:+.2f} m forward, {v[1]:+.2f} m right, {-v[2]:+.2f} m up",
            f"more than 80 % {name}", hint=f"it went mostly {most}: mocap.axes or mocap.body_yaw_deg is wrong")


def _vehicle(add, core, rows) -> None:
    tel, cfg, ck, tk = core.tel, core.cfg, core.cfg["check"], core.cfg["task"]
    if tel.mode is not None:
        add("FC mode", True, f"{tel.mode}, {'armed' if tel.armed else 'disarmed'}")
    v = (tel.battery or {}).get("voltage_v")
    add("Battery", None if v is None else v >= ck["battery_min_v"], "not reported" if v is None else f"{v:.2f} V", f"{ck['battery_min_v']:g} V")
    for name, want in cfg["fc"]["params"].items():
        got = core.params.get(name)
        add(f"Parameter {name}", None if got is None else math.isclose(got, want, abs_tol=1e-4), "not read" if got is None else f"{got:g}", f"{want:g}",
            hint="--read-params, or look it up in the ground station" if got is None else "params/outer_loop.parm has the right value")
    gcs = core.params.get("MAV_GCS_SYSID")
    if gcs is not None:
        add("Not the FC's ground station", gcs != cfg["fc"]["source_system"], f"MAV_GCS_SYSID {gcs:g}, this program is {cfg['fc']['source_system']}", "different")
    m = core.task_margin.at((*tk["handover_xy_m"], -tk["height_m"]))
    add(f"Task {tk['name']} fits the site", min(m["fence_stop_m"], m["alt_stop_m"]) > 0, f"from the planned point, with braking: {m['fence_stop_m']:.2f} m to the "
        f"inner fence, {m['alt_stop_m']:.2f} m to the height limits", "more than 0 m", "safety.fence_rect_m", hint="a smaller or slower task, or another handover point")
    pos = [(r["x"], r["y"]) for r in rows if math.isfinite(r["x"])]
    if pos:
        f = min(core.sup.fence_distance(x, y) for x, y in pos)
        add("Position inside the fence", f > 0, f"at least {f:.2f} m inside" if f > 0 else f"up to {-f:.2f} m outside", "inside", "safety.fence_rect_m",
            hint="fine if it was carried there; otherwise mocap.origin_m or safety.fence_rect_m", bad="warn")
    late = [r["late_ms"] for r in rows if math.isfinite(r.get("late_ms", math.nan))]
    if late:
        add("This computer", _p(late, 99) <= ck["late_max_ms"], f"steps late by {_p(late, 50):.1f} ms median, {_p(late, 99):.1f} ms at 99 %, {max(late):.1f} ms at most",
            f"{ck['late_max_ms']:g} ms at 99 %", hint="close other programs, use mains power")


def _quietest(mocap: list[tuple], seconds: float = 5.0):
    """(sd x, y, z [m]), sd yaw [deg] of the stillest stretch; None if it always moved."""
    if len(mocap) < 50:
        return None
    a = np.array([m[:7] for m in mocap], float)
    best = None
    for i in range(0, len(a), 25):
        j = int(np.searchsorted(a[:, 0], a[i, 0] + 1e3 * seconds))
        if j >= len(a):
            break
        p = a[i:j, 1:4]
        if len(p) > 20 and (best is None or np.ptp(p, axis=0).max() < best[0]):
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
