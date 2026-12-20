"""The hover command estimate: what thrust command the FC needed in the hover just before handover.

A law is told one number about the vehicle's lift: the normalised thrust the FC itself commanded while it
held the hover (ATTITUDE_TARGET.thrust, 0..1). It is an estimate of a command, not a force in newtons, and it
is only worth something if it was really measured in this handover window. estimate_hover() therefore takes
samples with their times and accepts the window only if

  fresh       measured and received inside the window; a value from before it (an old message still in a
              buffer, the last target of another phase) is not used
  distinct    one sample per FC time stamp
  valid       finite and inside `range`; received no later than delay_max_s after its measurement
  enough      at least min_fraction of the samples the rate promises
  covering    no gap longer than gap_max_s, the edges of the window included, so the newest sample is at most
              last_age_max_s old at its end
  steady      scatter at most sd_max, at most outlier_max_fraction of it further than `outlier` from the median

Otherwise `mean` is None and `reasons` says why. Nothing is filled in: no m g / T_max, no derate factor, no
parameter. Whoever needs the estimate has to refuse the handover.

The thresholds are placeholders (scenario controller.hover_estimate, config hover_estimate of the ground
program) until hover logs of the real vehicle over the real link exist. The same function serves the ground
loop, the event-driven loop and the simulated handover of other models.
"""
from __future__ import annotations

import math
import statistics

DEFAULTS = {
    "min_fraction": 0.5,          # accepted samples / (rate x window)
    "gap_max_s": 0.2,             # longest time without a sample, edges included
    "last_age_max_s": 0.15,       # age of the newest sample at the end of the window
    "delay_max_s": 0.3,           # receive time - measurement time
    "range": [0.1, 0.9],          # a hover command outside is not one
    "sd_max": 0.02,               # SITL: 0.0012 at most in still air
    "outlier": 0.05,              # distance from the median
    "outlier_max_fraction": 0.1,
}


def check_config(cfg: dict) -> dict:
    """The thresholds with defaults filled in; ValueError on an unknown key or a senseless value."""
    unknown = set(cfg) - set(DEFAULTS)
    if unknown:
        raise ValueError(f"hover_estimate: unknown keys {sorted(unknown)}")
    c = {**DEFAULTS, **cfg}
    lo, hi = c["range"]
    if not (0 < c["min_fraction"] <= 1 and 0 <= lo < hi <= 1 and 0 <= c["outlier_max_fraction"] < 1
            and min(c["gap_max_s"], c["last_age_max_s"], c["delay_max_s"], c["sd_max"], c["outlier"]) > 0):
        raise ValueError(f"hover_estimate: values out of range: {c}")
    return c


def estimate_hover(samples, t0_ms: float, t1_ms: float, rate_hz: float, cfg: dict | None = None) -> dict:
    """samples: (stamp, measured_ms, received_ms, thrust) in the order of arrival; stamp identifies the message
    (the FC's time stamp), the two times are on the clock of t0_ms / t1_ms, the window. rate_hz: the rate the
    messages were asked for."""
    c = check_config(cfg or {})
    window = (t1_ms - t0_ms) / 1e3
    rej = dict.fromkeys(("outside_window", "repeated", "late", "invalid", "outlier"), 0)
    seen, kept = set(), []
    for stamp, meas, rx, th in samples:
        if not (math.isfinite(meas) and t0_ms <= meas <= t1_ms and t0_ms <= rx <= t1_ms):
            rej["outside_window"] += 1
        elif stamp in seen:
            rej["repeated"] += 1
        elif not (isinstance(th, (int, float)) and math.isfinite(th) and c["range"][0] <= th <= c["range"][1]):
            seen.add(stamp)
            rej["invalid"] += 1
        elif rx - meas > c["delay_max_s"] * 1e3:
            seen.add(stamp)
            rej["late"] += 1
        else:
            seen.add(stamp)
            kept.append((meas, float(th)))
    why = []
    if kept:
        med = statistics.median(th for _, th in kept)
        far = [k for k in kept if abs(k[1] - med) > c["outlier"]]
        rej["outlier"] = len(far)
        if len(far) > c["outlier_max_fraction"] * len(kept):
            why.append(f"{len(far)} of {len(kept)} samples further than {c['outlier']:g} from the median")
        kept = [k for k in kept if abs(k[1] - med) <= c["outlier"]]
    kept.sort()
    n, need = len(kept), max(2, math.ceil(c["min_fraction"] * rate_hz * window))
    mean = sd = gap = last = None
    if n:
        edges = [t0_ms, *(k[0] for k in kept), t1_ms]
        gap = max(b - a for a, b in zip(edges, edges[1:]))
        last = t1_ms - kept[-1][0]
        mean = math.fsum(k[1] for k in kept) / n
        sd = math.sqrt(math.fsum((k[1] - mean) ** 2 for k in kept) / n)
    if n < need:
        used = ", ".join(f"{v} {k.replace('_', ' ')}" for k, v in rej.items() if v)
        why.insert(0, f"{n} usable samples, {need} needed" + (f" (not used: {used})" if used else ""))
    if n:
        if last > c["last_age_max_s"] * 1e3:
            why.append(f"newest sample {last:.0f} ms old (limit {c['last_age_max_s'] * 1e3:.0f} ms)")
        elif gap > c["gap_max_s"] * 1e3:
            why.append(f"{gap:.0f} ms without a sample (limit {c['gap_max_s'] * 1e3:.0f} ms)")
        if sd > c["sd_max"]:
            why.append(f"scatter {sd:.3f} > {c['sd_max']:g}")
    ok = not why
    return {"ok": ok, "mean": mean if ok else None, "sd": sd, "n": n, "reasons": why, "window_s": window,
            "expected": rate_hz * window, "gap_max_ms": gap, "last_age_ms": last, "rejected": rej}
