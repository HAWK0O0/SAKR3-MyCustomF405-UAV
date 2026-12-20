"""Run a recorded session through the same code again, and play it back.

The recorded messages, mocap frames and requests of the user go into core.Core at their recorded times, and
every recorded step is computed again. With the recorded settings the result has to be the recorded one, to
the last bit: compare() reports the largest difference of every column. With other settings (another law,
other limits) the same flight shows what they would have done. The vehicle's motion does not change then: a
law that was not flown sees the state that another one, or the pilot, produced.
"""
from __future__ import annotations

import math

from .core import LIVE_ONLY, Core, plan
from .live import hello, sample
from .status import Monitor


def replay(ses: dict, cfg: dict | None = None, *, law: str | None = None, on_row=None, on_sample=None) -> tuple[Core, list[dict]]:
    """(core at the end, recomputed rows). cfg: None = the recorded settings. law: this law from the first
    engagement on, instead of the recorded choice. on_row(now, row, core), on_sample(core, now) 25 times per
    second with a Monitor kept up to date."""
    man = ses["manifest"]
    cfg = cfg or man["config"]
    if law is not None:
        if law not in cfg["laws"]["list"]:
            raise ValueError(f"law {law!r} is not in laws.list ({', '.join(cfg['laws']['list'])})")
        cfg = {**cfg, "laws": {**cfg["laws"], "active": law}}
    core = Core(cfg, man["mode"])
    asked = [(ms, text) for ms, kind, text in ses["events"] if kind == "command" and not (law and text.startswith("select"))]
    if not ses["ticks"]:
        return core, []
    core.start(next((ms for ms, kind, _ in ses["events"] if kind == "session"), ses["ticks"][0]["ground_ms"]))
    i = j = k = 0
    fc, mc, rows = ses["fc"], ses["mocap"], []
    for n, old in enumerate(ses["ticks"]):
        now = old["ground_ms"]
        while i < len(fc) and fc[i][0] <= now:
            core.on_fc(*fc[i])
            i += 1
        while j < len(mc) and mc[j][0] <= now:
            core.on_mocap(*mc[j])
            j += 1
        while k < len(asked) and asked[k][0] <= now:
            core.command(*asked[k])
            k += 1
        row = core.tick(now)
        rows.append(row)
        if on_row:
            on_row(now, row, core)
        if on_sample and n % 2 == 0:
            on_sample(core, now)
    return core, rows


def compare(old: list[dict], new: list[dict], tol: float = 0.0) -> dict:
    """Recomputed against recorded rows: {"rows", "differing_rows", "max_diff", "column", "row", "columns":
    {name: largest difference}}. Timing columns of the computer are left out; NaN equals NaN."""
    worst: dict[str, float] = {}
    out = {"rows": len(old), "differing_rows": 0, "max_diff": 0.0, "column": None, "row": None}
    for n, (a, b) in enumerate(zip(old, new)):
        bad = False
        for c, v in a.items():
            if c in LIVE_ONLY:
                continue
            w = b.get(c)
            if isinstance(v, float) and isinstance(w, (int, float)):
                if v == w or (math.isnan(v) and math.isnan(w)):
                    continue
                d = abs(v - w)
                d = math.inf if math.isnan(d) else d
            elif v == w:
                continue
            else:
                d = math.inf
            if d > tol:
                bad = True
                worst[c] = max(worst.get(c, 0.0), d)
                if d > out["max_diff"]:
                    out.update(max_diff=d, column=c, row=n)
        out["differing_rows"] += bad
    if len(old) != len(new):
        out["max_diff"] = math.inf
    return {**out, "columns": worst}


def law_difference(rows: list[dict], other: list[dict]) -> dict:
    """How far the commands of two runs through the same recording are apart: rms and maximum."""
    out = {}
    for c, unit in (("cmd_roll", "deg"), ("cmd_pitch", "deg"), ("cmd_thrust", "")):
        d = [a[c] - b[c] for a, b in zip(rows, other) if math.isfinite(a[c]) and math.isfinite(b[c])]
        if d:
            k = math.degrees(1.0) if unit else 1.0
            out[c] = {"rms": k * math.sqrt(sum(v * v for v in d) / len(d)), "max": k * max(map(abs, d)), "unit": unit, "n": len(d)}
    return out


PAGE_SAMPLES = 45_000                     # MAX in view.html: the page drops the oldest of more


def messages(ses: dict, cfg: dict | None = None, law: str | None = None) -> list[dict]:
    """The session as the page's messages, all at once: the page plays them at any speed. A session of more than
    half an hour is thinned out, so that the page can hold all of it."""
    cfg = cfg or ses["manifest"]["config"]
    thin = -(-len(ses["ticks"]) // (2 * PAGE_SAMPLES)) or 1
    t0 = ses["ticks"][0]["ground_ms"] if ses["ticks"] else 0.0
    out = [hello(cfg, ses["manifest"]["mode"], ses["manifest"]["tx_level"], t0, str(ses["dir"]), replay=True)]
    mon, next_ms, n_ev, n, n_st = None, -math.inf, 0, 0, 0

    def on_sample(core, now):
        nonlocal mon, next_ms, n_ev, n, n_st
        mon = mon or Monitor(core)
        if now >= next_ms:
            next_ms = now + 200.0
            mon.update(now)
            if n_st % thin == 0:
                out.append({"k": "st", "ms": now, **mon.status, "warnings": mon.warnings})
            n_st += 1
        for ms, kind, text in core.events[n_ev:]:
            out.append({"k": "ev", "ms": ms, "kind": kind, "text": text})
        n_ev = len(core.events)
        if n % thin == 0:
            out.extend(sample(core, now))
        n += 1
    replay(ses, cfg, law=law, on_sample=on_sample)
    return out


__all__ = ["replay", "compare", "law_difference", "messages", "plan"]
