"""Command line of the ground program; ground/README.md explains the commands."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

from . import now_ms
from . import config as C


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(prog="python -m ground",
                                 description="Receives, computes and records. Never sends a command to the vehicle.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p, live=True):
        p.add_argument("--config", metavar="FILE", help="your settings, merged on top of ground/site.yaml")
        p.add_argument("--set", action="append", metavar="KEY=VALUE", help="one setting, e.g. --set mocap.body_id=3")
        if live:
            p.add_argument("--duration", type=float, metavar="S", help="stop after this long (default: Ctrl-C)")
            p.add_argument("--out", metavar="DIR", help="session folder (default: ground/sessions/<time>_<mode>)")
            p.add_argument("--note", default="", help="free text for session.json")
            p.add_argument("--no-view", action="store_true", help="no page for the browser")
            p.add_argument("--quiet", action="store_true", help="events only, no status line every second")

    def inputs(p):
        p.add_argument("--fc", metavar="ADDRESS",
                       help="udpin:0.0.0.0:14550, udpout:HOST:PORT, tcp:HOST:PORT, COM5, /dev/ttyUSB0, or none")
        p.add_argument("--baud", type=int, help="serial ports only")
        p.add_argument("--mocap", metavar="PORT", help="UDP port the mocap bridge sends to, or none")
        p.add_argument("--telemetry", action="store_true",
                       help="allow requests for message rates and the clock, and a heartbeat. Default: nothing is sent")
        p.add_argument("--read-params", action="store_true",
                       help="with --telemetry: also ask for the parameters in site.yaml and the firmware version")

    p = sub.add_parser("record", help="record flight controller and mocap")
    common(p), inputs(p)
    p = sub.add_parser("shadow", help="record, and let the laws compute commands that are only written down")
    common(p), inputs(p)
    p.add_argument("--task", help="hover, height, circle, figure8 (site.yaml: tasks)")
    p.add_argument("--law", help="the active law (site.yaml: laws.list)")
    p.add_argument("--auto", action="store_true", help="engage when a handover would be accepted, then start the task")
    p = sub.add_parser("check", help="pre-flight checklist, read-only")
    common(p), inputs(p)
    p.add_argument("--axes", action="store_true", help="ask for three moves by hand (propellers off) and check the axes")
    p.add_argument("--session", metavar="DIR", help="judge a recorded session instead of live data; with --axes: look for the three moves "
                                                    "in it (recordings of `check --axes` always)")
    p = sub.add_parser("replay", help="compute a recorded session again, compare, play it back")
    common(p, live=False)
    p.add_argument("session")
    p.add_argument("--law", help="another active law from the first engagement on")
    p.add_argument("--view", action="store_true", help="play it in the browser")
    p.add_argument("--port", type=int, help="port of the page")
    p = sub.add_parser("sim", help="everything without hardware: simulated flight controller and mocap")
    common(p)
    p.add_argument("--mode", choices=("shadow", "record", "check"), default="shadow", help="what to run on the simulated data")
    p.add_argument("--task", help="hover, height, circle, figure8")
    p.add_argument("--faults", choices=("none", "typical", "demo"), default="typical", help="demo: every fault in turn")
    p.add_argument("--bench", action="store_true", help="no flight: the vehicle stands still, then is moved and tilted by hand")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--fast", action="store_true", help="as fast as possible instead of in real time")
    p.add_argument("--serve", action="store_true",
                   help="only play the hardware: MAVLink and mocap packets over UDP, for the program in another terminal")
    p.add_argument("--fc-to", default="udpout:127.0.0.1:14550", help="--serve: where the simulated flight controller sends, a port of this computer")
    return ap


def _config(a) -> dict:
    """The settings with the command line's own options on top."""
    cfg = C.load(a.config, a.set)
    opt = {k: None if v == "none" else v for k, v in vars(a).items()}
    if opt.get("task"):
        cfg["task"]["name"] = a.task
    if opt.get("law"):
        cfg["laws"]["active"] = a.law
    if opt.get("fc"):
        cfg["fc"]["address"] = a.fc
    if opt.get("baud"):
        cfg["fc"]["baud"] = a.baud
    if opt.get("mocap"):
        cfg["mocap"]["port"] = int(a.mocap)
    return C.validate(cfg)


def _inputs(a, cfg: dict):
    from client.mocap_io import UdpSource

    from .link import MavLink, NoLink
    if a.read_params and not a.telemetry:
        raise ValueError("--read-params needs --telemetry: asking means sending")
    if a.fc == "none":
        link = NoLink()
    else:
        link = MavLink(cfg["fc"], "telemetry" if a.telemetry else "silent", a.read_params)
    return link, None if a.mocap == "none" else UdpSource(cfg["mocap"]["port"], now_ms, cfg["mocap"]["host"])


def _live(a, cfg: dict, mode: str, link, src, *, clock=None, manifest=None, auto=False, bench=False) -> int:
    """record, shadow or check on the given inputs."""
    from .live import Live
    from .session import new_folder
    view = col = None
    if not a.no_view and clock is None:
        from .view import View
        try:
            view = View(cfg["view"]["port"])
        except OSError as e:
            print(f"no page: port {cfg['view']['port']} is taken ({e}); set view.port")
    folder = Path(a.out) if a.out else new_folder(C.sessions_dir(cfg), mode)
    sends = "nothing is sent" if link.level == "silent" else "only requests for data are sent"
    print(f"{mode}, transmission {link.level}: {sends}\nsession: {folder}" + (f"\nview: {view.url}" if view else ""), flush=True)

    def log(text: str) -> None:
        if not a.quiet or text.startswith("  [") or "session:" in text:
            print(text, flush=True)
    lv = Live(cfg, "record" if mode == "check" else mode, link, src, folder=folder, view=view, clock=clock, auto=auto, log=log,
              manifest={"command": a.cmd, "note": a.note, "axes": mode == "check" and bench, **(manifest or {})})
    if mode == "check":
        from .checks import Collector
        col = Collector(lv.core)
        lv.on_row.append(col.on_row)
        if bench:
            print("\n>>> propellers off, vehicle disarmed. Let it stand still until the first instruction\n")
            col.ask_moves(lambda s: print(f"\n>>> {s}\n", flush=True))
    try:
        lv.run(a.duration)
    finally:
        if view:
            view.close()
    if col:
        col.tail_ms = lv.tail_ms
    code = _report(lv.core, col, folder) if col else 0
    return 1 if lv.writer.error else code


def _report(core, col, folder: Path) -> int:
    from .checks import as_json, evaluate, table
    items = evaluate(core, col)
    print("\n" + table(items))
    (folder / "check.json").write_bytes(json.dumps(as_json(items), indent=1).encode())
    return int(any(i.verdict == "fail" for i in items))


def _replay(a) -> int:
    from .replay import compare, law_difference, messages, replay
    from .session import read
    ses = read(a.session)
    man = ses["manifest"]
    print(f"{ses['dir']}: {man['mode']}, {man['started_utc']}, {len(ses['ticks'])} steps, {len(ses['fc'])} FC messages, "
          f"{len(ses['mocap'])} mocap frames" + ("" if man["closed"] else "; was not closed (crash?)")
          + (f"; cut end: {', '.join(ses['damaged'])}" if ses["damaged"] else ""))
    if not ses["ticks"]:
        print("no steps recorded")
        return 1
    t = time.perf_counter()
    c = compare(ses["ticks"], replay(ses)[1])
    print(f"computed again in {time.perf_counter() - t:.1f} s with the recorded settings: " + (
        f"all {c['rows']} steps equal, bit by bit" if not c["max_diff"] else
        f"{c['differing_rows']} of {c['rows']} steps differ, at most by {c['max_diff']:.3g} ({c['column']}, step {c['row']}).\n"
        "Differences near 1e-15 come from another computer's mathematics library, larger ones from changed code"))
    cfg = man["config"]
    if a.config or a.set or a.law:
        cfg = C.validate(C.with_sets(C.load(a.config) if a.config else cfg, a.set))
        core, rows = replay(ses, cfg, law=a.law)
        print(f"with the other settings (active law {core.laws.active if core.laws else 'none'}), its commands minus the recorded ones:")
        for name, d in law_difference(rows, ses["ticks"]).items():
            print(f"  {name:10s} rms {d['rms']:.4f}, at most {d['max']:.4f} {d['unit']}")
        stops = [sum(bool(r["reason"]) for r in x if r["phase"] in ("hold", "run")) for x in (rows, ses["ticks"])]
        print(f"  steps in which a limit would have stopped the law: {stops[0]} (recorded: {stops[1]})")
    if a.view:
        from .view import View
        v = View(a.port or man["config"]["view"]["port"], messages(ses, cfg, a.law))
        print(f"view: {v.url}   (Ctrl-C ends)", flush=True)
        try:
            while True:
                time.sleep(1)
        except KeyboardInterrupt:
            v.close()
    return int(c["max_diff"] > 1e-9)


def _check_session(a) -> int:
    from .checks import Collector
    from .replay import replay
    from .session import read
    ses = read(a.session)
    if not ses["ticks"]:
        raise ValueError(f"{a.session}: no steps recorded")
    cfg = C.validate(C.with_sets(C.load(a.config) if a.config else ses["manifest"]["config"], a.set))
    found = []

    def on_row(now, row, core):
        if not found:
            found.append(Collector(core))
            if a.axes or ses["manifest"].get("axes"):      # in a flight the climb would be taken for a move
                found[0].ask_moves(lambda s: None)
        late = ses["ticks"][len(found[0].rows)].get("late_ms", math.nan)
        found[0].on_row(now, {**row, "late_ms": late})
    core, _ = replay(ses, cfg, on_row=on_row)
    counts = [f for _, kind, f in ses["fc"] if kind == "LINK"]
    if counts:                                            # sequence numbers are not recorded, what they showed is
        core.tel.seq_seen, core.tel.seq_lost = counts[-1]["seen"], counts[-1]["lost"]
    found[0].tail_ms = ses["manifest"].get("tail_ms", 0.0)
    return _report(core, found[0], ses["dir"])


def _sim(a, cfg: dict) -> int:
    from . import simworld
    if a.serve:
        simworld.serve(cfg, a.duration or 120.0, a.faults, a.seed, a.fc_to, (cfg["mocap"]["host"], cfg["mocap"]["port"]),
                       now_ms, time.sleep, bench=a.bench)
        return 0
    from .live import FastClock
    clock = FastClock() if a.fast else None
    if a.duration is None:
        a.duration = 42.0 if a.bench else cfg["tasks"][cfg["task"]["name"]]["duration_s"] + 28.0
    _, link, src = simworld.make(cfg, clock.now() if clock else now_ms(), a.faults, a.seed, a.bench)
    return _live(a, cfg, a.mode, link, src, clock=clock, auto=True, bench=a.bench,
                 manifest={"simulated": {"faults": a.faults, "seed": a.seed, "bench": a.bench}})


def main(argv=None) -> int:
    a = _parser().parse_args(argv)
    for s in (sys.stdout, sys.stderr):
        if hasattr(s, "reconfigure"):
            s.reconfigure(errors="replace")
    try:
        if a.cmd == "replay":
            return _replay(a)
        if a.cmd == "check" and a.session:
            return _check_session(a)
        cfg = _config(a)
        if a.cmd == "sim":
            return _sim(a, cfg)
        if a.cmd == "check" and a.duration is None:
            a.duration = 120.0 if a.axes else cfg["check"]["duration_s"]
        link, src = _inputs(a, cfg)
        return _live(a, cfg, a.cmd, link, src, auto=getattr(a, "auto", False), bench=getattr(a, "axes", False))
    except ModuleNotFoundError as e:
        print(f"error: the python package {e.name} is missing: pip install -r ground/requirements.txt", file=sys.stderr)
        return 2
    except (ValueError, KeyError, OSError) as e:
        print(f"error: {e.args[0] if isinstance(e, KeyError) else e}", file=sys.stderr)
        return 2
