"""ArduCopter SITL in the place of the vehicle and the mocap system (Linux, where SITL is installed).

    python -m ground.bridge_sitl --instance 0 [--fc-to 127.0.0.1:14550] [--mocap-to 127.0.0.1:14660]

It connects to SITL's second port (tcp 5762 + 10 x instance), next to whatever flies the vehicle on the first
one, and splits it into what the ground program sees on site: the flight controller's MAVLink as UDP, and the
simulator's true pose as the mocap bridge's JSON lines (Z up, millimetres, with noise, through
runner/mocap_sim.py). What the ground program sends is passed on unchanged and counted, so that the FC's log
shows exactly what arrived. A test tool of its own: nothing in the ground program uses it.
"""
from __future__ import annotations

import argparse
import json
import math
import socket
import sys
import time

from . import SIM, now_ms

RATE_HZ = 50.0                   # the rate the ground program asks for too: the truth has to share its messages' pace


def _gone():
    raise ConnectionError("closed")


def _connect(mavutil, port: int, wait_s: float = 60.0):
    """The connection once the vehicle talks on it; SITL may still be starting, or restart once at the beginning."""
    end = time.monotonic() + wait_s
    while time.monotonic() < end:
        try:
            m = mavutil.mavlink_connection(f"tcp:127.0.0.1:{port}", source_system=249, retries=1)
        except OSError:
            time.sleep(0.5)
            continue
        m.handle_eof = m.handle_disconnect = _gone
        try:
            if m.wait_heartbeat(timeout=10) is not None:
                return m
        except OSError:
            pass
        m.close()
    return None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="SITL -> MAVLink over UDP + mocap JSON lines")
    ap.add_argument("--instance", type=int, default=0)
    ap.add_argument("--fc-to", default="127.0.0.1:14550")
    ap.add_argument("--mocap-to", default="127.0.0.1:14660")
    ap.add_argument("--body", type=int, default=1)
    ap.add_argument("--duration", type=float, default=1e9)
    ap.add_argument("--seed", type=int, default=1)
    a = ap.parse_args(argv)
    sys.path.insert(0, str(SIM))
    from client import mav
    from client.clock import OffsetFilter
    from client.mocap_io import FrameMap, euler_to_quat
    from runner.mocap_sim import SitlMocapStream
    from runner.scenario import load_scenario
    from sitl_runner import DEFAULT_HOME

    mc = load_scenario(SIM / "scenarios/indoor/t1_hover.yaml")["state_source"]["mocap"]
    addr = lambda s: (s.rpartition(":")[0], int(s.rpartition(":")[2]))        # noqa: E731
    fc_to, mocap_to = addr(a.fc_to), addr(a.mocap_to)
    m = _connect(mav.mavutil, 5762 + 10 * a.instance)
    if m is None:
        print("error: no heartbeat from SITL", file=sys.stderr)
        return 2
    udp, out = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    udp.setblocking(False)
    stream, fmap, clock = SitlMocapStream(m, DEFAULT_HOME, mc, a.seed, 1e9), FrameMap(), OffsetFilter(window_ms=3_000.0)
    for mid in (mav.M.MAVLINK_MSG_ID_ATTITUDE, mav.M.MAVLINK_MSG_ID_LOCAL_POSITION_NED, mav.M.MAVLINK_MSG_ID_ATTITUDE_TARGET,
                mav.M.MAVLINK_MSG_ID_SIM_STATE):
        mav.set_message_rate(m, mid, RATE_HZ)
    m.message_hooks.append(stream._on_msg)
    tilt, k, n = (0.0, 0.0), 0, {"to_program": 0, "mocap": 0, "from_program": 0}
    end = time.monotonic() + a.duration
    print(f"SITL {a.instance}: MAVLink to udp {a.fc_to}, mocap to udp {a.mocap_to}", flush=True)
    try:
        while time.monotonic() < end:
            msg = m.recv_msg()
            if msg is None:
                m.select(0.002)
            elif msg.get_type() != "BAD_DATA":
                udp.sendto(bytes(msg.get_msgbuf()), fc_to)
                n["to_program"] += 1
                if msg.get_type() == "SIM_STATE":
                    tilt = (float(msg.roll), float(msg.pitch))
                elif msg.get_type() == "LOCAL_POSITION_NED":
                    clock.update(msg.time_boot_ms, now_ms())
            for smp in stream.poll(math.inf):                     # capture times on the FC's clock
                k += 1
                pos, q = fmap.raw(smp.pos, euler_to_quat(*tilt, smp.yaw))
                late = now_ms() - smp.t_ms - clock.offset
                out.sendto(json.dumps({"frame": k, "t_ms": smp.t_ms, "latency_ms": round(max(late, 0.0), 3), "id": a.body, "name": "SITL",
                                       "tracked": True, "pos_mm": [1e3 * v for v in pos], "quat_xyzw": [*q[1:], q[0]]}).encode() + b"\n", mocap_to)
                n["mocap"] += 1
            try:
                data = udp.recv(65535)
                m.write(data)
                n["from_program"] += 1
            except (BlockingIOError, ConnectionError):
                pass
            if stream.fault:
                print(f"error: {stream.fault}", file=sys.stderr)
                return 1
    except (ConnectionError, OSError) as e:
        print(f"SITL has gone: {e}")
    except KeyboardInterrupt:
        pass
    print(f"messages: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
