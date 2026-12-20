"""Bridge from the NOKOV XINGYING 3.2 SDK to the ground program. NOT COMPLETE: the SDK has not been available yet.

    python -m ground.bridge_nokov --server 10.1.1.198 [--to 127.0.0.1:14660]

The SDK calls back with every mocap frame; this process turns each rigid body into one JSON line and sends it
to the ground program on this computer (format: client/mocap_io.py and ground/README.md). It decides nothing:
lost bodies and odd values go out as they are, and the ground program judges, counts and records them.

Everything but the three places marked SDK is written and tested. The SDK is a C++ / C# library; if it has no
Python binding for this version, the same JSON lines can be sent from a small C++ program made from the SDK's
sample client: the callback then needs snprintf() and sendto(), nothing more.

What to find out from the SDK's header and manual, and to write down in README.md when known:
  - what the frame's time stamp marks (capture or sending), its unit and its clock
  - what the latency covers (capture to sending, as the manual says?) and its unit
  - how a lost rigid body is reported (NaN as in the official ROS driver? a flag?)
  - whether a velocity is available, in which unit, and how it is filtered
"""
from __future__ import annotations

import argparse
import json
import socket
import sys
import time

NOT_WRITTEN = ("the calls into the NOKOV SDK are not written yet: the SDK for XINGYING 3.2 is not available here.\n"
               "Fill in the places marked SDK in ground/bridge_nokov.py, or send the same JSON lines from a C++ program.\n"
               "To try the ground program without it: python -m ground sim")


class NokovClient:
    """The only part that knows the SDK."""

    def __init__(self, server: str):
        # SDK 1: create the client, connect to the server's address, fail with a clear message
        raise NotImplementedError(NOT_WRITTEN)

    def names(self) -> dict[int, str]:
        # SDK 2: the data descriptions: rigid body id -> name
        raise NotImplementedError(NOT_WRITTEN)

    def run(self, on_frame) -> None:
        # SDK 3: in the frame callback, for every frame:
        #   on_frame(frame=number, t_ms=time stamp in ms, latency_ms=latency in ms,
        #            bodies=[(id, (x, y, z) in mm, (qx, qy, qz, qw), tracked, velocity in mm/s or None), ...])
        # and return when the connection is lost
        raise NotImplementedError(NOT_WRITTEN)


def line(frame: int, t_ms: float, latency_ms: float, body: int, name: str | None, pos_mm, quat_xyzw, tracked: bool,
         vel_mm_s=None) -> bytes:
    """One rigid body of one frame as the ground program expects it."""
    out = {"frame": frame, "t_ms": t_ms, "latency_ms": latency_ms, "id": body, "name": name, "tracked": bool(tracked),
           "pos_mm": [float(v) for v in pos_mm], "quat_xyzw": [float(v) for v in quat_xyzw]}
    if vel_mm_s is not None:
        out["vel_mm_s"] = [float(v) for v in vel_mm_s]
    return json.dumps(out, separators=(",", ":")).encode() + b"\n"


class Sender:
    def __init__(self, host: str, port: int, names: dict[int, str], log=print):
        self.sock, self.to = socket.socket(socket.AF_INET, socket.SOCK_DGRAM), (host, port)
        self.names, self.log, self.n, self.t = names, log, 0, time.monotonic()

    def on_frame(self, frame, t_ms, latency_ms, bodies) -> None:
        self.sock.sendto(b"".join(line(frame, t_ms, latency_ms, i, self.names.get(i), p, q, ok, v)
                                  for i, p, q, ok, v in bodies), self.to)
        self.n += 1
        if time.monotonic() - self.t > 5:
            self.log(f"{self.n / (time.monotonic() - self.t):.1f} frames per s, frame {frame}, latency {latency_ms:.1f} ms, "
                     f"bodies {[b[0] for b in bodies]}")
            self.n, self.t = 0, time.monotonic()


def main(argv=None, client=NokovClient) -> int:
    ap = argparse.ArgumentParser(description="NOKOV XINGYING SDK -> JSON lines over UDP (SDK calls not written yet)")
    ap.add_argument("--server", default="10.1.1.198", help="address of the mocap computer (the manual's default)")
    ap.add_argument("--to", default="127.0.0.1:14660", help="where the ground program listens")
    a = ap.parse_args(argv)
    host, _, port = a.to.rpartition(":")
    try:
        c = client(a.server)
        c.run(Sender(host, int(port), c.names()).on_frame)
    except NotImplementedError as e:
        print(f"error: {e}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        pass
    return 0


if __name__ == "__main__":
    sys.exit(main())
