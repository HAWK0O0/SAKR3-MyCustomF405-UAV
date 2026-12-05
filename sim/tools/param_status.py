"""Parameter status: real-vehicle snapshot vs what SITL loaded vs what outer-loop experiments need.

Three sources that must not be confused:
  snapshot   the real FC's parameter export (sakr-7.param in the repository root): what the vehicle had
             when the collaborator exported it. Not proof of what it has now.
  SITL       what the simulated FC actually ran with: the first PARM value of each name in a run's own
             .BIN log (the same values sakr3.param_check compares against our .parm files).
  required   what an outer-loop experiment needs on the FC (params/outer_loop.parm). Loading it onto the
             real vehicle is a deployment step of its own.
The deployment state on the real vehicle comes only from a read-back record: a parameter file read from
the vehicle after loading (Mission Planner "Save to file", or a MAVLink PARAM_REQUEST_LIST dump), given
with --readback. Without one the state is "no read-back", whatever the snapshot says.

Usage (WSL, venv active; the SITL runs default to the first run of each profile in suite_core and m4_profiles):
    python tools/param_status.py [--readback vehicle_readback.param] [--out table.md]
"""
from __future__ import annotations

import argparse
import datetime as dt
import sys
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))

from sakr3 import OUTER_LOOP_PARM, parm_values  # noqa: E402

SNAPSHOT = SIM.parent / "sakr-7.param"
RUN_A = SIM / "results/suite_core"                   # profile A (GPS + baro)
RUN_B = SIM / "results/m4_profiles"                  # profile B (flow + rangefinder)

ROWS = [   # (group, name, note)
    ("outer loop", "GUID_OPTIONS", "8: SET_ATTITUDE_TARGET.thrust is collective thrust, not a climb rate"),
    ("outer loop", "GUID_TIMEOUT", "s without a command before the FC levels and holds altitude"),
    ("outer loop", "ATC_ANGLE_BOOST", "0: the outer loop compensates tilt itself"),
    ("motors", "MOT_THST_HOVER", "real: learned with the real thrust; SITL: model value at the start"),
    ("motors", "MOT_THST_EXPO", ""),
    ("motors", "MOT_SPIN_MIN", ""),
    ("motors", "MOT_SPIN_MAX", "SITL derate points lower it"),
    ("motors", "MOT_BAT_VOLT_MAX", "voltage compensation"),
    ("motors", "MOT_BAT_VOLT_MIN", ""),
    ("motors", "MOT_HOVER_LEARN", ""),
    ("control", "ATC_ANGLE_MAX", "deg"),
    ("control", "ATC_RAT_YAW_P", ""),
    ("control", "INS_GYRO_FILTER", "Hz"),
    ("control", "INS_ACCEL_FILTER", "Hz"),
    ("control", "EK3_IMU_MASK", "real: one IMU"),
    ("sensors", "GPS1_TYPE", "profile A uses GPS, B none"),
    ("sensors", "FLOW_TYPE", "real 5 = MAVLink; SITL 10 = simulated"),
    ("sensors", "RNGFND1_TYPE", "real 10 = MAVLink; SITL 100 = simulated"),
    ("sensors", "EK3_SRC1_POSXY", "real indoor flight uses source set 3 (RC6 high), set 1 is GPS"),
    ("sensors", "EK3_SRC1_VELXY", ""),
    ("sensors", "EK3_SRC1_POSZ", ""),
    ("sensors", "EK3_SRC3_POSZ", "real indoor set: rangefinder height"),
    ("sensors", "EK3_SRC3_VELXY", "real indoor set: flow velocity"),
    ("sensors", "EK3_FLOW_DELAY", "ms"),
    ("sensors", "RNGFND1_MIN", "m"),
    ("sensors", "RNGFND1_MAX", "m"),
    ("sensors", "RNGFND1_GNDCLR", "m, landed reading; real value not measured yet"),
    ("sensors", "FLOW_POS_Z", "m; real mount offsets not measured yet"),
    ("safety", "FS_GCS_ENABLE", "GCS link loss failsafe"),
    ("safety", "FS_THR_ENABLE", "RC loss failsafe"),
    ("safety", "FS_EKF_ACTION", ""),
    ("safety", "BATT_FS_LOW_ACT", ""),
    ("safety", "BATT_FS_CRT_ACT", ""),
    ("safety", "FENCE_ENABLE", ""),
]


def read_param_file(path: Path) -> dict[str, float]:
    """Mission Planner / QGC style `NAME,VALUE` or `NAME VALUE` lines."""
    out = {}
    for line in path.read_text(errors="replace").splitlines():
        tok = line.replace(",", " ").replace("\t", " ").split()
        if len(tok) >= 2 and not tok[0].startswith("#"):
            try:
                out[tok[0]] = float(tok[1])
            except ValueError:
                pass
    return out


def first_params(batch_dir: Path, sensors: str) -> tuple[dict[str, float], str]:
    """First PARM value per name of the batch's first run with this sensor profile, and that run's folder."""
    import pandas as pd
    from pymavlink import mavutil
    df = pd.read_csv(batch_dir / "runs.csv")
    rd = Path(df[df.sensors == sensors].run_dir.iloc[0])
    log = sorted((rd / "logs").glob("*.BIN"))[0]
    m, first = mavutil.mavlink_connection(str(log), dialect="ardupilotmega"), {}
    while (msg := m.recv_match(type="PARM")) is not None:
        first.setdefault(msg.Name, msg.Value)
    return first, str(rd)


def fmt(v) -> str:
    if v is None:
        return "—"
    return f"{v:g}"


def table(snapshot: dict, sitl_a: dict, sitl_b: dict, required: dict, readback: dict | None) -> list[str]:
    head = ["| group | parameter | real snapshot (sakr-7.param) | SITL loaded, profile A | SITL loaded, profile B "
            "| outer-loop experiment needs | real vehicle now (read-back) | note |",
            "|---|---|---|---|---|---|---|---|"]
    rows = []
    for grp, n, note in ROWS:
        need = required.get(n)
        if readback is None:
            now = "no read-back"
        elif n not in readback:
            now = "not in read-back"
        else:
            now = fmt(readback[n]) + ("" if need is None else (" (as needed)" if readback[n] == need else " (NOT as needed)"))
        rows.append(f"| {grp} | `{n}` | {fmt(snapshot.get(n))} | {fmt(sitl_a.get(n))} | {fmt(sitl_b.get(n))} "
                    f"| {fmt(need)} | {now} | {note} |")
    return head + rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--snapshot", default=str(SNAPSHOT))
    ap.add_argument("--run-a", default=str(RUN_A), help="results/<batch> flown with profile A")
    ap.add_argument("--run-b", default=str(RUN_B), help="results/<batch> flown with profile B")
    ap.add_argument("--readback", help="parameter file read back from the real vehicle")
    ap.add_argument("--out", help="write the table here (markdown) instead of stdout")
    a = ap.parse_args()
    snap = read_param_file(Path(a.snapshot))
    pa, rda = first_params(Path(a.run_a), "gps")
    pb, rdb = first_params(Path(a.run_b), "flow")
    rb = read_param_file(Path(a.readback)) if a.readback else None
    lines = [f"Generated {dt.date.today()} by tools/param_status.py. Snapshot: {Path(a.snapshot).name}; "
             f"SITL: first PARM values of {rda} (A) and {rdb} (B); outer-loop needs: params/outer_loop.parm; "
             f"read-back: {Path(a.readback).name if a.readback else 'none'}.", ""]
    lines += table(snap, pa, pb, parm_values([OUTER_LOOP_PARM]), rb)
    text = "\n".join(lines) + "\n"
    if a.out:
        Path(a.out).write_text(text, encoding="utf-8")
    else:
        print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
