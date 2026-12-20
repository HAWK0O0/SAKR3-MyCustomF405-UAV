"""T7: the protections of the indoor ground loop, each provoked in SITL through the formal entry.

Every case is the indoor hover (or the circle, where the vehicle has to move) with one thing going wrong at
t = 6 s (8 s on the circle). Checked per case: how the run ends and for which reason; that the vehicle lands;
after a trip that the FC reaches BRAKE; after a pilot's takeover that the client sends nothing more; after a
refused handover that the law never sent anything; that the position stays inside the net (fence_rect_m minus
the body radius) until the landing: the truth during the loop, from there on the FC's own estimate carried on
from the last true position.

push_1ms and push_2ms give the vehicle about 1 and 2 m/s towards the near side (1.55 m away). Both trip at
once. The second cannot be held: BRAKE needs ~2 m to stop from 2 m/s and the vehicle goes through where the
net is (1.9 to 2.1 m reached, the push still acting when the loop trips). No setting of the ground program
changes that, only a larger distance or a stronger BRAKE. The case is kept to show it and records how far
the vehicle got; being inside the net is not required of it.

poor_link is a link the site can live with. At 30 ms + 15 ms of jitter + 5 % loss each way the attitude gets
older than att_timeout_s now and then and the run trips, as it should: scenarios/batches/indoor_link.yaml.

    python sim/tests/t7_indoor_faults.py [--only GLOB] [--workers 13] [--base-instance 40]
"""
from __future__ import annotations

import argparse
import fnmatch
import json
import re
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))

import pandas as pd  # noqa: E402

from runner.run import run_scenario  # noqa: E402
from runner.scenario import load_scenario, set_dotted, validate  # noqa: E402

MC, SITE = "state_source.mocap.", SIM / "scenarios" / "indoor"
# name: (task, overrides, outcome, reason as a regular expression)
CASES = {
    "mocap_gap_100ms": ("t1_hover", {MC + "outages": [[6.0, 0.10]]}, "ok", ""),
    "mocap_lost": ("t3_circle", {MC + "outages": [[8.0, 3.0]]}, "trip", "mocap lost"),
    "wrong_body_50ms": ("t1_hover", {MC + "jumps": [[6.0, 0.05, 0.8, 0.0, 0.0]]}, "ok", ""),
    "wrong_body": ("t1_hover", {MC + "jumps": [[6.0, 3.0, 0.8, 0.0, 0.0]]}, "trip", "mocap lost"),
    "heading_moves": ("t1_hover", {MC + "yaw_err_deg": 15.0, MC + "yaw_err_t_s": 6.0}, "trip", "heading drift"),
    "heading_wrong": ("t1_hover", {MC + "offset_expect_deg": 40.0}, "error", "handover refused: heading offset"),
    "wrong_place": ("t1_hover", {MC + "home_xyz_m": [0.9, 0.0, -0.1]}, "error",
                    "handover refused: .* from the planned handover point"),
    # handover over the link: losses and delays from the clock sync on
    "handover_poor_link": ("t1_hover", {"link.up": {"delay_s": 0.03, "jitter_s": 0.008, "drop_prob": 0.10},
                                        "link.down": {"delay_s": 0.03, "jitter_s": 0.008, "drop_prob": 0.10}}, "ok", ""),
    "handover_gap": ("t1_hover", {"link.sync_outages": [[2.3, 0.4, "up"]]}, "error",
                     "handover refused: .*hover thrust estimate refused: .*without a sample"),
    "handover_no_target": ("t1_hover", {"link.block_up": [83]}, "error",
                           "handover refused: hover thrust estimate refused: 0 usable samples"),
    "no_weighing": ("t1_hover", {"controller.law": "tests.test_unit_observability:NeedsMass"}, "error",
                    "there is no weighing"),
    "wrong_latency_claim": ("t3_circle", {MC + "reported_latency_s": 0.040}, "ok", ""),
    "no_latency_claim": ("t3_circle", {MC + "reported_latency_s": None}, "ok", ""),
    "link_up_lost": ("t3_circle", {"link.outages": [[8.0, 1.0, "up"]]}, "trip", "attitude stale"),
    "link_down_lost": ("t3_circle", {"link.outages": [[8.0, 1.5, "down"]]}, "trip", "commands not arriving"),
    "link_lost": ("t3_circle", {"link.outages": [[8.0, 2.5, "both"]]}, "trip", "attitude stale"),
    "pilot_takes_over": ("t1_hover", {"task.pilot_modes": [{"t_s": 6.0, "mode": "BRAKE"}, {"t_s": 10.0, "mode": "LAND"}]},
                         "trip", "FC left GUIDED \\(BRAKE\\)"),
    "push_1ms": ("t1_hover", {"task.events": [{"t_s": 6.0, "push": {"n": 0, "e": 5.0, "d": 0, "ms": 200}}]},
                 "trip", "fence|tracking error"),
    "land_lost": ("t1_hover", {MC + "yaw_err_deg": 15.0, MC + "yaw_err_t_s": 6.0, "link.outages": [[9.9, 1.0, "down"]]},
                  "trip", "heading drift"),            # the first LAND commands, 4 s after the trip, do not arrive
    # nothing from the FC for 14 s; the pilot switches to LOITER meanwhile and must be left alone
    "pilot_in_a_gap": ("t1_hover", {"task.pilot_modes": [{"t_s": 6.8, "mode": "LOITER"}, {"t_s": 22.0, "mode": "LAND"}],
                                    "link.outages": [[6.0, 14.0, "up"]]}, "trip", "attitude stale|mocap|commands not arriving"),
    # the link is gone both ways for longer than the hold after a trip: BRAKE and LAND as soon as it is back
    "link_lost_long": ("t1_hover", {"link.outages": [[8.0, 5.0, "both"]]}, "trip", "attitude stale|commands not arriving"),
    # far too little thrust from the first step on (1.55 kg): it has to stop above the floor
    "sinks": ("t1_hover", {"controller.law": "client.baselines:Baseline", "controller.args": {"name": "pd_wrong_prior"},
                           "vehicle.mass_kg": 1.55}, "trip", "altitude .*predicted stop"),
    "push_2ms": ("t1_hover", {"task.events": [{"t_s": 6.0, "push": {"n": 0, "e": 5.0, "d": 0, "ms": 400}}]},
                 "trip", "fence|tracking error"),
    "poor_link": ("t3_circle", {"link.up": {"delay_s": 0.02, "jitter_s": 0.006, "drop_prob": 0.03},
                                "link.down": {"delay_s": 0.02, "jitter_s": 0.006, "drop_prob": 0.03}}, "ok", ""),
}


def fly(job) -> dict:
    name, inst = job
    task, over, outcome, reason = CASES[name]
    sc = load_scenario(SITE / f"{task}.yaml")
    for k, v in over.items():
        if isinstance(v, dict) and k != "controller.args":
            for kk, vv in v.items():
                set_dotted(sc, f"{k}.{kk}", vv)
        else:
            set_dotted(sc, k, v)
    validate(sc)
    s = run_scenario(sc, name, "t7_indoor_faults", inst, log=lambda *_: None)
    rd = Path(s["run_dir"])
    man = json.loads((rd / "manifest.json").read_text())
    c = {"outcome": s["outcome"] == outcome, "reason": bool(re.search(reason, s["reason"])) if reason else s["reason"] == "",
         }
    ev = {"t_end": s.get("t_end_s"), "reason": s["reason"]}
    rows = pd.read_csv(rd / "rows.csv.gz") if (rd / "rows.csv.gz").exists() else None
    if outcome == "error":                  # refused: the FC keeps holding the hover, the runner ends the run
        c["law_never_sent"] = man["client_tx"]["attitude_target"] == 0 and rows is None
    else:
        c["landed"] = bool(s["landed"])
        r = sc["safety"]["fence_rect_m"]
        b = sc["safety"]["body_radius_m"]
        after = pd.read_csv(rd / "after.csv.gz") if (rd / "after.csv.gz").exists() else None
        ext, last = [], rows.dropna(subset=["t_n", "ekf_x"]).iloc[-1]
        for tk, ek, ak in (("t_n", "ekf_x", "x"), ("t_e", "ekf_y", "y")):
            v = rows[tk].abs().max()
            if after is not None:
                v = max(v, (after[ak] - last[ek] + last[tk]).abs().max())
            ext.append(v)
        ev["max_abs_x_y_m"] = [round(float(v), 3) for v in ext]
        inside = ext[0] < r[1] - b and ext[1] < r[3] - b
        ev["inside_net"] = bool(inside)
        if name != "push_2ms":
            c["inside_net"] = inside
        if outcome == "trip" and after is not None:
            modes = after["mode"].tolist()
            ev["t_brake_s"] = float(after.t[after["mode"] == "BRAKE"].min()) if "BRAKE" in modes else None
            c["fc_reached_brake"] = "BRAKE" in modes
    if name == "pilot_takes_over":
        tx = (man["takeover"] or {}).get("tx_after") or {}
        ev["tx_after"] = tx
        c["client_silent"] = bool(tx) and not any(tx.values())
    if name == "pilot_in_a_gap":                 # the client's last mode command is older than the pilot's first
        del c["fc_reached_brake"]
        link = pd.read_csv(rd / "link.csv")
        own = link.t[(link.dir == "down") & link.msg_id.isin([11, 76])]
        ev["last_command_s"], ev["mode_after"] = float(own.max()) if len(own) else None, sorted(set(after["mode"].dropna()))
        c["pilot_left_alone"] = (not len(own) or own.max() < 6.8) and (man["takeover"] or {}).get("mode") == "LOITER"
    if name == "sinks":
        ev["lowest_m"] = round(float(-(after.z - last.ekf_z + last.t_d)[after["mode"] == "BRAKE"].max()), 3)
        c["above_the_floor"] = ev["lowest_m"] > 0.15
    if name.startswith("wrong_body"):
        ev["rejected"] = man["ground_loop"]["mocap_rejected"]
        c["samples_rejected"] = ev["rejected"] > 0
    return {"case": name, "ok": all(c.values()), "failed": [k for k, v in c.items() if not v], **ev}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", default="*")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--base-instance", type=int, default=40)
    a = ap.parse_args()
    names = [n for n in CASES if fnmatch.fnmatch(n, a.only)]
    jobs = [(n, a.base_instance + i) for i, n in enumerate(names)]
    with ProcessPoolExecutor(a.workers) as ex:
        out = list(ex.map(fly, jobs))
    for r in out:
        print(("ok    " if r["ok"] else "FAIL  ") + json.dumps(r, default=str))
    bad = [r["case"] for r in out if not r["ok"]]
    print(f"{len(out) - len(bad)} of {len(out)} cases as expected" + (f"; not: {bad}" if bad else ""))
    return bool(bad)


if __name__ == "__main__":
    sys.exit(main())
