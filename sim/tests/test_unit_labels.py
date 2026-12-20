"""Unit checks of the display names (analysis/labels.py); no SITL, no pymavlink.

    python -m pytest sim/tests/test_unit_labels.py        or        python sim/tests/test_unit_labels.py

What they guard: no internal key reaches the reader as a name, every text exists in both languages, and
the sentences say what the numbers say (a NaN is explained, not printed).
"""
from __future__ import annotations

import math
import re
import sys
from pathlib import Path

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))

import yaml  # noqa: E402

from analysis import labels  # noqa: E402
from runner.scenario import load_scenario  # noqa: E402

NAN = float("nan")
# every metric key analysis/metrics.py writes (runs.csv columns of the batches flown so far)
METRIC_KEYS = """t_end_s iae_m_s iae_h_m_s iae_v_m_s est_err_h_rms_m est_err_v_rms_m est_err_h_max_m est_drift_h_m
est_drift_v_m max_tilt_deg clamped_frac thrust_p50 thrust_p99 client_ms_p50 client_ms_p99 state_gap_wall_max_ms
hold_rms_h_m hold_rms_v_m traj_rms_m traj_rms_h_m traj_rms_v_m traj_max_m cmd_rate_hz cmd_gap_p99_ms cmd_gap_max_ms
lat_p50_ms lat_p95_ms lat_max_ms lat_matched_frac speedup_fc_aspd speedup_achieved
seg0_final_err_m seg0_final_std_m seg3_rise_s seg3_overshoot_pct seg3_settled seg3_settle_s seg3_cross_max_m
ev0_max_dev_m ev2_recover_s ev0_margin_pwm mot_sat_frac mot_sat_motor mot_sat_first_s law_lim_frac law_lim_first_s
fc_thrust_loss_s""".split()


def scenario(task_file: str | None = None, **over) -> dict:
    """defaults.yaml merged with a task file (one level deep is enough for these checks)."""
    sc = yaml.safe_load((SIM / "scenarios/defaults.yaml").read_text(encoding="utf-8"))
    files = [yaml.safe_load((SIM / "scenarios/tasks" / task_file).read_text(encoding="utf-8"))] if task_file else []
    for src in files + [over]:
        for k, v in src.items():
            if isinstance(v, dict) and isinstance(sc.get(k), dict):
                for k2, v2 in v.items():
                    if isinstance(v2, dict) and isinstance(sc[k].get(k2), dict):
                        sc[k][k2] = {**sc[k][k2], **v2}
                    else:
                        sc[k][k2] = v2
            else:
                sc[k] = v
    return sc


def texts(obj):
    """Every {zh, en} text inside a nested structure."""
    if isinstance(obj, dict):
        if set(obj) == {"zh", "en"}:
            yield obj
        else:
            for v in obj.values():
                yield from texts(v)
    elif isinstance(obj, list):
        for v in obj:
            yield from texts(v)


def test_every_metric_key_has_a_name_a_group_and_a_help_text():
    for k in METRIC_KEYS:
        s, _ = labels.find_spec(k)
        assert s is not None, f"{k} has no display name in analysis/labels.py"
        assert s.group in labels.GROUPS and s.help["zh"] and s.help["en"], k
    assert labels.find_spec("no_such_metric") == (None, None)
    rxs = [s.rx for s in labels.SPECS]
    assert len(rxs) == len(set(rxs))


def test_names_never_show_the_key_and_carry_what_the_index_means():
    for f in ("steps.yaml", "push.yaml", "motor_fault.yaml", "circle.yaml"):
        ctx = labels.Context(scenario(f))
        for k in METRIC_KEYS:
            for lang in labels.LANGS:
                name = ctx.name(k)[lang]
                assert name and k not in name and "_" not in name, (f, k, name)
    steps = labels.Context(scenario("steps.yaml"))
    assert steps.name("seg1_overshoot_pct") == {"zh": "阶跃 1（上升 1 m） · 超调量", "en": "step 1 (1 m up) · Overshoot"}
    assert "向北 2 m" in steps.name("seg3_rise_s")["zh"] and "2 m south" in steps.name("seg4_rise_s")["en"]
    push = labels.Context(scenario("push.yaml"))
    assert push.name("ev1_max_dev_m")["zh"] == "第 2 次推扰（向西） · 最大偏离"          # ev index 1 = second event
    assert labels.Context(scenario("motor_fault.yaml")).name("ev0_recover_s")["zh"] == "电机故障 · 恢复时间"
    assert labels.Context(scenario("circle.yaml")).name("seg0_final_err_m")["zh"] == "轨迹结束后 · 稳态误差"


def test_numbers_and_units():
    assert [labels.num(v) for v in (3.001, 0.0497, 15.83, 300.2, 0, 0.00012)] == ["3.00", "0.0497", "15.8", "300", "0", "0.0001"]
    assert labels.num(NAN) == "—" and labels.num(None) == "—"
    ctx = labels.Context(scenario("steps.yaml"))
    assert ctx.value("seg1_overshoot_pct", 19.52)["en"] == "19.5%"
    assert ctx.value("max_tilt_deg", 6.89)["zh"] == "6.89°"
    assert ctx.value("clamped_frac", 0.125)["zh"] == "12.5%"                     # a fraction is shown as percent
    assert ctx.value("iae_m_s", 5.06)["zh"] == "5.06 m·s" and ctx.value("thrust_p99", 0.9)["zh"] == "0.900"
    assert ctx.value("seg1_settled", 0.0) == {"zh": "否", "en": "no"}
    assert ctx.bound("seg1_overshoot_pct", 30)["zh"] == "≤ 30%" and ctx.bound("ev0_max_dev_m", 0.5)["en"] == "≤ 0.5 m"


def test_a_missing_value_is_explained_not_printed():
    sc = scenario("push.yaml")
    m = {"ev0_max_dev_m": 0.68, "ev0_recover_s": NAN, "ev1_max_dev_m": 1.2, "ev1_recover_s": 3.0,
         "ev2_max_dev_m": 0.34, "ev2_recover_s": None}
    rows = {c["key"]: c for c in labels.checks(sc, m, completed=True)}
    assert [rows[k]["status"] for k in ("ev0_max_dev_m", "ev1_max_dev_m", "ev1_recover_s", "ev0_recover_s", "ev2_recover_s")] \
        == ["ok", "over", "ok", "unmet", "unmet"]
    assert rows["ev0_recover_s"]["value"]["zh"] == "未恢复" and "±0.1 m" in rows["ev0_recover_s"]["note"]["zh"]
    assert rows["ev1_max_dev_m"]["ratio"] == 1.2 and rows["ev0_recover_s"]["ratio"] is None
    for c in rows.values():
        for t in texts(c):
            assert "nan" not in t["zh"].lower() and "nan" not in t["en"].lower() and "None" not in t["zh"]
    # the flight ended first: the metric of a later phase does not exist -> "not evaluated", with the reason
    early = labels.checks(scenario("steps.yaml"), {"seg1_overshoot_pct": 12.0, "seg1_rise_s": 1.9}, completed=False)
    untested = [c for c in early if c["status"] == "untested"]
    assert len(untested) == 1 and untested[0]["key"] == "seg[1-4]_final_err_m" and untested[0]["name"]["zh"] == "稳态误差"
    assert "结束" in untested[0]["note"]["zh"]
    # a recovery cut short by a trip says when the flight stopped
    mf = labels.checks(scenario("motor_fault.yaml"), {"ev0_max_dev_m": 3.0, "ev0_recover_s": NAN}, completed=False, trip_t=9.68)
    assert "1.7 s" in mf[1]["note"]["zh"] and mf[0]["status"] == "over" and mf[0]["ratio"] == 6.0
    # no value because the flight ended first (not because something failed to happen): not evaluated
    dd = labels.checks(scenario("derate_drop.yaml"), {"ev0_max_dev_m": 2.6, "ev0_recover_s": NAN, "hold_rms_v_m": NAN}, completed=False, trip_t=11.7)
    assert [c["status"] for c in dd] == ["over", "unmet", "untested"] and dd[2]["value"]["zh"] == "未评估"
    assert labels.checks(scenario("derate_drop.yaml"), {"hold_rms_v_m": NAN}, completed=True)[2]["status"] == "unmet"


def test_events_and_trips_in_plain_words():
    assert labels.params_text({"SIM_ENGINE_MUL": 0.8, "SIM_ENGINE_FAIL": 1}) == \
        {"zh": "1 号电机输出降到 80 %", "en": "motor 1 output drops to 80 %"}
    assert labels.params_text({"SIM_ENGINE_FAIL": 5})["en"] == "motor 1, 3 fails"            # a bit mask
    assert labels.params_text({"FOO_BAR": 2})["zh"] == "参数 FOO_BAR 设为 2"                  # unknown: the name itself
    assert labels.event_text({"t_s": 8, "derate": 0.85})["zh"] == "可用推力降到 85 %"
    p = labels.event_text({"t_s": 6, "push": {"n": 0.0, "e": -5.0, "d": 0.0, "ms": 300}})
    assert p["zh"] == "向西推扰（5 m/s²，持续 0.3 s，约 1.5 m/s）" and p["en"].startswith("push west")
    assert labels.step_text([0, 0, -1], [0, 0, 0])["zh"] == "目标下降 1 m（回到起点）"
    assert labels.trip_text("altitude 1.96 m outside [2.0, 10.0]") == \
        {"zh": "高度 1.96 m，低于下限 2 m", "en": "altitude 1.96 m, below the 2 m floor"}
    assert "上限 10 m" in labels.trip_text("altitude 10.31 m outside [2.0, 10.0]")["zh"]
    assert "低于下限 2 m" in labels.trip_text("altitude 2.00 m outside [2.0, 10.0]")["zh"]   # 1.998 m, printed 2.00
    assert labels.trip_kind("altitude 2.00 m outside [2.0, 10.0]") == "alt_low"
    assert labels.trip_kind("altitude 10.00 m outside [2.0, 10.0]") == "alt_high"
    assert "围栏" in labels.trip_text("fence: at 5.21 m, predicted stop 10.40 m from centre > 10.0 m")["zh"]
    assert "非数值" in labels.trip_text("controller fault: non-finite command (thrust=nan)")["zh"]
    assert "ZeroDivisionError" in labels.trip_text("controller fault: ZeroDivisionError('x')")["en"]
    assert "链路" in labels.trip_text("no state for 0.412 s wall (link dead?)")["zh"]
    assert "非数值（roll=nan）" in labels.trip_text("state fault: non-finite state (roll=nan)")["zh"]
    assert labels.trip_kind("state fault: non-finite state (roll=nan)") == "state"
    assert "0.32 s 没有更新" in labels.trip_text("attitude stale: 0.320 s old (FC time)")["zh"]
    assert labels.trip_kind("attitude stale: 0.320 s old (FC time)") == "state"
    assert "BRAKE" in labels.trip_text("FC left GUIDED (BRAKE)")["zh"]
    assert labels.trip_text("something new") == {"zh": "something new", "en": "something new"}   # unknown: as it is


def test_refusals_and_inputs_in_plain_words():
    t = labels.reason_text("handover refused: hover thrust estimate refused: 3 usable samples, 25 needed (not used: 1 outside "
                           "window, 2 late), newest sample 980 ms old (limit 150 ms); attitude up to 414 ms old (limit 150 ms)")
    assert t["zh"] == ("交接前的悬停推力估计不可用：可用样本 3 个，需要 25 个（未采用：不在交接窗口内 1 个，到得太晚 2 个），"
                       "最新样本已是 980 ms 前的（上限 150 ms）；飞控姿态最旧 414 ms（上限 150 ms）")
    assert t["en"].startswith("no valid hover thrust estimate before handover: 3 usable samples, 25 needed (not used: 1 outside the window, 2 too late)")
    for why in ("0 usable samples, 25 needed", "420 ms without a sample (limit 200 ms), scatter 0.031 > 0.02",
                "12 of 50 samples further than 0.05 from the median"):
        zh = labels.reason_text("handover refused: hover thrust estimate refused: " + why)["zh"]
        assert not re.search(r"sample|scatter|median|needed", zh), zh
    assert "换过模式" in labels.reason_text("handover refused: the FC changed its mode during the window (now LOITER)")["zh"]
    assert "没有称重记录" in labels.reason_text("ValueError: law 'x' needs the weighed mass and there is no weighing (preflight.weighed_mass)")["zh"]
    assert labels.setting_text("state_source.mocap.reported_latency_s", None)["zh"] == "动捕不报告延迟"
    assert labels.setting_text("state_source.mocap.reported_latency_s", 0.01)["en"] == "latency the mocap reports 10 ms"
    assert "真实延迟" in labels.setting_text("state_source.mocap.reported_latency_s", "exact")["zh"]
    from client.baselines import LAWS
    assert set(LAWS) == set(labels.BASELINES)
    sc = load_scenario(SIM / "scenarios/indoor/t1_hover.yaml")
    sc["preflight"]["weighed_mass"].update(type="fixed", value_kg=1.3, source="秤", config_id="A")
    row = next(r for r in labels.facts(sc, 0.5) if r["raw"] == "preflight.weighed_mass")
    assert row["value"]["zh"] == "1.300 kg（秤，构型 A）"
    assert any("自报延迟 10 ms" in r["value"]["zh"] for r in labels.facts(sc, 0.5))


def test_verdict_sentences():
    sc = scenario("motor_fault.yaml")
    m = {"ev0_max_dev_m": 3.001, "ev0_recover_s": NAN}
    loop = {"trip": "altitude 1.96 m outside [2.0, 10.0]", "trip_t": 9.68}
    events = [{"t": 8.0, "kind": "param", "label": labels.event_text(sc["task"]["events"][0])}]
    chk = labels.checks(sc, m, completed=False, trip_t=9.68)
    v = labels.verdict({"outcome": "trip", "pass": False, "landed": True, "reason": loop["trip"]}, chk, loop, events)
    assert v["state"] == "trip" and v["headline"]["zh"] == "提前中止"
    assert v["detail"]["zh"] == "8.0 s 1 号电机输出降到 80 % → 9.7 s 高度 1.96 m，低于下限 2 m，外环停止。"
    ok = labels.checks(sc, {"ev0_max_dev_m": 0.2, "ev0_recover_s": 4.0}, completed=True)
    v = labels.verdict({"outcome": "ok", "pass": True, "landed": True}, ok, None)
    assert v["state"] == "pass" and "2 项要求全部满足" in v["detail"]["zh"] and "恢复时间：4.00 s（要求 ≤ 8 s）" in v["detail"]["zh"]
    bad = labels.checks(sc, {"ev0_max_dev_m": 1.03, "ev0_recover_s": NAN}, completed=True)
    v = labels.verdict({"outcome": "ok", "pass": False, "landed": False}, bad, None)
    assert v["state"] == "fail" and "2 项要求中有 2 项未满足" in v["detail"]["zh"]
    assert "恢复时间：未恢复" in v["detail"]["zh"] and v["detail"]["zh"].endswith("没有确认降落。")     # the unmet one ranks worst
    v = labels.verdict({"outcome": "error", "pass": False, "landed": False, "reason": "params: X not applied"}, [], None)
    assert v["state"] == "error" and "params: X not applied" in v["detail"]["en"]
    v = labels.verdict({"outcome": "ok", "pass": True, "landed": True}, [], None)
    assert "没有设要求" in v["detail"]["zh"]


def test_summary_facts_and_the_whole_panel_in_both_languages():
    assert labels.summary(scenario("motor_fault.yaml"))["zh"] == "定点悬停 30 s；8 s 1 号电机输出降到 80 %。"
    assert labels.summary(scenario("steps.yaml"))["zh"] == "依次阶跃：上升 1 m → 下降 1 m → 向北 2 m → 向南 2 m。"
    assert labels.summary(scenario("circle.yaml"))["en"] == "Fly 2 laps of a horizontal circle: radius 1.5 m, 8 s per lap."
    assert "来自东北（45°）" in labels.summary(scenario("hover_gust.yaml"))["zh"]
    assert "高度起伏 0.5 m" in labels.summary(scenario("figure8.yaml"))["zh"]
    assert labels.law_text("pd", {"gains": {"ki_xy": 0.2}})["zh"] == "PD 测试控制律，带前馈，水平积分增益 0.2"
    assert labels.law_text("pd", {"gains": {"ki_xy": 0.0, "kp_z": 5}, "feedforward": False})["zh"] == \
        "PD 测试控制律，无前馈，无水平积分，gains.kp_z=5"
    assert labels.law_text("mymodule:MyLaw", {"k": 1})["en"] == "mymodule:MyLaw, k=1"
    assert labels.task_title("motor_fault")["zh"] == "电机部分失效" and labels.task_title("new_task")["en"] == "new_task"

    sc = scenario("push.yaml", vehicle={"mass_kg": 1.6, "derate": 0.85})
    m = {k: 0.5 for k in METRIC_KEYS} | {"ev0_recover_s": NAN, "ev1_max_dev_m": 0.7, "ev1_recover_s": 2.0, "brand_new_metric": 1.0}
    t = labels.run_text(sc, {"outcome": "ok", "pass": False, "landed": True, "completed": True}, m, None, 0.5953)
    assert t["facts"][0]["value"]["zh"] == "1.6 kg，可用推力 85 %" and "0.595" in t["facts"][4]["value"]["zh"]
    assert t["facts"][3]["raw"] == 'pd {"gains":{"ki_xy":0.2}}'                   # the raw form stays reachable
    all_keys = [it["key"] for g in t["groups"] for it in g["items"]]
    assert sorted(all_keys) == sorted(m)                                          # nothing is dropped
    assert [g["group"] for g in t["groups"]][-1] == "other" and t["groups"][-1]["items"][0]["key"] == "brand_new_metric"
    n = 0
    for x in texts(t):
        n += 1
        assert isinstance(x["zh"], str) and isinstance(x["en"], str) and x["zh"] and x["en"], x
        assert not re.search(r"\bnan\b|None|\{[a-z_]*\}", x["zh"] + x["en"]), x     # no leaked placeholder or NaN
    assert n > 100
    assert not math.isnan(t["checks"][0]["ratio"])


def test_overview_causes_headline_and_group_titles():
    # trip kinds: categories without numbers, so trips can be counted by cause
    assert labels.trip_kind("altitude 1.96 m outside [2.0, 10.0]") == "alt_low"
    assert labels.trip_kind("altitude 10.3 m outside [2.0, 10.0]") == "alt_high"
    assert labels.trip_kind("no state for 0.4 s wall (link dead?)") == "link"
    assert labels.trip_kind("controller fault: non-finite command (thrust=nan)") == "fault"
    assert labels.trip_kind("FC left GUIDED (BRAKE)") == "takeover" and labels.trip_kind("new thing") == "other"
    # causes: a trip counts only its reason; a completed run each missed rule once
    sc = scenario("push.yaml")
    m = {"ev0_max_dev_m": 1.2, "ev0_recover_s": NAN, "ev1_max_dev_m": 0.5, "ev1_recover_s": NAN,
         "ev2_max_dev_m": 0.3, "ev2_recover_s": 1.0}
    chk = labels.checks(sc, m, completed=True)
    assert {c["rule"] for c in chk} == {"ev*_max_dev_m", "ev*_recover_s"} and chk[0]["rule_name"]["zh"] == "最大偏离"
    cs = labels.causes({"outcome": "ok", "pass": False}, chk, None)
    assert [c["id"] for c in cs] == ["req:ev*_max_dev_m", "req:ev*_recover_s"] and cs[1]["name"]["zh"] == "恢复时间"
    assert labels.causes({"outcome": "ok", "pass": True}, chk, None) == []
    trip = labels.causes({"outcome": "trip", "pass": False}, chk, {"trip": "altitude 1.96 m outside [2.0, 10.0]"})
    assert trip == [{"id": "trip:alt_low", "name": {"zh": "提前中止：高度低于下限", "en": "stopped early: altitude below the floor"}}]
    assert labels.causes({"outcome": "error"}, [], None)[0]["id"] == "error"
    mf = labels.checks(scenario("motor_fault.yaml"), {"ev0_max_dev_m": 1.0, "ev0_recover_s": NAN}, completed=True)
    assert mf[1]["rule_name"]["zh"] == "电机故障 · 恢复时间"                      # a single key keeps its context
    # headline: the batch's per-task metric, the largest of a pattern (as scorecard.py)
    h = labels.headline_info(sc, "ev*_max_dev_m")
    assert h["name"]["zh"] == "最大偏离（各次中最大）" and h["bound"] == 1.0 and h["bound_text"]["zh"] == "≤ 1 m" and h["unit"] == "m"
    assert labels.headline_info(scenario("steps.yaml"), "iae_m_s")["bound"] is None
    assert labels.headline_value(m, "ev*_max_dev_m") == 1.2 and labels.headline_value(m, "ev*_recover_s") is None
    assert labels.headline_value(m, "traj_rms_m") is None
    # groups of one task are named by what sets them apart; a task alone by its name
    flow = scenario("steps.yaml", environment={"sensors": "flow"}, run={"setup_speedup": 10})
    full = scenario("steps.yaml", environment={"sensors": "flow"}, run={"setup_speedup": None})
    gps = scenario("steps.yaml", environment={"sensors": "gps"}, run={"setup_speedup": 10})
    groups = {k: {"name": "steps", "attrs": labels.group_attrs(v)} for k, v in (("flow", flow), ("flow_1x", full), ("gps", gps))}
    groups["circle"] = {"name": "circle", "attrs": labels.group_attrs(scenario("circle.yaml"))}
    t = labels.group_titles(groups)
    assert t["circle"]["zh"] == "圆轨迹跟踪"
    assert t["flow"]["zh"] == "阶跃响应 · 光流 + 测距（无 GPS） · 起降 10×、外环 1× 仿真速度"
    assert t["flow_1x"]["zh"] == "阶跃响应 · 光流 + 测距（无 GPS） · 全程 1× 仿真速度"
    assert t["gps"]["en"] == "Position steps · GPS + baro · takeoff / landing at 10×, outer loop at 1×"
    same = labels.group_titles({"a": {"name": "steps", "attrs": labels.group_attrs(gps)},
                                "b": {"name": "steps", "attrs": labels.group_attrs(gps)}})
    assert same["a"]["zh"] == "阶跃响应 · a"                                   # nothing differs: the label tells them apart


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for f in fns:
        f()
        print("ok  ", f.__name__)
    print(f"{len(fns)} passed")
