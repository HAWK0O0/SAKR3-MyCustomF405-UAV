"""Unit checks of the hover thrust the law is told (controller.hover_thrust); no SITL.

    python sim/tests/test_unit_prior.py

What they guard: the default is the FC's actual thrust before handover ("fc_out"), the parameter ("fc")
and fixed numbers still work, the measurement averages one second of FC time, and the labels say
where the value came from.
"""
from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))

from analysis import labels  # noqa: E402
from client import mav  # noqa: E402
from client.laws import PRIORS, hover_prior  # noqa: E402
from runner.scenario import load_scenario  # noqa: E402

TASK = SIM / "scenarios/tasks/steps.yaml"


class FakeFC:
    """Sends ATTITUDE_TARGET every 50 ms of FC time; records the message-interval requests."""

    def __init__(self, thrusts, t0_ms=10_000, waiting=()):
        self.waiting = list(waiting)
        self.thrusts, self.t, self.i, self.rates = list(thrusts), t0_ms, 0, []
        self.target_system = self.target_component = 1
        self.mav = SimpleNamespace(command_long_send=lambda *a: self.rates.append(a[4:6]))

    def recv_match(self, type=None, blocking=True, timeout=None):
        if self.waiting:                                        # what is in the buffer comes first, like on a link
            return SimpleNamespace(time_boot_ms=self.t - 5000 - 50 * len(self.waiting), thrust=self.waiting.pop())
        if not blocking:
            return None
        if self.i >= len(self.thrusts):
            return None
        msg = SimpleNamespace(time_boot_ms=self.t, thrust=self.thrusts[self.i])
        self.t += 50
        self.i += 1
        return msg


def test_hover_prior():
    assert PRIORS[0] == "fc_out"
    assert hover_prior("fc_out", 0.53, 0.5648) == 0.5648
    assert hover_prior("fc", 0.53, 0.5648) == 0.53
    assert hover_prior(0.58, 0.53, 0.5648) == 0.58


def test_default_is_the_fc_output():
    assert load_scenario(TASK)["controller"]["hover_thrust"] == "fc_out"
    for ok in ("fc", "fc_out", 0.566):
        assert load_scenario({**_task(), "controller": {"hover_thrust": ok}})["controller"]["hover_thrust"] == ok
    for bad in ("param", True, 1.2, 0):
        try:
            load_scenario({**_task(), "controller": {"hover_thrust": bad}})
        except AssertionError:
            continue
        raise AssertionError(f"accepted hover_thrust={bad!r}")


def _task() -> dict:
    import yaml
    return yaml.safe_load(TASK.read_text(encoding="utf-8"))


def test_fc_thrust_averages_one_second_of_fc_time():
    fc = FakeFC([0.56] * 10 + [0.57] * 10 + [0.9] * 5, waiting=[0.8] * 25)   # samples 0-19 inside the second
    r = mav.fc_thrust(fc, seconds=1.0, hz=20)
    assert r["n"] == 20 and abs(r["mean"] - 0.565) < 1e-9 and abs(r["sd"] - 0.005) < 1e-9
    assert fc.rates == [(mav.M.MAVLINK_MSG_ID_ATTITUDE_TARGET, 50_000)]
    assert fc.i == 21                                           # stopped at the first sample past 1 s


def test_fc_thrust_refuses_bad_data():
    try:
        mav.fc_thrust(FakeFC([0.56] * 3), timeout=0.2)
        raise AssertionError("no TimeoutError")
    except TimeoutError:
        pass
    r = mav.fc_thrust(FakeFC([0.0] * 30), timeout=0.2)
    assert not r["ok"] and r["mean"] is None and r["rejected"]["invalid"] == 20


def test_labels_name_the_source():
    zh = lambda d: d["zh"]
    assert "实际推力" in zh(labels.prior_text("fc_out"))
    assert "参数" in zh(labels.prior_text("fc"))
    assert "场景" in zh(labels.prior_text(0.566))
    sc = load_scenario(TASK)
    rows = {zh(r["name"]): r for r in labels.facts(sc, 0.5648)}
    row = rows["告诉控制律的悬停推力"]
    assert "0.565" in zh(row["value"]) and "交接前" in zh(row["value"]) and row["raw"].endswith("=fc_out")


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for f in fns:
        f()
        print("ok  ", f.__name__)
    print(f"{len(fns)} passed")
