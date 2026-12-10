"""Unit checks of the parameter files and the parameter-status table; no SITL.

    python sim/tests/test_unit_params.py

What they guard: params/sakr7_flight.parm is exactly what tools/import_fc_params.py makes from sakr-7.param
(nobody edited the generated file by hand), it leaves out what other files own, and the status table
never reports a real-vehicle state without a read-back record.
"""
from __future__ import annotations

import hashlib
import shutil
import sys
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace

SIM = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SIM))
sys.path.insert(0, str(SIM / "tools"))

import import_fc_params as imp  # noqa: E402
import param_status as ps  # noqa: E402
from sakr3 import OUTER_LOOP_PARM, parm_values  # noqa: E402


def test_flight_parm_is_the_generated_one():
    committed = (SIM / "params/sakr7_flight.parm").read_text().replace("\r\n", "\n").splitlines()
    tmp = Path(tempfile.mkdtemp(dir=SIM))               # inside sim/: the tool prints the path relative to it
    out, imp.OUT = imp.OUT, tmp / "x.parm"
    try:
        imp.main()
        made = imp.OUT.read_text().splitlines()
    finally:
        imp.OUT = out
        shutil.rmtree(tmp)
    # The header records the sha256 of sakr-7.param's bytes as checked out: CRLF in a Windows checkout
    # (core.autocrlf), LF elsewhere. Every other line must be identical; the recorded hash must be the
    # source's in one of the two forms.
    i = next(k for k, line in enumerate(committed) if "sha256" in line)
    assert made[:i] + made[i + 1:] == committed[:i] + committed[i + 1:]
    lf = imp.SRC_DEFAULT.read_bytes().replace(b"\r\n", b"\n")
    forms = {hashlib.sha256(b).hexdigest()[:12] for b in (lf, lf.replace(b"\n", b"\r\n"))}
    assert any(h in committed[i] for h in forms), committed[i]


def test_flight_parm_leaves_out_what_other_files_own():
    names = set(parm_values([SIM / "params/sakr7_flight.parm"]))
    for n in ("GUID_OPTIONS", "GUID_TIMEOUT", "ATC_ANGLE_BOOST", "MOT_THST_HOVER", "EK3_SRC1_POSXY", "EK3_FLOW_DELAY"):
        assert n not in names, n
    assert {"MOT_THST_EXPO", "MOT_BAT_VOLT_MAX", "INS_GYRO_FILTER", "PSC_NE_JERK"} <= names
    assert "PSC_JERK_NE" not in names                      # 4.8 name, renamed for the 4.7.3 build


def test_status_needs_a_read_back():
    need = parm_values([OUTER_LOOP_PARM])
    assert need == {"GUID_OPTIONS": 8.0, "GUID_TIMEOUT": 0.5, "ATC_ANGLE_BOOST": 0.0}
    snap = {"GUID_OPTIONS": 0.0, "ATC_ANGLE_BOOST": 1.0}
    rows = ps.table(snap, {"GUID_OPTIONS": 8.0}, {"GUID_OPTIONS": 8.0}, need, None)
    g = next(r for r in rows if "`GUID_OPTIONS`" in r)
    assert "| 0 |" in g and "no read-back" in g                 # the snapshot is not the deployment state
    rows = ps.table(snap, {}, {}, need, {"GUID_OPTIONS": 8.0, "ATC_ANGLE_BOOST": 1.0})
    assert "8 (as needed)" in next(r for r in rows if "`GUID_OPTIONS`" in r)
    assert "1 (NOT as needed)" in next(r for r in rows if "`ATC_ANGLE_BOOST`" in r)
    assert "not in read-back" in next(r for r in rows if "`GUID_TIMEOUT`" in r)


class _ParamFC:
    """Answers PARAM_REQUEST_READ from a dict; a name it does not have gets no answer."""
    target_system, target_component = 1, 1

    def __init__(self, params: dict[str, float]):
        self.params, self.asked = params, []
        self.mav = SimpleNamespace(param_request_read_send=lambda sys_, comp, name, idx: self.asked.append(
            name.decode()))

    def recv_match(self, type=None, blocking=True, timeout=None):
        name = self.asked[-1] if self.asked else None
        if name in self.params:
            return SimpleNamespace(param_id=name, param_value=self.params[name])
        return None


def test_outer_loop_params_are_read_back_before_arming():
    from sakr3 import require_outer_loop_params
    from client import mav
    need = parm_values([OUTER_LOOP_PARM])
    assert mav.param_problems(_ParamFC(dict(need)), need) == []
    require_outer_loop_params(_ParamFC(dict(need)))                       # as loaded: no error
    snapshot = {"GUID_OPTIONS": 0.0, "GUID_TIMEOUT": 3.0, "ATC_ANGLE_BOOST": 1.0}   # sakr-7.param as exported
    assert mav.param_problems(_ParamFC(snapshot), need) == [
        "GUID_OPTIONS=0, needs 8", "GUID_TIMEOUT=3, needs 0.5", "ATC_ANGLE_BOOST=1, needs 0"]
    try:
        require_outer_loop_params(_ParamFC(snapshot))
        raise AssertionError("armed without the outer-loop parameters")
    except RuntimeError as e:
        assert "not arming" in str(e) and "GUID_OPTIONS=0" in str(e)
    fc = _ParamFC({"GUID_OPTIONS": 8.0, "ATC_ANGLE_BOOST": 0.0})        # one name never answered
    t0 = time.monotonic()
    assert mav.param_problems(fc, need) == ["GUID_TIMEOUT not received"]
    assert time.monotonic() - t0 < 6.0 and fc.asked.count("GUID_TIMEOUT") == 3   # 3 tries, 5 s in all


def test_read_param_file_takes_both_formats():
    f = Path(tempfile.mkdtemp()) / "r.param"
    f.write_text("# comment\nGUID_OPTIONS,8\nATC_ANGLE_BOOST 0\nBAD,x\n")
    assert ps.read_param_file(f) == {"GUID_OPTIONS": 8.0, "ATC_ANGLE_BOOST": 0.0}


if __name__ == "__main__":
    fns = [v for k, v in sorted(globals().items()) if k.startswith("test_") and callable(v)]
    for f in fns:
        f()
        print("ok  ", f.__name__)
    print(f"{len(fns)} passed")
