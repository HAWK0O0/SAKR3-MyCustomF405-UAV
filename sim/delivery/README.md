# Package for the SAKR3 indoor tests, version 0.1

Software to receive, check, show, record and replay the flight controller's telemetry and the motion capture on one
computer. It also computes position-control commands for comparison, but **it cannot send them**. The aircraft is flown by the
pilot exactly as without it.

| File | For |
|---|---|
| `ground/README.md` | installation, commands, the mocap bridge, file formats. Read this first |
| `delivery/CHECKLIST.md` | what to do on site, step by step |
| `delivery/DATA_REQUEST.md` | what we need back, in order of importance, and what each item is used for |
| `ground/site.yaml` | every setting with its source. `PLACEHOLDER` marks numbers that nobody has measured |
| `ground/bridge_nokov.py` | connection to the NOKOV SDK, with three calls left to fill in |
| `analysis/report.py` | tables and figures from recorded sessions |

## Is it working? (10 minutes, no hardware)

In the folder that holds `ground/`:

```
pip install -r ground/requirements.txt
python tests/test_unit_groundapp.py           # must end with "passed" and no failure
python -m ground sim --faults demo            # then open http://127.0.0.1:8771
python -m ground replay ground/sessions/<the new folder>        # must say that all steps are equal
python analysis/report.py ground/sessions/<the new folder> --lang en      # needs: pip install pandas matplotlib
```

If one of these fails, please send us its output before going to the site.

## What has been tested and what has not

| | State |
|---|---|
| Recording, page, checklist, replay, comparison of laws | tested with a simulated aircraft and with ArduCopter 4.7.3 in simulation |
| Connection to the real flight controller | not yet. Over serial, UDP and TCP the MAVLink code is the same as in simulation |
| NOKOV XINGYING | not yet: we have no SDK. The bridge is tested with made-up frames |
| Sending commands to the aircraft | not included, on purpose: no file in this package can arm the aircraft, fly it or change a setting. It comes as a separate version after the data below has been checked |
