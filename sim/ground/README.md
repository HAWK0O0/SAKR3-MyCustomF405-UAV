# Ground program for the real vehicle, version 0.1

Receives the flight controller's telemetry and the motion capture on one computer, works out the state 50
times per second, shows it and records everything. In shadow mode the position control laws run as well: their
commands are written down and drawn, but **never sent**.

What it never does, in this version:

- It does not arm, take off, land, change a mode or a parameter, or send a command or a setpoint. There is no
  option for it and no code. Two locks refuse such a message even if somebody adds code for it (`link.py`).
- By default it sends nothing at all. With `--telemetry` it sends a heartbeat, clock requests and requests for
  message rates (with `--read-params` also requests to read parameters), as system 245. The flight controller must not
  take that for a ground station: 245 has to be outside `MAV_GCS_SYSID` ... `MAV_GCS_SYSID_HI`, which `check` compares.
- It does not protect the vehicle. The limits it shows are only displayed. **The pilot flies**, with the
  transmitter, as without this program.

All commands are run in the `sim` folder.

## Install

Python 3.10 or newer. Windows:

```
py -m venv .venv
.venv\Scripts\activate
pip install -r ground/requirements.txt
```

Linux: `python3 -m venv .venv && source .venv/bin/activate && pip install -r ground/requirements.txt`. For a serial
port the user has to be in the group `dialout`. Windows asks once whether Python may receive from the network
(a telemetry bridge on Wi-Fi needs that). The page works without internet.

## Five minutes without hardware

```
python -m ground sim --faults demo          # simulated flight of the figure-eight with every fault in turn, 80 s
```

Open the printed address (http://127.0.0.1:8771) in a browser on the same computer. The page shows the net, the
inner fence the vehicle's centre has to stay in, the reference, the vehicle, ages and losses of both streams, and
each warning as a text with the measured value and its limit. English / Chinese: top right. Then:

```
python -m ground replay ground/sessions/<folder>               # compute it again: "all 4000 steps equal, bit by bit"
python -m ground replay ground/sessions/<folder> --view        # play it in the same page
python -m ground replay ground/sessions/<folder> --law pd_noff --set safety.max_tilt_deg=15
python -m ground sim --bench --mode check                      # the pre-flight checklist with a simulated vehicle
python tests/test_unit_groundapp.py                            # the tests, about 30 s
```

With real network traffic on one computer: `python -m ground sim --serve` in one terminal (a simulated flight
controller and mocap sending MAVLink and JSON over UDP), any command below with `--fc udpin:127.0.0.1:14550` in another.

## On site

1. Copy the keys that differ from `ground/site.yaml` into a file of your own, `mysite.yaml`, and pass it with
   `--config mysite.yaml`. Every key is explained in `site.yaml`; unknown keys are refused. Values marked
   PLACEHOLDER have not been measured by anybody: first of all the net's size (`safety.fence_rect_m`), the height limit,
   `mocap.body_id`, `mocap.rate_hz`. `vehicle.weighed_mass` is empty until the aircraft has been weighed as it will fly:
   give `value_kg`, `source` and `config_id` together.
2. Start the mocap bridge (below), then:

```
python -m ground check  --config mysite.yaml --telemetry --read-params --axes
python -m ground record --config mysite.yaml --telemetry --note "pilot's hover, battery 3"
python -m ground shadow --config mysite.yaml --telemetry --task hover
```

| Command | What it does |
|---|---|
| `check` | Pre-flight list: rates, gaps, losses, round trip, clock, mocap latency, noise at rest, heading between the two systems, battery, mode, required parameters. Each item with its value, its limit and whether the limit is a placeholder; `--` means not measured, which is no pass. `--axes` (propellers off, vehicle disarmed): asks you to move it by hand forward, right and up and then to tilt it, and finds wrong axes or signs; while the motors are armed, or the flight controller is silent, it asks for nothing. `--session DIR` judges a recording; moves by hand are looked for only if it was made with `check --axes`, or if `--axes` is given. Exit code 1 if an item failed. Not a clearance to fly |
| `record` | Receives, shows, records until Ctrl-C. If the recording has to stop (disk full), the page and the console say so from then on, and the exit code is 1 |
| `shadow` | Also computes the laws in `laws.list`, side by side. Once the vehicle hovers (pilot or flight controller), press *engage* in the page: the program measures the heading offset and hover thrust over 1 s and holds the reference at that point. *go* starts the task, *stop* ends it. `--auto` does both by itself. The active law can be changed while the reference holds |
| `replay` | See above. Exit code 1 if the result is not the recorded one |
| `sim` | No hardware: `--mode record/shadow/check`, `--faults none/typical/demo`, `--bench` (moved by hand), `--fast` (no page, as fast as possible) |

`--fc`: `udpin:0.0.0.0:14550` (a Wi-Fi bridge that sends to this computer, the default), `udpout:HOST:PORT` (a bridge that
waits to be called; needs `--telemetry`), `tcp:HOST:PORT`, `COM5` or `/dev/ttyUSB0` with `--baud`, `none`.
`--mocap`: the UDP port, or `none`. `--help` after a command lists the rest.

Two things to know:

- The flight controller sends only a heartbeat on a link until somebody asks for more. Without `--telemetry` you
  therefore see the attitude only if its parameters set the stream rates or a ground station on the same link asks.
- In shadow mode the vehicle does not follow the law. It flies what the pilot flies, so the law's errors grow and the page
  says that a limit would have stopped it. That is expected. What shadow mode shows is whether the commands are
  sensible in sign and size while hovering, and that timing and links hold.

## What to send back

The whole session folders (zipped; about 2 MB per minute), `mysite.yaml`, and for each what was flown, e.g. in `--note` or with the
page's note field. Please record, in this order:

1. 30 s standing still on the floor, motors off (`check` without `--axes`): noise, rates, latency
2. `check --axes`
3. a hover of at least 60 s by the pilot: hover thrust, heading scatter, link under load
4. slow movements by the pilot within the net, with `shadow`
5. the mocap software's version and settings, and the answers to the questions in `bridge_nokov.py`

## The mocap bridge

A small process between the mocap system's SDK and this program. For every frame and rigid body it sends one JSON
object per line over UDP to port 14660 on the same computer; one packet may hold several lines:

```
{"frame":1234,"t_ms":45210.0,"latency_ms":6.2,"id":1,"name":"SAKR3","tracked":true,"pos_mm":[120.5,-340.2,1003.7],"quat_xyzw":[0.001,-0.002,0.707,0.707]}
```

| Field | |
|---|---|
| `frame` | frame number of the system, rising; lost frames show as gaps |
| `t_ms` | the system's time of capture, **ms**, any origin. `null` if there is none: the program then uses receive time minus latency. Another unit makes the capture times wrong; the program compares its speed with this computer's clock and warns after 10 s |
| `latency_ms` | capture to sending, ms, as the system reports it; `null` if unknown, not 0 |
| `id`, `name` | rigid body, `id` a number or a text; `mocap.body_id` selects the vehicle |
| `tracked` | false if the system says that the body is lost |
| `pos_mm` or `pos_m` | position in the mocap's own frame, unchanged. NaN may stay NaN (or `null`) |
| `quat_xyzw` or `quat_wxyz` | orientation of the body in that frame |
| `vel_mm_s` or `vel_m_s` | optional |

Do not filter, repeat or correct anything in the bridge: the program converts axes and units (`mocap.axes`, `origin_m`,
`body_yaw_deg`, `marker_to_centre_m`), refuses frames that are repeated, late, NaN, zero, frozen, untracked or of another
body, and counts each kind.

`bridge_nokov.py` is that process for NOKOV XINGYING 3.2, **not finished**: the SDK was not available. Its three calls into the
SDK are marked `SDK 1` to `SDK 3` and raise an error that says so. Everything around them works.

Assumed calibration: Z up, the long arm of the L-frame along the net's long side, origin in the middle of the floor, the
rigid body created while the vehicle stands level with its nose along +X. The program's own frame is x forward, y right, z down.

## A session folder

| File | Content |
|---|---|
| `session.json` | all settings, program version and hash, start in UTC, what was sent, laws with source hash, statistics |
| `ticks.csv.gz` | one line per step: state, reference, the active law's command (`cmd_*`), ages, flight controller's own estimate, `phase`, `law`, then `shadow_<law>_{roll,pitch,yaw,thrust}`. Angles in rad, `sent` is always False |
| `fc.jsonl.gz` | `[receive time ms, message, fields]` |
| `mocap.jsonl.gz` | `[receive time ms, the bridge's object as received]` |
| `events.jsonl` | `[time ms, kind, text]`: requests, phases, modes, warnings |
| `check.json` | the checklist, after `check` |

`pandas.read_csv("ticks.csv.gz")` reads them. Files are written twice per second, so a crash costs less than one second.
Times are this computer's monotonic clock; `clock_anchor` in `session.json` ties it to UTC.

## Code

`core.py` is the program without hardware, files and clock: recorded inputs in, steps out. `live.py` feeds it from `link.py` and
`client/mocap_io.py`, `replay.py` from a folder. State, limits, handover and laws are those of the simulation (`client/`).
Another law: add it under `laws.list` as `module:Class` (interface in `client/laws.py`).
