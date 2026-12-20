# What we need back

Raw files are fine; nothing has to be tidied up. Please do not filter, resample or cut anything. If an item is not available, say
so: a missing number is better than a guessed one.

## 1. From the aircraft

| # | Item | Used for |
|---|---|---|
| 1 | Take-off weight with the battery in, for every configuration that will fly: number, date, battery, propellers, payload; photo of the scale | the only mass a controller may be told (`vehicle.weighed_mass`). Nothing is set today: the last reading, 1.30 kg with the 3S 4200 mAh battery on 2026-12-05, is from before the new power board |
| 2 | Which power board is fitted, with its revision, and the result of the voltage and temperature checks | the configuration all other data belong to |
| 3 | ArduCopter version and git hash, full `.param` file read back from the flight controller on the day | above all `GUID_OPTIONS`, `GUID_TIMEOUT`, `ATC_ANGLE_BOOST`, `MOT_THST_EXPO`, `MOT_SPIN_*`, `MOT_BAT_*`, `MOT_THST_HOVER`, `PSC_*`, `FS_*`. We do not assume that the old `sakr-7.param` still applies |
| 4 | Two separate hovers of at least 60 s: the original `.BIN` logs **and** the session folders of the ground program recorded at the same time, with the time window and the flight mode of the steady part | one to set the hover thrust and the measurement limits of the simulation, the other to check them |
| 5 | A short flight with small, sharp stick inputs in roll, pitch and throttle, if the pilot is comfortable with it (`.BIN`) | how fast the aircraft follows an attitude command. Without it this stays an assumption with a wide range |
| 6 | Telemetry link: module, how it is connected, serial port and baud rate, protocol, address; whether a ground station runs at the same time | delays and losses in both directions |
| 7 | What the aircraft does when the telemetry is lost, and how the pilot takes over: which switch, which mode | needed before any version that sends commands. In simulation an aircraft that was already sinking when the pilot switched to a height-holding mode went on sinking for about 1 s, up to 0.9 m: from 1 m of height the pilot's plan has to allow for that |
| 8 | Which payloads can be fixed in the middle, and their weights | the second take-off weight of the experiment |

## 2. From the motion capture

| # | Item | Used for |
|---|---|---|
| 1 | Exact XINGYING version, number and type of cameras, frame rate; screenshot of the broadcast settings | `mocap.rate_hz`, the bridge |
| 2 | The SDK of that version with its example program; supported systems and languages | finishing `ground/bridge_nokov.py` |
| 3 | For each frame: units, axes, order of the quaternion, what the frame number counts, **what the time stamp means** (exposure, end of processing, sending) and on which clock, how a lost body is reported | a wrong answer here shifts the position without any error message |
| 4 | Whether smoothing, filtering or prediction is on, and whether it can be switched off. If it can: the same movement with and without | a filter is a delay that the system may not report |
| 5 | A raw recording of one rigid body as it arrives over the network, **with receive times**: 30 s still, moved 1 m by hand along each axis, turned by 90°, hidden for about 1 s and shown again. `python -m ground record` writes exactly this | noise, jitter, losses, behaviour at the return of a lost body |
| 6 | The volume in which the body is tracked without interruption at 0.4 to 1.8 m height, the inner size of the net, the height limit and its reason | size and speed of the figure-eight |
| 7 | Whether the cameras' infrared light disturbs the optical flow or range sensor on the aircraft | these sensors stay in use during take-off and landing |

The latency that the system reports and the delay until a frame can be used are two different numbers. The report alone does not
tell us the second one. Recordings with receive times and a sharp movement seen by both systems do.

## 3. Numbers in the programs that nobody has measured yet

| Setting (`ground/site.yaml`) | Today | Settled by |
|---|---|---|
| `safety.fence_rect_m` | 6 × 4 m | part 2, item 6 |
| `safety.alt_max_m`, `safety.alt_min_m` | 1.8 m, 0.4 m | part 2, item 6 |
| `safety.fence_margin_m`, `safety.brake_delay_s` | 0.10 m, 0.12 s | later flights under control |
| `mocap.rate_hz` | 100 Hz | part 2, item 1 |
| `mocap.transport_ms`, noise, jitter, losses | 0 ms; 0.5 mm, 1 ms, 0.2 % in simulation | part 2, items 3 and 5 |
| `mocap.origin_m`, `mocap.marker_to_centre_m` | 0 | calibration on site |
| delay, jitter and loss of the telemetry | 8 ms, 4 ms, 1 % each way in simulation | part 1, items 4 and 6 |
| `vehicle.weighed_mass` | empty: a law that asks for the mass is refused | part 1, item 1 |
| `laws.hover_estimate` (when a hover thrust is believed) | limits taken from simulation | part 1, item 4 |
| follow-up of attitude commands | simulated vehicle model | part 1, item 5 |

Known so far: the propeller and arm dimensions, from the parts list. The only weighing, 1.30 kg on 2026-12-05, belongs to an older
configuration and is not used.
