# Checklist for the first session on site

Read-only session: the computer listens, the pilot flies. Steps A to C need no flight. Stop at any item that fails and write
down what happened; a half-finished session is still useful.

## A. At the desk

- [ ] Self-test of `delivery/README.md` passed on the computer that goes to the site
- [ ] Laptop on mains power, sleep and automatic updates off, about 1 GB free
- [ ] Own settings file `mysite.yaml` written (only the keys that differ from `ground/site.yaml`)
- [ ] Aircraft weighed ready to fly, battery in. Number, date and configuration in `vehicle.weighed_mass` of `mysite.yaml` (`value_kg`,
      `source`, `config_id`, all three; it is empty until then); photo of the scale
- [ ] New power board: supply voltages and temperature under load checked by the person responsible for it
- [ ] Full parameter file exported from the flight controller today, with the firmware version and git hash

## B. The room, with nothing powered

- [ ] Inner size of the net along x and y and the height limit measured -> `safety.fence_rect_m`, `safety.alt_max_m`
- [ ] Mocap calibrated: Z up, long arm of the L-frame along the net's long side, origin in the middle of the floor
- [ ] Rigid body created with the aircraft level and its nose along +X. Body number -> `mocap.body_id`
- [ ] Smoothing and filtering in the mocap software: note whether on or off, and the setting
- [ ] Wi-Fi: channel, distance, other networks noted. Laptop and telemetry module on their own network if possible

## C. Connection, propellers off

- [ ] `python -m ground check --config mysite.yaml --telemetry --read-params`
- [ ] The same with `--axes`, motors disarmed: moving the aircraft forward, right and up by hand gives rising x, rising y and falling z; rolling
      right and pitching up, each held for 2 s, give positive angles in both systems
- [ ] No item reads FAIL or `--` (not measured). Without `--axes` four items may read `--`: the three moves by hand, and roll and pitch.
      If the system cannot give a value at all, write down which one and why. Limits marked "placeholder" are noted, not ignored
- [ ] `python -m ground record --config mysite.yaml --telemetry --note "still, 30 s"`: aircraft still on the floor for 30 s
- [ ] Cover the markers for about 1 s, uncover them, twice. The page shows the loss and the return
- [ ] Switch the telemetry module off and on once. The page shows the loss and the return
- [ ] Pilot changes the flight mode on the transmitter: the page shows each change

## D. Flights by the pilot

The pilot decides whether to fly. The program has no part in the aircraft's safety: its warnings are for information.

- [ ] Transmitter failsafe, kill switch and mode switch checked as before any flight
- [ ] `record` running: the time in the page rises and there is no warning "RECORDING STOPPED". Then take off
- [ ] Hover 1: at least 60 s at about 1 m, as still as possible
- [ ] Land, change or recharge the battery, hover 2: the same again, as a separate flight
- [ ] Slow movements inside the net, about 0.3 m/s: forward and back, left and right, up and down
- [ ] If time allows, one hover with `shadow --task hover`; press *engage* while the aircraft hovers. The commands are only drawn
- [ ] After each flight: copy the `.BIN` log from the flight controller, note battery, time and mode

## E. Before leaving

- [ ] One session replayed: `python -m ground replay <folder>` says that all steps are equal
- [ ] Session folders, `mysite.yaml`, `.BIN` logs, parameter file and photos copied twice
- [ ] The questions in `delivery/DATA_REQUEST.md`, part 2, answered
