# SAKR3 / MyCustomF405 — Custom STM32F405 UAV Platform (ArduPilot)

Custom two-board **STM32F405RGT6** quadrotor platform (`47 × 47 mm` avionics stack) running **ArduPilot (`ArduCopter V4.8.0-dev`, commit `cb227b0d`, `ChibiOS: b8f4f3c0`)** on the custom `MyCustomF405` target, prepared for Python/MAVLink outer-loop control (`GUIDED` / `GUIDED_NOGPS`) and SITL validation.

- **Measured All-Up Takeoff Weight (AUW):** `1.30 kg` (1,300 g, with YUANH 3S 4200 mAh LiPo)
- **Active Parameter Snapshot:** `params/sakr-7.param` (1,139 parameters)
- **Firmware Build:** `983,024 B` Flash used / `16,396 B` free (`-Werror` clean)
- **Last Updated:** December 5, 2026

---

## 1. System Architecture Tree

```text
[Laptop / Ground Station (Mission Planner + Python MAVLink Outer Loop)]
       │
       ▼  MAVLink2 (pymavlink / MAVSDK / ROS 2, GUIDED mode)
[RadioMaster Pocket ELRS 2.4G] ──► [RATE ELRS 2.4G Nano RX (v3.5.1, 460800 bps)]
   or [USB OTG1 (SERIAL0)]         (SE switch mutes ELRS TX telemetry while keeping RC active)
       │
       ▼
[Top PCB: SAKR3 Flight Controller (WeAct STM32F405RGT6 @ 168 MHz, ArduCopter V4.8.0-dev)]
 ├── Sensors ──► GY-91 10-DOF (MPU-9250 8kHz IMU + AK8963 Compass + BMP280 Baro via SPI1)
 │           ├── MicoAir MTF-01P (Optical Flow + 12m LiDAR via UART4 / MAVLink1 @ 115200)
 │           └── u-blox NEO-7M (GPS + GLONASS via USART3 @ 115200–230400, 5 Hz)
 ├── Video   ──► RunCam WiFiLink 2 (OpenIPC HD Video + MSP DisplayPort OSD via USART1)
 ├── Storage ──► microSD (4-bit SDIO, FATFS, BRD_SD_SLOWDOWN=2, per-flight .BIN rotation)
 └── Power   ◄── 8-pin GH1.25 (9V, 5V, 3.3V, INA226 I2C1 SDA/SCL)
       │
       ▼  400 Hz Standard PWM (TIM3/TIM4/TIM1/TIM12, NODMA)
[Bottom PCB: SAKR2.1 Power Regulator & Distribution Board]
 ├── Input   ◄── YUANH 3S 4200mAh 35C LiPo (XT60, LM5050MKX + IRF1404PBF ORing, 5A Fuse, INA226 + 1 mΩ Shunt)
 └── Output  ──► 4× Hobbywing Skywalker 40A V2 ESCs ──► 4× DJI 2212 920KV + 1045 / 9450 Props
```

---
## 2. Repository Structure

```text
SAKR3-MyCustomF405-UAV/
├── readme.md                      # Platform overview & full engineering documentation
├── RELEASE_NOTES_SAKR2.2.md       # SAKR2.1 failure diagnosis & SAKR2.2 4-layer PDB changelog
├── sim/                           # ArduCopter SITL simulation & Python outer-loop controller
├── hwdef/
│   └── MyCustomF405/
│       ├── hwdef.dat              # ArduPilot ChibiOS board definition (DMA2-isolated, LED1)
│       ├── hwdef-bl.dat           # Bootloader definition
│       └── defaults.parm          # Default board parameters
├── hardware/
│   ├── SAKR3/                     # Custom FC schematic & PCB (sakr3-fc-schematic.png, sakr3-fc-pcb.png)
│   ├── SAKR Power regulator/      # Custom PDB schematic & PCB (SAKR Power regulator.png, SAKR Power regulator-pcb.png)
│   ├── stm32-f405-WeAct/          # WeAct STM32F405RGT6 core board schematics & pinouts
│   ├── GY91/                      # MPU-9250 + AK8963 + BMP280 datasheets & pinout diagram
│   ├── ESC 40A V2/                # Hobbywing Skywalker 40A V2 specs & manual
│   ├── battery/                   # YUANH 3S 4200mAh 35C LiPo specs
│   └── dji-F450/                  # DJI F450 airframe user manual
└── params/
    └── sakr-7.param               # Verified flight controller parameter export (1,139 params)
---

## 3. Two-Board Stacked Avionics (47 × 47 mm)

- **Bottom Board (`SAKR2.1` Power Board):** Dual-battery ideal-diode ORing (`25V-IN1`/`25V-IN2` via **XT60**), 2× **LM5050MKX** + 2× **IRF1404PBF**, **2920L500/30GR** 5A fuse, **INA226** I2C voltage/current monitor with external **1 mΩ 3W shunt** (`BATT_MONITOR = 21`, `BATT_SHUNT = 0.001`), and regulated `9V` / `5V` / `3.3V` rails.
- **Top Board (`SAKR3` Flight Controller):** **WeAct STM32F405RGT6** running **ArduCopter V4.8.0-dev** (`MyCustomF405` target with `TIM3`/`TIM4`/`TIM1`/`TIM12` PWM mapping to avoid ChibiOS `TIM2` systick conflict, `AHRS_ORIENTATION = 0`), with dedicated headers for `WiFiLink 2`, `GPS`, `MTF-01P`, `ELRS`, `PWM/SERVO 1–9`, `I2C1`, `SPI1`, `SDIO`, and `USB OTG1`.

---

## 4. Airframe, Sensors & Propulsion Specs (Simulation & Real Aircraft)

| Subsystem | Specification | Status / Notes |
| :--- | :--- | :--- |
| **Airframe & Layout** | DJI F450 / 3D-printed folding quadrotor (`QUAD/X`) | `FRAME_CLASS = 1`, `FRAME_TYPE = 1` |
| **Measured All-Up Weight (AUW)** | **1.30 kg** (1,300 g) | Scale-measured with 3S 4200 mAh battery, no SBC |
| **Max Total Thrust (Est.)** | **~2.40 kg** (~23.5 N, ~600 g/motor on 3S + 1045) | Estimated for SITL; learned `MOT_THST_HOVER = 0.381` |
| **Moments of Inertia (Est.)** | `Ix = 0.02 kg·m²`, `Iy = 0.02 kg·m²`, `Iz = 0.04 kg·m²` | Estimated for SITL baseline |
| **Motors & Propellers** | 4× **DJI 2212 920KV** + **1045** (or **9450**) props | Silver nut = CCW (`M1`,`M2`); Black nut = CW (`M3`,`M4`) |
| **ESCs** | 4× **Hobbywing Skywalker 40A V2 UBEC** (40A/60A) | Standard PWM (`MOT_PWM_TYPE = 0`), 5V/5A BEC, 36 g each |
| **Battery** | **YUANH 3S 4200 mAh 35C** LiPo (11.1V, 290.5 g) | 130 × 47 × 24 mm, XT60 |
| **10-DOF IMU + Baro** | **GY-91** (`MPU-9250` + `AK8963` + `BMP280` on `SPI1`) | 8 kHz/1 kHz Fast Sampling; `AK8963` DevID `262410` |
| **GPS** | **u-blox NEO-7M** (`HW: 00070000`, `SW: 1.00 (59842)`) | `USART3` (`SERIAL3`), 5 Hz (`GPS1_RATE_MS = 200`) |
| **Optical Flow & LiDAR** | **[MicoAir MTF-01P](https://micoair.com/optical_range_sensor_mtf-01p/)** (0.02–12 m ToF + Optical Flow) | `UART4` (`SERIAL4`), MAVLink1 @ 115200 bps, 100 Hz |
| **RC & Wireless Telemetry** | **RadioMaster Pocket ELRS** + **RATE ELRS 2.4G Nano** (v3.5.1) | `USART6` (`SERIAL5`), [ExpressLRS MAVLink](https://www.expresslrs.org/software/mavlink/) @ 460800 bps, 100 mW |
| **Digital Video & OSD** | **RunCam WiFiLink 2** (OpenIPC) | `USART1` (`SERIAL1`), [MSP DisplayPort OSD](https://ardupilot.org/copter/docs/common-msp-osd-overview-4.2.html) @ 115200 bps |

---

## 5. Serial Port Mapping & Motor Layout

### 5.1 Serial Ports (`SERIAL_ORDER OTG1 USART1 USART2 USART3 UART4 USART6`)

| Logical Port | Physical UART | Pins (TX / RX) | Peripheral | Protocol | Baud | MAVLink Instance |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **`SERIAL0`** | `OTG1` (USB) | `PA12` / `PA11` | Mission Planner / Bench GCS | `2` (MAVLink2) | `115` (USB) | `MAV1` |
| **`SERIAL1`** | `USART1` | `PA9` / `PA10` | RunCam WiFiLink 2 (OpenIPC OSD) | `42` (MSP DisplayPort) | `115` (115200) | — |
| **`SERIAL2`** | `USART2` | `PA2` / `PA3` | Spare / Unused | `-1` (Disabled) | — | — |
| **`SERIAL3`** | `USART3` | `PB10` / `PB11` | u-blox NEO-7M GPS | `5` (GPS) | `115` (auto up to 230400) | — |
| **`SERIAL4`** | `UART4` | `PA0` / `PA1` | MicoAir MTF-01P (Flow + LiDAR) | `1` (MAVLink1) | `115` (115200) | `MAV2` |
| **`SERIAL5`** | `USART6` | `PC6` / `PC7` | RATE ELRS 2.4G (RC + Telemetry) | `2` (MAVLink2) | `460` (460800) | `MAV3` |

### 5.2 Motor Order & Spin Direction (`QUAD/X`, `FRAME_CLASS = 1`, `FRAME_TYPE = 1`)

Verified via Mission Planner `Motor Test` (`A → B → C → D`) per [ArduPilot Connect ESCs and Motors](https://ardupilot.org/copter/docs/connect-escs-and-motors.html):

| Motor | PWM Output & Pin | Position (Top View, Nose Forward) | Rotation | 2212 Nut Color | Motor Test |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **Motor 1** | `PWM 1` (`PB0`, `TIM3_CH3`) | Front Right | **CCW** | Silver | **A** |
| **Motor 2** | `PWM 2` (`PB1`, `TIM3_CH4`) | Rear Left | **CCW** | Silver | **C** |
| **Motor 3** | `PWM 3` (`PA6`, `TIM3_CH1`) | Front Left | **CW** | Black | **D** |
| **Motor 4** | `PWM 4` (`PA7`, `TIM3_CH2`) | Rear Right | **CW** | Black | **B** |

---

## 6. Custom Target (`hwdef.dat`) & Firmware Modifications

### 6.1 Key Updates in `hwdef/MyCustomF405/hwdef.dat`

1. **Zero-Contention STM32F405 DMA2 Allocation:** Added `NODMA` to `PWM(1)–PWM(9)` (`TIM3`, `TIM4`, `TIM12`, `TIM1` buzzer) and assigned non-shared DMA priorities so `SPI1` (IMU), `USART6` (ELRS @ 460800), `SDIO` (microSD), `USART1` (OSD), and `ADC1` never stall each other:
   ```text
   DMA_PRIORITY SPI1* USART6* SDIO* USART1* UART4* USART3*
   DMA_NOSHARE SPI1_TX SPI1_RX USART6_TX USART6_RX SDIO ADC1
   ```
2. **Onboard Status LED Fix (`PB2`, GPIO 58):** Updated to ArduPilot 4.8 single-LED macros (`HAL_GPIO_LED_OFF` is implicitly `!HAL_GPIO_LED_ON`):
   ```text
   define AP_NOTIFY_GPIO_LED_1_ENABLED 1
   PB2 LED OUTPUT LOW GPIO(58)
   define AP_NOTIFY_GPIO_LED_1_PIN 58
   define HAL_GPIO_LED_ON 1
   ```
3. **Explicit Sensor & Target Macros:** Enabled `AP_OPTICALFLOW_MAV_ENABLED 1`, `AP_RANGEFINDER_MAVLINK_ENABLED 1`, `AP_FRSKY_TELEM_ENABLED 1` (required by `AP_CRSF_Telem`), and `define SAKR_ELRS_SERIAL_IDX 5`.

### 6.2 Custom C++ Patch: `SE` Telemetry Toggle (`AUX_FUNC::USER_FUNC1 = 47`)

Because `STM32F405RGT6` (1 MB Flash) disables Lua scripting (`AP_SCRIPTING_ENABLED 0`), a target-isolated C++ patch (`#ifdef SAKR_ELRS_SERIAL_IDX`) mutes outgoing MAVLink TX telemetry on `SERIAL5` (ELRS) when the `SE` switch (`CH9`) is `HIGH` (`2000`), while keeping incoming `RC_CHANNELS_OVERRIDE` manual flight control 100% active. No flight dynamics, EKF3, or control loops were modified.

- **`libraries/GCS_MAVLink/GCS.h`** (inside `class GCS`, ~line 1408):
```cpp
#ifdef SAKR_ELRS_SERIAL_IDX
public:
    void set_elrs_telem_muted(bool muted) { _elrs_telem_muted = muted; }
    bool elrs_telem_muted() const { return _elrs_telem_muted; }
private:
    bool _elrs_telem_muted = false;
#endif
```

- **`libraries/GCS_MAVLink/GCS_Common.cpp`** (top of `GCS_MAVLINK::update_send()`, line 1565):
```cpp
void GCS_MAVLINK::update_send()
{
#ifdef SAKR_ELRS_SERIAL_IDX
    if (gcs().elrs_telem_muted() && _port != nullptr && _port == hal.serial(SAKR_ELRS_SERIAL_IDX)) {
        return;
    }
#endif
```

- **`libraries/RC_Channel/RC_Channel.cpp`** (inside `RC_Channel::do_aux_function()`, line 1519):
```cpp
    switch (ch_option) {
#if defined(SAKR_ELRS_SERIAL_IDX) && HAL_GCS_ENABLED
    case AUX_FUNC::USER_FUNC1: {
        const bool mute = (ch_flag == AuxSwitchPos::HIGH);
        if (gcs().elrs_telem_muted() != mute) {
            gcs().set_elrs_telem_muted(mute);
            gcs().send_text(MAV_SEVERITY_INFO, "ELRS Telem: %s (RC Active)",
                            mute ? "MUTED" : "ACTIVE");
        }
        break;
    }
#endif
```

---

## 7. Flight Controller Parameters (`params/sakr-7.param`)

### 7.1 MAVLink Stream Priorities & Isolation

Configured per [ArduPilot MAVLink Configuration](https://ardupilot.org/copter/docs/common-mavlink-configuration.html) to eliminate USB parameter-download stalls:

| Channel | Port | Role | `OPTIONS` | `PARAMS` | `EXT_STAT` | `EXTRA1` | `EXTRA2` | `EXTRA3` | `POSITION` | `RAW_SENS` | `RC_CHAN` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MAV1`** | `SERIAL0` (USB) | Priority 1: Fast GCS | `0` | `50` | `2` | `4` | `4` | `2` | `2` | `2` | `2` |
| **`MAV2`** | `SERIAL4` (MTF-01P) | Priority 3: Sensor RX Only | `6` (Isolated + Locked) | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` |
| **`MAV3`** | `SERIAL5` (ELRS) | Priority 2: Lean RF Link | `4` (Locked rates) | `10` | `2` | `4` | `2` | `1` | `2` | `0` | `1` |

### 7.2 EKF3 3-Way Sensor Fusion (`RC6_OPTION = 90`, `EK3_SRC_OPTIONS = 0`)

| Source Set | `SB` (`CH6`) PWM | Flight Environment | `POSXY` | `POSZ` | `VELXY` | `VELZ` | `YAW` |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: | :---: |
| **Set 1** | `1000` (LOW) | Outdoor GPS + Baro | `3` (GPS) | `1` (Baro) | `3` (GPS) | `3` (GPS) | `1` (Compass) |
| **Set 2** | `1500` (MID) | Hybrid GPS + Flow + LiDAR | `3` (GPS) | `2` (RangeFinder) | `5` (OpticalFlow) | `3` (GPS) | `1` (Compass) |
| **Set 3** | `2000` (HIGH) | Indoor GPS-Free Flow + LiDAR | `0` (None) | `2` (RangeFinder) | `5` (OpticalFlow) | `0` (None) | `1` (Compass) |

### 7.3 Core Tuning, Power & Logging Summary

- **Filters & PIDs:** `SCHED_LOOP_RATE = 400`, `INS_FAST_SAMPLE = 1`, `INS_GYRO_FILTER = 42`, `INS_ACCEL_FILTER = 10`, `ATC_RAT_RLL/PIT_P = 0.135`, `I = 0.135`, `D = 0.0036`, `ATC_RAT_YAW_P = 0.18`, `I = 0.018`.
- **Battery (INA226):** `BATT_MONITOR = 21`, `BATT_SHUNT = 0.001`, `BATT_MAX_AMPS = 160`, `BATT_CAPACITY = 4200`, `BATT_CRT_VOLT = 9.9` *(raise `BATT_ARM_VOLT` to `11.1` and `BATT_LOW_VOLT` to `10.5` for flight)*.
- **DataFlash microSD Logging:** `BRD_SD_SLOWDOWN = 2`, `LOG_BITMASK = 802559`, `LOG_FILE_BUFSIZE = 16`, `LOG_FILE_DSRMROT = 1` (new `.BIN` file per disarm), `INS_LOG_BAT_MASK = 1` (vibration/FFT capture); set `LOG_DISARMED = 1` before SITL calibration flights.

---

## 8. RadioMaster Pocket ELRS Switch Mapping

Configured per [ExpressLRS Switch Configs](https://www.expresslrs.org/software/switch-config/) and [ArduPilot Auxiliary Functions](https://ardupilot.org/copter/docs/common-auxiliary-functions.html):

| RC Channel | Control | EdgeTX Output | ArduPilot Parameter | Function |
| :--- | :--- | :--- | :--- | :--- |
| **CH1–CH4** | Gimbals (`AETR`) | Normal | Default | Roll / Pitch / Throttle / Yaw |
| **CH5** | **SA** (2-pos latch) | `INV` (`2000` = Arm, `1000` = Disarm) | `RC5_OPTION = 153` | Arm / Disarm |
| **CH6** | **SB** (3-pos toggle) | `1000` / `1500` / `2000` | `RC6_OPTION = 90` | EKF3 Source Set (1: GPS / 2: Hybrid / 3: Indoor Flow+LiDAR) |
| **CH7** | **SC** (3-pos toggle) | `1000` / `1500` / `2000` | `FLTMODE_CH = 7` | `AltHold` (`1000`) / `Stabilize` (`1500`) / `Loiter` (`2000`) |
| **CH8** | **SD** (2-pos latch) | `INV` (`2000` = ON, `1000` = OFF) | `RC8_OPTION = 55` | `GUIDED` Mode *(set to `17` temporarily for in-flight AutoTune)* |
| **CH9** | **SE** (latching logic) | `1000` = ON / `2000` = Muted | `RC9_OPTION = 47` | SE Telemetry Toggle (mutes ELRS TX only, keeps RC active) |
| **CH10** | **S1** (Rotary dial) | `1000`–`2000` | `RC10_OPTION = 0` | Spare / Unassigned |

---

## 9. MAVLink Interface (Python Outer Loop & SITL Validation)

The external Python controller (`sim/`) connects via `pymavlink`, `MAVSDK`, or `ROS 2 / MAVROS` in `GUIDED` / `GUIDED_NOGPS` mode (activated via `SD` / `CH8`):
- **State Feedback:** `LOCAL_POSITION_NED`, `ATTITUDE`, `ATTITUDE_QUATERNION`, `GLOBAL_POSITION_INT`, `DISTANCE_SENSOR`, `OPTICAL_FLOW`
- **Control Commands:** `SET_POSITION_TARGET_LOCAL_NED` or `SET_ATTITUDE_TARGET`
- **Indoor SITL Parity:** Switching `SB` to `2000` selects `EKF Source Set 3` (`EK3_SRC3_POSZ = 2` RangeFinder + `EK3_SRC3_VELXY = 5` Optical Flow), matching the indoor simulation configuration over a flat floor.
---
## 10. Hardware Documentation & `SAKR2.2` 4-Layer PDB Upgrade

### 10.1 `SAKR2.1` Failure Diagnosis & `SAKR2.2` Redesign
- **Root Cause (`SAKR2.1`):** During an indoor lift test (`25–30 A` draw), the thin `~1 mm` (`1 oz`) copper trace between `XT60+` (`battery-1`) and the `IRF1404` / `LM5050` ideal-diode stage overheated and opened, while `R001` shunt, `INA226`, and the `3V/5V/9V` regulators remained intact.
- **`SAKR2.2` 4-Layer Architecture (`1 oz` outer / `0.5 oz` inner):**
  - Full copper pours (`Top` + `Inner2` for high-current power, `Inner1` + `Bottom` for `GND`) stitched with `65+` vias (`1.0/0.5 mm`).
  - Exposed `Top Solder Mask` (`Fill Region`) openings over main power buses for solder/copper-wire reinforcement.
  - Upgraded ideal-diode stage: `2× LM74700QDBVRQ1` (`SOT-23-6`) + `2× IPT015N10N5` (`100 V`, `1.5 mΩ`, `~2.4 W @ 40 A` vs `~6.4 W` previously, reverse polarity protection down to `-65 V`).
  - Transient & rail protection: unidirectional `5.0SMDJ26A` (`5000 W`) TVS diode (`6S` safe) + `2920L500/33GR` (`33 V / 5 A` PTC resettable fuse) isolating the `3V/5V/9V` regulator branch.
  - Pre-fab verification in EasyEDA Pro & JLCPCB: fixed `LM74700QDBVRQ1` pinout (`VCAP` via `100 nF 50 V` to `25V-IN`, `EN` & `ANODE` to `25V-IN`, `CATHODE` to `OUT`), closed `U4 Pin 3`–`U1` (`INA226`) airwire, and exported `InnerLayer1.G1` / `InnerLayer2.G2` in Gerbers.

### 10.2 Custom PCB Schematics & Layouts (`V1.0`)

- **SAKR3 Flight Controller (`V1.0`) — Schematic & PCB:**
  ![SAKR3 FC Schematic](hardware/SAKR3/sakr3-fc-schematic.png)
  ![SAKR3 FC PCB](hardware/SAKR3/sakr3-fc-pcb.png)

- **SAKR Power Regulator (`V1.0`) — Schematic & PCB:**
  ![SAKR Power Regulator Schematic](hardware/SAKR%20Power%20regulator/SAKR%20Power%20regulator.png)
  ![SAKR Power Regulator PCB](hardware/SAKR%20Power%20regulator/SAKR%20Power%20regulator-pcb.png)

### 10.3 Component Datasheets & Reference Hardware (`hardware/`)
- **IMU & Barometer (`GY-91`):** [GY-91 Pinout](hardware/GY91/GY91.png) | [MPU-9250 Datasheet](hardware/GY91/MPU-9250-Datasheet.pdf) | [AK8963 Datasheet](hardware/GY91/ak8963c-datasheet.pdf) | [BMP280 Datasheet](hardware/GY91/BST-BMP280-DS001-18.pdf)
- **MCU Core Board:** [WeAct STM32F405RGT6 CoreBoard V11](hardware/stm32-f405-WeAct/)
- **Propulsion & Power:** [Hobbywing Skywalker 40A V2](hardware/ESC%2040A%20V2/ESC%2040A%20V2%20.png) | [YUANH 3S 4200mAh 35C Battery](hardware/battery/battery%20.png) | [DJI F450 Manual](hardware/dji-F450/F450_User_Manual_v2.2_en%20(1).pdf)