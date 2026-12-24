# SAKR / MyCustomF405 — Dual-Platform Custom STM32F405 UAV Fleet (ArduPilot)

Custom **STM32F405RGT6** quadrotor platform family running a **single unified ArduPilot firmware (`ArduCopter V4.8.0-dev`, commit `cb227b0d`, `ChibiOS: b8f4f3c0`)** on the custom `MyCustomF405` target, supporting two distinct airframes for Python/MAVLink outer-loop control (`GUIDED` / `GUIDED_NOGPS`), SITL validation, and high-power 6S flight:

- **Drone 1 — 10-Inch Research Platform (`SAKR3` FC + `SAKR2.2` 4-Layer PDB):** DJI F450 / 1045 props, 3S 4200 mAh LiPo, `1.30 kg` AUW, `4× Skywalker 40A V2` PWM ESCs, `INA226` I2C power monitoring, indoor/outdoor EKF3 fusion (`MTF-01P` + `NEO-7M`).
- **Drone 2 — 7-Inch High-Power Platform (`SAKR3-1` Integrated FC + `60A AM32 4-in-1 ESC`):** Mark4 7-inch carbon frame, `4× 2810-1300KV` motors (`7040` props), `6S 3300 mAh 95C` LiPo, onboard `LMR14030` 5V/9V + `ME6211` 3.3V regulators, `DShot300` + AM32 Passthrough, analog `ADC` voltage/current sensing (`PC2`/`PC1`).

- **Active 10-Inch Parameter Snapshot:** `sakr-7.param` (1,139 parameters)
- **Firmware Build (`MyCustomF405`):** Unified binary supporting both `PWM` + `INA226` (10-inch) and `DShot300` + `Analog ADC` (7-inch) via parameter profiles (`-Werror` clean)
- **Last Updated:** December 24, 2026

---

## 0. Real Hardware & Live Verification Showcase

### 0.1 Assembled Research Platform & Live Bench Setup
| Live Bench Setup (Drone + ELRS + Mission Planner) | Side View of `SAKR3` Avionics & Frame | Close-Up (`JST-GH` & `XT60` Stack) |
| :---: | :---: | :---: |
| ![Bench Setup](Media/01_SAKR3_Bench_Setup_GCS.jpg) | ![SAKR3 Side View](Media/02_SAKR3_Drone_Side_Avionics.jpg) | ![SAKR3 Stack](Media/03_SAKR3_Stack_JSTGH_XT60.jpg) |

### 0.2 Custom PCBs & Avionics Hardware (`SAKR3`, `SAKR3-1`, `SAKR2.2`)
| Custom PCBs, `STM32F405` & `AM32 ESC` Overview | Full Hardware Kit with Sensor Modules |
| :---: | :---: |
| ![PCBs Overview](Media/14_PCBs_CoreBoard_AM32_ESC_Overview.jpg) | ![Hardware Kit](Media/16_PCBs_Full_Hardware_Kit_With_Sensors.jpg) |

### 0.3 Mission Planner Live Telemetry & Configuration
| Live HUD, `EKF3` Optical Flow & Boot Log (`MyCustomF405`) | Frame Setup (`QUAD/X`) | Full Parameter List (`sakr-7.param`) |
| :---: | :---: | :---: |
| ![Mission Planner Boot Log](Media/12_MissionPlanner_BootLog_EKF3_OpticalFlow.png) | ![Frame Type](Media/11_MissionPlanner_Frame_Type_QuadX.png) | ![Parameters](Media/10_MissionPlanner_Full_Parameters.png) |

---

## 1. Fleet Comparison — 10-Inch (`SAKR3`) vs. 7-Inch (`SAKR3-1`)

| Subsystem | Drone 1: 10-Inch Research Quad (`SAKR3`) | Drone 2: 7-Inch High-Power Quad (`SAKR3-1`) |
| :--- | :--- | :--- |
| **Airframe** | DJI F450 / 3D-printed folding (`QUAD/X`) | **Mark4 7-Inch Carbon Fiber** (`QUAD/X`) |
| **Avionics Architecture** | Two-board stack: `SAKR3` FC + `SAKR2.2` 4-Layer PDB | **All-in-One `SAKR3-1` FC** (integrated `5V/9V/3.3V` bucks) + `4-in-1 ESC` |
| **Power Regulators** | External on `SAKR2.2` (`3V/5V/9V` + dual-battery `LM74700` ORing) | Onboard `2× LMR14030SDDAR` (`5V` / `9V`, 3.5A, 40V) + `ME6211C33M5G-N` (`3.3V`) + `SMBJ36A` TVS |
| **Motors & Props** | 4× **DJI 2212 920KV** + **1045 / 9450** props | 4× **2810-1300KV** (SunnySky OEM, `2.5 kg` max thrust/motor, `19×19 mm`, MR30) + **7040** props |
| **ESCs & Protocol** | 4× **Hobbywing Skywalker 40A V2** (`MOT_PWM_TYPE = 0`, Standard PWM) | **Yingyuan Tech 千重山 V2.3 60A/75A 4-in-1** (`AT32F421` + **AM32 v2.17**, `MOT_PWM_TYPE = 5`, **`DShot300`**) |
| **ESC Connection** | Individual 3-pin PWM headers + 4× XT60 | Direct 1-to-1 **`ZX-SH1.0-8PWT`** (`SH1.0-8P`: `BAT, NC, GND, CURR, M1–M4`) |
| **Battery** | **YUANH 3S 4200 mAh 35C** (`11.1V`, `290.5 g`) | **YDUAV 6S 3300 mAh 95C** (`22.2V`, `510 g`, `138×44×40 mm`, XT60) |
| **Power Monitoring** | **INA226** I2C + `1 mΩ` shunt (`BATT_MONITOR = 21`, `BATT_SHUNT = 0.001`) | **Analog ADC** (`BATT_MONITOR = 4`, `PC2` `VOLT_MULT = 11.0`, `PC1` `AMP_PERVLT = 100.0`) |
| **Digital Video & Antenna** | RunCam WiFiLink 2 (OpenIPC, `USART1` MSP DisplayPort) | RunCam WiFiLink 2 + **FOXER Link OpenIPC HD Antenna** (`USART1` MSP DisplayPort) |
| **PCB Protection** | Acrylic Conformal Coating (`LUXIANZI 三防漆`) | Acrylic Conformal Coating (`LUXIANZI 三防漆`) |

---

## 2. System Architecture Trees

### 2.1 Drone 1 — 10-Inch Platform (`SAKR3` + `SAKR2.2`)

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
       ▼  400 Hz Standard PWM (MOT_PWM_TYPE=0, TIM3)
[Bottom PCB: SAKR2.2 4-Layer Power Regulator & Distribution Board]
 ├── Input   ◄── YUANH 3S 4200mAh 35C LiPo (XT60, 2× LM74700 + 2× IPT015N10N5 ORing, 5.0SMDJ26A, INA226 + 1 mΩ Shunt)
 └── Output  ──► 4× Hobbywing Skywalker 40A V2 ESCs ──► 4× DJI 2212 920KV + 1045 / 9450 Props
```

### 2.2 Drone 2 — 7-Inch High-Power Platform (`SAKR3-1` + `60A AM32 4-in-1 ESC`)

```text
[Laptop / Ground Station (Mission Planner + Python MAVLink Outer Loop)]
       │
       ▼  MAVLink2 (ELRS 2.4G @ 460800 bps or USB OTG1)
[Top PCB: SAKR3-1 Integrated Flight Controller (WeAct STM32F405RGT6 @ 168 MHz, Low-Profile 2.54mm Headers)]
 ├── Power   ──► Onboard 2× LMR14030SDDAR (5V / 9V, 3.5A) + ME6211 (3.3V) + SMBJ36A TVS
 ├── ADC     ──► PC2 (VBAT ÷ 11.0 via 100kΩ/10kΩ) + PC1 (CURR 10 mV/A via 1kΩ/100nF)
 ├── Sensors ──► GY-91 / GY-MPU9250 (SPI1) + GPS (USART3 + I2C1 w/ 4.7kΩ pull-ups) + MTF-01P + SBC (UART4)
 ├── Video   ──► RunCam WiFiLink 2 + FOXER Link OpenIPC Antenna (USART1 + 9V)
 ├── Servos  ──► SERVO-1 (PB6/PB7) + SERVO-2 (PB14/PB15)
 └── ESC Bus ──► Direct SH1.0-8P (ZX-SH1.0-8PWT): VBAT, GND, CURR, M1–M4 (DShot300 via TIM3 DMA1)
       │
       ▼  DShot300 + AM32 Passthrough (MOT_PWM_TYPE=5, SERVO_BLH_AUTO=1)
[Bottom PCB: Yingyuan Tech 千重山 V2.3 60A/75A 4-in-1 AM32 ESC (30.5×30.5 mm, 14g)]
 ├── Input   ◄── YDUAV 6S 3300mAh 95C LiPo (22.2V, 510g, XT60 + 1000µF solid cap)
 └── Output  ──► 4× 2810-1300KV Motors (MR30) + 7040 Props on Mark4 7-Inch Carbon Frame
```

---

## 3. Repository Structure

```text
SAKR3-MyCustomF405-UAV/
├── readme.md                      # Dual-platform overview & full engineering documentation
├── hwdef.dat                      # Active unified ArduPilot ChibiOS board definition
├── sakr-7.param                   # Verified 10-inch flight controller parameter export (1,139 params)
├── sim/                           # ArduCopter SITL simulation & Python outer-loop controller
├── Media/                         # Real drone photos, PCB flat-lays & Mission Planner captures
├── hwdef/                         # ArduPilot target definitions
└── hardware/                      # EasyEDA schematics, 2D/3D renders & component datasheets
    ├── SAKR3/                     # 10-inch FC 2D/3D PCB & schematic
    ├── SAKR3.1/                   # 7-inch integrated FC 2D/3D PCB & 3 schematic views
    ├── SAKR Power regulator/      # SAKR2.2 4-layer PDB 2D/3D PCB & schematic
    ├── stm32-f405-WeAct/          # WeAct STM32F405RGT6 core board schematics & pinouts
    ├── GY91/                      # MPU-9250 + AK8963 + BMP280 datasheets & pinout diagram
    ├── ESC 40A V2/                # Hobbywing Skywalker 40A V2 specs & manual (10-inch)
    ├── ESC 60-75A ARM32 4-1/      # Yingyuan Tech 千重山 V2.3 60A AM32 manual & pinout (7-inch)
    └── ...                        # Batteries, motors & airframe manuals
```

---

## 4. Airframe, Sensors & Propulsion Specs (Simulation & Real Aircraft)

### 4.1 Drone 1 — 10-Inch Platform (`SAKR3` + `SAKR2.2`)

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

### 4.2 Drone 2 — 7-Inch High-Power Platform (`SAKR3-1` + `60A AM32`)

| Subsystem | Specification | Status / Notes |
| :--- | :--- | :--- |
| **Airframe & Layout** | **Mark4 7-Inch Carbon Fiber** (`QUAD/X`) | `FRAME_CLASS = 1`, `FRAME_TYPE = 1`, `30.5×30.5 mm` stack |
| **Flight Controller** | **`SAKR3-1` V1.0** (WeAct STM32F405RGT6 on low-profile 2.54 mm sockets) | Integrated `LMR14030` 5V/9V + `ME6211` 3.3V + `SMBJ36A` TVS + ADC |
| **Motors & Propellers** | 4× **2810-1300KV** (SunnySky OEM, `3–6S`, `19×19 mm`, MR30) + **7040** props | Up to **`2.5 kg` thrust/motor** (~`10 kg` theoretical max thrust) |
| **4-in-1 ESC** | **Yingyuan Tech 千重山 V2.3 60A/75A** (`AT32F421G8U7`, `FD6288Q`, `24× 5C430L`) | **AM32 v2.17** (`48 kHz`), `DShot300`, `14 g`, `10 mV/A` current sensor |
| **Battery** | **YDUAV 6S 3300 mAh 95C** LiPo (`22.2V`, `510 g`) | `138 × 44 × 40 mm`, XT60 (`6S`: 25.2V full / 21.0V low / 19.8V crit) |
| **Digital Video Link** | **RunCam WiFiLink 2** + **FOXER Link OpenIPC HD Antenna** | `USART1` (`SERIAL1`), powered from onboard `9V` `LMR14030` rail |

---

## 5. Serial Port Mapping & Motor Layout

### 5.1 Serial Ports (`SERIAL_ORDER OTG1 USART1 USART2 USART3 UART4 USART6`)

| Logical Port | Physical UART | Pins (TX / RX) | Drone 1 (`SAKR3`) Role | Drone 2 (`SAKR3-1`) Role | Protocol / Baud |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **`SERIAL0`** | `OTG1` (USB) | `PA12` / `PA11` | Mission Planner / Bench GCS | Mission Planner / AM32 Passthrough | `2` (MAVLink2) / USB |
| **`SERIAL1`** | `USART1` | `PA9` / `PA10` | RunCam WiFiLink 2 (OSD) | RunCam WiFiLink 2 + FOXER Antenna | `42` (MSP DisplayPort) / `115200` |
| **`SERIAL2`** | `USART2` | `PA2` / `PA3` | Spare (`-1`) | `ELRS-Telemetry` header (or Spare) | `2` (MAVLink2 @ `460800`) if used |
| **`SERIAL3`** | `USART3` | `PB10` / `PB11` | u-blox NEO-7M GPS | GPS (`USART3` + `I2C1`) | `5` (GPS) / `115200–230400` |
| **`SERIAL4`** | `UART4` | `PA0` / `PA1` | MicoAir MTF-01P (Flow + LiDAR) | SBC Companion / MTF-01P | `1` (MAVLink1) / `115200` |
| **`SERIAL5`** | `USART6` | `PC6` / `PC7` | RATE ELRS 2.4G (RC + Telem) | `MTF-01P` header (`TX5/RX5`) or ELRS | `2` (MAVLink2 @ `460800`) or `1` |

### 5.2 Motor Order & Spin Direction (`QUAD/X`, `FRAME_CLASS = 1`, `FRAME_TYPE = 1`)

Verified via Mission Planner `Motor Test` (`A → B → C → D`) per [ArduPilot Connect ESCs and Motors](https://ardupilot.org/copter/docs/connect-escs-and-motors.html), and mapped 1-to-1 to the `SH1.0-8P` 4-in-1 ESC connector on `SAKR3-1`:

| Motor | PWM Output & Pin | `SH1.0-8P` Pin (`SAKR3-1`) | Position (Top View, Nose Forward) | Rotation | Motor Test |
| :--- | :--- | :---: | :--- | :---: | :---: |
| **Motor 1** | `PWM 1` (`PB0`, `TIM3_CH3`) | Pin 5 (`M1`) | Front Right | **CCW** | **A** |
| **Motor 2** | `PWM 2` (`PB1`, `TIM3_CH4`) | Pin 6 (`M2`) | Rear Left | **CCW** | **C** |
| **Motor 3** | `PWM 3` (`PA6`, `TIM3_CH1`) | Pin 7 (`M3`) | Front Left | **CW** | **D** |
| **Motor 4** | `PWM 4` (`PA7`, `TIM3_CH2`) | Pin 8 (`M4`) | Rear Right | **CW** | **B** |

---

## 6. Unified Dual-Platform Firmware (`hwdef.dat` & C++ Modifications)

### 6.1 Key Updates in `hwdef.dat` (Supports Both 10-Inch & 7-Inch)

1. **Dual-Mode Motor Outputs (`PWM` + `DShot300` without DMA2 Contention):**
   Removed `NODMA` from `PWM(1)–PWM(4)` (`TIM3`, which uses **DMA1 Stream 2**, completely isolated from **DMA2** used by `SPI1`, `USART6`, `SDIO`, and `ADC1`), while retaining `NODMA` on `PWM(5)–PWM(9)` (servos and buzzer). This enables **hardware `DShot300` + AM32 Passthrough** on Drone 2 while remaining 100% compatible with Standard PWM (`MOT_PWM_TYPE = 0`) on Drone 1:
   ```text
   PB0  TIM3_CH3  TIM3  PWM(1)  GPIO(50)
   PB1  TIM3_CH4  TIM3  PWM(2)  GPIO(51)
   PA6  TIM3_CH1  TIM3  PWM(3)  GPIO(52)
   PA7  TIM3_CH2  TIM3  PWM(4)  GPIO(53)

   PB6  TIM4_CH1  TIM4  PWM(5)  GPIO(54) NODMA  # Servo 1
   PB7  TIM4_CH2  TIM4  PWM(6)  GPIO(55) NODMA  # Servo 2
   PB14 TIM12_CH1 TIM12 PWM(7)  GPIO(56) NODMA  # Servo 3
   PB15 TIM12_CH2 TIM12 PWM(8)  GPIO(57) NODMA  # Servo 4
   ```
   ```text
   DMA_PRIORITY SPI1* USART6* SDIO* USART1* UART4* USART3*
   DMA_NOSHARE SPI1_TX SPI1_RX USART6_TX USART6_RX SDIO ADC1
   ```
2. **Dual Battery Monitoring (`INA226` I2C + `SAKR3-1` Analog ADC):**
   Both `AP_BATTERY_INA2XX_ENABLED 1` (for Drone 1 `SAKR2.2`) and calibrated analog ADC defaults (for Drone 2 `SAKR3-1` `PC2`/`PC1`) are compiled into the same firmware image:
   ```text
   PC1  BATT_CURRENT_SENS ADC1 SCALE(1)
   PC2  BATT_VOLTAGE_SENS ADC1 SCALE(1)
   define HAL_BATT_VOLT_PIN 12
   define HAL_BATT_CURR_PIN 11
   define HAL_BATT_VOLT_SCALE 11.0
   define HAL_BATT_CURR_SCALE 100.0
   ```
3. **Onboard Status LED Fix (`PB2`, GPIO 58):**
   ```text
   define AP_NOTIFY_GPIO_LED_1_ENABLED 1
   PB2 LED OUTPUT LOW GPIO(58)
   define AP_NOTIFY_GPIO_LED_1_PIN 58
   define HAL_GPIO_LED_ON 1
   ```
4. **Explicit Sensor & Target Macros:** Enabled `AP_OPTICALFLOW_MAV_ENABLED 1`, `AP_RANGEFINDER_MAVLINK_ENABLED 1`, `AP_FRSKY_TELEM_ENABLED 1`, and `define SAKR_ELRS_SERIAL_IDX 5`.

### 6.2 Custom C++ Patch: `SE` Telemetry Toggle (`AUX_FUNC::USER_FUNC1 = 47`)

Target-isolated C++ patch (`#ifdef SAKR_ELRS_SERIAL_IDX`) that mutes outgoing MAVLink TX telemetry on the ELRS UART when `SE` (`CH9`) is `HIGH` (`2000`), while keeping incoming `RC_CHANNELS_OVERRIDE` manual flight control 100% active.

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

## 7. Flight Controller Parameter Profiles (10-Inch vs. 7-Inch)

### 7.1 Platform-Specific Parameter Overrides

| Parameter | Drone 1: 10-Inch (`SAKR3` + `SAKR2.2`, 3S) | Drone 2: 7-Inch (`SAKR3-1` + `AM32 60A`, 6S) | Purpose |
| :--- | :---: | :---: | :--- |
| `MOT_PWM_TYPE` | `0` (Normal PWM) | **`5` (`DShot300`)** | ESC output protocol |
| `SERVO_BLH_AUTO` | `0` | **`1`** | Enables AM32 Passthrough over USB |
| `SERVO_BLH_MASK` | `0` | **`15`** (Bits 0–3: M1–M4) | Applies DShot/Passthrough to M1–M4 |
| `BATT_MONITOR` | `21` (`INA226` I2C) | **`4` (Analog V + I)** | Power sensor backend |
| `BATT_VOLT_PIN` / `CURR_PIN` | N/A (I2C) | **`12` (`PC2`) / `11` (`PC1`)** | Onboard `SAKR3-1` ADC inputs |
| `BATT_VOLT_MULT` | N/A | **`11.0`** (`100kΩ / 10kΩ`) | Voltage divider scale |
| `BATT_AMP_PERVLT` | `BATT_SHUNT = 0.001` | **`100.0`** (`10 mV/A`) | AM32 ESC current sensor scale |
| `BATT_CAPACITY` | `4200` mAh | **`3300` mAh** | Pack capacity |
| `BATT_ARM_VOLT` | `11.1` V (3S) | **`22.2` V** (6S) | Minimum arming voltage |
| `BATT_LOW_VOLT` | `10.5` V (3S) | **`21.0` V** (6S, 3.5V/cell) | Low-battery failsafe |
| `BATT_CRT_VOLT` | `9.9` V (3S) | **`19.8` V** (6S, 3.3V/cell) | Critical failsafe |
| `MOT_BAT_VOLT_MAX` / `MIN` | `12.6` / `9.9` V | **`25.2` / `19.8` V** | Thrust linearization for 3S vs. 6S |

> **Pre-Flight AM32 Requirement (Drone 2):** Connect via ArduPilot Passthrough (`https://esc-configurator.com` or `https://am32.ca/configurator`) and update AM32 `Motor KV` from the default `2220` to **`1300`** (`Motor Poles = 14`) to match the `2810-1300KV` motors.

### 7.2 Shared MAVLink, EKF3 & Logging Configuration

| Channel | Port | Role | `OPTIONS` | `PARAMS` | `EXT_STAT` | `EXTRA1` | `EXTRA2` | `EXTRA3` | `POSITION` | `RAW_SENS` | `RC_CHAN` |
| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`MAV1`** | `SERIAL0` (USB) | Priority 1: Fast GCS | `0` | `50` | `2` | `4` | `4` | `2` | `2` | `2` | `2` |
| **`MAV2`** | `SERIAL4` (MTF-01P) | Priority 3: Sensor RX Only | `6` (Isolated + Locked) | `0` | `0` | `0` | `0` | `0` | `0` | `0` | `0` |
| **`MAV3`** | `SERIAL5` (ELRS) | Priority 2: Lean RF Link | `4` (Locked rates) | `10` | `2` | `4` | `2` | `1` | `2` | `0` | `1` |

- **EKF3 3-Way Sensor Fusion (`RC6_OPTION = 90`, `EK3_SRC_OPTIONS = 0`):**
  - **Set 1 (`SB = 1000`):** Outdoor GPS + Baro (`POSXY=3, POSZ=1, VELXY=3, VELZ=3, YAW=1`).
  - **Set 2 (`SB = 1500`):** Hybrid GPS + Flow + LiDAR (`POSXY=3, POSZ=2, VELXY=5, VELZ=3, YAW=1`).
  - **Set 3 (`SB = 2000`):** Indoor GPS-Free Flow + LiDAR (`POSXY=0, POSZ=2, VELXY=5, VELZ=0, YAW=0` indoors to avoid rebar compass variance).
- **Filters, PIDs & Logging:** `SCHED_LOOP_RATE = 400`, `INS_FAST_SAMPLE = 1`, `INS_GYRO_FILTER = 42`, `INS_ACCEL_FILTER = 10`, `BRD_SD_SLOWDOWN = 2`, `LOG_BITMASK = 802559`, `LOG_FILE_DSRMROT = 1`, `INS_LOG_BAT_MASK = 1`.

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

## 10. Hardware Evolution & Documentation (`SAKR2.2` & `SAKR3-1`)

### 10.1 `SAKR2.1` → `SAKR2.2` 4-Layer PDB Upgrade (Drone 1 — 10-Inch)
- **Root Cause (`SAKR2.1`):** During an indoor lift test (`25–30 A` draw), the thin `~1 mm` (`1 oz`) copper trace between `XT60+` (`battery-1`) and the `IRF1404` / `LM5050` ideal-diode stage overheated and opened, while `R001` shunt, `INA226`, and the `3V/5V/9V` regulators remained intact.
- **`SAKR2.2` 4-Layer Architecture (`1 oz` outer / `0.5 oz` inner):**
  - Full copper pours (`Top` + `Inner2` for high-current power, `Inner1` + `Bottom` for `GND`) stitched with `65+` vias (`1.0/0.5 mm`) and exposed `Top Solder Mask` (`Fill Region`) strips for solder reinforcement.
  - Upgraded ideal-diode stage: `2× LM74700QDBVRQ1` (`SOT-23-6`) + `2× IPT015N10N5` (`100 V`, `1.5 mΩ`, `~2.4 W @ 40 A`, `-65 V` reverse polarity protection).
  - Protection & sensing: `5.0SMDJ26A` (`5000 W` unidirectional TVS), `2920L500/33GR` (`33 V / 5 A` PTC fuse on regulator branch), `INA226AIDGSR` + `R001` (`2512 3W ±1%`), and `4.7kΩ` I2C pull-up resistors (`R1/R3`) added to `SDA`/`SCL`.

### 10.2 `SAKR3-1` Integrated Flight Controller (Drone 2 — 7-Inch)
- **All-in-One Power & Stack Integration:** Integrates `2× LMR14030SDDAR` (`5V` via `10µH` + `68kΩ/12kΩ`, `9V` via `15µH` + `110kΩ/10kΩ`, `SS56` Schottky diodes), `ME6211C33M5G-N` (`3.3V` LDO), `SMBJ36A` TVS on `VBAT`, and low-profile `2.54 mm` female headers for the WeAct STM32F405 core board.
- **Plug-and-Play 4-in-1 ESC Interface:** Standard `ZX-SH1.0-8PWT` (`SH1.0-8P`) connector wired 1-to-1 with the Yingyuan Tech `60A AM32` 4-in-1 ESC, feeding onboard `PC2` (`100kΩ/10kΩ` voltage divider) and `PC1` (`1kΩ/100nF` current sense) ADC inputs.
- **I2C Pull-Ups & Clean Peripherals:** Dedicated `SERVO-1` (`PB6/PB7`) and `SERVO-2` (`PB14/PB15`) headers, onboard `4.7kΩ` I2C pull-ups (`R14/R15`), and acrylic conformal coating (`LUXIANZI 三防漆`).

### 10.3 Custom PCB Schematics & Layouts (`EasyEDA`)

#### `SAKR3` Flight Controller (`V1.0` — 10-Inch Platform)
| `SAKR3` 2D PCB Layout | `SAKR3` 3D PCB Render | `SAKR3` Full Schematic |
| :---: | :---: | :---: |
| ![SAKR3 2D PCB](hardware/SAKR3/SAKR3(1).png) | ![SAKR3 3D PCB](hardware/SAKR3/SAKR3(2).png) | ![SAKR3 Schematic](hardware/SAKR3/Schematic%20SAKR3.png) |

#### `SAKR3-1` Integrated Flight Controller (`V1.0` — 7-Inch Platform)
| `SAKR3-1` 2D PCB Layout (`69 × 60 mm`) | `SAKR3-1` 3D PCB Render |
| :---: | :---: |
| ![SAKR3-1 2D PCB](hardware/SAKR3.1/SAKR3-1(1).png) | ![SAKR3-1 3D PCB](hardware/SAKR3.1/SAKR3-1(2).png) |

| Full Schematic Overview | Schematic Zoom — Top (Sensors, Power & Peripherals) | Schematic Zoom — Bottom (STM32 Headers, ELRS & I2C) |
| :---: | :---: | :---: |
| ![SAKR3-1 Full Schematic](hardware/SAKR3.1/Schematic%20SAKR3-1(3).png) | ![SAKR3-1 Schematic Top](hardware/SAKR3.1/Schematic%20SAKR3-1(2).png) | ![SAKR3-1 Schematic Bottom](hardware/SAKR3.1/Schematic%20SAKR3-1.png) |

#### `SAKR2.2` 4-Layer Power Regulator & Distribution Board (10-Inch Platform)
| `SAKR2.2` 2D PCB Layout | `SAKR2.2` 3D PCB Render | `SAKR2.2` Full Schematic |
| :---: | :---: | :---: |
| ![SAKR2.2 2D PCB](hardware/SAKR%20Power%20regulator/SAKR%20Power%20regulator(1).png) | ![SAKR2.2 3D PCB](hardware/SAKR%20Power%20regulator/SAKR%20Power%20regulator(2).png) | ![SAKR2.2 Schematic](hardware/SAKR%20Power%20regulator/Schematic%20SAKR%20Power%20regulator%20.png) |

### 10.4 Component Datasheets & Reference Hardware (`hardware/`)
- **IMU & Barometer (`GY-91`):** [GY-91 Pinout](hardware/GY91/GY91.png) | [MPU-9250 Datasheet](hardware/GY91/MPU-9250-Datasheet.pdf) | [AK8963 Datasheet](hardware/GY91/ak8963c-datasheet.pdf) | [BMP280 Datasheet](hardware/GY91/BST-BMP280-DS001-18.pdf)
- **MCU Core Board:** [WeAct STM32F405RGT6 CoreBoard V11](hardware/stm32-f405-WeAct/)
- **Propulsion & Power:** [Hobbywing Skywalker 40A V2](hardware/ESC%2040A%20V2/ESC%2040A%20V2%20.png) | [Yingyuan Tech 60A AM32 Manual](hardware/ESC%2060-75A%20ARM32%204-1/) | [YUANH 3S 4200mAh 35C Battery](hardware/battery-3S-4200-35C/battery%20.png) | [DJI F450 Manual](hardware/dji-F450/F450_User_Manual_v2.2_en%20(1).pdf)