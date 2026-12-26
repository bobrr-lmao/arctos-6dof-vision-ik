# Arctos 6-DOF Robotic Arm: Computer Vision + Inverse Kinematics

A real-time computer vision and inverse kinematics (IK) pipeline for 6-DOF robotic arms, preconfigured for the open-source **ARCTOS** 6-DOF stepper arm (Arduino Mega + Arctos GRBL) and adaptable to URDF/DH arms and MicroPython servo arms.

A standard webcam detects a target and estimates its 3D pose. A Levenberg-Marquardt IK solver converts that target pose into **6 joint angles**, driving a real-time 3D OpenCV simulation and—optionally—streaming live commands to physical hardware.

```text
webcam ─► detection (ArUco / HSV color / YOLO) ─► 3D target pose in camera frame
       ─► camera-to-robot transform ─► One Euro filter ─► desired gripper pose
       ─► Levenberg-Marquardt IK ─► joint angles ─► 3D simulator / Arctos (GRBL) / servos
```

The entire codebase is pure Python with only `numpy` and `opencv-python` required (plus `pyserial` for real hardware and `ultralytics` for optional YOLO detection).

> **Note:** On-screen HUD labels, CLI help messages, and inline code comments are currently written in Romanian.

![Demo: left camera view with detected ArUco marker, right 3D Arctos arm and joint angles](docs/demo.png)

---

## 1. Installation

Requires Python 3.8 or newer.

```bash
pip install -r requirements.txt
pip install pyserial            # only needed for --grbl or --serial hardware control
```

---

## 2. Quick Start

### Simulation without a webcam

Runs a synthetic camera with a moving ArUco marker:

```bash
python main.py --demo
```

### With a webcam

Ready-to-print markers and a calibration chessboard are already included in `markere/` (or regenerate them anytime):

```bash
python generate_markers.py      # generates markere/markere.pdf and PNGs
```

Print `markere/markere.pdf` at **100% scale ("Actual size"**, not "Fit to page") and verify the 100 mm ruler printed on page 1. Then run:

```bash
python main.py
```

Hold the target marker (page 1, ID `1`) 25–60 cm in front of the webcam. The simulated arm positions its gripper in front of the marker and mirrors its 3D orientation. Because ARCTOS uses high-reduction gearboxes, move the marker smoothly.

> **No printer?** Display `markere/marker_id1.png` on a phone screen, measure the width of the black square with a ruler, and pass it in meters—for example, for 4.2 cm:
> ```bash
> python main.py --marker-size 0.042
> ```

### On-Screen Interface

- **Left panel:** Camera feed with detected marker, 3D axes (`red = X`, `green = Y`, `blue = Z`), and target coordinates in the robot base frame.
- **Right panel:** 3D arm visualization, target pose, camera frustum, hardware status, and live joint angle bars (gray center line = zero position, red = near joint limit).

### Controls

| Key / Input | Action |
|---|---|
| `q` / `Esc` | Quit |
| `e` | **Hardware:** enable / stop motors (starts disabled for safety) |
| `g` | **Hardware:** open / close gripper |
| `u` | **Hardware:** unlock GRBL after an alarm (`$X`) |
| `o` | Cycle IK mode: 6D pose → gripper pointing down → position only |
| `Space` | Pause / resume |
| `h` | Return arm to home position (press `Space` to resume) |
| `m` | Switch detector: ArUco → HSV color ball (→ YOLO if `ultralytics` is installed) |
| `p` | Save screenshot (`captura_YYYYMMDD_HHMMSS.png`) |
| Mouse in 3D panel | Drag to orbit, scroll wheel to zoom |
| `a` `d` `w` `s` `+` `-` `r` | Orbit, tilt, and zoom 3D view; `r` resets view |

---

## 3. ARCTOS Hardware Setup

### 3.1 Preset Configuration (`arctos` in `config.py`)

- **Geometry:** Matches the official URDF ([Arctos-Robotics/ROS](https://github.com/Arctos-Robotics/ROS), `arctos_urdf_description/urdf/arctos.urdf`), verified against official joint origins and axes.
- **Zero ("home") pose:** Matches the official MoveIt configuration (L-shaped posture: vertical shoulder, horizontal forearm forward, gripper straight ahead).
- **Tool tip:** Centered between the gripper fingers, ~7 cm ahead of the last joint (measured from the official 3D models).
- **Joint limits are estimates:** The official URDF does not define mechanical limits. Verify them on your physical arm and adjust `config.ROBOTS["arctos"]["joints"]` before running hardware.
- **Joint speeds:** Limited to `15°/s` per joint by default, matching the official GRBL feedrate of `1000 units/min` (~16°/s).

Joint-to-GRBL axis mapping matches the official Arctos GUI ([arctosgui](https://github.com/Arctos-Robotics/arctosgui), `rosjog.py`):

| Joint | G-code Axis | Gear Reduction (Arctos docs) |
|---|---|---|
| J1 base | `X` | 1:13.5 (belt) |
| J2 shoulder | `Y` | 1:150 (cycloidal) |
| J3 elbow | `Z` | 1:150 (cycloidal) |
| J4 forearm roll | `A` | 1:48 (planetary) |
| J5 wrist pitch, J6 gripper roll | `B = (J6 - J5) / 2`, `C = (J5 + J6) / 2` | 1:67.82 (planetary, differential wrist) |

Motors `B` and `C` drive J5 and J6 differentially. Mixing and direction signs can be adjusted via `config.GRBL["mix"]` and `config.GRBL["sign"]`.

### 3.2 Connecting Real Hardware (Open-Loop: Arduino Mega + GRBL)

1. **Firmware:** Flash [Arctos GRBL](https://github.com/Arctos-Robotics/Arctos-grbl-v0.1) (6-axis GRBL 1.1 `X Y Z A B C`, 115200 baud) onto the Arduino Mega.
2. **GRBL settings:** Use the official Arctos steps/degree and dynamics settings:
   `$100=60  $101=576  $102=576  $103=200  $104=122  $105=122`, `$110..$112=1000`, `$120..$122=150`.
   Setting `$10=3` is also recommended so GRBL reports planner buffer occupancy (`Bf`), keeping motion latency low.
3. **Power on in the home pose:** GRBL assumes power-on position is zero. If you manually moved the arm to home after powering on, pass `--grbl-zero` to zero the current position on connect.
4. **Connect:**
   ```bash
   python main.py --grbl COM3            # Windows
   python main.py --grbl /dev/ttyUSB0    # Linux (or /dev/ttyACM0)
   ```
   Add `--demo` to test hardware motion using the synthetic target without a webcam.
5. **Verify before enabling:** Check the reported GRBL state (`Idle`/`Jog`/`Alarm`) and coordinates in the window. Motors start **disabled**. Press `e` to sync with the arm's current position and smoothly track the target; press `e` again for an immediate GRBL jog cancel.
6. **First motion check:** Move the marker slightly and verify each joint direction. If a joint moves opposite to the simulation, set its entry to `-1` in `config.GRBL["sign"]` (or invert its `$3` bit in GRBL). If the differential wrist pitches instead of rolling, swap the `B` and `C` rows in `config.GRBL["mix"]`.

**Command streaming details:**
- Sends absolute jog commands (`$J=G90 X.. Y.. Z.. A.. B.. C.. F..`) at 10 Hz.
- Computes vector feedrate so each segment spans approximately one control interval.
- Caps in-flight unacknowledged commands at 2 (and planner queue blocks when `Bf` is reported) to prevent lag buildup.
- Uses jog commands instead of `G1` so motion can be cancelled immediately.
- Gripper control uses Arctos firmware `M97` (`M97 B40 T0.2` closed, `M97 B120 T0.2` open).

> **Safety:**
> - Open-loop steppers have no position feedback. If the arm collides or skips steps, GRBL's position estimate is lost—stop (`e`), return the arm to home manually, and restart.
> - Keep a hand near the emergency stop or power switch during initial tests.
> - Start with conservative speeds (`tracking.max_joint_speed_deg` in `config.py`) and a clear workspace.

> **Closed-loop note:** The CAN-based closed-loop variant (MKS SERVO42D/57D + CANable) uses a different protocol and is not yet implemented.

---

## 4. How It Works

### 4.1 Vision & 3D Pose Estimation

- **ArUco marker (`--detector aruco`, default):** Detects marker corners and computes the full 6D pose `T_cam_marker` via `cv2.solvePnP` (IPPE square method) from a single monocular camera. Only detector that provides full orientation.
- **HSV color object (`--detector color`):** Segments a sphere of known diameter (e.g., a tennis ball) in HSV space and estimates depth from apparent angular radius (`sin α = R / D`). Click the object in the camera window to sample its color. Provides position only.
- **YOLO (`--detector yolo`, optional `pip install ultralytics`):** Detects common COCO objects (`bottle`, `cup`, `cell phone`, `sports ball`, `apple`, `orange`) and estimates approximate depth (±15–25%) from bounding-box width and nominal object widths in `config.VISION["yolo_classes"]`. Provides position only.

### 4.2 Camera-to-Robot Calibration

```text
T_robot_target = T_robot_cam · T_cam_target
```

`T_robot_cam` can be set in two ways:
- **Manual:** Configure `camera_eye` and `camera_look_at` in `config.py`.
- **Automatic base marker:** Place the printed base marker (page 2 of `markere/markere.pdf`, or `markere/marker_id0_baza.png`, ID `0`) on the table at the pose specified in `config.BASE_MARKER`, then launch with:
  ```bash
  python main.py --base-marker-id 0
  ```
  The camera continuously computes `T_robot_cam = T_robot_marker · (T_cam_marker)⁻¹`, allowing the webcam to be repositioned freely.

For desktop webcam demos, `workspace_scale` (`1.4` for `arctos`) scales camera-observed distances into the robot workspace. When using a base marker or real hardware calibration, work in real meters (`workspace_scale = 1.0`).

Target position and orientation are smoothed with a **One Euro filter**, suppressing jitter when stationary while keeping low lag during motion.

### 4.3 Forward Kinematics (FK)

`kinematics.py` supports three equivalent chain descriptions:
- **URDF** (inline joint tuples or loaded directly from a `.urdf` file via XML),
- **Standard Denavit-Hartenberg** (`T_i = Rz(θ_i) · Tz(d_i) · Tx(a_i) · Rx(α_i)`),
- **Modified Denavit-Hartenberg** (Craig convention).

All compile into a unified transform chain:

```text
T_base_ee = T_base · Π_i [ A_i · Rot(axis_i, q_i) ] · T_tool
```

### 4.4 Inverse Kinematics (IK)

The IK solver minimizes position + rotation-vector error using **Levenberg-Marquardt** damped least squares with geometric Jacobians (`J_i = [z_i × (p − o_i); z_i]`):

```text
Δq = (JᵀJ + λI)⁻¹ Jᵀ e
```

Key tracking features:
- **Warm-starting** from the previous frame's solution (typically 1–3 iterations, <1 ms).
- **Adaptive damping `λ`** and **per-step trust region** for smooth behavior near singularities.
- **Active-set joint limits:** saturated joints are locked out of the step so remaining joints compensate.
- **Multi-start restarts** when the target jumps, selecting the valid solution closest to the current posture and furthest from joint limits.
- **Table collision rejection:** solutions placing links or the tool below `table_z` / `min_height` are rejected.
- **Per-joint velocity rate limiting:** `15°/s` on `arctos`, `120°/s` on demo presets.

### 4.5 IK Modes (key `o`)

| Mode | Controlled Degrees of Freedom | Typical Use |
|---|---|---|
| `pose` | Full 6D position + orientation | Aligning gripper with an ArUco marker |
| `down` | 3D position + gripper pointing straight down | Pick-and-place above a table |
| `position` | 3D tool-tip position only | Lower-DOF arms or unconstrained orientation |

Orientation-free detectors (`color`, `yolo`) automatically fall back to `down` when `pose` is selected.

---

## 5. Using Other Robotic Arms & Servos

Two additional presets are included in `config.py`:
- `desktop6` — a 6-DOF spherical-wrist desktop arm defined with standard DH parameters (`python main.py --robot desktop6 --demo`)
- `ur5` — Universal Robots UR5 with official DH parameters (`python main.py --robot ur5 --demo`)

To add your own arm in `config.py`, either point directly to a URDF file:

```python
ROBOTS["my_arm"] = {
    "urdf_file": "robot.urdf",
    "tip_link": "gripper",
    "limits_deg": [(-170, 170), (-90, 90), ...],
    ...
}
```

or copy the `arctos` (inline URDF) or `desktop6` (DH table) preset. Lengths are in **meters**, angles in **degrees**. Launch with `--demo` and press `h` to visually verify the home pose.

**Hobby servo arms (Raspberry Pi Pico / ESP32):** Flash `micropython_servo.py` onto the microcontroller as `main.py`, configure `config.SERVO`, and connect with:

```bash
python main.py --serial /dev/ttyACM0
```

It streams plain-text lines of the form `J,90.0,75.5,...` at `config.SERVO["send_rate_hz"]`.

---

## 6. Camera Calibration (Recommended)

Without calibration, focal length is estimated from an assumed 65° horizontal FOV, which can introduce ~10% depth error. Calibration takes about a minute:

```bash
python calibrate_camera.py
```

Mount the chessboard (page 3 of `markere/markere.pdf` or `markere/tabla_sah.png`, 9×6 inner corners, 25 mm squares) on a flat rigid backing. Move and tilt it across the frame until 20 sharp views are captured. The script saves `camera_calib.json`, which `main.py` loads automatically. An RMS reprojection error below `0.5 px` is good.

---

## 7. Useful CLI Options

```bash
python main.py --detector color                # HSV colored ball (click object to pick color)
python main.py --detector yolo                 # COCO objects (requires ultralytics)
python main.py --mode down                     # keep gripper pointing vertically down
python main.py --camera 1                      # select alternate webcam
python main.py --print-angles                  # print joint angles to console
python main.py --log-csv angles.csv            # log target pose and joint angles per frame
python main.py --demo --save-video demo.mp4    # record visualization to MP4
python main.py --help                          # list all options
```

---

## 8. Running Tests

```bash
python tests/run_all.py          # no extra dependencies required
# or:
python -m pytest tests
```

The 43 automated tests cover:
- **Kinematics (`tests/test_kinematics.py`):** analytic vs. numerical Jacobians, standard/modified DH & URDF equivalence, URDF XML loader, `arctos` preset verification, and randomized 6D/axis/position IK solves.
- **Vision (`tests/test_vision.py`):** ArUco and HSV sphere detection on synthetic renders, camera intrinsics calibration on known synthetic checkerboards, and One Euro filtering.
- **End-to-end pipeline (`tests/test_pipeline.py`):** synthetic camera → vision → IK → arm tracking, base-marker auto-extrinsics, and `micropython_servo.py` serial protocol.
- **GRBL driver (`tests/test_grbl.py` & `tests/fake_grbl.py`):** simulated 6-axis GRBL controller testing jog streaming, flow control, alarms, unlock (`$X`), differential wrist mixing, gripper `M97`, and immediate cancel.

---

## 9. Troubleshooting

| Issue | Solution |
|---|---|
| GRBL does not respond | Verify the serial port (`COM3`, `/dev/ttyUSB0`), close other apps holding it (Arctos GUI, UGS), and confirm 115200 baud firmware. |
| GRBL in `ALARM` state | Press `u` (`$X`) **only if the arm is at a known pose**; otherwise home or power-cycle in home pose. |
| A joint moves in the wrong direction | Set its entry to `-1` in `config.GRBL["sign"]` or flip its direction bit in GRBL `$3`. |
| Physical angles don't match simulation | Check steps/degree (`$100`–`$105`): `steps/deg = 200 × microstepping × gear_ratio / 360`. |
| Real arm lags behind target | Lower `tracking.max_joint_speed_deg` or increase GRBL max rates (`$110`–`$115`); enable `$10=3`. |
| Cannot open webcam | Close apps using the camera (Zoom, Teams), try `--camera 1`, or grant camera permission to the terminal on macOS. |
| Marker not detected | Keep the white border around the black square intact, avoid glare, move closer, and ensure good lighting. |
| Incorrect depth / distances | Measure the **black square** width accurately and pass `--marker-size`; run `calibrate_camera.py`. |
| Arm jitter | Lower `filter_min_cutoff` in `config.TRACKING`. |
| `cv2.imshow` error | Uninstall `opencv-python-headless` and install `opencv-python`. |
| `cv2` missing `aruco` | Install `opencv-python>=4.7` and avoid installing both `opencv-python` and `opencv-contrib-python` simultaneously. |

---

## 10. Project Structure

| Path | Description |
|---|---|
| `main.py` | Main application: capture → detection → IK → 3D simulator / hardware drivers |
| `config.py` | Robot presets (`arctos`, `desktop6`, `ur5`), camera, IK, filtering, GRBL, and servo settings |
| `kinematics.py` | FK (URDF, standard & modified DH), URDF XML loader, Jacobian, Levenberg-Marquardt IK |
| `vision.py` | Camera intrinsics, ArUco / HSV color / YOLO detectors, One Euro pose filter, synthetic camera |
| `visualizer.py` | OpenCV 3D arm and scene renderer |
| `transforms.py` | 3D rotations, rotation vectors, SLERP, and 4×4 homogeneous transforms |
| `robot_driver.py` | Hardware drivers: 6-axis GRBL (Arctos), serial servo driver, console logger |
| `micropython_servo.py` | MicroPython receiver for Raspberry Pi Pico / ESP32 servo arms |
| `calibrate_camera.py` | Interactive chessboard camera calibration utility |
| `generate_markers.py` | Vector PDF and PNG generator for ArUco markers and calibration chessboard |
| `markere/` | Pre-generated printable PDF (`markere.pdf`) and PNG markers/chessboard |
| `docs/demo.png` | Demo screenshot shown above |
| `tests/` | Automated test suite (`run_all.py`, unit/integration tests, and `fake_grbl.py`) |

---

## 11. License

MIT License — see [LICENSE](LICENSE).
