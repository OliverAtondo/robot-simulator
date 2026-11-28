# Real arm: white balls → plates, with the iPhone as the camera

```
iPhone (Continuity Camera) ─► ArUco markers: camera pose ─► detector (classic / YOLO)
        ─► ball XY on the table ─► reach correction ─► IK (tool down) ─► servos (Arduino)
```

Everything runs on the Mac. The same code runs in simulation (`models/ball_plates.xml`,
with a virtual camera), so try every step there first: `python scripts/sort_balls.py`.

Settings for the whole task: [config/pick_place.yaml](../config/pick_place.yaml).
Positions use the **table frame**: origin at the base turntable axis, on the table;
+X forward, +Y to the robot's left.

## 0. Install (macOS)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt            # simulation, calibration, classic vision
pip install -r requirements-vision.txt     # + YOLO (PyTorch, uses the Mac GPU)
python -m pytest tests
```

On macOS the serial port is `/dev/cu.usbmodem…` / `/dev/cu.usbserial…`; every script
accepts `--robot auto`.

## 1. Firmware (NodeMCU-32S / ESP32)

Sketch: [hardware/esp32_servo_bridge](../hardware/esp32_servo_bridge/esp32_servo_bridge.ino)
(library *ESP32Servo*, board *NodeMCU-32S*). Servo signals on GPIO 17, 18, 19, 21, 22, 23
(channels 0-5: base, shoulder, elbow, wrist pitch, wrist roll, gripper); servo supply GND
joined to the ESP32 GND. On power-up every servo goes to the zero pose (`center` of each
joint, arm straight up: mount the horns there) and then ramps slowly to the rest pose. From the IDE's Serial Monitor
(115200, newline) you can type `?`, `M 1 100`, `H` (zero pose), `R` (comfortable rest pose: a soft "Z",
where the arm ramps to after boot), `S 30`, `D` (limp). Servo travel is limited to 5-175° (MG996R margin).

(`hardware/arduino_servo_bridge` is the older Arduino Uno + PCA9685 version; same `J` protocol.)

## 2. Servos: check the calibration and measure the play

```bash
python scripts/servo_jog.py --robot auto
```

It starts at the pose the Arduino boots into (nothing jumps), shows the simulated arm
next to it, and moves slowly (40°/s). It **never writes `servo_calibration.yaml`**; what
you mark goes to `config/servo_calibration.measured.yaml` so you can compare.

1. `zero` → the real arm must match the simulated one (straight up). If not, check
   `center` with `j <joint>` and `+`/`-`.
2. `q 30` / `q -30` per joint → the real one must turn the same way as the simulated one.
3. **Scale**: `= 0`, `= 90`, `= 180` on one servo and measure the angles. 180 commanded
   degrees must be 180 real degrees. If you get ~270° (a 270° servo) or ~165° (the PCA9685
   oscillator differs from 27 MHz), every angle is off: see "Things to check" below.
4. **Sag**: `j shoulder`, `q 90` (horizontal arm), put the iPhone on the link with the
   *Measure* app → *Level*, type `level <reading>`. Repeat for elbow / wrist_pitch.
   A few degrees is normal; the reach calibration (step 4) compensates it.
5. **Backlash**: `backlash` on base_yaw and wrist_roll (follow the prompts). If it is
   more than ~1°, put it in `motion.preload_deg` (the arm will then always arrive at the
   final pose from the same side).
6. **Gripper**: `j g`, `g 1` (open) → measure the gap between the fingertips. It must be
   **≥ 6 cm** for the 5 cm ball. `g 0` must close on the ball without stalling the
   servo for long (a stalled SG90/MG90 burns out): find the angle that just squeezes it
   and `mark closed`.
7. `save`.

## 3. Camera: iPhone on a tripod

- macOS Ventura or later, same Apple ID, Wi-Fi + Bluetooth on. Lock the iPhone, mount it
  in landscape, still, ~70 cm above the table and in front of the arm, looking down
  as steeply as you can (less occlusion between balls). A cheap phone tripod with an arm
  is enough.
- In Control Center → *Video Effects* turn **off Center Stage**, Portrait and Studio
  Light. Center Stage crops and pans the image and would break the calibration.
- A **dark, matte mat** under the workspace: the white ball needs contrast; no
  reflections from lamps.

```bash
python scripts/vision_tool.py list           # find the iPhone's index → camera.index
python scripts/vision_tool.py markers        # print/ : marker_*.png + checkerboard.png
```

Print at 100% scale. Measure the printed black square → `markers.size`. Glue the
checkerboard on something flat (cardboard).

```bash
python scripts/vision_tool.py intrinsics --square-mm <measured>   # ~15 captures, RMS < 0.6 px
```

Tape the 4 markers flat at `markers.positions` (measured from the base axis, top edge of
the print facing away from the robot), outside where the arm and the balls go. Then:

```bash
python scripts/vision_tool.py check
```

You should see the table grid, the red +X arrow leaving the base forward, the pick area
(orange) and the plates (magenta) where they really are, and each ball with its cm
coordinates. Put a ball on a ruler mark and check: a few mm is fine (the next step
absorbs what is left). If the camera moves, it re-locates itself as long as ≥ 2
markers are visible.

## 4. First pick

```bash
python scripts/sort_balls.py --robot auto --speed 0.5 --viewer
```

Tune `grasp.tcp_z` until the fingers close around the ball's equator (the model's tip
point is an estimate), and `grasp.gripper_closed` in [0, 1].

## 5. Reach calibration (the "learning" part for the play and the sag)

```bash
python scripts/calibrate_reach.py --robot auto --repeat 2    # ~24 placements
python scripts/calibrate_reach.py --robot auto --validate 8  # verify
```

The arm puts the ball on a grid of points, the camera measures where it really landed,
and a smooth correction is fitted (`config/reach_correction.yaml`). In simulation with a
fake miscalibration of several degrees per servo the error goes from ~17 mm to ~2 mm:
`python scripts/calibrate_reach.py --sim-bias 4 -3 3 2 0 --headless` (then `--validate 8`).
Redo it if you move the arm on the table, re-mount a horn or change the gripper.

## 6. YOLO

The classic detector (white round blob) is enough to start. For YOLO:

```bash
python scripts/collect_dataset.py --auto 2      # 150-300 real images, pre-labeled
# review the labels + draw the plates in CVAT / Label Studio / Roboflow (YOLO format)
python scripts/train_yolo.py                    # runs/yolo/balls/weights/best.pt
```

then `detector.type: yolo`. Optional: `collect_dataset.py --from-sim 500 --out
datasets/balls_sim` for synthetic pre-training with exact labels. Vary the light and
include the arm, touching balls, and white non-ball objects in the images.

## Workspace

The claw is long (~17 cm from the wrist-pitch axis to the tip), so with the tool pointing
down the reach is short: picks at **~10-22 cm** from the base axis, drops at `drop_z` at
**~10-20 cm**. `python scripts/sort_balls.py --reach-map` prints the map. The plates are at
±70° to the sides, 16 cm away; the pick area is in front.
