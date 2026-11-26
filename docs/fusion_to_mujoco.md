# From SolidWorks (via Fusion 360) to MuJoCo

MuJoCo does not read CAD files (`.SLDPRT`, `.SLDASM`, `.f3d`, `.step`). It only uses
**meshes** (STL/OBJ) and an **MJCF** (XML) file that defines links, joints, masses and
actuators. There are two routes:

| Route | When | Tool |
|---|---|---|
| **A. Fusion add-in exports MJCF** (currently used) | You defined joints in Fusion and exported `Arm.xml` + meshes | `tools/adapt_fusion_mjcf.py` |
| **B. Export STLs only** | You do not want to define joints in Fusion | `tools/build_mjcf.py` + `cad/robot_config.yaml` |

---

## Route A: MJCF exported by a Fusion add-in

1. Put the exported XML at `models/Arm.xml` and its meshes in `models/meshes/`.
2. Run:

   ```bash
   python tools/adapt_fusion_mjcf.py
   ```

   It generates `models/arm_cad.xml` (your `Arm.xml` is never modified):
   - joints renamed base → tip to `base_yaw`, `shoulder`, `elbow`, `wrist_pitch`, `wrist_roll`
   - position servos and limits (the limits are overridden at runtime by
     `config/servo_calibration.yaml`)
   - axis signs normalized (all pitch joints point +Y, so "positive angle" means the same for every servo)
   - `tcp` site estimated at the tip of the last link (override with `--tcp x y z`)
   - floor, walls, lights and the RL target marker
3. Check it: `python scripts/view_model.py --sweep`.

Run it again every time you re-export from Fusion.

---

## Route B: STLs + configuration file

```
parts/*.SLDASM ──(Fusion: Upload)──► assembly in Fusion
               ──(Fusion: Save As Mesh, one STL per body)──► cad/stl_raw/*.stl
               ──(you: cad/robot_config.yaml)──► which STL goes in which link + servo axes
               ──(python tools/build_mjcf.py)──► models/arm_cad.xml
```

### 1. Open the SolidWorks assembly in Fusion

1. In Fusion open the **Data Panel** (grid icon, top left) → **Upload**.
2. Select **all** files in `parts/` at once: the `.SLDASM` **and** every `.SLDPRT`.
   The assembly only stores references to the parts, so if you upload the `.SLDASM`
   alone, Fusion cannot find the parts.
3. Wait for the translation to finish (shown in *Job Status*) and open
   **`2. 6 DOF ARM ASSEMBLY`**. It should look like `parts/Arm render 1.JPG`.

**Plan B:** if the assembly fails, upload only `2. 6 DOF ARM ASSEMBLY.SLDPRT` (8.9 MB).
It is the full arm saved as a multi-body part; it works the same because one STL is
exported per body.

**Plan C:** with SolidWorks (e.g. at school): *Save As → STEP*, then open the STEP in Fusion.

> Check the units: *Document Settings → Units* should be **mm**.

### 2. Y-up or Z-up?

Look at the *ViewCube*: if "TOP" faces +Y, the design is **Y-up** (typical for files
imported from SolidWorks). Set `up_axis: y` or `up_axis: z` in `cad/robot_config.yaml`.
If you get it wrong, the arm will appear lying down in the MuJoCo viewer.

### 3. Export one STL per body

1. In the *Browser* (tree on the left), right-click the **root component** →
   **Save As Mesh** (or *File → Export → STL*).
2. Options:
   - **Format:** STL (Binary)
   - **Unit type:** Millimeter
   - **Structure:** **One File Per Body**
   - **Refinement:** Medium (High produces huge meshes; not needed)
3. Save all STLs to **`cad/stl_raw/`** in this repo.

The STLs are exported in assembly coordinates, which is exactly what we need: the script
places them. If your Fusion version does not offer *One File Per Body*, export each
component separately (right-click the component → *Save As Mesh*); the result is the same.

### 4. Identify the parts

```bash
python tools/inspect_stl.py --up y
```

It lists every STL with its center and size, sorted bottom to top. Use it to fill the
`meshes:` lists of each link in `cad/robot_config.yaml`. Rule: **everything that moves
together belongs to the same link** (including the servo mounted on that link, screws, etc.).

Arm chain:

| Link          | Moved by joint            | Contains (approx.)                                  |
|---------------|---------------------------|-----------------------------------------------------|
| `base`        | — (fixed)                 | base plates, supports, base servo                   |
| `turntable`   | `base_yaw` (vertical)     | disk/horn, bracket, shoulder servo                  |
| `upper_arm`   | `shoulder`                | long U bracket, elbow servo if mounted here         |
| `forearm`     | `elbow`                   | cylinder, bracket, wrist servo                      |
| `wrist`       | `wrist_pitch`             | top bracket, roll servo                             |
| `hand`        | `wrist_roll`              | flange, gripper base, gripper servo                 |
| `finger_left` / `finger_right` | `finger_*` | gear links + fingers                              |

> A servo belongs to the link its **body is screwed to**, not the one its horn moves.

### 5. Measure the servo axes

For each joint you need a point on its axis (`pos`) and its direction (`axis`), in
Fusion coordinates:

1. **Inspect → Measure**.
2. Select the **circular edge** of the servo horn (or of the shaft hole). Fusion shows the
   **center position** (X, Y, Z). That is `pos`.
3. The direction is the normal of that circle. On this arm it is almost always a
   Cartesian axis: `base_yaw` is vertical (`[0, 1, 0]` if Y-up) and the pitch joints are
   usually all parallel (e.g. `[0, 0, 1]` or `[1, 0, 0]`).
4. `tcp.pos`: a point between the fingertips.

The ranges (`range`, in degrees) are measured **from the pose the assembly is in**, which
becomes the simulation's zero pose.

### 6. Build and verify

```bash
python tools/build_mjcf.py --preview      # generates models/arm_cad.xml and opens the viewer
python scripts/view_model.py --sweep      # moves each joint, one at a time
```

Check during the sweep:

- **Each joint rotates around the correct horn.** If not, check `pos`.
- **It rotates in the correct plane.** If not, check `axis`.
- **No part is left "floating".** If a part does not follow the motion, its STL is in
  the wrong link.
- **Reasonable masses.** The script prints each link's mass. If you can, weigh the real
  parts and put it in `mass`.
- In the viewer, group key **3** shows the collision geometry (convex hulls of each link).

Once `models/arm_cad.xml` exists, **the whole repo uses it automatically**.

---

## Other options

- **Onshape + [onshape-to-robot](https://github.com/Rhoban/onshape-to-robot):** Onshape is
  free for education and imports SolidWorks assemblies. If you name the *mates*
  `dof_shoulder`, etc., the tool exports MuJoCo MJCF directly.
- **Fusion add-ins** such as *ACDC4Robot* or *fusion2urdf*: require defining *joints* in
  Fusion. They export URDF (some also MJCF); a URDF can be converted to MJCF by compiling
  it with MuJoCo (`mujoco.MjModel.from_xml_path("robot.urdf")` + `mujoco.mj_saveLastXML`).
