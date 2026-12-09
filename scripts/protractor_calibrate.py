"""Calibrate the arm with a PROTRACTOR (no printer, no camera): make the model match the real arm.

    .venv/bin/python scripts/protractor_calibrate.py images             # 1. the reference pose, 3D + 2D
    .venv/bin/mjpython scripts/protractor_calibrate.py run --robot auto  # 2. interactive (your terminal)

The reference pose has angles that are easy to read with a protractor (side view, from the
robot's RIGHT side, angles against the table):
    upper arm (shoulder → elbow axis)        60° above the table
    forearm   (elbow → wrist axis)           0°  = horizontal
    claw      (wrist axis → fingertips)      vertical, pointing down (-90°)
    base: the arm points straight forward (90° to the base's front edge)
    wrist roll: the fingers close LEFT-RIGHT (parallel to the base's front edge)
Measure from axis CENTER to axis CENTER (the screws), not along a bracket edge.

`run` moves the arm there slowly (path checked in MuJoCo), then, joint by joint:
  1. you nudge it with + / - until the protractor reads the target (the link resting by itself);
  2. you push the link gently one way and the other (holding the previous link still with your
     other hand) and type both readings: their MIDDLE is where the servo really is, their
     DIFFERENCE is the joint's play (backlash).
At the end it shows old → new servo centers and the play, and saves only if you say yes
(backup in config/backups/). The play goes to config/arm_geometry.yaml (joint_play_deg): the
commands then pre-compensate it (arm_ai/play.py), so the real arm sags into the pose the
simulation shows.
"""

from __future__ import annotations

import argparse
import re
import shutil
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_ai import ARM_JOINTS, ArmSim  # noqa: E402
from arm_ai.calibration import CALIBRATION_FILE, load_calibration  # noqa: E402
from arm_ai.paths import ROOT  # noqa: E402
from arm_ai.sim import SimToRobot  # noqa: E402

REF_ABS = (60.0, 0.0, -90.0)        # upper arm, forearm, claw: degrees above the table (side view)
GEOMETRY_FILE = ROOT / "config" / "arm_geometry.yaml"
OUT_DIR = ROOT / "print"

# What the person reads for each joint, its target, and dq/d(reading) (+q = sim convention).
# "+" in the jog always means: reading goes UP.
JOINT_STEPS = [
    ("shoulder", "BRAZO (hombro → codo)", "ángulo del brazo sobre la mesa", 60.0, -1.0,
     "ARRIBA", "ABAJO"),
    ("elbow", "ANTEBRAZO (codo → muñeca)", "ángulo del antebrazo (0 = horizontal, + = punta arriba)", 0.0, -1.0,
     "ARRIBA", "ABAJO"),
    ("wrist_pitch", "GARRA (muñeca → puntas)", "inclinación de la garra respecto a vertical (+ = puntas hacia ADELANTE)",
     0.0, -1.0, "ADELANTE", "ATRÁS"),
    ("base_yaw", "BASE", "giro del brazo respecto a 'derecho al frente' (+ = hacia la IZQUIERDA del robot)", 0.0, 1.0,
     "IZQUIERDA", "DERECHA"),
    ("wrist_roll", "GIRO DE LA GARRA", "ángulo de la línea de cierre de los dedos respecto a izquierda-derecha "
     "(+ = como gira con '+')", 0.0, 1.0, "un lado (+)", "el otro lado (−)"),
]


def reference_q(sim: ArmSim, conv: SimToRobot) -> np.ndarray:
    """Simulation angles (deg) putting the links at REF_ABS (axis-to-axis lines, side view)."""
    def angles(q):
        d = sim._kin(np.radians(q))
        P = [conv.point(d.joint(j).xanchor.copy()) for j in ("shoulder", "elbow", "wrist_pitch")]
        P.append(conv.point(d.site_xpos[sim.tcp_id].copy()))
        return np.array([np.degrees(np.arctan2(b[2] - a[2], b[0] - a[0])) for a, b in zip(P, P[1:])]), P

    q = np.zeros(5)
    for _ in range(60):
        A, _ = angles(q)
        e = np.array(REF_ABS) - A
        q[1] -= e[0]                       # +q = forward / down = the absolute angle decreases
        q[2] -= e[1] - e[0]
        q[3] -= e[2] - e[1]
        if np.abs(e).max() < 0.01:
            break
    return q


def key_points(sim, conv, q_deg):
    d = sim._kin(np.radians(q_deg))
    P = {j: conv.point(d.joint(j).xanchor.copy()) for j in ARM_JOINTS}
    P["tcp"] = conv.point(d.site_xpos[sim.tcp_id].copy())
    return P


# ------------------------------------------------------------------------------ images
def render_3d(sim, conv, q_deg, servo, path):
    import cv2
    import mujoco

    from arm_ai.sim import robot_to_sim

    m = sim.model
    m.vis.global_.offwidth, m.vis.global_.offheight = 1280, 1024     # offscreen buffer big enough
    d = mujoco.MjData(m)
    d.qpos[sim.arm_qadr] = np.radians(q_deg)
    mujoco.mj_forward(m, d)
    if m.nmocap:
        d.mocap_pos[:] = [0, 0, -5]                        # hide the IK target marker
        mujoco.mj_forward(m, d)
    W, H = 960, 720
    r = mujoco.Renderer(m, H, W)
    fwd_az = np.degrees(np.arctan2(conv.X[1], conv.X[0]))
    views = []
    for title, az, el in (("vista 3/4 (frente-derecha)", fwd_az + 135, -18), ("vista lateral (lado DERECHO)", fwd_az + 90, -2)):
        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = robot_to_sim(conv, [90, 0, 160])
        cam.distance, cam.azimuth, cam.elevation = 0.62, az, el
        r.update_scene(d, cam)
        img = cv2.cvtColor(r.render(), cv2.COLOR_RGB2BGR)
        cv2.putText(img, title, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (30, 30, 30), 2, cv2.LINE_AA)
        views.append(img)
    out = np.hstack(views)
    panel = np.full((170, out.shape[1], 3), 255, np.uint8)
    lines = [f"POSE DE REFERENCIA   brazo {REF_ABS[0]:g} grados sobre la mesa   |   antebrazo horizontal (0)   |   "
             "garra vertical hacia abajo (-90)",
             "base: brazo derecho al frente (90 grados con el borde frontal de la base)   |   "
             "dedos cierran IZQUIERDA-DERECHA",
             f"servos (modelo actual): base {servo[0]:.1f}  hombro {servo[1]:.1f}  codo {servo[2]:.1f}  "
             f"muneca {servo[3]:.1f}  giro {servo[4]:.1f}",
             f"angulos de simulacion q = {np.round(q_deg, 1).tolist()}"]
    for i, t in enumerate(lines):
        cv2.putText(panel, t, (20, 40 + 38 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.75, (20, 20, 20), 2, cv2.LINE_AA)
    cv2.imwrite(str(path), np.vstack([out, panel]))
    r.close()


def draw_2d(sim, conv, q_deg, servo, path):
    import cv2

    P = key_points(sim, conv, q_deg)
    W, H = 1700, 1000
    img = np.full((H, W, 3), 255, np.uint8)
    blk, red, blu, grn, gry = (20, 20, 20), (40, 40, 220), (200, 90, 20), (30, 150, 30), (150, 150, 150)
    font = cv2.FONT_HERSHEY_SIMPLEX

    def txt(t, p, s=0.8, c=blk, th=2):
        cv2.putText(img, t, (int(p[0]), int(p[1])), font, s, c, th, cv2.LINE_AA)

    # ---- side view (from the robot's RIGHT side: forward = right, up = up)
    S, ox, oy = 2.6, 330, 860                       # px per mm, base axis on the table
    to = lambda p: (int(ox + S * p[0]), int(oy - S * p[2]))   # noqa: E731
    txt("VISTA LATERAL (parado a la DERECHA del robot)", (40, 50), 0.95)
    cv2.line(img, (40, oy), (1000, oy), blk, 3)
    txt("mesa", (45, oy + 35), 0.7, gry)
    cv2.rectangle(img, to((-50, 0, P["base_yaw"][2])), to((50, 0, 0)), gry, 2)
    txt("base", (to((-45, 0, 30))[0], to((-45, 0, 30))[1]), 0.7, gry)
    pts = [P["shoulder"], P["elbow"], P["wrist_pitch"], P["tcp"]]
    cv2.line(img, to((0, 0, P["base_yaw"][2])), to(pts[0]), gry, 6)
    for a, b, c in zip(pts, pts[1:], (blu, grn, red)):
        cv2.line(img, to(a), to(b), c, 9, cv2.LINE_AA)
    for p in pts[:3]:
        cv2.circle(img, to(p), 13, blk, -1)
        cv2.circle(img, to(p), 6, (255, 255, 255), -1)
    # fingers (open) at the tcp
    t = to(pts[3])
    cv2.rectangle(img, (t[0] - 9, t[1] - 70), (t[0] + 9, t[1]), red, -1)   # 2 fingers, one behind the other
    txt("dedos (uno detras del otro)", (t[0] + 25, t[1] - 10), 0.65, red, 2)

    def arc(center, a0, a1, rad, color, label, loff=(10, 0)):
        c = to(center)
        # cv2 angles: clockwise from +x in image; our angles counter-clockwise from forward
        cv2.ellipse(img, c, (rad, rad), 0, -a1, -a0, color, 3, cv2.LINE_AA)
        mid = np.radians((a0 + a1) / 2)
        txt(label, (c[0] + (rad + 12) * np.cos(mid) + loff[0], c[1] - (rad + 12) * np.sin(mid) + loff[1]), 0.95, color, 3)

    def hline(p, length=170):
        c = to(p)
        for x in range(c[0] - 30, c[0] + length, 22):
            cv2.line(img, (x, c[1]), (x + 11, c[1]), gry, 2)

    hline(pts[0])
    arc(pts[0], 0, REF_ABS[0], 110, blu, f"{REF_ABS[0]:g}")
    hline(pts[1], 400)
    txt("0 = horizontal", (to(pts[1])[0] + 60, to(pts[1])[1] - 18), 0.85, grn, 2)
    arc(pts[1], REF_ABS[0] - 180 + 360, 360, 75, (120, 60, 160), f"{180 - REF_ABS[0]:g} interior", (-30, 45))
    cw = to(pts[2])
    for y in range(cw[1] - 160, cw[1] + 30, 22):
        cv2.line(img, (cw[0], y), (cw[0], y + 11), gry, 2)
    arc(pts[2], 270, 360, 70, red, "90", (8, 20))
    txt("garra VERTICAL", (cw[0] + 40, cw[1] + 140), 0.85, red, 2)
    txt("(puntas abajo)", (cw[0] + 40, cw[1] + 172), 0.75, red, 2)
    for name, p, off in (("HOMBRO", pts[0], (-150, 40)), ("CODO", pts[1], (-100, -30)),
                         ("MUNECA", pts[2], (25, -25))):
        txt(name, (to(p)[0] + off[0], to(p)[1] + off[1]), 0.85, blk, 2)
    L1 = np.linalg.norm((pts[1] - pts[0])[[0, 2]])
    L2 = np.linalg.norm((pts[2] - pts[1])[[0, 2]])
    L3 = np.linalg.norm((pts[3] - pts[2])[[0, 2]])
    txt(f"eje a eje: brazo {L1:.0f} mm, antebrazo {L2:.0f} mm, muneca-puntas {L3:.0f} mm", (40, 950), 0.75, gry)

    # ---- top view
    ox2, oy2, S2 = 1330, 760, 1.6
    top = lambda p: (int(ox2 - S2 * p[1]), int(oy2 - S2 * p[0]))   # noqa: E731
    txt("VISTA DE ARRIBA (desde atras del robot)", (1060, 50), 0.95)
    cv2.rectangle(img, top((-50, 50, 0)), top((50, -50, 0)), gry, 2)
    cv2.line(img, top((50, 120, 0)), top((50, -120, 0)), blk, 3)
    txt("borde frontal de la base", (1060, top((50, 0, 0))[1] + 32), 0.6, blk, 2)
    cv2.line(img, top((0, 0, 0)), top((P["tcp"][0], 0, 0)), blu, 9, cv2.LINE_AA)
    tp = top((P["tcp"][0], 0, 0))
    cv2.line(img, (tp[0] - 30, tp[1]), (tp[0] + 30, tp[1]), red, 6)
    txt("dedos: cierran IZQ-DER", (tp[0] - 140, tp[1] - 25), 0.75, red, 2)
    c = top((50, 0, 0))
    cv2.ellipse(img, c, (55, 55), 0, 180, 270, blu, 3)
    txt("90", (c[0] - 85, c[1] - 30), 0.95, blu, 3)
    txt("FRENTE (+X)", (tp[0] - 70, tp[1] - 70), 0.75, gry, 2)
    txt("IZQ del robot", (top((0, 120, 0))[0] - 60, top((0, 120, 0))[1] + 60), 0.7, gry, 2)
    txt("DER", (top((0, -120, 0))[0] - 20, top((0, -120, 0))[1] + 60), 0.7, gry, 2)

    rows = ["Mide de CENTRO de eje a CENTRO de eje (tornillos).",
            f"servos (modelo actual): base {servo[0]:.1f}  hombro {servo[1]:.1f}",
            f"codo {servo[2]:.1f}  muneca {servo[3]:.1f}  giro {servo[4]:.1f}"]
    for i, t in enumerate(rows):
        txt(t, (1060, 860 + 34 * i), 0.7, blk, 2)
    cv2.imwrite(str(path), img)


def cmd_images(args):
    from arm_ai.hardware import sim_to_servo_degrees

    sim = ArmSim(calibration=True, geometry=True)
    conv = SimToRobot(sim)
    q = reference_q(sim, conv)
    servo = sim_to_servo_degrees(np.radians(q), 1.0, load_calibration())
    OUT_DIR.mkdir(exist_ok=True)
    p3, p2 = OUT_DIR / "pose_referencia_3d.png", OUT_DIR / "pose_referencia_2d.png"
    render_3d(sim, conv, q, servo, p3)
    draw_2d(sim, conv, q, servo, p2)
    print(f"{p3}\n{p2}\nreference pose: sim q = {np.round(q, 2).tolist()} → servos {np.round(servo[:5], 1).tolist()}")


# ------------------------------------------------------------------------------ interactive run
def read_pos(b):
    r = b.command("?").split()
    i = r.index("POS")
    return [float(x) for x in r[i + 1:i + 7]]


def ask_float(prompt):
    while True:
        s = input(prompt).strip().replace(",", ".")
        if s == "":
            return None
        try:
            return float(s)
        except ValueError:
            print("  escribe un número (ej. 58 o -2.5), o Enter para saltar")


def cmd_run(args):
    from arm_sequence import REST, board_health, channels_line, check, plan, run_segments

    from arm_ai.hardware import ServoBridge, servo_degrees_to_sim
    from arm_ai.safety import SafetyChecker

    cal = load_calibration()
    sim = ArmSim(calibration=True, geometry=True)
    conv = SimToRobot(sim)
    q_ref = reference_q(sim, conv)
    safety = SafetyChecker(sim)
    b = ServoBridge(args.robot)
    start = b.firmware_positions
    errs0, pca_ok = board_health(b.command("?"))
    if not start or not pca_ok:
        b.close()
        sys.exit("board position unknown or PCA not answering: not moving")
    q0, _ = servo_degrees_to_sim(start, cal)
    g = float(np.clip(start[cal["gripper"]["channel"]], 70, 115))
    segs = plan(q0, g, [("referencia", tuple(q_ref), 90.0, 0.5)], args.max_speed, cal)
    ok, _ = check(segs, safety, 8.0, cal)
    if not ok:
        b.close()
        sys.exit("path rejected by MuJoCo: nothing was sent")
    target_servo = channels_line(np.radians(q_ref), 90.0, cal)
    print(f"Voy a la pose de referencia (servos {np.round(target_servo[:5], 1).tolist()}), despacio.")
    fw = b.command("?")
    spd = float(fw.split(" SPD ")[1].split()[0]) if " SPD " in fw else None
    b.command(f"S {2 * args.max_speed:.0f}")
    run_segments(segs, b, sim, cal)
    time.sleep(1.0)
    b.command("S 10")                                 # jog: 10°/s
    print("\nComandos: + / -  (1°)   ++ / --  (5°)   +0.5 / -0.5   ok = ya coincide   s = saltar esta articulación\n")
    results = {}
    try:
        for joint, title, reading, target, k, dir_a, dir_b in JOINT_STEPS:
            c = cal["joints"][joint]
            ch = c["channel"]
            s0 = read_pos(b)[ch]
            print(f"=== {title} ===  objetivo: {reading} = {target:g}°")
            skipped = False
            while True:
                s_now = read_pos(b)[ch]
                cmd = input(f"  servo {s_now:6.1f}  (movido {s_now - s0:+.1f})  > ").strip()
                if cmd == "ok":
                    break
                if cmd == "s":
                    skipped = True
                    break
                steps = {"+": 1.0, "-": -1.0, "++": 5.0, "--": -5.0}
                try:
                    step = steps[cmd] if cmd in steps else float(cmd)
                except ValueError:
                    print("  ? usa + - ++ -- +0.5 -0.5 ok s")
                    continue
                # "+" = the reading goes up. reading up ⇔ q changes by k·step ⇔ servo by direction·k·step
                new = s_now + c["direction"] * k * step
                if abs(new - s0) > args.max_jog or not c["min"] <= new <= c["max"]:
                    print(f"  no: más de {args.max_jog:g}° desde el inicio o fuera de {c['min']}-{c['max']}")
                    continue
                b.command(f"M {ch} {new:.1f}")
                time.sleep(abs(step) / 10 + 0.4)
            if skipped:
                print("  saltada\n")
                continue
            s_now = read_pos(b)[ch]
            print(f"  Ahora la holgura: sostén quieto el eslabón anterior con una mano y con la otra empuja SUAVE.")
            a = ask_float(f"  empujando hacia {dir_a}: ¿qué marca el transportador? (Enter = no medir) ")
            bb = ask_float(f"  empujando hacia {dir_b}: ¿qué marca? ") if a is not None else None
            if a is None or bb is None:
                mid, play = target, None
            else:
                mid, play = (a + bb) / 2, abs(a - bb)
            q_mid = q_ref[ARM_JOINTS.index(joint)] + k * (mid - target)   # where the servo really is
            new_center = s_now - c["direction"] * q_mid
            results[joint] = {"old": c["center"], "new": round(float(new_center), 1), "play": play}
            print(f"  centro {c['center']:g} → {new_center:.1f}" + (f", holgura {play:.1f}°" if play is not None else "")
                  + "\n")
    except (KeyboardInterrupt, EOFError):
        print("\ninterrumpido")
    print("\nRESUMEN")
    for j, r in results.items():
        print(f"  {j:12s} centro {r['old']:g} → {r['new']:g}" + (f"   holgura {r['play']:.1f}°" if r["play"] is not None else ""))
    if results and input("\n¿Guardar? (s/n) ").strip().lower().startswith("s"):
        save(results)
        cal = load_calibration()
    else:
        print("no se guardó nada")
    # back to rest with whatever calibration is now in the file (no jump: start = where it is)
    q_now, _ = servo_degrees_to_sim(read_pos(b), cal)
    segs = plan(q_now, 90.0, [("descanso", REST, 90.0, 0.5)], args.max_speed, cal)
    ok, _ = check(segs, safety, 8.0, cal)
    if ok:
        b.command(f"S {2 * args.max_speed:.0f}")
        run_segments(segs, b, sim, cal)
    else:
        print("no encontré un camino seguro a descanso: el brazo se queda quieto aquí")
    if spd is not None:
        b.command(f"S {spd:.0f}")
    b.close()


def save(results):
    import yaml

    bdir = ROOT / "config" / "backups" / time.strftime("%Y%m%d_%H%M%S")
    bdir.mkdir(parents=True, exist_ok=True)
    for f in (CALIBRATION_FILE, GEOMETRY_FILE):
        shutil.copy2(f, bdir / f.name)
    text = CALIBRATION_FILE.read_text()
    stamp = time.strftime("%Y-%m-%d")
    for j, r in results.items():
        pat = re.compile(rf"^(\s*{j}:\s*\{{[^}}]*?center:\s*)(-?[\d.]+)(.*)$", re.M)
        text, n = pat.subn(lambda m: f"{m.group(1)}{r['new']:g}{m.group(3)}  [center {m.group(2)} → {r['new']:g}: "
                                     f"protractor {stamp}]", text)
        if n != 1:
            sys.exit(f"could not find {j} in {CALIBRATION_FILE}")
    CALIBRATION_FILE.write_text(text)
    plays = {j: r["play"] for j, r in results.items() if r["play"] is not None}
    if plays:
        geo = yaml.safe_load(GEOMETRY_FILE.read_text()) or {}
        cur = dict(geo.get("joint_play_deg") or {})
        cur.update({j: round(float(p), 1) for j, p in plays.items()})
        gtext = GEOMETRY_FILE.read_text()
        block = ("joint_play_deg:   # servo play (backlash), total degrees, measured with protractor_calibrate.py "
                 f"{stamp}\n" + "".join(f"  {j}: {cur.get(j, 0.0)}\n" for j in ARM_JOINTS))
        if re.search(r"^joint_play_deg:", gtext, re.M):
            gtext = re.sub(r"^joint_play_deg:.*\n(?:[ \t]+.*\n)*", block, gtext, flags=re.M)
        else:
            gtext = gtext.rstrip("\n") + "\n" + block
        GEOMETRY_FILE.write_text(gtext)
    print(f"guardado. copia de antes en {bdir.relative_to(ROOT)}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("images", help="3D + 2D pictures of the reference pose (print/)")
    r = sub.add_parser("run", help="interactive: go to the pose, nudge, measure play, save")
    r.add_argument("--robot", default="auto")
    r.add_argument("--max-speed", type=float, default=10.0)
    r.add_argument("--max-jog", type=float, default=20.0, help="max nudge per joint (deg)")
    args = ap.parse_args()
    {"images": cmd_images, "run": cmd_run}[args.cmd](args)


if __name__ == "__main__":
    main()
