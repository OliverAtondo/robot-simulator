"""Click on the live camera image: the arm puts its TCP over that spot, 2.5 cm above the table.

    .venv/bin/python scripts/click_to_point.py                      # dry run: shows the plan, no arm
    .venv/bin/python scripts/click_to_point.py --robot auto         # real arm
    .venv/bin/python scripts/click_to_point.py --robot auto --height 40

In the window:  CLICK = go there   R = rest   G = grid on/off   Q = quit (goes to rest first)

Every move: claw roughly vertical (gentlest pose, min_torque_ik), base turns to the spot, the
2 cm TCP offset is accounted for. Path: up to a hover height over the current spot → over the
new spot → down to --height. Each path is checked in MuJoCo (collisions, servo limits, load)
before anything is sent; a spot out of gentle reach (about 16-24 cm from the base axis for a
vertical claw) is refused without moving. The servo degrees are printed before each move.
The gripper is not moved.

Accuracy = camera calibration (config/workspace.yaml) + arm calibration: use it to check them —
click a mark on the table and look where the claw lands.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from arm_sequence import REST, board_health, channels_line, check, plan, run_segments  # noqa: E402
from pick_object import Planner  # noqa: E402

from arm_ai import ArmSim  # noqa: E402
from arm_ai.calibration import load_calibration  # noqa: E402
from arm_ai.hardware import servo_degrees_to_sim  # noqa: E402
from arm_ai.safety import SafetyChecker  # noqa: E402
from arm_ai.sim import SimToRobot  # noqa: E402
from arm_ai.vision import fit_for_screen, load_vision_config  # noqa: E402
from arm_ai.vision.workspace import GridOverlay, Workspace  # noqa: E402


class ReachPlanner(Planner):
    """Planner whose claw-down poses come from reach_ik (solved, calibrated servo ranges, claw
    tilt up to max_tilt) instead of the grid search: it finds the poses the grid missed."""

    max_tilt, margin, max_torque = 45.0, 8.0, 9.0

    def _pose_once(self, R, theta_deg, z, closing=None, extra_roll_deg=0.0):
        from arm_ai.ik import reach_ik

        q, _ = reach_ik(self.sim, self.safety, R / 1000, z / 1000, max_tilt_deg=self.max_tilt,
                        margin_deg=self.margin, max_torque_kgcm=self.max_torque, cal=self.cal)
        if q is None:
            raise RuntimeError(f"no pose for R {R:.0f} mm, z {z:.0f} mm (claw tilt ≤ {self.max_tilt:g}°)")
        tip = self.conv.point(self.sim.fk(q))
        q[0] = np.radians(theta_deg) - np.arctan2(tip[1], tip[0])   # the base does the turning
        return q


def reach_band(sim, safety, cal, height_mm, planner):
    """(r_min, r_max) mm: TCP distances from the base axis reachable at this height (bisection)."""
    from arm_ai.ik import reach_ik

    def ok(r):
        return reach_ik(sim, safety, r / 1000, height_mm / 1000, max_tilt_deg=planner.max_tilt,
                        margin_deg=planner.margin, max_torque_kgcm=planner.max_torque, cal=cal,
                        tilt_step_deg=3)[0] is not None

    def edge(lo, hi, inside_at_hi):
        for _ in range(6):
            mid = (lo + hi) / 2
            if ok(mid) == inside_at_hi:
                hi = mid
            else:
                lo = mid
        return (lo + hi) / 2

    return edge(90.0, 215.0, True), edge(215.0, 360.0, False)


def draw_reach(img, ws, r_min, r_max, th_lo, th_hi, scale=1.0):
    """Green outline of the reachable band on the table (robot frame → pixels)."""
    import cv2

    th = np.radians(np.linspace(th_lo, th_hi, 80))
    outer = np.c_[r_max * np.cos(th), r_max * np.sin(th), np.zeros_like(th)]
    inner = np.c_[r_min * np.cos(th), r_min * np.sin(th), np.zeros_like(th)][::-1]
    poly = ws.robot_to_pixel(np.vstack([outer, inner])) * scale
    cv2.polylines(img, [np.round(poly).astype(np.int32)], True, (0, 200, 0), 2, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--robot", help="serial port or 'auto' (omit = dry run, nothing moves)")
    ap.add_argument("--source", help="camera (default config/vision.yaml)")
    ap.add_argument("--height", type=float, default=25.0, help="TCP height above the table (mm)")
    ap.add_argument("--hover", type=float, default=30.0, help="extra height for travelling between spots (mm)")
    ap.add_argument("--max-tilt", type=float, default=45.0, help="max claw tilt from vertical (deg)")
    ap.add_argument("--max-speed", type=float, default=15.0, help="peak deg/s per joint")
    ap.add_argument("--max-torque", type=float, default=9.0, help="kg·cm per pitch servo (model); user limit 9")
    args = ap.parse_args()
    if args.height < 15:
        sys.exit("--height below 15 mm: the fingertips would touch the table")

    import cv2

    from arm_ai.vision.sources import open_source

    cal = load_calibration()
    sim = ArmSim()
    safety = SafetyChecker(sim)
    conv = SimToRobot(sim)
    P = ReachPlanner(sim, safety, conv, cal)
    P.max_tilt, P.max_torque = args.max_tilt, args.max_torque
    print("computing the reach at this height (a few seconds)...")
    r_min, r_max = reach_band(sim, safety, cal, args.height, P)
    bj = cal["joints"]["base_yaw"]
    th_lo, th_hi = sorted(((bj["min"] + 8 - bj["center"]) / bj["direction"], (bj["max"] - 8 - bj["center"]) / bj["direction"]))
    print(f"reach: {r_min / 10:.1f} to {r_max / 10:.1f} cm from the base axis, base {th_lo:+.0f}° to {th_hi:+.0f}° "
          f"(the green outline on the image)")
    cfg = load_vision_config()
    ws = Workspace.load(cfg["workspace_file"], cfg["camera_file"])

    robot = None
    g_now = 90.0
    if args.robot:
        from arm_ai.hardware import ServoBridge

        robot = ServoBridge(args.robot)
        start = robot.firmware_positions
        errs0, pca_ok = board_health(robot.command("?"))
        if not start or not pca_ok:
            robot.close()
            sys.exit("board position unknown or PCA not answering: not moving")
        q_now, _ = servo_degrees_to_sim(start, cal)
        g_now = float(np.clip(start[cal["gripper"]["channel"]], 70, 115))     # gripper stays where it is
        rep = robot.command("?")
        fw_speed = float(rep.split(" SPD ")[1].split()[0]) if " SPD " in rep else None
        robot.command(f"S {min(600.0, 2 * args.max_speed):.0f}")
    else:
        q_now = np.radians(REST)
        print("DRY RUN: nothing moves (add --robot auto).")

    state = {"q": q_now, "spot": None, "target_px": None, "tcp_px": None, "msg": "click on the table"}

    def pose_at(xy, z):
        R, th = float(np.hypot(*xy)), float(np.degrees(np.arctan2(xy[1], xy[0])))
        q = P.pose(R, th, z)                          # RuntimeError if no gentle pose
        tip = conv.point(sim.fk(q))                   # the solver may give up far from the spot
        err = float(np.linalg.norm([tip[0] - xy[0], tip[1] - xy[1], tip[2] - z]))
        if err > 10.0:
            raise RuntimeError(f"best pose leaves the TCP {err:.0f} mm away from the spot")
        return q

    def move(steps_q, label):
        steps = [(name, tuple(np.degrees(q)), g_now, 0.3) for name, q in steps_q]
        segs = plan(state["q"], g_now, steps, args.max_speed, cal)
        ok, _ = check(segs, safety, args.max_torque, cal)
        if not ok:
            state["msg"] = f"{label}: path rejected by MuJoCo, not moved"
            print("  " + state["msg"])
            return False
        for name, q in steps_q:
            print(f"  {name:10s} servo {[round(v, 1) for v in channels_line(q, g_now, cal)[:5]]}")
        if robot is not None:
            run_segments(segs, robot, sim, cal)
        state["q"] = np.asarray(steps_q[-1][1], float)
        return True

    def go_to(xy):
        z, zh = args.height, args.height + args.hover
        try:
            q_down = pose_at(xy, z)
        except RuntimeError as e:
            state["msg"] = f"X {xy[0]:.0f} Y {xy[1]:.0f}: out of gentle reach ({e})"
            print("  " + state["msg"])
            return
        steps = []
        for h in (zh, z + 15.0):                        # hover over the old spot, then over the new one
            try:
                up_old = pose_at(state["spot"], h) if state["spot"] is not None else None
                over_new = pose_at(xy, h)
                steps = ([("up", up_old)] if up_old is not None else []) + [("over", over_new)]
                break
            except RuntimeError:
                continue
        steps.append(("down", q_down))
        print(f"→ X {xy[0]:.1f} Y {xy[1]:.1f} mm, TCP {z:g} mm above the table "
              f"({np.hypot(*xy):.0f} mm from the base axis)")
        if move(steps, "go"):
            state["spot"] = np.asarray(xy, float)
            tip = conv.point(sim.fk(state["q"]))
            state["tcp_px"] = ws.robot_to_pixel([[tip[0], tip[1], 0.0]])[0]
            state["msg"] = f"TCP at X {tip[0]:.1f} Y {tip[1]:.1f} Z {tip[2]:.1f} mm (model)"
            print("  " + state["msg"])

    def go_rest():
        steps = []
        if state["spot"] is not None:
            try:
                steps.append(("up", pose_at(state["spot"], args.height + args.hover)))
            except RuntimeError:
                pass
        steps.append(("rest", np.radians(REST)))
        print("→ rest")
        if move(steps, "rest"):
            state["spot"], state["tcp_px"] = None, None
            state["msg"] = "at rest: click on the table"

    src = open_source(args.source or cfg["source"])
    clicks, scale = [], {"disp": 1.0, "frame": 1.0}

    def on_mouse(event, x, y, flags, param):
        if event == cv2.EVENT_LBUTTONDOWN:
            clicks.append(np.array([x, y], float) / scale["disp"] / scale["frame"])

    cv2.namedWindow("click_to_point")
    cv2.setMouseCallback("click_to_point", on_mouse)
    grid, show_grid = GridOverlay(ws), False
    try:
        while True:
            frame = src.read()
            scale["frame"] = frame.shape[1] / ws.image_size[0]
            view = frame.copy()
            if show_grid:
                grid.draw(view, scale["frame"])
            draw_reach(view, ws, r_min, r_max, th_lo, th_hi, scale["frame"])
            f = scale["frame"]
            if state["target_px"] is not None:
                cv2.drawMarker(view, tuple(np.round(state["target_px"] * f).astype(int)), (0, 0, 255),
                               cv2.MARKER_CROSS, 40, 2)
            if state["tcp_px"] is not None:
                cv2.circle(view, tuple(np.round(state["tcp_px"] * f).astype(int)), 12, (0, 255, 0), 2)
            for i, t in enumerate([state["msg"], "click = go   R = rest   G = grid   Q = quit"]):
                cv2.putText(view, t, (15, 35 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4)
                cv2.putText(view, t, (15, 35 + 32 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 255), 2)
            shown, scale["disp"] = fit_for_screen(view)
            cv2.imshow("click_to_point", shown)
            k = cv2.waitKey(1) & 0xFF
            if clicks:
                uv = clicks.pop()
                clicks.clear()
                xy = ws.pixel_to_robot(uv[0], uv[1], 0.0)[:2]
                state["target_px"] = uv
                go_to(xy)
            if k == ord("g"):
                show_grid = not show_grid
            elif k == ord("r"):
                go_rest()
            elif k == ord("q"):
                if state["spot"] is not None:
                    go_rest()
                break
    except KeyboardInterrupt:
        print("Ctrl+C: the arm holds the last pose sent.")
    finally:
        src.close()
        cv2.destroyAllWindows()
        if robot is not None:
            if fw_speed is not None:
                robot.command(f"S {fw_speed:.0f}")
            robot.close()


if __name__ == "__main__":
    main()
