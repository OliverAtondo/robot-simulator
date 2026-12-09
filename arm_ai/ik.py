"""Inverse kinematics via damped least squares (Levenberg–Marquardt).

This is the "classic" baseline controller: useful to compare against the RL policy,
generate demonstrations, or move the real arm to a Cartesian position.

Optionally it also asks the tool to point in a given direction (e.g. straight down
[0, 0, -1] to pick objects from above). With 5 joints the arm can fix position (3) +
tool direction (2), but not the spin about the tool axis.
"""

from __future__ import annotations

import numpy as np

from arm_ai.sim import ArmSim


def _dls(sim, target, q, tool_dir, dir_weight, dir_tol, tol, max_iters, damping, step):
    err, ang = np.inf, 0.0
    for _ in range(max_iters):
        e = target - sim.fk(q)
        err = float(np.linalg.norm(e))
        Jp, Jr = sim.tcp_jacobian(q)
        if tool_dir is not None:
            d = sim.fk_tool_dir(q)
            er = np.cross(d, tool_dir)  # rotate d towards tool_dir
            ang = float(np.arccos(np.clip(d @ tool_dir, -1, 1)))
            J = np.vstack([Jp, dir_weight * Jr])
            e = np.concatenate([e, dir_weight * er])
        else:
            J = Jp
        if err < tol and ang < dir_tol:
            break
        # dq = J^T (J J^T + λ² I)^-1 e
        dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(len(e)), e)
        q = np.clip(q + step * dq, sim.ctrl_low, sim.ctrl_high)
    return q, err, ang


def solve_ik(
    sim: ArmSim,
    target: np.ndarray,
    q0: np.ndarray | None = None,
    tool_dir: np.ndarray | None = None,
    dir_weight: float = 0.05,
    dir_tol: float = np.radians(15),
    tol: float = 1e-3,
    max_iters: int = 150,
    damping: float = 1e-2,
    step: float = 0.5,
    restarts: int = 10,
    seed: int = 0,
) -> tuple[np.ndarray, float, bool]:
    """Find q such that the TCP reaches `target` (and points along `tool_dir`, if given).

    If it gets stuck from q0 (singularity or joint limit) it retries from random
    configurations. Returns (q, position_error_m, converged).
    """
    rng = np.random.default_rng(seed)
    tdir = None if tool_dir is None else np.asarray(tool_dir, float) / np.linalg.norm(tool_dir)
    q_init = sim.q() if q0 is None else np.array(q0, dtype=float)
    best = (q_init, np.inf, np.inf)
    for k in range(restarts + 1):
        start = q_init if k == 0 else rng.uniform(sim.ctrl_low, sim.ctrl_high)
        q, err, ang = _dls(sim, target, start, tdir, dir_weight, dir_tol, tol, max_iters, damping, step)
        if (err < tol and ang < dir_tol) or err + 0.01 * ang < best[1] + 0.01 * best[2]:
            best = (q, err, ang)
        if best[1] < tol and best[2] < dir_tol:
            break
    q, err, ang = best
    return q, err, bool(err < tol and ang < dir_tol)


def min_torque_ik(
    sim: ArmSim,
    safety,
    z: float,
    r: float | None = None,
    r_tol: float = 0.01,
    fixed: dict[int, float] | None = None,
    max_tilt_deg: float = 30.0,
    margin_deg: float = 10.0,
    cal: dict | None = None,
    step_deg: float = 2.0,
) -> tuple[np.ndarray, dict] | tuple[None, None]:
    """Gentlest pose (base_yaw = wrist_roll = 0) with the tool tip at height z.

    Searches shoulder / elbow / wrist_pitch on a grid and returns the pose with the LOWEST
    maximum gravity torque among the pitch servos, subject to:
      - tool within max_tilt_deg of pointing straight down,
      - safe (no floor / self collision, SafetyChecker),
      - every servo at least margin_deg away from its calibrated min/max (no internal stops),
      - optional: horizontal distance r ± r_tol from the base axis, and joints held at a
        given angle: fixed = {joint index (1 shoulder, 2 elbow, 3 wrist_pitch): rad}.
    Returns (q, info) or (None, None). info: r, tilt_deg, torque_kgcm (per joint).
    """
    from arm_ai.calibration import load_calibration
    from arm_ai.sim import ARM_JOINTS

    cal = cal or load_calibration()
    m = sim.model
    axis = sim.data.joint("base_yaw").xanchor[:2].copy()

    def servo_ok(i, q_deg):
        c = cal["joints"][ARM_JOINTS[i]]
        d = c["center"] + c["direction"] * q_deg
        return c["min"] + margin_deg <= d <= c["max"] - margin_deg

    lo, hi = np.degrees(sim.ctrl_low), np.degrees(sim.ctrl_high)
    fixed = fixed or {}

    def values(i, step):
        if i in fixed:
            return [float(np.degrees(fixed[i]))]
        return [v for v in np.arange(lo[i], hi[i] + 1e-9, step) if servo_ok(i, v)]

    best, best_info = None, None
    for sh in values(1, 5.0 if 2 not in fixed and 3 not in fixed else step_deg):
        for el in values(2, step_deg):
            for wr in values(3, step_deg):
                q = np.radians([0.0, sh, el, wr, 0.0])
                p = sim.fk(q)
                if abs(p[2] - z) > step_deg * 0.0015:
                    continue
                rr = float(np.linalg.norm(p[:2] - axis))
                if r is not None and abs(rr - r) > r_tol:
                    continue
                tilt = float(np.degrees(np.arccos(np.clip(-sim.fk_tool_dir(q)[2], -1, 1))))
                if tilt > max_tilt_deg or not safety.is_safe(q):
                    continue
                tau = np.abs(safety.last_torque) / 9.81 * 100
                if best is None or tau.max() < best_info["torque_kgcm"].max():
                    best, best_info = q, {"r": rr, "z": float(p[2]), "tilt_deg": tilt, "torque_kgcm": tau}
    if best is None:
        return None, None
    return best, best_info


def reach_ik(
    sim: ArmSim,
    safety,
    r: float,
    z: float,
    max_tilt_deg: float = 45.0,
    margin_deg: float = 8.0,
    max_torque_kgcm: float = 9.0,
    cal: dict | None = None,
    tilt_step_deg: float = 2.0,
    tilt_weight: float = 0.05,
) -> tuple[np.ndarray, dict] | tuple[None, None]:
    """Pose (base_yaw = wrist_roll = 0) with the TCP at horizontal distance r (m) from the base
    axis and height z (m), SOLVED (Newton) instead of searched on a grid.

    For every claw tilt φ in [-max_tilt, +max_tilt] (0 = pointing straight down, + = tip forward)
    it solves shoulder / elbow / wrist for the three equations r, z, φ from a few starting poses,
    keeps the solutions inside the CALIBRATED servo ranges (minus margin_deg), safe (SafetyChecker)
    and under max_torque_kgcm, and returns the one with the lowest
        max servo load (kg·cm) + tilt_weight · |φ| (deg)
    i.e. near-vertical and gentle. info: r, z, tilt_deg, torque_kgcm.
    """
    from arm_ai.calibration import load_calibration
    from arm_ai.sim import ARM_JOINTS

    cal = cal or load_calibration()
    axis = sim.data.joint("base_yaw").xanchor[:2].copy()
    lim = []
    for name in ARM_JOINTS:
        c = cal["joints"][name]
        a = (c["min"] + margin_deg - c["center"]) / c["direction"]
        b = (c["max"] - margin_deg - c["center"]) / c["direction"]
        lim.append(np.radians(sorted((a, b))))
    lim = np.array(lim)

    def resid(qp, phi):
        q = np.array([0.0, qp[0], qp[1], qp[2], 0.0])
        p = sim.fk(q)
        d = sim.fk_tool_dir(q)
        horiz = p[:2] - axis
        rr = float(np.linalg.norm(horiz))
        fwd = horiz / max(rr, 1e-9)
        tilt = np.arctan2(d[:2] @ fwd, -d[2])
        return np.array([rr - r, p[2] - z, (tilt - phi) * 0.15])      # 0.15 m per rad ≈ claw length

    def solve(phi, seed):
        x = np.array(seed, float)
        for _ in range(30):
            f = resid(x, phi)
            if np.abs(f).max() < 2e-4:
                return x
            J = np.empty((3, 3))
            for j in range(3):
                dx = np.zeros(3)
                dx[j] = 1e-5
                J[:, j] = (resid(x + dx, phi) - f) / 1e-5
            try:
                step = np.linalg.solve(J.T @ J + 1e-6 * np.eye(3), -J.T @ f)
            except np.linalg.LinAlgError:
                return None
            x = x + np.clip(step, -0.3, 0.3)
        return x if np.abs(resid(x, phi)).max() < 5e-4 else None

    seeds = [np.radians(s) for s in ((20, 60, 90), (0, 80, 100), (40, 40, 80), (10, 30, 120), (30, 70, 60))]
    best, best_info, best_score = None, None, np.inf
    prev = []
    for phi_deg in np.arange(-max_tilt_deg, max_tilt_deg + 1e-9, tilt_step_deg):
        phi = np.radians(phi_deg)
        for seed in prev + seeds:
            x = solve(phi, seed)
            if x is None:
                continue
            q = np.array([0.0, x[0], x[1], x[2], 0.0])
            if np.any(q < lim[:, 0]) or np.any(q > lim[:, 1]):
                continue
            if not safety.is_safe(q):
                continue
            tau = np.abs(safety.last_torque) / 9.81 * 100
            if tau.max() > max_torque_kgcm:
                continue
            prev = [x]                                  # warm start for the next tilt
            score = tau.max() + tilt_weight * abs(phi_deg)
            if score < best_score:
                p = sim.fk(q)
                best, best_score = q, score
                best_info = {"r": float(np.linalg.norm(p[:2] - axis)), "z": float(p[2]), "tilt_deg": float(phi_deg),
                             "torque_kgcm": tau}
            break
    if best is None:
        return None, None
    return best, best_info
