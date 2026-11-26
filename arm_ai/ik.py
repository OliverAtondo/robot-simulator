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
