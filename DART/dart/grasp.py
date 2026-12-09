"""Grasp planner: decides WHERE the two fingertips go, at WHAT height, how to lift and where to release.

  1. pose & height: the object's measured footprint (long x short, mm) is matched to the ways it
     can rest (config/objects.yaml) → its height and how it can be held;
  2. candidates: TCP positions along the object's long axis (centre first: the centre of mass),
     both finger orders (wrist roll and roll+180°), several heights (never lower than 10 mm,
     never so low that the palm reaches the object's top);
  3. each candidate is checked: IK exists, servo ranges, static load ≤ 9 kg·cm, claw above the
     table, claw outside the basket walls / posts, both fingertips clear of this object AND of the
     neighbours (the pad finger needs more room);
  4. the survivors are scored (distance from the centre, balanced finger clearances, load, servo
     end stops, claw tilt) and the best one is returned with its approach / lift poses and the
     gripper servo value to close to (object width minus a small squeeze, ≤ 110.5).
"""

from __future__ import annotations

import time

import numpy as np

from .ik import IK, IKError


class GraspError(RuntimeError):
    pass


# ---------------------------------------------------------------------- basket model
class Basket:
    """The basket as solid boxes in its own frame (centre, u = long axis, v = short axis), mm."""

    def __init__(self, cfg, centre, u_dir):
        self.c = np.asarray(centre, float)
        self.u = np.asarray(u_dir, float) / np.linalg.norm(u_dir)
        self.v = np.array([-self.u[1], self.u[0]])
        b = cfg
        L, S, H, w, f = b["long"] / 2, b["short"] / 2, b["height"], b["wall"], b["floor"]
        pl, ps = b["post_long"], b["post_short"]
        boxes = [((-L, L), (S - w, S), (0, H)), ((-L, L), (-S, -S + w), (0, H)),           # long walls
                 ((L - w, L), (-S, S), (0, H)), ((-L, -L + w), (-S, S), (0, H)),           # short walls
                 ((-L, L), (-S, S), (0, f))]                                                # floor
        for su in (1, -1):
            for sv in (1, -1):                                                             # corner posts
                xu = sorted((su * (L - w), su * (L - w - pl)))
                yv = sorted((sv * (S - w), sv * (S - w - ps)))
                boxes.append((tuple(xu), tuple(yv), (0, H)))
        self.boxes = np.array(boxes, float)
        self.H, self.floor = H, f
        self.inner = (L - w, S - w)

    def local(self, P):
        d = np.asarray(P, float)[..., :2] - self.c
        return np.stack([d @ self.u, d @ self.v], axis=-1)

    def hits(self, P, margin=5.0):
        """Does the claw (its hull points P, mm) touch the basket? Conservative: every point lower
        than the wall top that is over the basket's outer footprint must lie in the free inside —
        and the whole group of them must fit inside (a thin wall cannot slip between two points)."""
        P = np.asarray(P, float).reshape(-1, 3)
        uv = self.local(P)
        L, S = self.boxes[0][0][1], self.boxes[0][1][1]          # outer half sizes
        over = (np.abs(uv[:, 0]) < L + margin) & (np.abs(uv[:, 1]) < S + margin)
        low = P[:, 2] < self.H + margin
        sel = over & low
        if not sel.any():
            return False
        iu, iv = self.inner
        g = uv[sel]
        if (np.abs(g[:, 0]).max() > iu - margin) or (np.abs(g[:, 1]).max() > iv - margin):
            return True                                          # does not fit between the walls
        if (P[sel, 2] < self.floor + margin).any():
            return True                                          # floor
        for (u0, u1), (v0, v1), (z0, z1) in self.boxes[5:]:     # corner posts
            inside = ((g[:, 0] > u0 - margin) & (g[:, 0] < u1 + margin) & (g[:, 1] > v0 - margin) & (g[:, 1] < v1 + margin))
            if inside.any():
                return True
        return False

    def contains(self, xy, shrink=0.0):
        uv = self.local(np.asarray(xy, float).reshape(-1, 2))
        return bool(np.all((np.abs(uv[:, 0]) <= self.inner[0] - shrink) & (np.abs(uv[:, 1]) <= self.inner[1] - shrink)))

    def finger_room(self, xy):
        """Clearance (mm) of a fingertip inside the basket from the walls and the corner posts."""
        uv = self.local(np.asarray(xy, float).reshape(1, 2))[0]
        cl = min(self.inner[0] - abs(uv[0]), self.inner[1] - abs(uv[1]))
        for (u0, u1), (v0, v1), _ in self.boxes[5:]:
            du = max(u0 - uv[0], 0, uv[0] - u1)
            dv = max(v0 - uv[1], 0, uv[1] - v1)
            cl = min(cl, float(np.hypot(du, dv)))
        return cl


# ---------------------------------------------------------------------- object geometry
def rect_poly(centre, long_dir, long, short):
    u = np.asarray(long_dir, float) / np.linalg.norm(long_dir)
    v = np.array([-u[1], u[0]])
    return np.array([centre + a * long / 2 * u + b * short / 2 * v for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1))])


def outside(pt, poly):
    """+ mm outside the polygon, − inside."""
    import cv2

    return -float(cv2.pointPolygonTest(np.asarray(poly, np.float32).reshape(-1, 1, 2), (float(pt[0]), float(pt[1])), True))


PLAN_BUDGET_S = 90.0        # a plan that takes longer is abandoned (the arm never hangs waiting); PC 3-25 s, DART ~3-5x slower


def _split(neighbours):
    """neighbours: footprint polygons, or (polygon, height mm) pairs → [(poly, height)] (height 0 = unknown/flat)."""
    out = []
    for n in neighbours:
        if isinstance(n, tuple):
            out.append((np.asarray(n[0], float), float(n[1])))
        else:
            out.append((np.asarray(n, float), 0.0))
    return out


def prisms_hit(P, prisms, margin=6.0):
    """True if any point (robot frame, mm) is inside a neighbour's block (footprint x height) grown by margin."""
    P = np.asarray(P, float).reshape(-1, 3)
    for poly, h in prisms:
        if h <= 0:
            continue
        low = P[P[:, 2] < h + margin]
        if not len(low):
            continue
        lo, hi = poly.min(0) - margin, poly.max(0) + margin
        near = low[(low[:, 0] > lo[0]) & (low[:, 0] < hi[0]) & (low[:, 1] > lo[1]) & (low[:, 1] < hi[1])]
        if any(outside(p[:2], poly) < margin for p in near):
            return True
    return False


class GraspPlanner:
    def __init__(self, ik: IK, objects_cfg):
        self.ik, self.arm, self.cfg = ik, ik.arm, objects_cfg
        self.g = objects_cfg["gripper"]

    # ---------------------------------------------------------------- 1. pose / height
    def infer_pose(self, cls, det):
        spec = self.cfg["objects"][cls]
        best, err = None, np.inf
        for name, p in spec["poses"].items():
            e = abs(p["long"] - det["long"]) + 1.5 * abs(p["short"] - det["short"])
            if e < err:
                best, err = (name, p), e
        return best

    # ---------------------------------------------------------------- fingertips
    def fingertips(self, q):
        t = self.arm.tcp(q)
        ld = self.arm.left_dir(q)
        half = self.g["opening_mm"] / 2
        return t[:2] + half * ld, t[:2] - half * ld, ld, t

    # ---------------------------------------------------------------- 2-4. plan
    def plan(self, cls, det, neighbours=(), basket: Basket | None = None, inside_basket=False):
        spec = self.cfg["objects"][cls]
        pose_name, pose = self.infer_pose(cls, det)
        neighbours = _split(neighbours)
        t_end = time.time() + PLAN_BUDGET_S
        self.prisms = neighbours
        tallest = max([h for _, h in neighbours] + [0.0])
        if pose["grasp"] == "none":
            raise GraspError(f"{cls} is lying '{pose_name}' ({pose['long']} x {pose['short']} mm): too wide for the "
                             f"gripper. Stand it on its edge.")
        H = float(pose["height"]) + (basket.floor if inside_basket else 0.0)
        floor_z = basket.floor if inside_basket else 0.0
        margin, pad = self.g["margin_mm"], self.g["pad_extra_mm"]
        c = np.asarray(det["centre"], float)
        long_dir = np.array([-det["close_dir"][1], det["close_dir"][0]])
        # the object's own outline: the model footprint, oriented as seen (union with the detected polygon)
        body = rect_poly(c, long_dir, pose["long"], pose["short"])
        cands = []
        if pose["grasp"] == "rim":
            ro, ri = spec["outer_diameter"] / 2, spec["inner_diameter"] / 2
            width = ro - ri
            for ang in np.radians(np.arange(0, 360, 30)):
                out = np.array([np.cos(ang), np.sin(ang)])
                cands.append((c + (ro + ri) / 2 * out, out, width, 0.0, ("ring", ro, ri, c)))
        else:
            width = float(pose["short"])
            span = max(0.0, pose["long"] / 2 - 12)
            for off in (0.0, 0.15, -0.15, 0.3, -0.3):
                if abs(off) * pose["long"] > span:
                    continue
                cands.append((c + off * pose["long"] * long_dir, np.asarray(det["close_dir"], float), width, abs(off),
                              ("rect", body)))
        if width > self.g["opening_mm"] - 2 * margin - pad:
            raise GraspError(f"{cls}: {width:.0f} mm across does not fit in the {self.g['opening_mm']} mm gripper with margins")
        depth = self.g["finger_depth_mm"]
        z_lo = max(floor_z + 10.0, floor_z + H - depth + 8.0)      # palm stays 8 mm over the top
        z_hi = max(z_lo, floor_z + float(pose['height']) * 0.6)
        heights = {round(z_lo, 1), round((z_lo + z_hi) / 2, 1), round(z_hi, 1)}
        # flat objects (z_lo == z_hi): a bit higher too, still below their top (a tilted claw's low fingertip)
        heights |= {round(z_lo + d, 1) for d in (2.0, 4.0) if z_lo + d <= floor_z + float(pose['height']) - 1.0}
        heights = sorted(heights)
        best, best_score, why = None, np.inf, "no candidate"
        for aim, cdir, w, off, shape in cands:
            for z in heights:
                if time.time() > t_end:
                    raise GraspError(f"{cls}: no plan found in {PLAN_BUDGET_S:.0f} s")
                try:
                    q = self.ik.solve(aim[0], aim[1], z, closing_dir=cdir, clearance=2.0 + floor_z)
                except IKError as e:
                    why = str(e)
                    continue
                alts = [q]
                q2 = q.copy()                                       # the other finger order
                q2[4] += np.pi if q[4] < 0 else -np.pi
                if self.arm.q_min[4] <= q2[4] <= self.arm.q_max[4]:
                    alts.append(q2)
                for qq in alts:
                    res = self._evaluate(qq, shape, neighbours, basket, margin, pad)
                    if res is None:
                        why = "fingers / basket"
                        continue
                    cl, cr = res
                    ok, reason, load = self.ik.check(qq, 2.0 + floor_z)
                    if not ok:
                        why = reason
                        continue
                    score = (60 * off + 0.5 * abs((cl - margin - pad) - (cr - margin)) + load.max()
                             + 0.15 * self.ik._limit_penalty(qq) + 0.05 * abs(self.arm.tilt_deg(qq))
                             + 0.08 * abs(z - (floor_z + 0.45 * float(pose['height']))))   # hold it near mid-height
                    if score < best_score:
                        best, best_score = (qq, z, w, cl, cr, off), score
        if best is None:
            raise GraspError(f"{cls}: no safe grasp ({why})")
        q, z, w, cl, cr, off = best
        gap = max(0.0, w - spec.get("grip_mm", 2))
        servo = self.g["servo_open"] + (self.g["opening_mm"] - gap) / self.g["opening_mm"] * (self.g["servo_closed"] - self.g["servo_open"])
        t = self.arm.tcp(q)
        # lift until the object's bottom clears the basket wall and the tallest neighbour
        # (a tall object far away may not go that high: lift less, the way to the basket is checked anyway)
        want = max(60.0, (basket.H - floor_z + 25.0) if basket is not None else 60.0, tallest - floor_z + 20.0)
        q_up = None
        for up in sorted({want, max(40.0, tallest - floor_z + 20.0), 40.0}, reverse=True):
            if up > want:
                continue
            try:
                q_up = self.ik.solve(t[0], t[1], z + up, closing_dir=self.arm.left_dir(q), clearance=5.0)
                break
            except IKError as e:
                why = str(e)
        if q_up is None:
            raise GraspError(f"{cls}: cannot lift it ({why})")
        return {"cls": cls, "pose": pose_name, "height": float(pose["height"]), "q": q, "z": z, "q_up": q_up,
                "grip": float(min(servo, self.g["max_close"])), "clear_left": cl, "clear_right": cr, "offset": off,
                "hang": z - floor_z,                                # object bottom is this far below the TCP
                "tallest": tallest}

    def _evaluate(self, q, shape, neighbours, basket, margin, pad):
        """(left, right) fingertip clearances from the object, or None if a finger is too close to
        it, to a neighbour or to the basket (or the claw hits the basket)."""
        tl, tr, _, _ = self.fingertips(q)
        clear = []
        for tip in (tl, tr):
            if shape[0] == "rect":
                clear.append(outside(tip, shape[1]))
            else:                                   # ring: + outside the outer edge or inside the hole
                _, ro, ri, centre = shape
                d = float(np.linalg.norm(tip - centre))
                clear.append(ri - d if d < ri else (d - ro if d > ro else -min(d - ri, ro - d)))
        cl, cr = clear
        if cl < margin + pad or cr < margin:
            return None
        for n, _ in neighbours:
            if min(outside(tl, n), outside(tr, n)) < margin:
                return None
        if prisms_hit(self.arm.surface_points(q), neighbours, margin):
            return None
        if basket is not None:
            if basket.hits(self.arm.surface_points(q), margin=4.0):
                return None
            for tip in (tl, tr):
                if basket.contains(tip) and basket.finger_room(tip) < margin:
                    return None
        return cl, cr


def plan_release_in_basket(planner: GraspPlanner, grasp, basket: Basket, obj_long):
    """Carry over the wall, then go down INSIDE the basket as low as is safe and release there.
    The object's long side goes along the basket's long side (fingers close across the short one)."""
    ik, arm, g = planner.ik, planner.arm, planner.g
    hang = grasp["hang"]                                   # object bottom below the TCP
    room_u = basket.inner[0] - obj_long / 2
    if room_u < 0:
        raise GraspError("the object is longer than the basket")
    z_over = max(basket.H, grasp.get("tallest", 0.0)) + 15.0 + hang    # object bottom 15 mm over the wall / tallest neighbour
    prisms = getattr(planner, "prisms", [])
    best = None
    t_end = time.time() + PLAN_BUDGET_S
    for du in (0.0, 0.25 * room_u, -0.25 * room_u):        # centre first
        if time.time() > t_end:
            raise GraspError(f"no way into the basket found in {PLAN_BUDGET_S:.0f} s")
        p = basket.c + du * basket.u
        try:
            q_over = ik.solve(p[0], p[1], z_over, closing_dir=basket.v, clearance=basket.H + 8)
        except IKError:
            continue
        if basket.hits(arm.surface_points(q_over), 4.0) or prisms_hit(arm.surface_points(q_over), prisms):
            continue
        # carrying over: from the lift pose to over the basket, clear of the other objects
        q_up = grasp["q_up"]
        def carried(qq):                                   # claw + the object hanging below the TCP
            tcp = arm.tcp(qq)
            hold = tcp - np.outer(np.linspace(0, hang, 6), [0, 0, 1])
            return np.vstack([arm.surface_points(qq), hold])
        path = [carried(q_up + s * (q_over - q_up)) for s in np.linspace(0.1, 0.9, 9)]
        if any(prisms_hit(P, prisms) or basket.hits(P, 4.0) for P in path):
            continue
        for bottom in (basket.floor + 12, basket.floor + 25, basket.floor + 40, basket.H - 15, basket.H + 10):
            z = bottom + hang
            try:
                q_drop = ik.solve(p[0], p[1], z, closing_dir=basket.v, clearance=basket.floor + 3)
            except IKError:
                continue
            tl, tr, _, _ = planner.fingertips(q_drop)
            inside_ok = all(basket.finger_room(t) >= g["margin_mm"] for t in (tl, tr)) if bottom < basket.H else True
            if not inside_ok or basket.hits(arm.surface_points(q_drop), 4.0):
                continue
            # the whole way down (the motion interpolates the joints between the two poses)
            if any(basket.hits(arm.surface_points(q_over + s * (q_drop - q_over)), 4.0) for s in np.linspace(0.1, 0.9, 9)):
                continue
            best = (q_over, q_drop, bottom)
            break
        if best:
            break
    if best is None:
        raise GraspError("no safe way to put it in the basket (reach, walls)")
    return {"q_over": best[0], "q_drop": best[1], "fall_mm": best[2] - basket.floor}


def plan_release_on_table(planner: GraspPlanner, grasp, spot, closing_dir):
    ik = planner.ik
    hang = grasp["hang"]
    q_over = ik.solve(spot[0], spot[1], hang + 60, closing_dir=closing_dir, clearance=5)
    q_down = ik.solve(spot[0], spot[1], hang + 3, closing_dir=closing_dir, clearance=2)
    return {"q_over": q_over, "q_drop": q_down, "fall_mm": 3.0}
