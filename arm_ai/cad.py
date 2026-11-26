"""Mesh utilities for the Fusion 360 → STL → MuJoCo workflow (numpy only).

Meshes are handled as triangle arrays of shape (n, 3, 3).
"""

from __future__ import annotations

import struct
from pathlib import Path

import numpy as np

UNIT_SCALE = {"mm": 1e-3, "cm": 1e-2, "m": 1.0, "in": 0.0254}


# ---------------------------------------------------------------------- STL I/O
def read_stl(path: str | Path) -> np.ndarray:
    raw = Path(path).read_bytes()
    if len(raw) >= 84:
        n = struct.unpack_from("<I", raw, 80)[0]
        if 84 + 50 * n == len(raw):  # binary (even if the header says "solid")
            rec = np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
            return np.frombuffer(raw, dtype=rec, count=n, offset=84)["v"].astype(np.float64)
    verts = [
        [float(x) for x in line.split()[1:4]]
        for line in raw.decode("ascii", errors="ignore").splitlines()
        if line.strip().startswith("vertex")
    ]
    if not verts or len(verts) % 3:
        raise ValueError(f"Invalid or empty STL: {path}")
    return np.asarray(verts, dtype=np.float64).reshape(-1, 3, 3)


def write_stl(path: str | Path, tris: np.ndarray) -> None:
    tris = np.asarray(tris, dtype=np.float32)
    normals = np.cross(tris[:, 1] - tris[:, 0], tris[:, 2] - tris[:, 0])
    norm = np.linalg.norm(normals, axis=1, keepdims=True)
    normals = np.divide(normals, norm, out=np.zeros_like(normals), where=norm > 0)
    rec = np.zeros(len(tris), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("attr", "<u2")])
    rec["n"], rec["v"] = normals, tris
    with open(path, "wb") as f:
        f.write(b"arm_ai binary STL".ljust(80, b"\0"))
        f.write(struct.pack("<I", len(tris)))
        f.write(rec.tobytes())


# ---------------------------------------------------------------------- transforms
def up_axis_rotation(up_axis: str) -> np.ndarray:
    """Rotation that maps the CAD 'up' axis to MuJoCo's +Z."""
    up_axis = up_axis.lower()
    if up_axis == "z":
        return np.eye(3)
    if up_axis == "y":  # Fusion/SolidWorks default: (x, y, z) -> (x, -z, y)
        return np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=float)
    raise ValueError("up_axis must be 'y' or 'z'")


# ---------------------------------------------------------------------- mass properties
def mass_properties(tris: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Volume, center of mass and inertia tensor (density 1, about the CoM).

    Signed-tetrahedra method; exact for closed meshes.
    """
    a, b, c = tris[:, 0], tris[:, 1], tris[:, 2]
    det = np.einsum("ij,ij->i", a, np.cross(b, c))
    vol = det.sum() / 6.0
    if abs(vol) < 1e-18:
        return 0.0, tris.reshape(-1, 3).mean(0), np.zeros((3, 3))
    com = (det[:, None] * (a + b + c)).sum(0) / (24.0 * vol)
    # Second-moment covariance: ∫ x xᵀ dV
    canon = np.array([[2, 1, 1], [1, 2, 1], [1, 1, 2]]) / 120.0
    A = np.stack([a, b, c], axis=2)  # columns = vertices
    C = np.einsum("n,nij,jk,nlk->il", det, A, canon, A)
    if vol < 0:  # inverted normals
        vol, C = -vol, -C
    C = C - vol * np.outer(com, com)
    inertia = np.trace(C) * np.eye(3) - C
    return float(vol), com, inertia


def box_mass_properties(tris: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    """Fallback for open meshes: solid bounding box."""
    pts = tris.reshape(-1, 3)
    lo, hi = pts.min(0), pts.max(0)
    size = np.maximum(hi - lo, 1e-6)
    vol = float(np.prod(size))
    x2, y2, z2 = size**2
    inertia = vol / 12.0 * np.diag([y2 + z2, x2 + z2, x2 + y2])
    return vol, (lo + hi) / 2, inertia


def robust_mass_properties(tris: np.ndarray) -> tuple[float, np.ndarray, np.ndarray]:
    vol, com, inertia = mass_properties(tris)
    box_vol = box_mass_properties(tris)[0]
    eig = np.linalg.eigvalsh(inertia) if vol > 0 else np.array([-1.0])
    # If the mesh is not closed the volume is nonsense → use the bounding box.
    if vol <= 1e-3 * box_vol or vol > 1.01 * box_vol or eig.min() <= 0:
        return box_mass_properties(tris)
    return vol, com, inertia


def combine_mass_properties(parts: list[tuple[float, np.ndarray, np.ndarray]]):
    """Combine (mass, com, inertia_about_com) using the parallel-axis theorem."""
    m = sum(p[0] for p in parts)
    com = sum(p[0] * p[1] for p in parts) / m
    inertia = np.zeros((3, 3))
    for mi, ci, Ii in parts:
        r = ci - com
        inertia += Ii + mi * (np.dot(r, r) * np.eye(3) - np.outer(r, r))
    return m, com, inertia


# ---------------------------------------------------------------------- simplification
def simplify(tris: np.ndarray, voxel: float) -> np.ndarray:
    """Vertex-clustering simplification on a grid of size `voxel`."""
    if voxel <= 0 or len(tris) == 0:
        return tris
    pts = tris.reshape(-1, 3)
    cells = np.floor(pts / voxel).astype(np.int64)
    _, idx, inv = np.unique(cells, axis=0, return_index=True, return_inverse=True)
    inv = inv.reshape(-1)
    sums = np.zeros((len(idx), 3))
    np.add.at(sums, inv, pts)
    reps = sums / np.bincount(inv)[:, None]
    faces = inv.reshape(-1, 3)
    ok = (faces[:, 0] != faces[:, 1]) & (faces[:, 1] != faces[:, 2]) & (faces[:, 0] != faces[:, 2])
    faces = faces[ok]
    _, keep = np.unique(np.sort(faces, axis=1), axis=0, return_index=True)
    faces = faces[np.sort(keep)]
    return reps[faces]
