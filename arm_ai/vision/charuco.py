"""Lens (intrinsic) calibration with a ChArUco board.

Why: the camera model K (focal length fx, fy and image center cx, cy, in pixels) plus the lens
distortion is what turns a pixel into a 3-D ray. Every later step (camera pose, pixel → mm,
object height correction) multiplies its errors by how wrong K is. A ChArUco board is a
chessboard whose white squares carry ArUco markers: corners are found even when the board is
partly out of the image or tilted, and every corner knows its own id.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from arm_ai.vision.pdf import PAPERS_MM, PdfPage


@dataclass
class BoardSpec:
    squares_x: int = 11
    squares_y: int = 8
    square_mm: float = 20.0
    marker_mm: float = 15.0
    dictionary: str = "DICT_5X5_100"

    @classmethod
    def from_cfg(cls, cfg: dict, square_mm: float | None = None) -> "BoardSpec":
        c = dict(cfg.get("charuco", {}))
        spec = cls(**{k: c[k] for k in ("squares_x", "squares_y", "square_mm", "marker_mm", "dictionary") if k in c})
        if square_mm:                 # measured on the print: scale the markers with it
            spec.marker_mm *= square_mm / spec.square_mm
            spec.square_mm = square_mm
        return spec

    @property
    def size_mm(self) -> tuple[float, float]:
        return self.squares_x * self.square_mm, self.squares_y * self.square_mm

    def board(self):
        import cv2

        d = cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, self.dictionary))
        return cv2.aruco.CharucoBoard((self.squares_x, self.squares_y), self.square_mm, self.marker_mm, d)

    def as_dict(self) -> dict:
        return {"squares_x": self.squares_x, "squares_y": self.squares_y, "square_mm": round(self.square_mm, 3),
                "marker_mm": round(self.marker_mm, 3), "dictionary": self.dictionary}


def board_pdf(spec: BoardSpec, path: str | Path, paper: str = "letter", px_per_mm: int = 20) -> Path:
    """Printable board at real size (landscape), with a 100 mm check ruler."""
    W, H = PAPERS_MM[paper]
    bw, bh = spec.size_mm
    margin = 10.0
    if bw > W - 2 * margin or bh > H - 2 * margin - 14:
        raise ValueError(f"a {bw:.0f}x{bh:.0f} mm board does not fit on {paper}: use a bigger paper "
                         f"(--paper tabloid / a3) or fewer / smaller squares in config/vision.yaml")
    img = spec.board().generateImage((int(round(bw * px_per_mm)), int(round(bh * px_per_mm))), marginSize=0)
    page = PdfPage(W, H)
    x0, y0 = (W - bw) / 2, margin
    page.image(img, x0, y0, bw, bh)
    y = y0 + bh + 6
    page.text(x0, y, f"ChArUco {spec.squares_x}x{spec.squares_y}, cuadro {spec.square_mm:g} mm, marcador "
                     f"{spec.marker_mm:g} mm, {spec.dictionary}. Pégalo PLANO sobre algo rígido (cartón, vidrio).", 8)
    page.ruler(x0, y + 7, 100)
    page.save(path)
    return Path(path)


# ---------------------------------------------------------------------------- detection
@dataclass
class BoardView:
    corners: np.ndarray        # (N, 2) px, ChArUco inner corners
    ids: np.ndarray            # (N,)
    sharpness: float
    image_size: tuple[int, int]
    tilt_deg: float = float("nan")     # board tilt vs. the camera axis (needs a rough K)

    @property
    def n(self) -> int:
        return len(self.ids)

    def center(self) -> np.ndarray:
        return self.corners.mean(axis=0)

    def spread(self) -> float:
        """Rough size of the board in the image (px)."""
        return float(np.sqrt(np.prod(self.corners.max(0) - self.corners.min(0))))


class BoardDetector:
    def __init__(self, spec: BoardSpec, K_guess: np.ndarray | None = None, guess_width: int | None = None):
        """K_guess: rough intrinsics (e.g. the one iOS reports, for images guess_width wide) used
        only to measure each view's tilt."""
        import cv2

        self.spec = spec
        self.K_guess = None if K_guess is None else np.asarray(K_guess, float)
        self.guess_width = guess_width
        self.board = spec.board()
        params = cv2.aruco.DetectorParameters()
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        cparams = cv2.aruco.CharucoParameters()
        cparams.tryRefineMarkers = True
        self.det = cv2.aruco.CharucoDetector(self.board, cparams, params)

    def detect(self, image, min_corners: int = 8) -> BoardView | None:
        import cv2

        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY) if image.ndim == 3 else image
        cc, ci, _mc, _mi = self.det.detectBoard(gray)
        if ci is None or len(ci) < min_corners:
            return None
        corners = cc.reshape(-1, 2).astype(np.float64)
        v = BoardView(corners, ci.ravel().astype(int), sharpness(gray, corners), (gray.shape[1], gray.shape[0]))
        if self.K_guess is not None and v.n >= 6:
            o, i = self.board.matchImagePoints(cc, ci)
            Kg = self.K_guess.copy()
            Kg[:2] *= gray.shape[1] / (self.guess_width or gray.shape[1])     # stream vs full-res
            ok, rv, _tv = cv2.solvePnP(o, i, Kg, None)
            if ok:
                v.tilt_deg = float(np.degrees(np.arccos(abs(cv2.Rodrigues(rv)[0][2, 2]))))
        return v


def sharpness(gray: np.ndarray, corners: np.ndarray | None = None) -> float:
    """Edge sharpness in 1/px: strongest gradients divided by the contrast (≈ 1 / edge width).

    Measured separately along x and y and the WORSE one is returned: motion blur only smears
    edges across the motion, so the sharp direction would hide it. Normalizing by contrast
    makes it independent of lighting; the light smoothing first keeps sensor noise (high ISO)
    from looking like sharp edges. Synthetic reference: sharp ≈ 0.35, blur σ 1.5 px ≈ 0.22.
    """
    import cv2

    if corners is not None and len(corners):
        x0, y0 = np.maximum(corners.min(0) - 20, 0).astype(int)
        x1, y1 = np.minimum(corners.max(0) + 20, [gray.shape[1] - 1, gray.shape[0] - 1]).astype(int)
        gray = gray[y0:y1 + 1, x0:x1 + 1]
    g = cv2.GaussianBlur(gray.astype(np.float32), (3, 3), 0.8)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=3) / 8
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=3) / 8
    lo, hi = np.percentile(g, [5, 95])
    c = max(hi - lo, 1.0)
    return float(min(np.percentile(np.abs(gx), 99.5), np.percentile(np.abs(gy), 99.5)) / c)


# ---------------------------------------------------------------------------- capture guidance
@dataclass
class CaptureSet:
    """Accepted views + the rules that keep them useful (sharp, enough corners, varied)."""
    min_sharpness: float = 0.15        # absolute floor; also relative to the views kept (below)
    relative_sharpness: float = 0.75   # reject < 75 % of the median sharpness already accepted
    min_corners: int = 12
    views: list[BoardView] = field(default_factory=list)
    grid: tuple[int, int] = (4, 3)
    tilt_min_deg: float = 20.0       # a view counts as "tilted" above this
    tilted_frac: float = 0.35        # at least this share of the views must be tilted

    def check(self, v: BoardView | None) -> str | None:
        """None if v is acceptable, otherwise the reason in plain words."""
        if v is None:
            return "no veo el tablero"
        if v.n < self.min_corners:
            return f"solo {v.n} esquinas (mínimo {self.min_corners}): acércalo o muéstralo completo"
        limit = self.sharpness_limit()
        if v.sharpness < limit:
            return f"borrosa (nitidez {v.sharpness:.2f} < {limit:.2f}): quédate quieto"
        for u in self.views:          # nearly the same view as one we already have
            same_place = np.linalg.norm(u.center() - v.center()) < 0.06 * v.image_size[0]
            same_size = abs(u.spread() - v.spread()) < 0.1 * u.spread()
            same_tilt = abs(self.tilt_of(u) - self.tilt_of(v)) < 8
            if same_place and same_size and same_tilt:
                return "igual a una foto anterior: muévelo o inclínalo"
        flat = len(self.views) - self.n_tilted()
        if self.tilt_of(v) < self.tilt_min_deg and flat >= max(8, len(self.views) + 1 - self.tilted_needed()):
            return f"ya hay {flat} fotos planas: ahora INCLÍNALO más de {self.tilt_min_deg:.0f}°"
        return None

    def tilt_of(self, v: BoardView) -> float:
        return v.tilt_deg if np.isfinite(v.tilt_deg) else 60.0 * abs(_skew(v))

    def n_tilted(self) -> int:
        return sum(self.tilt_of(v) >= self.tilt_min_deg for v in self.views)

    def tilted_needed(self, min_views: int = 15) -> int:
        return int(np.ceil(self.tilted_frac * max(len(self.views), min_views)))

    def ready(self, min_views: int = 15) -> str | None:
        """None when there are enough views to calibrate, otherwise what is missing."""
        if len(self.views) < min_views:
            return f"faltan fotos: {len(self.views)}/{min_views}"
        if self.n_tilted() < self.tilted_needed(min_views):
            return (f"faltan fotos INCLINADAS: {self.n_tilted()}/{self.tilted_needed(min_views)} "
                    f"con más de {self.tilt_min_deg:.0f}°. Levanta una orilla (libro) y gira el tablero")
        return None

    def sharpness_limit(self) -> float:
        if len(self.views) < 5:
            return self.min_sharpness
        return max(self.min_sharpness, self.relative_sharpness * float(np.median([u.sharpness for u in self.views])))

    def add(self, v: BoardView) -> None:
        self.views.append(v)

    def coverage(self, image_size) -> np.ndarray:
        """Grid cells (rows x cols) the accepted corners have covered."""
        gx, gy = self.grid
        cov = np.zeros((gy, gx), bool)
        for v in self.views:
            cols = np.clip((v.corners[:, 0] / image_size[0] * gx).astype(int), 0, gx - 1)
            rows = np.clip((v.corners[:, 1] / image_size[1] * gy).astype(int), 0, gy - 1)
            cov[rows, cols] = True
        return cov

    def advice(self, image_size) -> str:
        n = len(self.views)
        cov = self.coverage(image_size)
        if n >= 6 and not cov.all():
            names = {0: "arriba", 1: "centro", 2: "abajo"}
            r, c = np.argwhere(~cov)[0]
            side = "izquierda" if c < self.grid[0] / 2 else "derecha"
            return f"falta cubrir {names.get(int(r), '')} {side} de la imagen"
        need = self.tilted_needed()
        if self.n_tilted() < need and n >= 4:
            return f"inclinadas {self.n_tilted()}/{need}: levanta una orilla 25-40° (en varias direcciones)"
        if n < 20:
            return f"{n}/20 fotos: mueve el tablero a otra zona o ángulo"
        return f"{n} fotos: ya puedes calibrar (ENTER), 25-30 es mejor"


def _skew(v: BoardView) -> float:
    """Perspective of the board in the image: 0 = seen straight on, larger = more tilted."""
    c = v.corners
    w = c[:, 0].max() - c[:, 0].min()
    h = c[:, 1].max() - c[:, 1].min()
    if w < 1 or h < 1:
        return 0.0
    left = c[c[:, 0] < c[:, 0].min() + 0.15 * w]
    right = c[c[:, 0] > c[:, 0].max() - 0.15 * w]
    if len(left) < 2 or len(right) < 2:
        return 0.0
    hl = np.ptp(left[:, 1])
    hr = np.ptp(right[:, 1])
    return float((hl - hr) / max(hl, hr, 1.0))


# ---------------------------------------------------------------------------- calibration
@dataclass
class Calibration:
    K: np.ndarray
    dist: np.ndarray
    rms: float
    image_size: tuple[int, int]
    per_view_rms: np.ndarray
    std: dict
    used: int
    dropped: int


def calibrate(spec: BoardSpec, views: list[BoardView], drop_outliers: bool = True) -> Calibration:
    """cv2.calibrateCamera on the ChArUco corners; views with an error much larger than the
    rest (bad detection, the board bent) are dropped once and the calibration repeated."""
    import cv2

    board = spec.board()
    size = views[0].image_size

    def run(vs):
        obj, img = [], []
        for v in vs:
            o, i = board.matchImagePoints(v.corners.reshape(-1, 1, 2).astype(np.float32), v.ids.reshape(-1, 1))
            obj.append(o.astype(np.float32))
            img.append(i.astype(np.float32))
        flags = cv2.CALIB_FIX_K3 if len(vs) < 15 else 0      # few views: k3 only adds noise
        crit = (cv2.TERM_CRITERIA_COUNT + cv2.TERM_CRITERIA_EPS, 100, 1e-9)
        rms, K, dist, _r, _t, std_in, _std_ex, per_view = cv2.calibrateCameraExtended(
            obj, img, size, None, None, flags=flags, criteria=crit)
        return rms, K, dist, std_in.ravel(), per_view.ravel()

    rms, K, dist, std_in, per_view = run(views)
    dropped = 0
    if drop_outliers and len(views) > 10:
        limit = max(2.5 * np.median(per_view), 0.8)
        keep = [v for v, e in zip(views, per_view) if e <= limit]
        if len(keep) >= 10 and len(keep) < len(views):
            dropped = len(views) - len(keep)
            views = keep
            rms, K, dist, std_in, per_view = run(views)
    std = {"fx": float(std_in[0]), "fy": float(std_in[1]), "cx": float(std_in[2]), "cy": float(std_in[3])}
    return Calibration(K, dist.ravel(), float(rms), size, per_view, std, len(views), dropped)


def compare_with_ios(cal: Calibration, ios: dict | None) -> dict | None:
    """Differences against the matrix iOS reports (scaled if the resolutions differ)."""
    if not ios or not ios.get("available") or "K" not in ios:
        return None
    Ki = np.array(ios["K"], float)
    iw, ih = ios.get("image_size", cal.image_size)
    s = cal.image_size[0] / iw
    Ki[:2] *= s
    K = cal.K
    return {
        "ios_K": Ki.round(3).tolist(),
        "fx_diff_pct": float(100 * (K[0, 0] - Ki[0, 0]) / Ki[0, 0]),
        "fy_diff_pct": float(100 * (K[1, 1] - Ki[1, 1]) / Ki[1, 1]),
        "cx_diff_px": float(K[0, 2] - Ki[0, 2]),
        "cy_diff_px": float(K[1, 2] - Ki[1, 2]),
        "ios_lens_position": ios.get("lens_position"),
    }


def save_camera_yaml(path: str | Path, cal: Calibration, spec: BoardSpec, source: str,
                     ios_cmp: dict | None = None, meta: dict | None = None) -> None:
    import yaml

    d = {
        "# written by": "scripts/calibrate_intrinsics.py: do not edit by hand",
        "date": time.strftime("%Y-%m-%d %H:%M:%S"),
        "source": source,
        "image_size": [int(cal.image_size[0]), int(cal.image_size[1])],
        "rms_px": round(cal.rms, 4),
        "views_used": cal.used,
        "views_dropped": cal.dropped,
        "K": np.asarray(cal.K).round(4).tolist(),
        "dist": np.asarray(cal.dist).round(6).tolist(),     # k1 k2 p1 p2 k3 (OpenCV order)
        "std_px": {k: round(v, 3) for k, v in cal.std.items()},
        "board": spec.as_dict(),
    }
    if meta:
        d["capture"] = meta
    if ios_cmp:
        d["ios_comparison"] = ios_cmp
    Path(path).write_text(yaml.safe_dump(d, sort_keys=False, allow_unicode=True))


def load_camera_yaml(path: str | Path) -> tuple[np.ndarray, np.ndarray, tuple[int, int]]:
    import yaml

    d = yaml.safe_load(Path(path).read_text())
    return np.array(d["K"], float), np.array(d["dist"], float).ravel(), tuple(d["image_size"])
