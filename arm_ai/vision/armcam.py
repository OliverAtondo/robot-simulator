"""Client for the ArmCam iPhone app (ios/ArmCam): HTTP, standard library only (+ OpenCV to decode).

    cam = ArmCamClient("http://192.168.1.50:8080")
    cam.status(); cam.intrinsics(); cam.lock()
    img, meta = cam.snapshot()            # full-res BGR image + headers (timestamp, lens, lock)
    for img, ts_ns in cam.stream(fps=15): ...

The MJPEG stream is parsed here (no FFmpeg): each part carries X-Timestamp-Ns.
"""

from __future__ import annotations

import json
import urllib.request

import numpy as np

BOUNDARY = b"--armcamframe"


class ArmCamClient:
    def __init__(self, url: str, timeout: float = 5.0):
        self.url = url.rstrip("/")
        if not self.url.startswith("http"):
            self.url = "http://" + self.url
        self.timeout = timeout

    # ---------------------------------------------------------------- JSON endpoints
    def _json(self, path: str, method: str = "GET") -> dict:
        req = urllib.request.Request(self.url + path, method=method, data=b"" if method == "POST" else None)
        with urllib.request.urlopen(req, timeout=self.timeout) as r:
            return json.loads(r.read())

    def status(self) -> dict:
        return self._json("/status")

    def intrinsics(self) -> dict:
        return self._json("/intrinsics")

    def lock(self) -> dict:
        return self._json("/lock", "POST")

    def unlock(self) -> dict:
        return self._json("/unlock", "POST")

    def set_fps(self, fps: int) -> dict:
        return self._json(f"/fps?value={int(fps)}", "POST")

    # ---------------------------------------------------------------- images
    def snapshot(self, quality: float = 0.95) -> tuple[np.ndarray, dict]:
        """JPEG of the NEXT frame at full resolution, decoded to BGR, + its headers."""
        import cv2

        with urllib.request.urlopen(f"{self.url}/snapshot?quality={quality}", timeout=self.timeout) as r:
            data = r.read()
            meta = {k.lower(): v for k, v in r.headers.items() if k.lower().startswith("x-")}
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            raise RuntimeError("could not decode the snapshot")
        meta["jpeg_bytes"] = len(data)
        return img, meta

    def stream(self, fps: float = 15, width: int = 1280, quality: float = 0.6, decode: bool = True):
        """Yields (BGR image or JPEG bytes, timestamp_ns) forever. Close the generator to stop."""
        import cv2

        url = f"{self.url}/stream?fps={fps}&width={width}&quality={quality}"
        with urllib.request.urlopen(url, timeout=self.timeout) as r:
            while True:
                line = r.readline()
                if not line:
                    return
                if not line.startswith(BOUNDARY):
                    continue
                headers = {}
                while True:
                    h = r.readline().strip()
                    if not h:
                        break
                    k, _, v = h.decode(errors="ignore").partition(":")
                    headers[k.strip().lower()] = v.strip()
                n = int(headers.get("content-length", 0))
                jpeg = r.read(n)
                ts = int(headers.get("x-timestamp-ns", 0))
                if decode:
                    img = cv2.imdecode(np.frombuffer(jpeg, np.uint8), cv2.IMREAD_COLOR)
                    if img is not None:
                        yield img, ts
                else:
                    yield jpeg, ts


def intrinsics_matrix(info: dict) -> np.ndarray | None:
    """3x3 K from /intrinsics (None if iOS did not report it)."""
    return np.array(info["K"], dtype=float) if info.get("available") and "K" in info else None
