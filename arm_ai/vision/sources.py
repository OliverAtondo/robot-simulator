"""Camera sources behind one interface, so every tool works with the iPhone OR a webcam.

    src = open_source("armcam")              # ArmCam iPhone app, found on the Wi-Fi (Bonjour)
    src = open_source("http://192.168.1.214:8080")
    src = open_source("0")                   # webcam / Continuity Camera by OpenCV index
    frame = src.read()                       # latest frame (BGR), never a stale buffered one
    img, meta = src.snapshot()               # best still: ArmCam = full-res /snapshot
    src.close()

Both sources keep reading in a background thread and only keep the newest frame, so a
slow consumer never sees old images (no latency build-up).
"""

from __future__ import annotations

import re
import socket
import subprocess
import threading
import time

import numpy as np

from arm_ai.vision.armcam import ArmCamClient


class FrameSource:
    name = "?"
    can_lock = False        # focus / exposure lock available (ArmCam: yes; webcam: unreliable)

    def __init__(self):
        self._frame: np.ndarray | None = None
        self._ts = 0.0
        self._cond = threading.Condition()
        self._stop = False
        self._error: Exception | None = None
        self._thread = threading.Thread(target=self._run, daemon=True)

    def _publish(self, frame):
        with self._cond:
            self._frame, self._ts = frame, time.time()
            self._cond.notify_all()

    def read(self, timeout: float = 5.0, newer_than: float | None = None) -> np.ndarray:
        """Newest frame. newer_than: wait for a frame that arrived after that time.time()."""
        t_end = time.time() + timeout
        with self._cond:
            while self._frame is None or (newer_than is not None and self._ts <= newer_than):
                if self._error:
                    raise RuntimeError(f"{self.name}: {self._error}")
                left = t_end - time.time()
                if left <= 0:
                    raise TimeoutError(f"{self.name}: no frame in {timeout} s")
                self._cond.wait(left)
            return self._frame.copy()

    def snapshot(self) -> tuple[np.ndarray, dict]:
        return self.read(newer_than=time.time()), {"source": self.name}

    def ios_intrinsics(self) -> dict | None:
        return None

    def lock_state(self) -> str | None:
        """'locked' / 'partial' / 'unlocked', or None if this camera cannot be locked."""
        return None

    def lock(self) -> dict:
        raise RuntimeError(f"{self.name}: focus / exposure lock not available")

    def close(self):
        self._stop = True

    def _run(self):
        raise NotImplementedError


class ArmCamSource(FrameSource):
    can_lock = True

    def __init__(self, url: str, stream_fps: float = 15, stream_width: int = 1280):
        super().__init__()
        self.client = ArmCamClient(url)
        self.name = f"ArmCam {self.client.url}"
        self.stream_fps, self.stream_width = stream_fps, stream_width
        self.status = self.client.status()          # fails fast if the phone is not there
        self._thread.start()

    def _run(self):
        while not self._stop:
            try:
                gen = self.client.stream(fps=self.stream_fps, width=self.stream_width)
                for frame, _ts in gen:
                    if self._stop:
                        gen.close()
                        return
                    self._publish(frame)
            except Exception:        # reconnect (phone locked, Wi-Fi hiccup); read() times out meanwhile
                time.sleep(1.0)

    def snapshot(self) -> tuple[np.ndarray, dict]:
        """Full resolution (1920x1080) still of the NEXT frame + its headers."""
        img, meta = self.client.snapshot()
        meta["source"] = self.name
        return img, meta

    def ios_intrinsics(self) -> dict | None:
        try:
            return self.client.intrinsics()
        except Exception:
            return None

    def lock_state(self) -> str | None:
        return self.client.status().get("lock")

    def lock(self) -> dict:
        return self.client.lock()


class WebcamSource(FrameSource):
    """OpenCV camera index (USB webcam, or the iPhone as Continuity Camera on macOS)."""

    def __init__(self, index: int, width: int = 1920, height: int = 1080, uvc_ids=(1133, 2194)):
        super().__init__()
        import cv2

        api = cv2.CAP_AVFOUNDATION if hasattr(cv2, "CAP_AVFOUNDATION") else cv2.CAP_ANY
        self.cap = cv2.VideoCapture(index, api)
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise RuntimeError(f"camera {index} could not be opened (try another index: 0, 1, 2...)")
        self.name = f"webcam {index}"
        # OpenCV cannot turn autofocus off on macOS; UVC controls through tools/uvc_ctl can
        # (Logitech C920 ids by default; other cameras: pass uvc_ids or lock them by hand).
        self.uvc = None
        if uvc_ids:
            try:
                from arm_ai.vision.uvc import UVCCamera

                self.uvc = UVCCamera(*uvc_ids)
                self.uvc.status()
                self.can_lock = True
            except Exception:
                self.uvc = None
        self._thread.start()

    def lock_state(self) -> str | None:
        return self.uvc.status()["lock"] if self.uvc else None

    def lock(self) -> dict:
        if not self.uvc:
            return super().lock()
        return self.uvc.lock()

    def _run(self):
        while not self._stop:
            ok, frame = self.cap.read()
            if ok:
                self._publish(frame)
            else:
                time.sleep(0.01)
        self.cap.release()


def find_armcam(timeout: float = 5.0) -> str:
    """URL of the ArmCam app on the local network (Bonjour service _armcam._tcp, macOS dns-sd)."""
    try:
        p = subprocess.Popen(["dns-sd", "-L", "ArmCam", "_armcam._tcp", "local."],
                             stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
    except FileNotFoundError:
        raise RuntimeError("dns-sd not available: pass the URL, e.g. --source http://192.168.1.50:8080")
    host = port = None
    t0 = time.time()
    try:
        while time.time() - t0 < timeout and p.stdout:
            line = p.stdout.readline()
            m = re.search(r"can be reached at (\S+?)\.?:(\d+)", line)
            if m:
                host, port = m.group(1), int(m.group(2))
                break
    finally:
        p.kill()
    if host is None:
        raise RuntimeError("ArmCam not found on the network: is the app open and on the same Wi-Fi? "
                           "Or pass --source http://<IP>:8080")
    return f"http://{socket.gethostbyname(host)}:{port}"


def open_source(spec: str | int) -> FrameSource:
    """'armcam' | 'http://IP:8080' | camera index ('0', '1'...)."""
    s = str(spec).strip()
    if s.isdigit():
        return WebcamSource(int(s))
    if s.lower() == "armcam":
        return ArmCamSource(find_armcam())
    if s.startswith("http") or re.match(r"^\d+\.\d+\.\d+\.\d+(:\d+)?$", s):
        return ArmCamSource(s if ":" in s.split("//")[-1] else s + ":8080")
    raise ValueError(f"unknown source {spec!r}: use 'armcam', http://IP:8080 or a camera index")
