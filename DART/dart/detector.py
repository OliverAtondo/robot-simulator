"""Object detection on the overhead image → objects in the robot frame (mm).

Main path: a YOLO ORIENTED-box model (YOLOv8/11 "-obb"), so every detection carries the object's
rotation, which the gripper needs (it closes across the short side). Classes from
config/objects.yaml. Backends, first one found in models/:
    objects_int8.tflite   on the DART's NPU (tflite_runtime + the i.MX VX delegate) — fastest
    objects.onnx          onnxruntime / opencv
    objects.pt            ultralytics (laptop)
Fallback (no model yet): "classic" contrast segmentation — finds graspable things, no class.

Every detection: {cls, conf, centre (x, y) mm, long, short (mm), close_dir (unit 2-D, across the
short side), angle_deg, poly_mm (N,2), poly_px}.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parent.parent
CONFIG = ROOT / "config"
MODELS = ROOT / "models"


def load_objects():
    return yaml.safe_load((CONFIG / "objects.yaml").read_text())


def _to_mm(ws, rect_px, height):
    """Rotated rect in pixels → dict in mm on the plane z = height."""
    box = cv2.boxPoints(rect_px)
    P = ws.pixel_to_robot(box, height)[:, :2]
    (cx, cy), (w, h), ang = cv2.minAreaRect(P.astype(np.float32))
    a = np.radians(ang)
    dw = np.array([np.cos(a), np.sin(a)])
    short_dir = dw if w <= h else np.array([-dw[1], dw[0]])
    return {"centre": np.array([cx, cy]), "long": float(max(w, h)), "short": float(min(w, h)),
            "close_dir": short_dir, "angle_deg": float(np.degrees(np.arctan2(short_dir[1], short_dir[0]))),
            "poly_mm": P, "poly_px": box}


class Detector:
    def __init__(self, ws, conf=0.45):
        self.ws, self.conf = ws, conf
        # per-class minimum confidence (small dark things were taken for a standing marker)
        self.min_conf = {"plumon": 0.65}
        self.cfg = load_objects()
        self.classes = self.cfg["classes"]
        self.backend, self.model = None, None
        # first one that loads AND runs one test image wins: tflite (NPU, then CPU) → onnx → .pt → classic
        tries = [("tflite", MODELS / "objects_int8.tflite", True), ("tflite", MODELS / "objects_int8.tflite", False),
                 ("onnx", MODELS / "objects.onnx", None), ("pt", MODELS / "objects.pt", None)]
        for kind, path, npu in tries:
            if not path.exists():
                continue
            try:
                if kind == "tflite":
                    self._init_tflite(path, npu)
                elif kind == "onnx":
                    self._init_onnx(path)
                else:
                    from ultralytics import YOLO

                    self.backend, self.model = "ultralytics", YOLO(str(path))
                self._raw(np.zeros((1080, 1920, 3), np.uint8))      # one inference: catches unsupported ops / layouts
                break
            except Exception as e:
                print(f"detector: {path.name}{' (NPU)' if npu else ''} does not work here: {type(e).__name__}: {e}")
                self.backend, self.model = None, None
        if self.backend is None:
            self.backend = "classic"
            print("detector: NO YOLO MODEL WORKS: using the contrast detector (no object names)")

    # ------------------------------------------------------------------ backends
    def _init_onnx(self, path):
        self.imgsz = 640
        try:                                          # onnxruntime: any opset (pip install onnxruntime)
            import onnxruntime as ort

            self.model = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
            self.backend = "onnxruntime"
        except ImportError:                           # OpenCV >= ~4.8 loads this opset-18 model
            self.model = cv2.dnn.readNetFromONNX(str(path))
            self.backend = "onnx"

    def _init_tflite(self, path, npu=True):
        try:                                          # NXP BSP / older pip
            import tflite_runtime.interpreter as tfl
        except ImportError:
            try:                                      # the new name of tflite_runtime (pip install ai-edge-litert)
                import ai_edge_litert.interpreter as tfl
            except ImportError:                       # full TensorFlow
                import tensorflow as tf

                tfl = tf.lite
                tfl.load_delegate = tf.lite.experimental.load_delegate
        delegates = []
        for lib in ("/usr/lib/libvx_delegate.so", "/usr/lib/libethosu_delegate.so"):
            if npu and Path(lib).exists():
                try:
                    delegates = [tfl.load_delegate(lib)]
                    break
                except Exception:
                    pass
        self.model = tfl.Interpreter(model_path=str(path), experimental_delegates=delegates)
        if npu and not delegates:
            raise RuntimeError("no NPU delegate")
        self.model.allocate_tensors()
        self.inp = self.model.get_input_details()[0]
        self.out = self.model.get_output_details()[0]
        shp = self.inp["shape"]
        self.nchw = int(shp[1]) == 3                   # ultralytics >= 8.4 (litert-torch) exports (1, 3, H, W)
        self.imgsz = int(shp[2] if self.nchw else shp[1])
        self.backend = "tflite" + (" (NPU)" if delegates else " (CPU)")

    def _letterbox(self, img):
        h, w = img.shape[:2]
        s = self.imgsz / max(h, w)
        nh, nw = int(round(h * s)), int(round(w * s))
        canvas = np.full((self.imgsz, self.imgsz, 3), 114, np.uint8)
        top, left = (self.imgsz - nh) // 2, (self.imgsz - nw) // 2
        canvas[top:top + nh, left:left + nw] = cv2.resize(img, (nw, nh))
        return canvas, s, left, top

    def _decode_obb(self, out, s, left, top):
        """YOLO-OBB raw output (4 + nc + 1, N): cx cy w h, class scores, angle (rad), input pixels."""
        out = np.asarray(out, np.float32)
        if out.shape[0] > out.shape[1]:
            out = out.T
        nc = len(self.classes)
        boxes, scores, cls, rects = [], [], [], []
        for k in range(out.shape[1]):
            sc = out[4:4 + nc, k]
            c = int(np.argmax(sc))
            if sc[c] < self.conf:
                continue
            cx, cy, w, h = out[:4, k]
            if cx <= 1.5 and cy <= 1.5:          # normalised outputs
                cx, cy, w, h = cx * self.imgsz, cy * self.imgsz, w * self.imgsz, h * self.imgsz
            ang = float(np.degrees(out[4 + nc, k]))
            rect = (((cx - left) / s, (cy - top) / s), (w / s, h / s), ang)
            rects.append(rect)
            boxes.append(cv2.boxPoints(rect))
            scores.append(float(sc[c]))
            cls.append(c)
        if not rects:
            return []
        keep = cv2.dnn.NMSBoxesRotated(rects, scores, self.conf, 0.45)
        keep = np.array(keep).ravel().tolist()
        return [(cls[i], scores[i], rects[i]) for i in keep]

    def _raw(self, img):
        if self.backend == "ultralytics":
            r = self.model(img, verbose=False, conf=self.conf)[0]
            o = r.obb
            if o is None:
                return []
            res = []
            for (cx, cy, w, h, a), c, sc in zip(o.xywhr.cpu().numpy(), o.cls.cpu().numpy(), o.conf.cpu().numpy()):
                res.append((int(c), float(sc), ((cx, cy), (w, h), float(np.degrees(a)))))
            return res
        lb, s, left, top = self._letterbox(img)
        x = cv2.cvtColor(lb, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
        if self.backend == "onnxruntime":
            y = self.model.run(None, {self.model.get_inputs()[0].name: x.transpose(2, 0, 1)[None]})[0]
            return self._decode_obb(y[0], s, left, top)
        if self.backend == "onnx":
            self.model.setInput(x.transpose(2, 0, 1)[None])
            return self._decode_obb(self.model.forward()[0], s, left, top)
        # tflite
        if self.inp["dtype"] != np.float32:
            sc, zp = self.inp["quantization"]
            x = np.clip(np.round(x / sc + zp), np.iinfo(self.inp["dtype"]).min, np.iinfo(self.inp["dtype"]).max)
            x = x.astype(self.inp["dtype"])
        if self.nchw:
            x = x.transpose(2, 0, 1)
        self.model.set_tensor(self.inp["index"], x[None])
        self.model.invoke()
        y = self.model.get_tensor(self.out["index"])[0]
        if self.out["dtype"] != np.float32:
            sc, zp = self.out["quantization"]
            y = (y.astype(np.float32) - zp) * sc
        return self._decode_obb(y, s, left, top)

    # ------------------------------------------------------------------ public
    def detect(self, img, exclude=None):
        if self.backend == "classic":
            return self._classic(img, exclude)
        out = []
        for c, sc, rect in sorted(self._raw(img), key=lambda r: -r[1]):
            name = self.classes[c]
            if sc < self.min_conf.get(name, self.conf):
                continue
            if exclude is not None and name != "canasta":   # the basket is big: its centre may lie under the arm
                u, v = map(int, rect[0])
                if 0 <= v < exclude.shape[0] and 0 <= u < exclude.shape[1] and exclude[v, u]:
                    continue                      # on the arm itself
            if name == "canasta":
                H = float(self.cfg["basket"]["height"])
                d = _to_mm(self.ws, rect, H)                       # the outline is the top rim
                d["centre"] = _to_mm(self.ws, rect, H / 2)["centre"]
                d["pose"], d["height"] = "boca_arriba", H
            else:
                # how it rests, from its footprint on the table; then the centre at half its height
                # (a standing object is seen from its top down to its base)
                d = _to_mm(self.ws, rect, 0.0)
                poses = self.cfg["objects"][name]["poses"]
                pose = min(poses, key=lambda p: abs(poses[p]["long"] - d["long"]) + 1.5 * abs(poses[p]["short"] - d["short"]))
                H = float(poses[pose]["height"])
                d["centre"] = _to_mm(self.ws, rect, H / 2)["centre"]
                d["pose"], d["height"] = pose, H
            # the same object found twice (overlapping boxes): keep the surest one
            if any(o["cls"] == name and np.linalg.norm(o["centre"] - d["centre"]) < 0.6 * max(d["short"], o["short"])
                   for o in out):
                continue
            d.update({"cls": name, "conf": sc})
            out.append(d)
        return out

    def _classic(self, img, exclude=None, area=(140.0, 320.0, -70.0, 78.0), height=30.0):
        """No model yet: things that stand out from the wood (not shadows), graspable size."""
        r0, r1, th0, th1 = area
        th = np.radians(np.linspace(th0, th1, 60))
        ring = np.r_[np.c_[r1 * np.cos(th), r1 * np.sin(th)], np.c_[r0 * np.cos(th), r0 * np.sin(th)][::-1]]
        roi = np.zeros(img.shape[:2], np.uint8)
        cv2.fillPoly(roi, [self.ws.robot_to_pixel(np.c_[ring, np.zeros(len(ring))]).astype(np.int32)], 255)
        if exclude is not None:
            roi[exclude > 0] = 0
        inside = roi > 0
        lab = cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2LAB).astype(np.float32)
        L, A, B = lab[..., 0], lab[..., 1], lab[..., 2]
        L0, A0, B0 = (float(np.median(c[inside])) for c in (L, A, B))
        chroma = np.hypot(A - A0, B - B0)
        k = np.clip(L / max(L0, 1), 0.2, 1.0)
        shadow = np.hypot(A - 128 - k * (A0 - 128), B - 128 - k * (B0 - 128)) < 8
        brighter = L > L0 + 8                    # white paper, labels, reflections: none of the 4 objects is lighter than the wood
        m = ((((chroma > 18) & ~shadow & ~brighter) | (L < 0.45 * L0)) & inside).astype(np.uint8) * 255
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17)))
        cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        out = []
        for c in cs:
            if not 600 < cv2.contourArea(c) < 30000:
                continue
            blob = np.zeros(m.shape, np.uint8)
            cv2.drawContours(blob, [c], -1, 255, -1)
            sel = blob > 0
            contrast = max((L0 - float(np.median(L[sel]))) / L0, float(np.median(chroma[sel])) / 40.0)
            if contrast < 0.35:
                continue
            d = _to_mm(self.ws, cv2.minAreaRect(c), height)
            if not (10 <= d["short"] <= 40 and d["long"] <= 140):
                continue
            d.update({"cls": "objeto", "conf": float(min(1.0, contrast))})
            out.append(d)
        return sorted(out, key=lambda d: -d["conf"])
