"""
Partea de computer vision: camera, parametrii ei intrinseci, detectoarele de
țintă, filtrarea zgomotului și o cameră sintetică pentru teste fără webcam.

Detectoare (toate întorc o listă de Detection cu poza obiectului în cadrul
camerei, convenția OpenCV: x spre dreapta, y în jos, z înainte):
  ArucoDetector  - marker ArUco tipărit: poziție + orientare 3D (recomandat)
  ColorDetector  - obiect colorat de mărime cunoscută (ex. minge): doar poziție
  YoloDetector   - rețea neuronală YOLO pe obiecte obișnuite (opțional): doar poziție
"""
from __future__ import annotations

import json
import os
import sys
from dataclasses import dataclass
from typing import List, Optional

import cv2
import numpy as np

from transforms import (interpolate_R, make_T, orthonormalize,
                        rot_x, rot_y, rot_z, rotation_angle)


# =============================================================================
# Camera
# =============================================================================
@dataclass
class CameraIntrinsics:
    """Parametrii intrinseci: matricea K (distanța focală, centrul optic) și distorsiunea."""
    K: np.ndarray
    dist: np.ndarray
    width: int
    height: int
    calibrated: bool = False

    @property
    def fx(self) -> float:
        return float(self.K[0, 0])

    @classmethod
    def from_fov(cls, width: int, height: int, hfov_deg: float = 65.0) -> "CameraIntrinsics":
        """Estimare fără calibrare, din câmpul vizual orizontal (tipic 60-78° la laptopuri)."""
        f = (width / 2.0) / np.tan(np.radians(hfov_deg) / 2.0)
        K = np.array([[f, 0.0, width / 2.0], [0.0, f, height / 2.0], [0.0, 0.0, 1.0]])
        return cls(K, np.zeros(5), int(width), int(height), calibrated=False)

    @classmethod
    def load(cls, path: str, width: Optional[int] = None, height: Optional[int] = None):
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        intr = cls(np.array(data["K"], dtype=float), np.array(data["dist"], dtype=float).ravel(),
                   int(data["width"]), int(data["height"]), calibrated=True)
        if width and height and (width, height) != (intr.width, intr.height):
            if abs(width / height - intr.width / intr.height) > 0.01:
                print(f"[camera] ATENTIE: calibrarea e facuta la {intr.width}x{intr.height}, "
                      f"camera ruleaza la {width}x{height} (alt raport de aspect). "
                      "Recalibreaza la rezolutia folosita.")
            intr = intr.scaled(width, height)
        return intr

    @classmethod
    def load_or_estimate(cls, path: Optional[str], width: int, height: int, hfov_deg: float):
        if path and os.path.exists(path):
            try:
                intr = cls.load(path, width, height)
                print(f"[camera] Calibrare incarcata din {path}")
                return intr
            except (OSError, KeyError, ValueError) as exc:
                print(f"[camera] Nu pot citi {path} ({exc}); folosesc o estimare.")
        print(f"[camera] Necalibrata: estimez distanta focala din FOV={hfov_deg:.0f} grade. "
              "Distantele pot avea erori de ~10%. Ruleaza calibrate_camera.py pentru precizie.")
        return cls.from_fov(width, height, hfov_deg)

    def scaled(self, width: int, height: int) -> "CameraIntrinsics":
        sx, sy = width / self.width, height / self.height
        K = self.K.copy()
        K[0, 0] *= sx
        K[0, 2] *= sx
        K[1, 1] *= sy
        K[1, 2] *= sy
        return CameraIntrinsics(K, self.dist.copy(), int(width), int(height), self.calibrated)

    def save(self, path: str, rms: Optional[float] = None) -> None:
        data = {"width": self.width, "height": self.height,
                "K": self.K.tolist(), "dist": self.dist.ravel().tolist()}
        if rms is not None:
            data["rms_px"] = float(rms)
        with open(path, "w", encoding="utf-8") as f:
            json.dump(data, f, indent=2)

    def pixel_ray(self, u: float, v: float) -> np.ndarray:
        """Direcția (vector unitar) razei de lumină care trece prin pixelul (u, v)."""
        pt = np.array([[[u, v]]], dtype=np.float64)
        xn, yn = cv2.undistortPoints(pt, self.K, self.dist).ravel()
        ray = np.array([xn, yn, 1.0])
        return ray / np.linalg.norm(ray)


def open_camera(index: int = 0, width: int = 640, height: int = 480) -> cv2.VideoCapture:
    """Deschide webcam-ul, încercând backend-ul potrivit sistemului de operare."""
    if sys.platform.startswith("win"):
        names = ["CAP_DSHOW", "CAP_MSMF", "CAP_ANY"]     # DSHOW pornește mult mai repede
    elif sys.platform == "darwin":
        names = ["CAP_AVFOUNDATION", "CAP_ANY"]
    else:
        names = ["CAP_V4L2", "CAP_ANY"]
    for name in names:
        backend = getattr(cv2, name, None)
        if backend is None:
            continue
        cap = cv2.VideoCapture(index, backend)
        if not cap.isOpened():
            cap.release()
            continue
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        ok, frame = cap.read()
        if ok and frame is not None:
            return cap
        cap.release()
    raise RuntimeError(
        f"Nu pot deschide camera {index}. Verifica daca e folosita de alt program, "
        "incearca --camera 1, sau (macOS) da-i terminalului permisiune la camera. "
        "Fara webcam poti rula: python main.py --demo")


# =============================================================================
# Detecții
# =============================================================================
@dataclass
class Detection:
    name: str
    T_cam_obj: np.ndarray        # poza obiectului în cadrul camerei (4x4)
    has_orientation: bool        # False = doar poziția e validă
    image_points: np.ndarray     # contur în imagine (N x 2), pentru desen
    marker_id: Optional[int] = None
    confidence: float = 1.0
    reproj_error: float = 0.0    # [px], doar pentru markere


def make_marker_image(dictionary: str, marker_id: int, side_px: int = 240) -> np.ndarray:
    """Imaginea unui marker ArUco (alb-negru, fără margine albă)."""
    aruco = cv2.aruco
    d = aruco.getPredefinedDictionary(getattr(aruco, dictionary))
    if hasattr(aruco, "generateImageMarker"):        # OpenCV >= 4.7
        return aruco.generateImageMarker(d, marker_id, side_px, borderBits=1)
    return aruco.drawMarker(d, marker_id, side_px, borderBits=1)


class ArucoDetector:
    """Markere ArUco: poziție și orientare 3D complete dintr-o singură cameră.

    Poza se calculează cu solvePnP (metoda IPPE pentru pătrate) din cele 4 colțuri
    ale markerului și latura lui reală. Cadrul markerului: originea în centru,
    x spre dreapta, y în sus, z iese din foaie spre cameră.
    """

    name = "ArUco"

    def __init__(self, intrinsics: CameraIntrinsics, marker_size: float = 0.05,
                 dictionary: str = "DICT_4X4_50", sizes: Optional[dict] = None):
        """sizes = {id: latura} pentru markerele care au altă mărime decât marker_size."""
        if not hasattr(cv2, "aruco"):
            raise RuntimeError("OpenCV nu are modulul aruco. Instaleaza: pip install \"opencv-python>=4.8\"")
        self.intr = intrinsics
        self.marker_size = float(marker_size)
        self.sizes = {int(k): float(v) for k, v in (sizes or {}).items()}
        self.dictionary_name = dictionary
        aruco = cv2.aruco
        self.dictionary = aruco.getPredefinedDictionary(getattr(aruco, dictionary))
        if hasattr(aruco, "ArucoDetector"):           # OpenCV >= 4.7
            params = aruco.DetectorParameters()
            params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
            self._detect = aruco.ArucoDetector(self.dictionary, params).detectMarkers
        else:                                         # OpenCV mai vechi (opencv-contrib-python)
            params = aruco.DetectorParameters_create()
            params.cornerRefinementMethod = aruco.CORNER_REFINE_SUBPIX
            self._detect = lambda img: aruco.detectMarkers(img, self.dictionary, parameters=params)
        self._prev = {}     # marker_id -> (ultima orientare, nr. cadru)
        self._frame = 0

    def size_of(self, marker_id: Optional[int]) -> float:
        return self.sizes.get(marker_id, self.marker_size)

    @staticmethod
    def _object_points(size: float) -> np.ndarray:
        # Colțurile markerului în cadrul lui, în ordinea dată de detector și cerută de
        # SOLVEPNP_IPPE_SQUARE: stânga-sus, dreapta-sus, dreapta-jos, stânga-jos.
        s = size / 2.0
        return np.array([[-s, s, 0], [s, s, 0], [s, -s, 0], [-s, -s, 0]], dtype=np.float32)

    def detect(self, frame: np.ndarray) -> List[Detection]:
        self._frame += 1
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
        corners, ids, _ = self._detect(gray)
        detections = []
        if ids is None:
            return detections
        for c, mid in zip(corners, ids.ravel()):
            pts = np.asarray(c, dtype=np.float32).reshape(4, 2)
            pose = self._estimate_pose(pts, int(mid))
            if pose is not None:
                T, err = pose
                detections.append(Detection(f"marker {int(mid)}", T, True, pts, int(mid), 1.0, err))
        return detections

    def _estimate_pose(self, img_pts: np.ndarray, mid: int):
        try:
            n, rvecs, tvecs, errs = cv2.solvePnPGeneric(
                self._object_points(self.size_of(mid)), img_pts, self.intr.K, self.intr.dist,
                flags=cv2.SOLVEPNP_IPPE_SQUARE)
        except cv2.error:
            return None
        if not n:
            return None
        errs = np.zeros(len(rvecs)) if errs is None else np.asarray(errs, dtype=float).ravel()
        cands = sorted(((cv2.Rodrigues(r)[0], np.asarray(t, dtype=float).ravel(), float(e))
                        for r, t, e in zip(rvecs, tvecs, errs)
                        if np.all(np.isfinite(r)) and np.all(np.isfinite(t)) and t.ravel()[2] > 0),
                       key=lambda c: c[2])
        if not cands:
            return None     # detecție degenerată (ex. marker văzut aproape din profil)
        best = cands[0]
        prev = self._prev.get(mid)
        if prev is not None and self._frame - prev[1] <= 15 and len(cands) > 1:
            # Un marker plan văzut aproape din față are două poze aproape la fel de plauzibile
            # (ambiguitatea PnP planară). Dacă erorile sunt comparabile, alegem poza cea mai
            # apropiată de cea din cadrul anterior, ca orientarea să nu „sară”.
            alt = cands[1]
            if alt[2] < 1.5 * best[2] + 0.3 and rotation_angle(prev[0], alt[0]) < rotation_angle(prev[0], best[0]):
                best = alt
        self._prev[mid] = (best[0], self._frame)
        return make_T(best[0], best[1]), best[2]

    def draw(self, img: np.ndarray, detections: List[Detection], highlight=()) -> None:
        for d in detections:
            pts = np.round(d.image_points).astype(np.int32)
            color = (60, 220, 60) if d.marker_id in highlight else (255, 190, 0)
            cv2.polylines(img, [pts], True, color, 2, cv2.LINE_AA)
            cv2.circle(img, tuple(int(v) for v in pts[0]), 4, (0, 0, 255), -1, cv2.LINE_AA)
            rvec, _ = cv2.Rodrigues(d.T_cam_obj[:3, :3])
            cv2.drawFrameAxes(img, self.intr.K, self.intr.dist, rvec, d.T_cam_obj[:3, 3],
                              self.size_of(d.marker_id) * 0.75, 2)
            x, y = pts[:, 0].min(), pts[:, 1].min() - 8
            label = f"id {d.marker_id}  {np.linalg.norm(d.T_cam_obj[:3, 3]) * 100:.0f} cm"
            _text(img, label, (int(x), int(max(y, 12))), color)


class ColorDetector:
    """Obiect colorat de diametru cunoscut (ex. o minge): poziția 3D din mărimea aparentă.

    Distanța reiese din raza în pixeli: o sferă de rază R văzută sub unghiul α are
    sin(α) = R / D. Orientarea nu se poate afla dintr-o minge, deci doar poziția e validă.
    """

    name = "Obiect colorat"

    def __init__(self, intrinsics: CameraIntrinsics, diameter: float = 0.067,
                 hsv_low=(25, 80, 80), hsv_high=(45, 255, 255), min_radius_px: float = 6.0):
        self.intr = intrinsics
        self.diameter = float(diameter)
        self.hsv_low = tuple(int(v) for v in hsv_low)
        self.hsv_high = tuple(int(v) for v in hsv_high)
        self.min_radius_px = min_radius_px
        self.mask = None
        self._kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))

    def set_color_from_pixel(self, frame: np.ndarray, x: int, y: int,
                             tol_h: int = 10, tol_s: int = 70, tol_v: int = 70) -> str:
        """Alege culoarea urmărită din pixelul (x, y) pe care s-a dat click."""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        patch = hsv[max(0, y - 4):y + 5, max(0, x - 4):x + 5].reshape(-1, 3)
        h, s, v = (int(c) for c in np.median(patch, axis=0))
        self.hsv_low = ((h - tol_h) % 180, max(40, s - tol_s), max(40, v - tol_v))
        self.hsv_high = ((h + tol_h) % 180, 255, 255)
        msg = f"Culoare noua: H={h} S={s} V={v}"
        if s < 60:
            msg += " (culoare stearsa - alege un obiect mai viu colorat)"
        return msg

    def _make_mask(self, hsv: np.ndarray) -> np.ndarray:
        lo, hi = self.hsv_low, self.hsv_high
        if lo[0] <= hi[0]:
            mask = cv2.inRange(hsv, np.array(lo), np.array(hi))
        else:  # nuanța trece peste 179 -> 0 (roșu)
            mask = (cv2.inRange(hsv, np.array(lo), np.array((179, hi[1], hi[2])))
                    | cv2.inRange(hsv, np.array((0, lo[1], lo[2])), np.array(hi)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, self._kernel)
        return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, self._kernel)

    def detect(self, frame: np.ndarray) -> List[Detection]:
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        self.mask = self._make_mask(hsv)
        contours = cv2.findContours(self.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[-2]
        if not contours:
            return []
        c = max(contours, key=cv2.contourArea)
        (u, v), r = cv2.minEnclosingCircle(c)
        if r < self.min_radius_px:
            return []
        roundness = cv2.contourArea(c) / (np.pi * r * r)
        if roundness < 0.4:      # pată neregulată, probabil nu e mingea
            return []
        f = self.intr.fx
        dist = (self.diameter / 2.0) * np.sqrt(r * r + f * f) / r   # distanța până la centru
        p = dist * self.intr.pixel_ray(u, v)
        ang = np.linspace(0, 2 * np.pi, 24, endpoint=False)
        outline = np.stack([u + r * np.cos(ang), v + r * np.sin(ang)], axis=1)
        return [Detection("obiect", make_T(p=p), False, outline, None, float(roundness))]

    def draw(self, img: np.ndarray, detections: List[Detection], highlight=()) -> None:
        for d in detections:
            pts = np.round(d.image_points).astype(np.int32)
            cv2.polylines(img, [pts], True, (60, 220, 60), 2, cv2.LINE_AA)
            c = pts.mean(axis=0).astype(int)
            cv2.drawMarker(img, tuple(int(v) for v in c), (60, 220, 60), cv2.MARKER_CROSS, 12, 2)
            _text(img, f"{d.T_cam_obj[2, 3] * 100:.0f} cm", (int(c[0]) + 8, int(c[1]) - 8), (60, 220, 60))


class YoloDetector:
    """Obiecte obișnuite (sticlă, cană, telefon...) găsite de o rețea neuronală YOLO.

    Distanța se estimează din lățimea cutiei detectate și lățimea reală aproximativă
    a obiectului (config.VISION["yolo_classes"]), deci e orientativă (±15-25%).
    Necesită: pip install ultralytics  (modelul se descarcă automat la prima rulare).
    """

    name = "YOLO"

    def __init__(self, intrinsics: CameraIntrinsics, model: str = "yolo11n.pt",
                 classes: Optional[dict] = None, confidence: float = 0.4):
        try:
            from ultralytics import YOLO
        except ImportError as exc:
            raise RuntimeError("Detectorul YOLO necesita: pip install ultralytics") from exc
        self.intr = intrinsics
        self.model = YOLO(model)
        self.widths = dict(classes or {"bottle": 0.07, "cup": 0.08})
        names = self.model.names
        self.class_ids = [i for i, n in names.items() if n in self.widths]
        if not self.class_ids:
            raise RuntimeError(f"Niciuna din clasele {list(self.widths)} nu exista in model.")
        self.confidence = confidence

    def detect(self, frame: np.ndarray) -> List[Detection]:
        res = self.model.predict(frame, conf=self.confidence, classes=self.class_ids, verbose=False)[0]
        boxes = res.boxes
        detections = []
        for (x1, y1, x2, y2), cls, conf in zip(boxes.xyxy.cpu().numpy(),
                                               boxes.cls.cpu().numpy().astype(int),
                                               boxes.conf.cpu().numpy()):
            name = self.model.names[int(cls)]
            w_px = max(float(x2 - x1), 1.0)
            u, v = (x1 + x2) / 2.0, (y1 + y2) / 2.0
            ray = self.intr.pixel_ray(u, v)
            z = self.intr.fx * self.widths[name] / w_px     # adâncimea din lățimea aparentă
            p = ray * (z / ray[2])
            box = np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)
            detections.append(Detection(name, make_T(p=p), False, box, None, float(conf)))
        detections.sort(key=lambda d: -d.confidence)
        return detections

    def draw(self, img: np.ndarray, detections: List[Detection], highlight=()) -> None:
        for i, d in enumerate(detections):
            pts = np.round(d.image_points).astype(np.int32)
            color = (60, 220, 60) if i == 0 else (255, 190, 0)
            cv2.polylines(img, [pts], True, color, 2, cv2.LINE_AA)
            _text(img, f"{d.name} {d.confidence:.2f}  {d.T_cam_obj[2, 3] * 100:.0f} cm",
                  (int(pts[0, 0]), int(max(pts[0, 1] - 8, 12))), color)


def draw_text(img, text, org, color, scale=0.5):
    """Text lizibil pe orice fundal: contur negru, apoi textul colorat.

    Conturul se face din copii decalate cu 1 px, nu cu o grosime mai mare,
    pentru că la fonturile Hershey grosimea schimbă și spațierea literelor.
    """
    x, y = int(org[0]), int(org[1])
    for dx, dy in ((-1, -1), (1, -1), (-1, 1), (1, 1)):
        cv2.putText(img, text, (x + dx, y + dy), cv2.FONT_HERSHEY_SIMPLEX, scale, (0, 0, 0), 1, cv2.LINE_AA)
    cv2.putText(img, text, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)


_text = draw_text


# =============================================================================
# Filtrarea zgomotului
# =============================================================================
def _smoothing_alpha(cutoff_hz: float, dt: float) -> float:
    tau = 1.0 / (2.0 * np.pi * cutoff_hz)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """Filtrul „One Euro” (Casiez et al., 2012): netezește puternic când ținta stă pe loc
    și reacționează rapid când se mișcă (frecvența de tăiere crește cu viteza)."""

    def __init__(self, min_cutoff: float = 1.0, beta: float = 0.0, d_cutoff: float = 1.0):
        self.min_cutoff, self.beta, self.d_cutoff = min_cutoff, beta, d_cutoff
        self.reset()

    def reset(self):
        self.x = self.dx = self.t = None

    def __call__(self, x, t: float) -> np.ndarray:
        x = np.asarray(x, dtype=float)
        if self.t is None:
            self.x, self.dx, self.t = x.copy(), np.zeros_like(x), t
            return x.copy()
        dt = max(t - self.t, 1e-6)
        dx = (x - self.x) / dt
        a_d = _smoothing_alpha(self.d_cutoff, dt)
        self.dx = a_d * dx + (1.0 - a_d) * self.dx
        cutoff = self.min_cutoff + self.beta * float(np.linalg.norm(self.dx))
        a = _smoothing_alpha(cutoff, dt)
        self.x = a * x + (1.0 - a) * self.x
        self.t = t
        return self.x.copy()


class PoseFilter:
    """Netezește poza țintei: One Euro pe poziție, interpolare sferică pe orientare."""

    def __init__(self, min_cutoff=1.5, beta=2.0, rot_cutoff=3.0, reset_after=0.5):
        self.pos = OneEuroFilter(min_cutoff, beta)
        self.rot_cutoff = rot_cutoff
        self.reset_after = reset_after
        self.R = None
        self.t = None

    def reset(self):
        self.pos.reset()
        self.R = self.t = None

    def update(self, T: np.ndarray, t: float) -> np.ndarray:
        if not np.all(np.isfinite(T)):
            # măsurătoare invalidă: păstrăm ultima poză filtrată
            return make_T(self.R, self.pos.x) if self.R is not None else T
        if self.t is not None and t - self.t > self.reset_after:
            self.reset()        # ținta a lipsit: pornim de la noua poză, fără „alunecare”
        p = self.pos(T[:3, 3], t)
        if self.R is None:
            self.R = T[:3, :3].copy()
        else:
            a = _smoothing_alpha(self.rot_cutoff, max(t - self.t, 1e-6))
            self.R = orthonormalize(interpolate_R(self.R, T[:3, :3], a))
        self.t = t
        return make_T(self.R, p)


# =============================================================================
# Cameră sintetică (fără webcam)
# =============================================================================
def render_plane(img: np.ndarray, K: np.ndarray, T_cam_plane: np.ndarray,
                 texture: np.ndarray, width: float, height: float) -> bool:
    """Desenează o foaie plană cu imaginea `texture` (gri), văzută de o cameră ideală.

    Foaia are centrul în originea cadrului ei, lățimea pe x și înălțimea pe y;
    rândul 0 al texturii e la +y (sus). Întoarce False dacă foaia e în spatele camerei.
    """
    w2, h2 = width / 2.0, height / 2.0
    obj = np.array([[-w2, h2, 0], [w2, h2, 0], [w2, -h2, 0], [-w2, -h2, 0]])
    pts_cam = (T_cam_plane[:3, :3] @ obj.T).T + T_cam_plane[:3, 3]
    if np.any(pts_cam[:, 2] < 0.02):
        return False
    proj = (K @ pts_cam.T).T
    dst = (proj[:, :2] / proj[:, 2:3]).astype(np.float32)
    th, tw = texture.shape[:2]
    src = np.array([[-0.5, -0.5], [tw - 0.5, -0.5], [tw - 0.5, th - 0.5], [-0.5, th - 0.5]], dtype=np.float32)
    H = cv2.getPerspectiveTransform(src, dst)
    h, w = img.shape[:2]
    warped = cv2.warpPerspective(texture, H, (w, h), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full_like(texture, 255), H, (w, h), flags=cv2.INTER_LINEAR)
    alpha = (mask.astype(np.float32) / 255.0)[..., None]
    if img.ndim == 3:
        warped = warped[..., None]
    else:
        alpha = alpha[..., 0]
    img[:] = (img.astype(np.float32) * (1.0 - alpha) + warped.astype(np.float32) * alpha).astype(np.uint8)
    return True


def render_marker(img: np.ndarray, K: np.ndarray, T_cam_marker: np.ndarray,
                  marker_img: np.ndarray, marker_size: float, quiet_zone: float = 0.25) -> None:
    """Desenează în img un marker (cu margine albă) aflat la poza T_cam_marker."""
    pad = int(round(marker_img.shape[0] * quiet_zone))
    sheet = cv2.copyMakeBorder(marker_img, pad, pad, pad, pad, cv2.BORDER_CONSTANT, value=255)
    sheet = (sheet.astype(np.float32) * 0.9 + 10).astype(np.uint8)   # hârtie, nu alb pur
    side = marker_size * (1.0 + 2.0 * quiet_zone)
    render_plane(img, K, T_cam_marker, sheet, side, side)


def render_ball(img: np.ndarray, K: np.ndarray, p_cam, diameter: float, color_bgr) -> None:
    """Desenează o sferă umbrită cu centrul în p_cam (cadrul camerei)."""
    p_cam = np.asarray(p_cam, dtype=float)
    if p_cam[2] < 0.05:
        return
    D = np.linalg.norm(p_cam)
    R = diameter / 2.0
    u, v, s = K @ p_cam
    u, v = u / s, v / s
    r = K[0, 0] * R / np.sqrt(max(D * D - R * R, 1e-9))
    h, w = img.shape[:2]
    x0, x1 = int(max(0, np.floor(u - r - 2))), int(min(w, np.ceil(u + r + 2)))
    y0, y1 = int(max(0, np.floor(v - r - 2))), int(min(h, np.ceil(v + r + 2)))
    if x1 <= x0 or y1 <= y0:
        return
    yy, xx = np.mgrid[y0:y1, x0:x1].astype(np.float32)
    dx, dy = (xx - u) / r, (yy - v) / r
    rr = dx * dx + dy * dy
    inside = np.clip((1.0 - np.sqrt(rr)) * r + 0.5, 0.0, 1.0)      # margine anti-aliased
    nz = np.sqrt(np.clip(1.0 - rr, 0.0, 1.0))
    light = np.array([-0.4, -0.5, 0.77])
    shade = 0.55 + 0.45 * np.clip(dx * light[0] + dy * light[1] + nz * light[2], 0.0, 1.0)
    ball = shade[..., None] * np.array(color_bgr, dtype=np.float32)
    patch = img[y0:y1, x0:x1].astype(np.float32)
    a = inside[..., None]
    img[y0:y1, x0:x1] = (patch * (1.0 - a) + ball * a).astype(np.uint8)


def synthetic_background(width: int, height: int, seed: int = 0) -> np.ndarray:
    """Un fundal neutru, cu câteva forme estompate (ca o cameră văzută prin webcam)."""
    rng = np.random.default_rng(seed)
    y = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None, None]
    top, bottom = np.array([95, 100, 105], np.float32), np.array([55, 60, 70], np.float32)
    img = np.ascontiguousarray(np.broadcast_to(top * (1 - y) + bottom * y, (height, width, 3)))
    for _ in range(10):
        x0, y0 = int(rng.integers(0, width)), int(rng.integers(0, height))
        x1, y1 = x0 + int(rng.integers(40, 220)), y0 + int(rng.integers(30, 160))
        gray = float(rng.integers(35, 150))
        color = [gray + float(rng.integers(-12, 12)) for _ in range(3)]
        cv2.rectangle(img, (x0, y0), (x1, y1), color, -1)
    return np.clip(cv2.GaussianBlur(img, (0, 0), 5), 0, 255).astype(np.uint8)


class SyntheticCamera:
    """Cameră artificială: un marker ArUco (sau o minge) care se mișcă prin fața ei.

    Are aceeași interfață ca cv2.VideoCapture (read, isOpened, release), deci restul
    programului rulează neschimbat. Folosită de --demo și de teste.
    """

    def __init__(self, width=640, height=480, hfov_deg=65.0, target="aruco", marker_id=1,
                 marker_size=0.05, dictionary="DICT_4X4_50", ball_diameter=0.067,
                 ball_color_bgr=(60, 230, 200), fps=30.0, noise=2.0, seed=0, speed=1.0):
        self.intr = CameraIntrinsics.from_fov(width, height, hfov_deg)
        self.marker_size = marker_size
        self.marker_id = marker_id
        self.dictionary = dictionary
        self.ball_diameter = ball_diameter
        self.ball_color = ball_color_bgr
        self.fps = fps
        self.noise = noise
        self.speed = speed              # < 1 = ținta se mișcă mai încet (pentru brațe lente)
        self.frame_index = 0
        self.time = 0.0                 # momentul ultimului cadru citit [s]
        self.last_pose = None           # poza reală a țintei în ultimul cadru (pentru teste)
        self.rng = np.random.default_rng(seed)
        self.background = synthetic_background(width, height, seed)
        self.marker_img = None
        self.static_markers = []        # markere fixe în scenă, ex. markerul de bază
        self.table_path = None          # dacă e setat, mingea se rostogolește pe masă
        self.set_target(target)

    def add_static_marker(self, marker_id: int, T_cam_marker: np.ndarray, size: float) -> None:
        """Adaugă un marker care stă pe loc (de exemplu cel lipit pe masă)."""
        self.static_markers.append((make_marker_image(self.dictionary, marker_id), T_cam_marker, size))

    def set_target(self, target: str) -> None:
        """Ce apare în imagine: "aruco" (marker), "ball" (minge colorată) sau "none"."""
        self.target = target
        if target == "aruco" and self.marker_img is None:
            self.marker_img = make_marker_image(self.dictionary, self.marker_id)

    def set_table_path(self, T_world_cam, center_xy, scale: float = 1.0, table_z: float = 0.0) -> None:
        """Mingea se rostogolește pe masă în jurul punctului center_xy (cadrul robotului).

        `scale` e workspace_scale din config: punctele se generează astfel încât
        aplicația, după ce înmulțește distanțele cu scale, să le vadă exact pe masă.
        """
        self.table_path = (np.asarray(T_world_cam, dtype=float), np.asarray(center_xy, dtype=float),
                           float(scale), float(table_z))

    @staticmethod
    def hand_trajectory(t: float) -> np.ndarray:
        """Un marker ținut în mână: o curbă Lissajous la 32-48 cm în fața camerei."""
        p = np.array([0.10 * np.sin(0.60 * t),
                      0.05 * np.sin(0.90 * t + 0.6),
                      0.40 + 0.07 * np.sin(0.45 * t + 1.0)])
        # Markerul privește camera (rotit 180° în jurul lui x), apoi se înclină ușor.
        R = (rot_x(np.pi) @ rot_x(0.30 * np.sin(0.70 * t)) @ rot_y(0.30 * np.sin(0.50 * t + 0.3))
             @ rot_z(0.35 * np.sin(0.40 * t)))
        return make_T(R, p)

    def trajectory(self, t: float) -> np.ndarray:
        """Poza țintei (în cadrul camerei) la momentul t."""
        if self.table_path is None or self.target != "ball":
            return self.hand_trajectory(t)
        T_wc, c, s, table_z = self.table_path
        p_w = np.array([c[0] + 0.07 * np.sin(0.60 * t),
                        c[1] + 0.10 * np.sin(0.90 * t + 0.6),
                        table_z + self.ball_diameter / 2.0 * s])
        p_c = T_wc[:3, :3].T @ (p_w - T_wc[:3, 3]) / s
        return make_T(p=p_c)

    def render(self, T_cam_target: np.ndarray) -> np.ndarray:
        img = self.background.copy()
        for marker_img, T, size in self.static_markers:
            render_marker(img, self.intr.K, T, marker_img, size)
        if self.target == "aruco":
            render_marker(img, self.intr.K, T_cam_target, self.marker_img, self.marker_size)
        elif self.target == "ball":
            render_ball(img, self.intr.K, T_cam_target[:3, 3], self.ball_diameter, self.ball_color)
        # orice altă valoare (ex. "none"): ținta lipsește din imagine
        if self.noise > 0:
            n = self.rng.normal(0.0, self.noise, img.shape).astype(np.float32)
            img = np.clip(img.astype(np.float32) + n, 0, 255).astype(np.uint8)
        return img

    def read(self):
        self.time = self.frame_index / self.fps
        self.last_pose = self.trajectory(self.time * self.speed)
        img = self.render(self.last_pose)
        self.frame_index += 1
        return True, img

    def get(self, prop_id) -> float:
        if prop_id == cv2.CAP_PROP_FRAME_WIDTH:
            return float(self.intr.width)
        if prop_id == cv2.CAP_PROP_FRAME_HEIGHT:
            return float(self.intr.height)
        return 0.0

    def isOpened(self) -> bool:
        return True

    def release(self) -> None:
        pass
