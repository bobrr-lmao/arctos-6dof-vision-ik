"""
Vizualizarea 3D a brațului, desenată direct cu OpenCV (fără alte biblioteci):
o cameră virtuală care orbitează în jurul robotului proiectează pe un panou 2D
masa, segmentele, articulațiile, gripperul, ținta și poziția webcam-ului.

Mouse: trage cu click stânga ca să rotești, rotița pentru zoom.
Taste: a/d rotire, w/s înclinare, +/- zoom, r resetează vederea.
"""
from __future__ import annotations

import collections
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import cv2
import numpy as np

from kinematics import FKResult, RobotArm
from transforms import inv_T, look_at
from vision import draw_text as _text

BG = (34, 31, 29)
GRID = (58, 56, 54)
GRID_MAIN = (84, 81, 78)
JOINT_AXIS = (40, 200, 230)
OK = (90, 215, 90)
WARN = (0, 190, 255)
BAD = (80, 80, 240)
TEXT = (235, 235, 235)
DIM = (160, 160, 160)
AX_COLORS = ((70, 70, 235), (70, 205, 70), (235, 150, 50))   # x roșu, y verde, z albastru (BGR)
LINK_FROM = np.array([170, 150, 130], dtype=float)
LINK_TO = np.array([40, 150, 250], dtype=float)


@dataclass
class ViewState:
    """Tot ce trebuie desenat într-un cadru."""
    q: np.ndarray
    target_T: Optional[np.ndarray] = None       # poza țintei detectate (cadrul lumii)
    target_has_orientation: bool = False
    target_size: float = 0.05                   # latura markerului, pentru desen
    goal_T: Optional[np.ndarray] = None         # poza dorită a vârfului sculei
    goal_mode: str = "pose"
    ik_ok: Optional[bool] = None
    collision: bool = False
    T_world_cam: Optional[np.ndarray] = None    # unde e webcam-ul
    cam_fov: Tuple[float, float] = (1.0, 0.75)  # tan(fov/2) orizontal și vertical
    base_marker_T: Optional[np.ndarray] = None  # markerul de pe masă (dacă e folosit)
    base_marker_size: float = 0.06
    hud: List[Tuple[str, tuple]] = field(default_factory=list)


class ArmView:
    def __init__(self, robot: RobotArm, width: int = 640, height: int = 480,
                 center=(0.12, 0.0, 0.15), distance: float = 1.15,
                 azimuth_deg: float = -150.0, elevation_deg: float = 24.0):
        self.robot = robot
        self.w, self.h = width, height
        self.f = 0.95 * width
        self._default = (np.array(center, dtype=float), distance, azimuth_deg, elevation_deg)
        self.reset_view()
        self.trail = collections.deque(maxlen=90)
        self._drag = None
        reach = robot.max_reach
        self.grid_step = 0.05 if reach < 0.8 else 0.1
        self.grid_extent = np.ceil(reach * 1.25 / self.grid_step) * self.grid_step

    # ------------------------------------------------------------------ cameră
    def reset_view(self):
        self.center, self.distance, self.az, self.el = (self._default[0].copy(), *self._default[1:])

    def orbit(self, d_az: float, d_el: float):
        self.az = (self.az + d_az + 180.0) % 360.0 - 180.0
        self.el = float(np.clip(self.el + d_el, -10.0, 89.0))

    def zoom(self, factor: float):
        self.distance = float(np.clip(self.distance * factor, 0.2, 10.0))

    def on_mouse(self, event, x, y, flags):
        if event == cv2.EVENT_LBUTTONDOWN:
            self._drag = (x, y)
        elif event == cv2.EVENT_LBUTTONUP:
            self._drag = None
        elif event == cv2.EVENT_MOUSEMOVE and self._drag is not None:
            if flags & cv2.EVENT_FLAG_LBUTTON:
                self.orbit(-(x - self._drag[0]) * 0.4, (y - self._drag[1]) * 0.4)
                self._drag = (x, y)
            else:
                self._drag = None
        elif event == cv2.EVENT_MOUSEWHEEL:
            self.zoom(0.9 if flags > 0 else 1.1)

    def handle_key(self, key: int) -> bool:
        """Întoarce True dacă tasta a fost folosită de vizualizare."""
        actions = {ord("a"): lambda: self.orbit(-8, 0), ord("d"): lambda: self.orbit(8, 0),
                   ord("w"): lambda: self.orbit(0, 5), ord("s"): lambda: self.orbit(0, -5),
                   ord("+"): lambda: self.zoom(0.9), ord("="): lambda: self.zoom(0.9),
                   ord("-"): lambda: self.zoom(1.1), ord("r"): self.reset_view}
        if key in actions:
            actions[key]()
            return True
        return False

    def _update_camera(self):
        az, el = np.radians(self.az), np.radians(self.el)
        eye = self.center + self.distance * np.array([np.cos(el) * np.cos(az),
                                                      np.cos(el) * np.sin(az), np.sin(el)])
        T_cw = inv_T(look_at(eye, self.center))
        self._R, self._t = T_cw[:3, :3], T_cw[:3, 3]

    # --------------------------------------------------------------- proiecție
    def _to_cam(self, P):
        return np.atleast_2d(P) @ self._R.T + self._t

    def _px(self, Pc):
        return self.f * Pc[:, :2] / Pc[:, 2:3] + np.array([self.w / 2.0, self.h / 2.0])

    def _segment(self, img, a, b, color, thickness=1, near=0.05):
        """Desenează segmentul 3D a-b, tăiat la planul apropiat al camerei virtuale."""
        pa, pb = self._to_cam(np.vstack([a, b]))
        if pa[2] < near and pb[2] < near:
            return
        if pa[2] < near or pb[2] < near:
            s = (near - pa[2]) / (pb[2] - pa[2])
            cut = pa + s * (pb - pa)
            pa, pb = (cut, pb) if pa[2] < near else (pa, cut)
        uv = self._px(np.vstack([pa, pb]))
        if not np.all(np.isfinite(uv)) or np.abs(uv).max() > 1e5:
            return
        p1, p2 = (tuple(int(round(c)) for c in pt) for pt in uv)
        cv2.line(img, p1, p2, color, int(max(1, thickness)), cv2.LINE_AA)

    def _point(self, P):
        Pc = self._to_cam(P)
        if Pc[0, 2] < 0.05:
            return None, None
        uv = self._px(Pc)[0]
        return (int(round(uv[0])), int(round(uv[1]))), float(Pc[0, 2])

    def _axes(self, img, T, length, thickness=2):
        for k in range(3):
            self._segment(img, T[:3, 3], T[:3, 3] + length * T[:3, k], AX_COLORS[k], thickness)

    # ------------------------------------------------------------------- desen
    def render(self, s: ViewState) -> np.ndarray:
        self._update_camera()
        img = np.full((self.h, self.w, 3), BG, dtype=np.uint8)
        self._draw_table(img)
        if s.base_marker_T is not None:
            self._draw_base_marker(img, s.base_marker_T, s.base_marker_size)
        fk = self.robot.forward(s.q, with_links=True)
        self.trail.append(fk.T_ee[:3, 3].copy())
        self._draw_trail(img)
        if s.T_world_cam is not None:
            self._draw_camera(img, s.T_world_cam, s.cam_fov)
        self._draw_robot(img, fk, s.collision)
        if s.target_T is not None:
            self._draw_target(img, s)
        self._draw_hud(img, s)
        return img

    def _draw_table(self, img):
        e, st = self.grid_extent, self.grid_step
        ticks = np.arange(-e, e + 1e-9, st)
        for v in ticks:
            main = abs(round(v / 0.25) * 0.25 - v) < 1e-6 if st < 0.1 else abs(round(v / 0.5) * 0.5 - v) < 1e-6
            color = GRID_MAIN if main else GRID
            self._segment(img, (v, -e, 0), (v, e, 0), color)
            self._segment(img, (-e, v, 0), (e, v, 0), color)
        # soclul robotului
        ang = np.linspace(0, 2 * np.pi, 28, endpoint=False)
        r = 0.06 if self.robot.max_reach < 0.8 else 0.09
        ring = np.stack([r * np.cos(ang), r * np.sin(ang), np.zeros_like(ang)], 1) + self.robot.T_base[:3, 3]
        Pc = self._to_cam(ring)
        if np.all(Pc[:, 2] > 0.05):
            cv2.fillPoly(img, [np.round(self._px(Pc)).astype(np.int32)], (75, 72, 70), cv2.LINE_AA)
        self._axes(img, np.eye(4), 0.08 if r < 0.08 else 0.15, 1)

    def _draw_base_marker(self, img, T, size):
        h = size / 2.0
        sq = [T[:3, 3] + T[:3, :3] @ np.array(c) for c in ((-h, h, 0), (h, h, 0), (h, -h, 0), (-h, -h, 0))]
        Pc = self._to_cam(np.array(sq))
        if np.all(Pc[:, 2] > 0.05):
            cv2.fillPoly(img, [np.round(self._px(Pc)).astype(np.int32)], (90, 80, 60), cv2.LINE_AA)
        for i in range(4):
            self._segment(img, sq[i], sq[(i + 1) % 4], (255, 190, 0), 1)
        # săgeata: latura de sus a markerului (axa y) arată spre fața robotului
        self._segment(img, T[:3, 3], T[:3, 3] + T[:3, 1] * size, (255, 190, 0), 1)
        uv, _ = self._point(sq[2])
        if uv:
            _text(img, "marker baza", (uv[0] + 4, uv[1] + 12), (255, 190, 0), 0.38)

    def _draw_trail(self, img):
        pts = list(self.trail)
        for i in range(1, len(pts)):
            k = i / len(pts)
            self._segment(img, pts[i - 1], pts[i], tuple(int(c * k) for c in (200, 120, 255)), 1)

    def _draw_camera(self, img, T, fov, depth=None):
        depth = depth or (0.06 if self.robot.max_reach < 0.8 else 0.12)
        tx, ty = fov
        corners = [T[:3, 3] + depth * (T[:3, :3] @ np.array([sx * tx, sy * ty, 1.0]))
                   for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]
        for i in range(4):
            self._segment(img, T[:3, 3], corners[i], DIM, 1)
            self._segment(img, corners[i], corners[(i + 1) % 4], DIM, 1)
        uv, _ = self._point(T[:3, 3])
        if uv:
            _text(img, "webcam", (uv[0] + 6, uv[1] - 6), DIM, 0.4)

    def _draw_robot(self, img, fk: FKResult, collision: bool):
        pts = fk.link_points
        n_links = len(pts) - 2                    # ultimul segment (scula) se desenează separat
        segs = []
        for i in range(n_links):
            a, b = pts[i], pts[i + 1]
            if np.linalg.norm(b - a) < 1e-6:
                continue
            depth = self._to_cam((a + b) / 2.0)[0, 2]
            col = LINK_FROM + (LINK_TO - LINK_FROM) * (i / max(n_links - 1, 1))
            segs.append((depth, a, b, (80, 80, 235) if collision else tuple(int(c) for c in col)))
        for depth, a, b, col in sorted(segs, key=lambda s: -s[0]):
            th = np.clip(self.f * 0.024 / max(depth, 0.05), 3, 18)
            self._segment(img, a, b, (20, 20, 20), th + 3)
            self._segment(img, a, b, col, th)
        # articulațiile și axele lor de rotație
        L = 0.035 if self.robot.max_reach < 0.8 else 0.07
        for p, ax in zip(fk.points, fk.axes):
            self._segment(img, p - ax * L * 0.5, p + ax * L * 0.5, JOINT_AXIS, 2)
            uv, z = self._point(p)
            if uv:
                rad = int(np.clip(self.f * 0.012 / z, 3, 10))
                cv2.circle(img, uv, rad, (235, 235, 235), -1, cv2.LINE_AA)
                cv2.circle(img, uv, rad, (30, 30, 30), 1, cv2.LINE_AA)
        self._draw_gripper(img, fk.T_flange, fk.T_ee)

    def _draw_gripper(self, img, T_flange, T_ee):
        z, y = T_ee[:3, 2], T_ee[:3, 1]
        tip = T_ee[:3, 3]
        size = 0.02 if self.robot.max_reach < 0.8 else 0.04
        palm = tip - 1.6 * size * z
        col = (210, 210, 210)
        self._segment(img, T_flange[:3, 3], palm, col, 4)
        self._segment(img, palm + size * y, palm - size * y, col, 3)
        for sgn in (1, -1):
            self._segment(img, palm + sgn * size * y, tip + sgn * size * 0.8 * y, col, 3)
        self._axes(img, T_ee, 1.6 * size, 2)

    def _draw_target(self, img, s: ViewState):
        T = s.target_T
        color = OK if s.ik_ok else (WARN if s.ik_ok is None else BAD)
        if s.target_has_orientation:
            h = s.target_size / 2.0
            sq = [T[:3, 3] + T[:3, :3] @ np.array(c) for c in ((-h, h, 0), (h, h, 0), (h, -h, 0), (-h, -h, 0))]
            for i in range(4):
                self._segment(img, sq[i], sq[(i + 1) % 4], color, 2)
            self._axes(img, T, s.target_size * 0.8, 2)
        else:
            uv, z = self._point(T[:3, 3])
            if uv:
                cv2.circle(img, uv, int(np.clip(self.f * 0.03 / z, 4, 30)), color, 2, cv2.LINE_AA)
            # proiecția pe masă, ca să se înțeleagă înălțimea
            self._segment(img, T[:3, 3], (T[0, 3], T[1, 3], 0.0), DIM, 1)
        if s.goal_T is not None:
            # vârful sculei ar trebui să ajungă în goal; linia arată cât mai are
            ee = self.robot.fk(s.q)[:3, 3]
            if np.linalg.norm(ee - s.goal_T[:3, 3]) > 0.005:
                self._segment(img, ee, s.goal_T[:3, 3], color, 1)
            uv, _ = self._point(s.goal_T[:3, 3])
            if uv:
                cv2.drawMarker(img, uv, color, cv2.MARKER_CROSS, 10, 1, cv2.LINE_AA)

    def _draw_hud(self, img, s: ViewState):
        if s.hud:
            # fundal semitransparent, ca textul să se citească peste scena 3D
            w = max(cv2.getTextSize(t, cv2.FONT_HERSHEY_SIMPLEX, 0.48, 1)[0][0] for t, _ in s.hud)
            overlay = img.copy()
            cv2.rectangle(overlay, (4, 4), (min(self.w - 4, 18 + w), 10 + 19 * len(s.hud)), (20, 20, 20), -1)
            cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
        y = 20
        for text, color in s.hud:
            _text(img, text, (10, y), color, 0.48)
            y += 19
        # unghiurile articulațiilor, cu bare care arată poziția în cursa fiecăreia
        rob = self.robot
        n = rob.n
        x0, bar_w, row = 10, 110, 17
        top = self.h - 10 - row * n
        overlay = img.copy()
        cv2.rectangle(overlay, (4, top - 16), (x0 + 205 + bar_w, self.h - 4), (20, 20, 20), -1)
        cv2.addWeighted(overlay, 0.55, img, 0.45, 0, img)
        _text(img, "Unghiuri articulatii (grade)", (x0, top - 3), DIM, 0.42)
        for i in range(n):
            yy = top + 14 + i * row
            qd = np.degrees(s.q[i])
            lo, hi = np.degrees(rob.lower[i]), np.degrees(rob.upper[i])
            near = min(qd - lo, hi - qd) < 5.0
            col = BAD if near else TEXT
            _text(img, f"J{i + 1} {rob.joints[i].name[:14]}", (x0, yy), col, 0.42)
            value = f"{qd:+.1f}"                     # aliniat la dreapta, înaintea barei
            (tw, _), _ = cv2.getTextSize(value, cv2.FONT_HERSHEY_SIMPLEX, 0.42, 1)
            _text(img, value, (x0 + 188 - tw, yy), col, 0.42)
            bx = x0 + 200
            cv2.rectangle(img, (bx, yy - 9), (bx + bar_w, yy - 1), (90, 90, 90), 1)
            frac = (qd - lo) / max(hi - lo, 1e-9)
            px = int(bx + np.clip(frac, 0, 1) * bar_w)
            zero = int(bx + np.clip(-lo / max(hi - lo, 1e-9), 0, 1) * bar_w)
            cv2.line(img, (zero, yy - 9), (zero, yy - 1), (110, 110, 110), 1)
            cv2.rectangle(img, (min(zero, px), yy - 7), (max(zero, px), yy - 3), col, -1)
