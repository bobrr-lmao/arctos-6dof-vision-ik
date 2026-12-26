"""
Cinematica brațului: cinematică directă (FK), Jacobianul geometric și
cinematică inversă (IK) numerică.

Brațul se poate descrie în trei feluri (toate ajung la aceeași formă internă):
  - tabel Denavit-Hartenberg standard (Spong/Siciliano),
  - tabel DH modificat (Craig),
  - ca în URDF: pentru fiecare articulație, transformarea fixă față de cadrul
    anterior (origin xyz + rpy) și axa de rotație. Așa sunt descrise brațele în ROS,
    de exemplu Arctos; vezi și load_urdf_chain().

Forma internă comună:  T = T_bază · Π_i [ A_i · Rot(axa_i, q_i + offset_i) ] · T_ultim · T_sculă

IK folosește metoda Levenberg-Marquardt (cele mai mici pătrate amortizate):

    Δq = (JᵀJ + λ·I)⁻¹ · Jᵀ · e

- e  = eroarea efectorului final (poziție + orientare ponderată),
- J  = Jacobianul (cum se mișcă efectorul când se rotește fiecare articulație),
- λ  = amortizarea: crește lângă singularități sau când un pas nu reduce eroarea,
       scade când pașii merg bine.
"""
from __future__ import annotations

import os
import time
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from typing import List, Optional

import numpy as np

from transforms import (R_from_rpy, make_T, rot_x, rot_z, rotation_angle,
                        rotvec_between_vectors, rotvec_from_R, skew)


@dataclass
class Joint:
    """O articulație de rotație descrisă prin parametri DH (unghiuri în radiani)."""
    name: str
    a: float              # lungimea segmentului [m]
    alpha: float          # răsucirea segmentului [rad]
    d: float              # decalajul pe axa z [m]
    offset: float = 0.0   # theta = q + offset [rad]
    q_min: float = -np.pi
    q_max: float = np.pi


@dataclass
class UrdfJoint:
    """O articulație de rotație descrisă ca în URDF.

    origin = transformarea fixă (4x4) de la cadrul anterior la cadrul articulației,
    axis   = axa de rotație, exprimată în cadrul articulației.
    """
    name: str
    origin: np.ndarray
    axis: tuple = (0.0, 0.0, 1.0)
    q_min: float = -np.pi
    q_max: float = np.pi
    offset: float = 0.0


@dataclass
class FKResult:
    frames: List[np.ndarray]   # cadrul de după fiecare articulație (indicele 0 = baza)
    T_flange: np.ndarray       # flanșa: capătul ultimului segment, fără sculă
    T_ee: np.ndarray           # poza vârfului sculei (gripper) în cadrul bazei
    axes: np.ndarray           # (n, 3) axele de rotație ale articulațiilor
    points: np.ndarray         # (n, 3) câte un punct de pe fiecare axă
    link_points: Optional[np.ndarray] = None  # polilinia segmentelor, pentru desen


@dataclass
class _Chain:
    """Forma internă comună a lanțului cinematic."""
    A: List[np.ndarray] = field(default_factory=list)       # transformări fixe înaintea articulațiilor
    axes: List[np.ndarray] = field(default_factory=list)    # axe unitare, în cadrul articulației
    via: List[list] = field(default_factory=list)           # puncte intermediare, doar pentru desen
    T_last: np.ndarray = field(default_factory=lambda: np.eye(4))
    via_last: list = field(default_factory=list)


def _dh_chain(joints, convention) -> _Chain:
    ch = _Chain()
    z = np.array([0.0, 0.0, 1.0])
    for j in joints:
        if convention == "standard":
            # T_i = Rz(θ)·Tz(d)·Tx(a)·Rx(α): partea fixă C_i vine DUPĂ rotația articulației,
            # deci devine A-ul articulației următoare.
            C = make_T(p=(j.a, 0.0, j.d)) @ make_T(rot_x(j.alpha))
            if not ch.A:
                ch.A.append(np.eye(4))
                ch.via.append([])
            ch.axes.append(z)
            ch.A.append(C)
            ch.via.append([np.array([0.0, 0.0, j.d])])
        else:
            # T_i = Rx(α)·Tx(a)·Rz(θ)·Tz(d) = [Rx(α)·Tx(a)·Tz(d)]·Rz(θ)  (Rz și Tz comută)
            C = make_T(rot_x(j.alpha)) @ make_T(p=(j.a, 0.0, 0.0)) @ make_T(p=(0.0, 0.0, j.d))
            ch.A.append(C)
            ch.axes.append(z)
            ch.via.append([np.array([j.a, 0.0, 0.0])])
    if convention == "standard":
        ch.T_last = ch.A.pop()          # C_n: de la ultima articulație la flanșă
        ch.via_last = ch.via.pop()
    return ch


def _urdf_chain(joints) -> _Chain:
    ch = _Chain()
    for j in joints:
        origin = np.asarray(j.origin, dtype=float)
        axis_local = np.asarray(j.axis, dtype=float)
        axis_local = axis_local / np.linalg.norm(axis_local)
        ch.A.append(origin)
        ch.axes.append(axis_local)
        # Pentru desen: segmentul merge întâi perpendicular pe axa articulației,
        # apoi de-a lungul ei (decalajul lateral), ca să arate ca piesele reale.
        p = origin[:3, 3]
        a_parent = origin[:3, :3] @ axis_local
        ch.via.append([p - (p @ a_parent) * a_parent])
    return ch


class RobotArm:
    """Braț serial cu articulații de rotație (descris prin DH sau ca în URDF)."""

    CONVENTIONS = ("standard", "modified", "urdf")

    def __init__(self, name, joints, convention="standard", tool_length=0.0,
                 q_home=None, T_base=None, T_tool=None):
        if convention not in self.CONVENTIONS:
            raise ValueError(f"convention trebuie sa fie una din {self.CONVENTIONS}")
        self.name = name
        self.joints = list(joints)
        self.convention = convention
        self.T_base = np.eye(4) if T_base is None else np.asarray(T_base, dtype=float)
        self.T_tool = (make_T(p=(0.0, 0.0, tool_length)) if T_tool is None
                       else np.asarray(T_tool, dtype=float))
        self.lower = np.array([j.q_min for j in self.joints])
        self.upper = np.array([j.q_max for j in self.joints])
        self._offset = np.array([j.offset for j in self.joints])
        # Articulațiile cu cursă mai mare de o tură pot atinge același unghi în două feluri
        # (ex. +170° și -190°); vezi closest_equivalent().
        self.multi_turn = (self.upper - self.lower) > 2.0 * np.pi + 1e-9
        self.q_home = self.clip(np.zeros(self.n) if q_home is None else np.asarray(q_home, float))

        ch = _urdf_chain(self.joints) if convention == "urdf" else _dh_chain(self.joints, convention)
        self._A, self._via, self._T_last, self._via_last = ch.A, ch.via, ch.T_last, ch.via_last
        self._axes = ch.axes
        self._K = [skew(a) for a in ch.axes]           # pentru formula lui Rodrigues
        self._KK = [K @ K for K in self._K]
        self._A_eye = [bool(np.allclose(A, np.eye(4))) for A in self._A]
        # Axele paralele cu x, y sau z (aproape toate brațele) au o formulă directă, mai rapidă.
        self._fast = []
        for a in ch.axes:
            k = int(np.argmax(np.abs(a)))
            self._fast.append((k, float(np.sign(a[k]))) if abs(abs(a[k]) - 1.0) < 1e-12 else None)

        # Margine superioară garantată a razei de acțiune (măsurată din originea bazei).
        self.max_reach = float(sum(np.linalg.norm(A[:3, 3]) for A in self._A)
                               + np.linalg.norm(self._T_last[:3, 3])
                               + np.linalg.norm(self.T_tool[:3, 3]))

    # ------------------------------------------------------------------ utilitare
    @classmethod
    def from_config(cls, name: str, cfg: dict) -> "RobotArm":
        """Creează robotul dintr-un preset din config.ROBOTS (unghiuri în grade)."""
        convention = cfg.get("convention", "standard")
        T_tool = None
        if "urdf_file" in cfg:
            joints, T_end = load_urdf_chain(cfg["urdf_file"], cfg["tip_link"], cfg.get("base_link"))
            convention = "urdf"
            T_tool = T_end @ _tool_from_config(cfg)
            for j, lim in zip(joints, cfg.get("limits_deg", [])):
                j.q_min, j.q_max = np.radians(lim[0]), np.radians(lim[1])
        elif convention == "urdf":
            joints = [UrdfJoint(n, make_T(R_from_rpy(*np.radians(rpy)), xyz), axis,
                                np.radians(lo), np.radians(hi))
                      for (n, xyz, rpy, axis, lo, hi) in cfg["joints"]]
            T_tool = _tool_from_config(cfg)
        else:
            joints = [Joint(n, a, np.radians(al), d, np.radians(off), np.radians(lo), np.radians(hi))
                      for (n, a, al, d, off, lo, hi) in cfg["joints"]]
        home = np.radians(cfg.get("home_deg", [0.0] * len(joints)))
        T_base = make_T(rot_z(np.radians(cfg.get("base_yaw_deg", 0.0))))
        return cls(name, joints, convention, tool_length=cfg.get("tool_length", 0.0),
                   q_home=home, T_base=T_base, T_tool=T_tool)

    @property
    def n(self) -> int:
        return len(self.joints)

    @property
    def joint_names(self) -> List[str]:
        return [j.name for j in self.joints]

    def clip(self, q) -> np.ndarray:
        """Aduce unghiurile în limitele articulațiilor."""
        return np.clip(np.asarray(q, dtype=float), self.lower, self.upper)

    def closest_equivalent(self, q, q_ref) -> np.ndarray:
        """Pentru articulațiile cu cursă de peste o tură, alege varianta q ± 2π·k cea mai
        apropiată de q_ref (aceeași poză, dar fără o rotire inutilă de 360°)."""
        q = np.array(q, dtype=float)
        two_pi = 2.0 * np.pi
        for i in np.flatnonzero(self.multi_turn):
            k0 = np.round((q_ref[i] - q[i]) / two_pi)
            options = [q[i] + two_pi * k for k in (k0 - 1, k0, k0 + 1)]
            options = [v for v in options if self.lower[i] <= v <= self.upper[i]] or [q[i]]
            q[i] = min(options, key=lambda v: abs(v - q_ref[i]))
        return q

    def joints_at_limit(self, q, tol_rad: float = np.radians(0.5)) -> List[int]:
        q = np.asarray(q, dtype=float)
        return [int(i) for i in np.flatnonzero((q <= self.lower + tol_rad) | (q >= self.upper - tol_rad))]

    def random_q(self, rng: np.random.Generator) -> np.ndarray:
        return rng.uniform(self.lower, self.upper)

    # --------------------------------------------------------- cinematică directă
    def forward(self, q, with_links: bool = False) -> FKResult:
        """Cinematica directă: unghiurile articulațiilor -> poziția fiecărui cadru."""
        q = np.asarray(q, dtype=float) + self._offset
        T = self.T_base.copy()
        frames = [T]
        axes = np.empty((self.n, 3))
        points = np.empty((self.n, 3))
        links = [T[:3, 3].copy()] if with_links else None
        for i in range(self.n):
            if with_links:
                links.extend(T[:3, :3] @ v + T[:3, 3] for v in self._via[i])
            if not self._A_eye[i]:
                T = T @ self._A[i]
            axes[i] = T[:3, :3] @ self._axes[i]
            points[i] = T[:3, 3]
            if with_links:
                links.append(T[:3, 3].copy())
            c, s = np.cos(q[i]), np.sin(q[i])
            T = T @ self._joint_rotation(i, c, s)
            frames.append(T)
        if with_links:
            links.extend(T[:3, :3] @ v + T[:3, 3] for v in self._via_last)
        T_flange = T @ self._T_last
        T_ee = T_flange @ self.T_tool
        if with_links:
            links.append(T_flange[:3, 3].copy())
            links.append(T_ee[:3, 3].copy())
        return FKResult(frames, T_flange, T_ee, axes, points, np.array(links) if with_links else None)

    def _joint_rotation(self, i: int, c: float, s: float) -> np.ndarray:
        """Rotația articulației i (4x4) pentru cos/sin date."""
        fast = self._fast[i]
        if fast is None:                     # axă oarecare: formula lui Rodrigues
            R = np.eye(4)
            R[:3, :3] = np.eye(3) + s * self._K[i] + (1.0 - c) * self._KK[i]
            return R
        k, sign = fast
        s = s * sign
        if k == 2:
            return np.array([[c, -s, 0.0, 0.0], [s, c, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [0.0, 0.0, 0.0, 1.0]])
        if k == 0:
            return np.array([[1.0, 0.0, 0.0, 0.0], [0.0, c, -s, 0.0], [0.0, s, c, 0.0], [0.0, 0.0, 0.0, 1.0]])
        return np.array([[c, 0.0, s, 0.0], [0.0, 1.0, 0.0, 0.0], [-s, 0.0, c, 0.0], [0.0, 0.0, 0.0, 1.0]])

    def fk(self, q) -> np.ndarray:
        """Poza (4x4) vârfului sculei pentru unghiurile q."""
        return self.forward(q).T_ee

    def jacobian(self, q=None, fk: Optional[FKResult] = None) -> np.ndarray:
        """Jacobianul geometric 6×n în cadrul bazei: [v; ω] = J · q̇."""
        if fk is None:
            fk = self.forward(q)
        p = fk.T_ee[:3, 3]
        J = np.empty((6, self.n))
        J[:3] = np.cross(fk.axes, p - fk.points).T   # viteză liniară: z_i × (p - o_i)
        J[3:] = fk.axes.T                            # viteză unghiulară: z_i
        return J

    # ------------------------------------------------------------------ siguranță
    def below_table(self, q, table_z: float = 0.0, margin: float = 0.005) -> bool:
        """True dacă vreo parte a brațului (în afară de bază) coboară sub planul mesei."""
        # Baza și punctele până la prima articulație inclusiv stau fixe pe masă; verificăm
        # doar ce vine după ele (punctele segmentelor și mijloacele lor).
        pts = self.forward(q, with_links=True).link_points[2 + len(self._via[0]):]
        mids = 0.5 * (pts[1:] + pts[:-1])
        limit = table_z + margin
        return bool(np.any(pts[:, 2] < limit) or np.any(mids[:, 2] < limit))


def _tool_from_config(cfg) -> np.ndarray:
    tool = cfg.get("tool")
    if tool is None:
        return make_T(p=(0.0, 0.0, cfg.get("tool_length", 0.0)))
    return make_T(R_from_rpy(*np.radians(tool.get("rpy_deg", (0, 0, 0)))), tool.get("xyz", (0, 0, 0)))


def load_urdf_chain(source: str, tip_link: str, base_link: Optional[str] = None):
    """Citește lanțul de articulații de la base_link la tip_link dintr-un URDF.

    source = calea fișierului .urdf sau chiar textul XML. Articulațiile fixe se
    contopesc în transformarea următoare. Întoarce (articulații, T_capăt), unde
    T_capăt = transformarea fixă de după ultima articulație (de ex. până la gripper).
    """
    text = source
    if os.path.exists(source):
        with open(source, encoding="utf-8") as f:
            text = f.read()
    # Unele fișiere generate conțin mai multe documente lipite; îl citim doar pe primul.
    start = text.find("<robot")
    end = text.find("</robot>", start)
    if start < 0 or end < 0:
        raise ValueError("Nu gasesc elementul <robot> in URDF")
    root = ET.fromstring(text[start:end + len("</robot>")])

    def vec(elem, attr, default):
        return np.array([float(v) for v in elem.get(attr, default).split()]) if elem is not None \
            else np.array([float(v) for v in default.split()])

    by_child = {j.find("child").get("link"): j for j in root.findall("joint")}
    chain, link = [], tip_link
    while link in by_child and link != base_link:
        j = by_child[link]
        chain.append(j)
        link = j.find("parent").get("link")
    if base_link is not None and link != base_link:
        raise ValueError(f"{tip_link} nu e legat de {base_link} in URDF")
    if not chain:
        raise ValueError(f"Nu gasesc in URDF un lant care sa ajunga la {tip_link}")
    joints, pending = [], np.eye(4)
    for j in reversed(chain):
        origin = j.find("origin")
        T = pending @ make_T(R_from_rpy(*vec(origin, "rpy", "0 0 0")), vec(origin, "xyz", "0 0 0"))
        kind = j.get("type")
        if kind == "fixed":
            pending = T
            continue
        if kind not in ("revolute", "continuous"):
            raise ValueError(f"Articulatia {j.get('name')} e de tip '{kind}' (suportate: revolute, continuous)")
        limit = j.find("limit")
        lo, hi = -np.pi, np.pi
        if kind == "revolute" and limit is not None:
            lo, hi = float(limit.get("lower", -np.pi)), float(limit.get("upper", np.pi))
        joints.append(UrdfJoint(j.get("name"), T, tuple(vec(j.find("axis"), "xyz", "1 0 0")), lo, hi))
        pending = np.eye(4)
    return joints, pending


def rate_limit(q_current, q_target, max_delta) -> np.ndarray:
    """Apropie q_current de q_target cu cel mult max_delta (rad) pe fiecare articulație.

    max_delta poate fi un număr sau câte o valoare pentru fiecare articulație. Fiecare
    articulație merge spre ținta ei cu viteza ei maximă, independent de celelalte:
    la urmărirea unei ținte, umărul și cotul ajung repede, chiar dacă încheietura
    (mai lentă sau cu drum mai lung) mai are de rotit.
    """
    q_current = np.asarray(q_current, dtype=float)
    lim = np.abs(np.broadcast_to(np.asarray(max_delta, dtype=float), q_current.shape))
    dq = np.asarray(q_target, dtype=float) - q_current
    return q_current + np.clip(dq, -lim, lim)


@dataclass
class IKResult:
    q: np.ndarray        # unghiurile găsite (rad)
    success: bool        # a atins toleranțele (soluție exactă)
    pos_error: float     # eroarea de poziție rămasă [m]
    rot_error: float     # eroarea de orientare rămasă [rad]
    iterations: int
    restarts: int
    time_ms: float
    reachable: bool      # ținta e în raza maximă de acțiune
    mode: str
    note: str = ""       # explicație când soluția e doar aproximativă


@dataclass
class _Attempt:
    q: np.ndarray
    ok: bool
    cost: float
    pos_err: float
    rot_err: float
    iters: int


class IKSolver:
    """Cinematică inversă numerică (Levenberg-Marquardt) cu limite de articulații.

    Moduri:
      "pose"     - poziție + orientare completă (6 constrângeri),
      "axis"     - poziție + direcția axei z a sculei; rotația în jurul ei e liberă (5),
      "position" - doar poziția vârfului sculei (3).

    Strategia pentru urmărirea unei ținte în mișcare (vezi solve()):
      1. pornim de la soluția anterioară, cu articulațiile lăsate să se miște cel mult
         `trust_region` (o „regiune de încredere”) -> mișcări continue;
      2. dacă nu ajungem exact, dar suntem aproape (o articulație e la limită sau brațul
         e lângă o singularitate), păstrăm soluția aproximativă: brațul nu sare brusc;
      3. dacă suntem departe de țintă, renunțăm la limitare și, la nevoie, repornim
         din alte configurații, păstrând soluția cea mai apropiată de cea curentă.
    """

    MODES = ("pose", "axis", "position")

    def __init__(self, robot: RobotArm, pos_tol=5e-4, rot_tol=np.radians(0.5),
                 max_iters=100, rot_weight=0.25, max_restarts=8, time_budget_ms=25.0,
                 max_step=0.4, trust_region=np.radians(15.0), approx_pos=0.02,
                 approx_rot=np.radians(20.0), seed=0):
        self.robot = robot
        self.pos_tol = pos_tol
        self.rot_tol = rot_tol
        self.max_iters = max_iters
        self.rot_weight = rot_weight      # [m/rad]: cât „cântărește” 1 rad față de 1 m
        self.max_restarts = max_restarts
        self.time_budget_ms = time_budget_ms
        self.max_step = max_step          # pas maxim pe articulație per iterație [rad]
        self.trust_region = trust_region  # mișcarea maximă pe articulație la pasul 1 [rad]
        self.approx_pos = approx_pos      # sub aceste erori, o soluție aproximativă
        self.approx_rot = approx_rot      # e preferată unui salt de configurație
        self.rng = np.random.default_rng(seed)
        self._failed = None               # ultima țintă la care nici repornirile n-au ajutat

    # ------------------------------------------------------------------ API
    def solve(self, T_goal, q0=None, mode: str = "pose", is_valid=None,
              explore: bool = False) -> IKResult:
        """Găsește unghiurile pentru poza T_goal (4x4, în cadrul bazei).

        q0        punctul de start, de obicei soluția din cadrul video anterior;
        is_valid  funcție q -> bool pentru verificări suplimentare (ex. să nu atingă masa);
        explore   caută mai multe soluții și o alege pe cea mai „comodă” (aproape de q0,
                  departe de limitele articulațiilor). Util când ținta abia a apărut.
        """
        if mode not in self.MODES:
            raise ValueError(f"mod IK necunoscut: {mode}")
        t0 = time.perf_counter()
        rob = self.robot
        T_goal = np.asarray(T_goal, dtype=float)
        q0 = rob.q_home.copy() if q0 is None else rob.clip(q0)
        reachable = bool(np.linalg.norm(T_goal[:3, 3] - rob.T_base[:3, 3]) <= rob.max_reach)
        valid = (lambda q: True) if is_valid is None else is_valid

        def accept(att):
            return att.ok and valid(att.q)

        # 1) Pași mici în jurul soluției anterioare (mișcare continuă).
        lo = np.maximum(rob.lower, q0 - self.trust_region)
        hi = np.minimum(rob.upper, q0 + self.trust_region)
        best = self._descend(T_goal, q0, mode, lo, hi)
        iters, restarts = best.iters, 0
        if not explore and (accept(best) or (self._close_enough(best) and valid(best.q))):
            return self._result(best, q0, mode, iters, restarts, t0, reachable, valid)

        # 2) Fără limita de pas: ținta s-a mutat mult sau abia a apărut.
        candidates = [best] if accept(best) else []
        if not candidates:
            att = self._descend(T_goal, best.q, mode, rob.lower, rob.upper)
            iters += att.iters
            if accept(att):
                candidates.append(att)
            elif valid(att.q) and (att.cost < best.cost or not valid(best.q)):
                best = att

        # 3) Reporniri din „home” și din configurații aleatoare; păstrăm cea mai bună soluție.
        need = 3 if explore else (0 if candidates else 3)
        if len(candidates) < need and reachable and not self._near_failed(T_goal, mode):
            starts = [rob.q_home] if not np.allclose(q0, rob.q_home) else []
            while (restarts < self.max_restarts and len(candidates) < need
                   and (time.perf_counter() - t0) * 1000.0 < self.time_budget_ms):
                start = starts.pop() if starts else rob.random_q(self.rng)
                restarts += 1
                att = self._descend(T_goal, start, mode, rob.lower, rob.upper)
                iters += att.iters
                if accept(att):
                    candidates.append(att)
                elif valid(att.q) and (att.cost < 0.25 * best.cost or not valid(best.q)):
                    # O soluție aproximativă dintr-o configurație îndepărtată e acceptată
                    # doar dacă e clar mai bună; altfel brațul ar „sări” degeaba.
                    best = att
            self._failed = None if candidates else (T_goal.copy(), mode)
        if candidates:
            best = min(candidates, key=lambda a: self._preference(a.q, q0))
        return self._result(best, q0, mode, iters, restarts, t0, reachable, valid)

    def manipulability(self, q, mode: str = "pose") -> float:
        """Cea mai mică valoare singulară a Jacobianului: aproape de 0 = singularitate."""
        J = self._task_jacobian(self.robot.forward(q), mode)
        return float(np.linalg.svd(J, compute_uv=False)[-1])

    # --------------------------------------------------------------- intern
    def _result(self, att, q0, mode, iters, restarts, t0, reachable, valid) -> IKResult:
        q = self.robot.closest_equivalent(att.q, q0)
        ok = att.ok and valid(q)
        if ok:
            self._failed = None
        if ok:
            note = ""
        elif not valid(q):
            note = "solutia ar atinge masa"
        else:
            note = self._explain(q, mode, reachable)
        return IKResult(q=q, success=ok, pos_error=att.pos_err, rot_error=att.rot_err,
                        iterations=iters, restarts=restarts,
                        time_ms=(time.perf_counter() - t0) * 1000.0, reachable=reachable,
                        mode=mode, note=note)

    def _preference(self, q, q0, margin=np.radians(15.0)) -> float:
        """Cât de „incomodă” e o soluție: distanța față de q0 plus o penalizare
        pentru articulațiile aflate la mai puțin de 15° de limită."""
        rob = self.robot
        q = rob.closest_equivalent(q, q0)
        room = np.minimum(q - rob.lower, rob.upper - q)
        return float(np.linalg.norm(q - q0) + 2.0 * np.sum(np.maximum(0.0, margin - room)))

    def _close_enough(self, att: _Attempt) -> bool:
        return att.pos_err < self.approx_pos and att.rot_err < self.approx_rot

    def _near_failed(self, T_goal, mode) -> bool:
        """Ținta e practic aceeași cu una la care repornirile au eșuat deja?

        Când ținta e în afara razei și stă pe loc, nu are rost să consumăm
        tot bugetul de timp la fiecare cadru video.
        """
        if self._failed is None or self._failed[1] != mode:
            return False
        T_f = self._failed[0]
        return (np.linalg.norm(T_f[:3, 3] - T_goal[:3, 3]) < 0.01
                and rotation_angle(T_f[:3, :3], T_goal[:3, :3]) < np.radians(5.0))

    def _explain(self, q, mode, reachable) -> str:
        if not reachable:
            return "tinta e in afara razei de actiune"
        limits = self.robot.joints_at_limit(q)
        if limits:
            return "la limita: " + ", ".join(f"J{i + 1}" for i in limits)
        if self.manipulability(q, mode) < 0.01:
            return "aproape de o singularitate"
        return "aproximativ (urmareste tinta)"

    def _errors(self, T_goal, T, mode):
        e_p = T_goal[:3, 3] - T[:3, 3]
        pos_err = float(np.linalg.norm(e_p))
        if mode == "position":
            return e_p, pos_err, 0.0
        if mode == "pose":
            e_o = rotvec_from_R(T_goal[:3, :3] @ T[:3, :3].T)
        else:
            e_o = rotvec_between_vectors(T[:3, 2], T_goal[:3, 2])
        return np.concatenate([e_p, self.rot_weight * e_o]), pos_err, float(np.linalg.norm(e_o))

    def _task_jacobian(self, fk: FKResult, mode):
        J = self.robot.jacobian(fk=fk)
        if mode == "position":
            return J[:3]
        Jw = J[3:]
        if mode == "axis":
            z = fk.T_ee[:3, 2]
            Jw = Jw - np.outer(z, z @ Jw)   # rotația în jurul axei sculei nu contează
        return np.vstack([J[:3], self.rot_weight * Jw])

    def _descend(self, T_goal, q, mode, lo, hi) -> _Attempt:
        """Levenberg-Marquardt pornind din q, cu articulațiile ținute în [lo, hi]."""
        rob = self.robot
        q = np.clip(q, lo, hi)
        fk = rob.forward(q)
        e, pe, re = self._errors(T_goal, fk.T_ee, mode)
        cost = float(e @ e)
        lam = 1e-3
        it = stall = 0
        while it < self.max_iters and not (pe < self.pos_tol and re < self.rot_tol):
            it += 1
            J = self._task_jacobian(fk, mode)
            H = J.T @ J
            g = J.T @ e
            improved = False
            while lam <= 1e4:
                dq = self._step(H, g, lam, q, lo, hi)
                m = float(np.max(np.abs(dq)))
                if m > self.max_step:
                    dq *= self.max_step / m
                q_new = np.clip(q + dq, lo, hi)
                fk_new = rob.forward(q_new)
                e_new, pe_new, re_new = self._errors(T_goal, fk_new.T_ee, mode)
                cost_new = float(e_new @ e_new)
                if cost_new < cost:
                    stall = stall + 1 if cost - cost_new < 1e-4 * cost else 0
                    q, fk, e, pe, re, cost = q_new, fk_new, e_new, pe_new, re_new, cost_new
                    lam = max(lam * 0.3, 1e-7)
                    improved = True
                    break
                lam *= 8.0
            if not improved or stall >= 5:
                break   # minim local, blocat în limite sau progres neglijabil
        ok = pe < self.pos_tol and re < self.rot_tol
        return _Attempt(q, ok, cost, pe, re, it)

    @staticmethod
    def _step(H, g, lam, q, lo, hi):
        """Pasul Levenberg-Marquardt, cu articulațiile blocate în limită scoase din calcul.

        Dacă o articulație e deja în limită și pasul ar împinge-o mai departe, o
        „înghețăm” și recalculăm pasul doar cu celelalte. Altfel, tăierea pasului la
        limită ar strica direcția și solverul ar avansa în zig-zag, foarte încet.
        """
        n = q.size
        at_low = q <= lo + 1e-9
        at_high = q >= hi - 1e-9
        free = np.ones(n, dtype=bool)
        dq = np.zeros(n)
        for _ in range(n):
            idx = np.flatnonzero(free)
            if idx.size == 0:
                break
            dq[:] = 0.0
            dq[idx] = np.linalg.solve(H[np.ix_(idx, idx)] + lam * np.eye(idx.size), g[idx])
            blocked = free & ((at_low & (dq < 0.0)) | (at_high & (dq > 0.0)))
            if not blocked.any():
                break
            free &= ~blocked
        return dq
