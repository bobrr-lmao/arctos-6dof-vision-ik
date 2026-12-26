"""
Utilitare pentru transformări 3D: rotații, matrici omogene 4x4 și conversii
între matrice de rotație și vector de rotație (reprezentarea axă-unghi).

Convenții folosite în tot proiectul:
- unghiurile sunt în radiani, distanțele în metri;
- T_a_b (matrice 4x4) descrie cadrul b exprimat în cadrul a: p_a = T_a_b @ p_b.
"""
from __future__ import annotations

import numpy as np


def rot_x(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])


def rot_y(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])


def rot_z(a: float) -> np.ndarray:
    c, s = np.cos(a), np.sin(a)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def R_from_rpy(roll: float, pitch: float, yaw: float) -> np.ndarray:
    """Rotația din unghiurile roll-pitch-yaw (convenția URDF: axe fixe x, y, z)."""
    return rot_z(yaw) @ rot_y(pitch) @ rot_x(roll)


def make_T(R=None, p=None) -> np.ndarray:
    """Construiește o transformare omogenă 4x4 din rotația R (3x3) și translația p (3,)."""
    T = np.eye(4)
    if R is not None:
        T[:3, :3] = R
    if p is not None:
        T[:3, 3] = np.asarray(p, dtype=float).reshape(3)
    return T


def inv_T(T: np.ndarray) -> np.ndarray:
    """Inversa unei transformări rigide (mai rapidă și mai stabilă decât np.linalg.inv)."""
    R = T[:3, :3]
    p = T[:3, 3]
    Ti = np.eye(4)
    Ti[:3, :3] = R.T
    Ti[:3, 3] = -R.T @ p
    return Ti


def skew(v) -> np.ndarray:
    """Matricea antisimetrică [v]x, astfel încât skew(v) @ u == np.cross(v, u)."""
    x, y, z = v
    return np.array([[0.0, -z, y], [z, 0.0, -x], [-y, x, 0.0]])


def R_from_rotvec(w) -> np.ndarray:
    """Vector de rotație (axă * unghi) -> matrice de rotație (formula lui Rodrigues)."""
    w = np.asarray(w, dtype=float).reshape(3)
    theta = np.linalg.norm(w)
    if theta < 1e-12:
        return np.eye(3) + skew(w)
    K = skew(w / theta)
    return np.eye(3) + np.sin(theta) * K + (1.0 - np.cos(theta)) * (K @ K)


def rotvec_from_R(R) -> np.ndarray:
    """Matrice de rotație -> vector de rotație (axă * unghi), unghi în [0, pi].

    Tratează separat cazurile apropiate de 0 și de 180 de grade, unde formula
    generală devine instabilă numeric.
    """
    R = np.asarray(R, dtype=float)
    cos_t = np.clip((np.trace(R) - 1.0) * 0.5, -1.0, 1.0)
    theta = np.arccos(cos_t)
    w = np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])
    if theta < 1e-6:
        return 0.5 * w
    if np.pi - theta < 1e-3:
        # Lângă 180°, w ≈ 0 și formula generală pierde precizie. Partea simetrică a lui R
        # este cos(θ)·I + (1 - cos θ)·n·nᵀ, deci axa n se citește direct din ea.
        B = (0.5 * (R + R.T) - cos_t * np.eye(3)) / (1.0 - cos_t)   # = n·nᵀ
        i = int(np.argmax(np.diag(B)))
        n = B[:, i] / np.sqrt(max(B[i, i], 1e-12))
        n /= np.linalg.norm(n)
        if np.dot(n, w) < 0.0:
            n = -n
        return n * theta
    return w * (theta / (2.0 * np.sin(theta)))


def rotvec_between_vectors(a, b) -> np.ndarray:
    """Vectorul de rotație care suprapune direcția a peste direcția b (pe drumul cel mai scurt)."""
    a = np.asarray(a, dtype=float)
    b = np.asarray(b, dtype=float)
    a = a / np.linalg.norm(a)
    b = b / np.linalg.norm(b)
    c = np.cross(a, b)
    s = np.linalg.norm(c)
    d = float(np.clip(np.dot(a, b), -1.0, 1.0))
    if s < 1e-9:
        if d > 0.0:
            return np.zeros(3)
        # Direcții opuse: orice axă perpendiculară pe a funcționează.
        axis = np.cross(a, [1.0, 0.0, 0.0])
        if np.linalg.norm(axis) < 1e-6:
            axis = np.cross(a, [0.0, 1.0, 0.0])
        return axis / np.linalg.norm(axis) * np.pi
    return c / s * np.arctan2(s, d)


def rotation_angle(R1, R2) -> float:
    """Unghiul (rad) dintre două orientări."""
    cos_t = (np.trace(np.asarray(R1).T @ np.asarray(R2)) - 1.0) * 0.5
    return float(np.arccos(np.clip(cos_t, -1.0, 1.0)))


def interpolate_R(R0, R1, alpha: float) -> np.ndarray:
    """Interpolare sferică între două rotații: alpha=0 -> R0, alpha=1 -> R1."""
    return R0 @ R_from_rotvec(alpha * rotvec_from_R(R0.T @ R1))


def orthonormalize(R) -> np.ndarray:
    """Cea mai apropiată matrice de rotație validă (elimină erorile numerice acumulate)."""
    U, _, Vt = np.linalg.svd(R)
    Rn = U @ Vt
    if np.linalg.det(Rn) < 0:
        U[:, -1] *= -1
        Rn = U @ Vt
    return Rn


def look_at(eye, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """Poza unei camere aflate în `eye` care privește spre `target`.

    Întoarce T_world_cam în convenția OpenCV: x spre dreapta în imagine,
    y în jos, z înainte (axa optică).
    """
    eye = np.asarray(eye, dtype=float)
    z = np.asarray(target, dtype=float) - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, up)
    if np.linalg.norm(x) < 1e-9:  # privește exact în sus/jos
        x = np.cross(z, [0.0, 1.0, 0.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    return make_T(np.column_stack([x, y, z]), eye)
