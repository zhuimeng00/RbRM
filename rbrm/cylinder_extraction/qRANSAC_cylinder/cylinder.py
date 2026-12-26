from __future__ import annotations
import math
import numpy as np
from typing import Iterable, List, Optional, Tuple, Union

from cone_extraction.qRANSAC_cone.basic_py import Vec3f
from cone_extraction.qRANSAC_cone.levmar_fitting import LevMar
from cone_extraction.qRANSAC_cone.levmar_ls_weight import LevMarLSWeight

ArrayLike3 = Union[Vec3f, np.ndarray, Iterable[float]]


def _to_np3(x: ArrayLike3, dtype=np.float32) -> np.ndarray:
    if isinstance(x, Vec3f):
        return np.asarray([x[0], x[1], x[2]], dtype=dtype)
    return np.asarray(x, dtype=dtype).reshape(3)


def _normalize(v: np.ndarray, eps: float = 1e-12) -> Tuple[np.ndarray, float]:
    n = float(np.linalg.norm(v))
    if n > eps:
        return (v / n), n
    return v, n


def _build_hcs_from_normal(axis_dir: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """近似 GfxTL::HyperplaneCoordinateSystem::FromNormal。返回与 axis_dir 垂直的 (u,v) 单位向量。"""
    k, ln = _normalize(axis_dir.astype(np.float32))
    if ln <= 1e-12:
        k = np.array([0.0, 0.0, 1.0], dtype=np.float32)

    if abs(float(k[2])) < 0.9:
        ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
    else:
        ref = np.array([0.0, 1.0, 0.0], dtype=np.float32)

    u = np.cross(ref, k)
    u, lu = _normalize(u)
    if lu <= 1e-12:
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32)
        u = np.cross(ref, k)
        u, _ = _normalize(u)

    v = np.cross(k, u)
    v, _ = _normalize(v)
    return u.astype(np.float32), v.astype(np.float32)


def _rodrigues_rotate(v: np.ndarray, k: np.ndarray, rad: float) -> np.ndarray:
    c = math.cos(rad)
    s = math.sin(rad)
    return v * c + np.cross(k, v) * s + k * (float(np.dot(k, v))) * (1.0 - c)


class Cylinder:
    RequiredSamples = 2

    def __init__(self, axisDir=None, axisPos=None, radius=None, rotate: float = 0.0):
        self._axis_dir = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        self._axis_pos = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self._radius = 1.0
        self._u, self._v = _build_hcs_from_normal(self._axis_dir)
        self._angular_rotated_radians = 0.0

        # 允许 Cylinder(axisDir, axisPos, radius) 作为“拷贝式构造”
        if axisDir is not None and axisPos is not None and radius is not None:
            ok = self._init_from_axisdir_pos_radius(axisDir, axisPos, float(radius))
            if ok:
                self._angular_rotated_radians = 0.0
                if abs(float(rotate)) > 0.0:
                    self.RotateAngularDirection(float(rotate))

    # ---- C++ getter 对齐 ----
    def Radius(self) -> float:
        return float(self._radius)

    def AxisDirection(self) -> Vec3f:
        return Vec3f.from_array(self._axis_dir)

    def AxisPosition(self) -> Vec3f:
        return Vec3f.from_array(self._axis_pos)

    def AngularDirection(self) -> Vec3f:
        return Vec3f.from_array(self._u)

    # ---- Init 入口（samples / axisDir+axisPos+radius / 2点2法向） ----
    def Init(self, samples_or_a, b=None, c=None, d=None) -> bool:
        # 1) Init(samples)
        if b is None and c is None and d is None:
            return self._init_from_samples(samples_or_a)

        # 2) Init(axisDir, axisPos, radius)
        # 这里约定：Init(axisDir, axisPos, radius) => (a,b,c) 且 d=None
        if b is not None and c is not None and d is None:
            try:
                r = float(c)
            except Exception:
                r = None
            if r is not None:
                return self._init_from_axisdir_pos_radius(samples_or_a, b, r)

        # 3) Init(pointA, pointB, normalA, normalB)
        assert b is not None and c is not None and d is not None
        return self._init_from_two_point_normals(samples_or_a, b, c, d)

    def _init_from_axisdir_pos_radius(self, axisDir, axisPos, radius: float) -> bool:
        ad = _to_np3(axisDir).astype(np.float32)
        ad, ln = _normalize(ad)
        if ln < 1e-12:
            return False
        ap = _to_np3(axisPos).astype(np.float32)
        r = float(radius)
        if (not math.isfinite(r)) or r <= 0.0 or r > 1.0e6:
            return False
        self._axis_dir = ad.astype(np.float32)
        self._axis_pos = ap.astype(np.float32)
        self._radius = float(r)
        self._u, self._v = _build_hcs_from_normal(self._axis_dir)
        self._angular_rotated_radians = 0.0
        return True

    def _init_from_samples(self, samples: List[ArrayLike3]) -> bool:
        if samples is None or len(samples) < 4:
            return False
        c = len(samples) // 2
        if c < 2:
            return False

        p0 = _to_np3(samples[0])
        p1 = _to_np3(samples[1])
        n0 = _to_np3(samples[c])
        n1 = _to_np3(samples[c + 1])

        axis_dir = np.cross(n0, n1)
        axis_dir, ln = _normalize(axis_dir)
        if ln < 1e-3:
            return False

        l0 = float(np.dot(axis_dir, n0))
        xdir = n0 - l0 * axis_dir
        xdir, lx = _normalize(xdir)
        if lx < 1e-12:
            return False

        ydir = np.cross(axis_dir, xdir)
        ydir, ly = _normalize(ydir)
        if ly < 1e-12:
            return False

        lineBnx = float(np.dot(ydir, n1))
        if abs(lineBnx) < 1.0e-6:
            return False
        lineBny = -float(np.dot(xdir, n1))

        originB = p1 - p0
        lineBOx = float(np.dot(xdir, originB))
        lineBOy = float(np.dot(ydir, originB))
        lineBd = lineBnx * lineBOx + lineBny * lineBOy
        radius = lineBd / lineBnx

        axis_pos = p0 + float(radius) * xdir
        r = (abs(float(radius)) + float(np.sqrt((radius - lineBOx) ** 2 + (lineBOy) ** 2))) / 2.0
        if r > 1.0e6 or (not math.isfinite(r)) or r <= 0.0:
            return False

        self._axis_dir = axis_dir.astype(np.float32)
        self._axis_pos = axis_pos.astype(np.float32)
        self._radius = float(r)
        self._u, self._v = _build_hcs_from_normal(self._axis_dir)
        self._angular_rotated_radians = 0.0

        # point on axis closest to origin
        lam = float(np.dot(self._axis_dir, -self._axis_pos))
        self._axis_pos = (self._axis_pos + lam * self._axis_dir).astype(np.float32)
        return True

    def _init_from_two_point_normals(self, pA, pB, nA, nB) -> bool:
        pA = _to_np3(pA)
        pB = _to_np3(pB)
        nA = _to_np3(nA)
        nB = _to_np3(nB)
        if abs(float(np.dot(nA, nB))) > 0.9998477:
            return False
        axis_dir = np.cross(nA, nB)
        axis_dir, ln = _normalize(axis_dir)
        if ln < 1e-6:
            return False

        plane_y = np.cross(nA, axis_dir)
        plane_y, _ = _normalize(plane_y)

        diff = pA - pB
        lineBnx = float(np.dot(plane_y, nB))
        if abs(lineBnx) < 1e-6:
            return False

        radius = float(np.dot(plane_y, diff)) / lineBnx
        axis_pos = pA + radius * nA
        radius = abs(radius)
        if radius > 1.0e6 or radius <= 0.0:
            return False

        self._axis_dir = axis_dir.astype(np.float32)
        self._axis_pos = axis_pos.astype(np.float32)
        self._radius = float(radius)
        self._u, self._v = _build_hcs_from_normal(self._axis_dir)
        self._angular_rotated_radians = 0.0
        return True

    # ---- 距离/法向：对齐 C++ ----
    def Distance(self, p: ArrayLike3) -> float:
        pp = _to_np3(p)
        diff = pp - self._axis_pos
        lam = float(np.dot(self._axis_dir, diff))
        axisDist = float(np.linalg.norm(diff - lam * self._axis_dir))
        return abs(axisDist - self._radius)

    def SignedDistance(self, p: ArrayLike3) -> float:
        pp = _to_np3(p)
        diff = pp - self._axis_pos
        lam = float(np.dot(self._axis_dir, diff))
        axisDist = float(np.linalg.norm(diff - lam * self._axis_dir))
        return axisDist - self._radius

    def Normal(self, p: ArrayLike3, normal: Optional[Vec3f] = None):
        pp = _to_np3(p)
        diff = pp - self._axis_pos
        lam = float(np.dot(self._axis_dir, diff))
        nvec = (diff - lam * self._axis_dir).astype(np.float32)
        nn = float(np.linalg.norm(nvec))
        if nn > 1e-12:
            nvec /= nn
        if normal is None:
            return Vec3f.from_array(nvec)
        normal.setValue(nvec)
        return None

    def DistanceAndNormal(self, p: ArrayLike3, normal: Optional[Vec3f] = None):
        pp = _to_np3(p)
        diff = pp - self._axis_pos
        lam = float(np.dot(self._axis_dir, diff))
        nvec = (diff - lam * self._axis_dir).astype(np.float32)
        axisDist = float(np.linalg.norm(nvec))
        if axisDist > 1e-12:
            nvec /= axisDist
        d = abs(axisDist - self._radius)
        if normal is None:
            return float(d), Vec3f.from_array(nvec)
        normal.setValue(nvec)
        return float(d)

    # ---- Project / Parameters / RotateAngularDirection：对齐你贴的 Cylinder.cpp ----
    def Project(self, p: ArrayLike3, pp: Optional[Vec3f] = None):
        pnp = _to_np3(p)
        diff = self._axis_pos - pnp
        lam = float(np.dot(self._axis_dir, diff))
        proj = diff - lam * self._axis_dir
        l = float(np.linalg.norm(proj))
        if l > 1e-12:
            proj = proj * ((l - self._radius) / l) + pnp
        else:
            proj = pnp
        out = Vec3f.from_array(proj.astype(np.float32))
        if pp is None:
            return out
        pp.setValue(proj.astype(np.float32))
        return None

    def Parameters(self, p: ArrayLike3) -> Tuple[float, float]:
        pp = _to_np3(p)
        diff = pp - self._axis_pos
        u = float(np.dot(self._axis_dir, diff))
        planex = float(np.dot(diff, self._u))
        planey = float(np.dot(diff, self._v))
        l = planex * planex + planey * planey
        if l > 1e-12:
            planex /= l
            planey /= l
        a = math.atan2(planey, planex)
        if a < 0.0:
            a += 2.0 * math.pi
        return float(u), float(a)

    def RotateAngularDirection(self, radians: float) -> None:
        rad = float(radians)
        k, _ = _normalize(self._axis_dir.astype(np.float64))
        u = self._u.astype(np.float64)

        u_rot = _rodrigues_rotate(u, k, rad)
        u_rot, _ = _normalize(u_rot)
        v_rot = np.cross(k, u_rot)
        v_rot, _ = _normalize(v_rot)

        self._u = u_rot.astype(np.float32)
        self._v = v_rot.astype(np.float32)
        self._angular_rotated_radians += rad

    # ---- LeastSquaresFit：对齐 C++ 后半段（LevMarCylinder） ----
    def LeastSquaresFit(self, pc, begin, end) -> bool:
        pts = _collect_points_for_fit(pc, begin, end)
        if pts is None or pts.shape[0] < 3:
            return False

        param = np.zeros(7, dtype=float)
        param[0:3] = self._axis_pos.astype(float)
        param[3:6] = self._axis_dir.astype(float)
        param[6] = float(self._radius)

        func = _LevMarCylinder(pts)  # 반드시 __init__ 设置 self._pts
        ok = bool(LevMar(0, int(pts.shape[0]), func, param, False))
        if not ok:
            return False

        self._axis_pos = param[0:3].astype(np.float32)
        self._axis_dir = param[3:6].astype(np.float32)
        self._radius = float(param[6])

        self._u, self._v = _build_hcs_from_normal(self._axis_dir)
        self._angular_rotated_radians = 0.0
        return True


def _collect_points_for_fit(pc, begin, end) -> Optional[np.ndarray]:
    """把 (begin,end) 转成 (M,3) float64 点阵。begin/end 可以是 index 列表或区间。"""
    # begin/end 是整数区间
    if isinstance(begin, (int, np.integer)) and isinstance(end, (int, np.integer)):
        b = int(begin)
        e = int(end)
        return np.asarray(pc.pos[b:e], dtype=float)

    # begin 是索引列表
    if isinstance(begin, (list, tuple, np.ndarray)):
        idxs = list(begin)
        if end is None:
            pass
        elif isinstance(end, (int, np.integer)):
            idxs = idxs[: int(end)]
        if len(idxs) == 0:
            return None
        return np.asarray(pc.pos[np.asarray(idxs, dtype=int)], dtype=float)

    # 迭代器（兜底）
    if hasattr(begin, "__iter__"):
        idxs = list(begin)
        if len(idxs) == 0:
            return None
        return np.asarray(pc.pos[np.asarray(idxs, dtype=int)], dtype=float)

    return None


class _LevMarCylinder(LevMarLSWeight):
    """严格对齐 C++ 后半段：CylinderDistance/Derivatives + NormalizeCylinderParams。"""
    NumParams = 7

    def __init__(self, pts_xyz: np.ndarray):
        super().__init__()
        pts = np.asarray(pts_xyz, dtype=float)
        if pts.ndim != 2 or pts.shape[1] != 3:
            raise ValueError("pts_xyz must be (N,3)")
        self._pts = pts  # 关键：避免 AttributeError

    def Normalize(self, param: np.ndarray) -> None:
        l = float(np.linalg.norm(param[3:6]))
        if l > 1.0e-30:
            param[3:6] /= l
        lam = -(param[0] * param[3] + param[1] * param[4] + param[2] * param[5])
        param[0:3] = param[0:3] + lam * param[3:6]

    def Chi(self, param: np.ndarray, begin: int, end: int,
            d: np.ndarray, temp: np.ndarray) -> float:
        b = int(begin)
        e = int(end)
        pts = self._pts[b:e]
        if pts.size == 0:
            return 0.0

        s = pts - param[0:3][None, :]
        u = (param[5] * s[:, 1] - param[4] * s[:, 2])
        u = u * u
        v = (param[3] * s[:, 2] - param[5] * s[:, 0])
        u = u + v * v
        v = (param[4] * s[:, 0] - param[3] * s[:, 1])
        u = u + v * v
        axisDist = np.sqrt(u)

        temp[b:e] = axisDist
        resid = axisDist - float(param[6])
        d[b:e] = resid
        return float(np.dot(resid, resid))

    def Derivatives(self, param: np.ndarray, begin: int, end: int,
                    d: np.ndarray, temp: np.ndarray, F0: np.ndarray) -> None:
        b = int(begin)
        e = int(end)
        pts = self._pts[b:e]
        if pts.size == 0:
            return

        s = pts - param[0:3][None, :]
        g = np.sum(s * pts, axis=1)  # 对齐 C++: g = s·x
        f = temp[b:e]

        grad0 = np.empty_like(g)
        grad1 = np.empty_like(g)
        grad2 = np.empty_like(g)

        mask = f < 1.0e-6
        if np.any(mask):
            grad0[mask] = math.sqrt(max(0.0, 1.0 - float(param[3]) * float(param[3])))
            grad1[mask] = math.sqrt(max(0.0, 1.0 - float(param[4]) * float(param[4])))
            grad2[mask] = math.sqrt(max(0.0, 1.0 - float(param[5]) * float(param[5])))

        if np.any(~mask):
            ff = f[~mask]
            gg = g[~mask]
            ss = s[~mask]
            grad0[~mask] = (float(param[3]) * gg - ss[:, 0]) / ff
            grad1[~mask] = (float(param[4]) * gg - ss[:, 1]) / ff
            grad2[~mask] = (float(param[5]) * gg - ss[:, 2]) / ff

        out = F0[0:(e - b), :]
        out[:, 0] = grad0
        out[:, 1] = grad1
        out[:, 2] = grad2
        out[:, 3] = g * grad0
        out[:, 4] = g * grad1
        out[:, 5] = g * grad2
        out[:, 6] = -1.0
