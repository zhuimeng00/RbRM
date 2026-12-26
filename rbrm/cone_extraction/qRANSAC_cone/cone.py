# Cone.py
import math
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple, IO

from cone_extraction.qRANSAC_cone.basic_py import Vec3f
from cone_extraction.qRANSAC_cone.pointcloud import PointCloud
from cone_extraction.qRANSAC_cone.levmar_ls_weight import LevMarLSWeight
from cone_extraction.qRANSAC_cone.levmar_fitting import LevMar
import struct
import io


# ---- 放在文件顶部工具函数区域 ----
def _vclone(v: Vec3f) -> Vec3f:
    # 安全克隆：Vec3f 没有 copy()，用分量重建
    return Vec3f(v[0], v[1], v[2])

def _safe_normalize(v: Vec3f) -> float:
    # Vec3f 有 normalize()（返回长度）；若没有再兜底
    try:
        return v.normalize()
    except Exception:
        l = v.length()
        if l > 0:
            v[0] /= l; v[1] /= l; v[2] /= l
        return l


def _build_hcs_from_normal(axis: Vec3f) -> Tuple[Vec3f, Vec3f]:
    """等价 GfxTL::HyperplaneCoordinateSystem.FromNormal(axis)：
       返回 (e0, e1)，都与 axis 正交且彼此正交，右手系。"""
    a = _vclone(axis)
    _safe_normalize(a)
    # 选一个与 axis 不平行的向量
    if abs(a[0]) <= abs(a[1]) and abs(a[0]) <= abs(a[2]):
        tmp = Vec3f(1.0, 0.0, 0.0)
    elif abs(a[1]) <= abs(a[0]) and abs(a[1]) <= abs(a[2]):
        tmp = Vec3f(0.0, 1.0, 0.0)
    else:
        tmp = Vec3f(0.0, 0.0, 1.0)
    e0 = a.cross(tmp)
    if _safe_normalize(e0) == 0.0:
        # 极端退化时再换一个 tmp
        tmp = Vec3f(0.0, 1.0, 0.0) if tmp[0] == 1.0 else Vec3f(1.0, 0.0, 0.0)
        e0 = a.cross(tmp)
        _safe_normalize(e0)
    e1 = a.cross(e0)
    _safe_normalize(e1)
    return e0, e1


class _HCS:
    """简化版 HyperplaneCoordinateSystem<float,3>
       - FromNormal(a): 以 a 为法向，生成两个与 a 正交的单位基 (u,v)，右手系
       - __getitem__(0)->u, __getitem__(1)->v
    """
    def __init__(self):
        self._u = Vec3f(1, 0, 0)
        self._v = Vec3f(0, 1, 0)

    def FromNormal(self, a: Vec3f) -> None:
        ax = Vec3f(a[0], a[1], a[2])
        ax.normalize()  # 就地标准化

        ref = Vec3f(1, 0, 0) if abs(ax[0]) < 0.9 else Vec3f(0, 1, 0)
        proj = ax * ref.dot(ax)
        u = ref - proj
        u.normalize()
        v = ax.cross(u)
        v.normalize()
        self._u, self._v = u, v

    def __getitem__(self, i: int):
        if i == 0:
            return self._u
        elif i == 1:
            return self._v
        raise IndexError


# 说明：LevMar（拟合主循环）在 levmar_fitting.py 中，此处仅实现 LevMarCone 的 Chi/Derivatives/Normalize
# —— 在 Cone.py 顶部 import 之后加 ——
class LevMarPlaneDistance:
    """
    等价 C++: class LevMarPlaneDistance
    用于拟合满足 n·x = d 的 x（这里 x 是圆锥顶点 m_center）
    """
    NumParams = 3
    ScalarType = float

    def __init__(self, planes: np.ndarray):
        """
        planes: (M,4) 数组，每行 [n_x, n_y, n_z, d]
        """
        self.planes = np.asarray(planes, dtype=np.float32).reshape(-1, 4)

    # Chi 与 Derivatives 的签名与 LevMarFitting.h 的数据集重载一致
    def Chi(self, params: np.ndarray, begin: int, end: int,
            values: np.ndarray, temp: np.ndarray) -> float:
        P = self.planes[begin:end]          # (m,4)
        n = P[:, :3]                        # (m,3)
        d = P[:, 3]                         # (m,)
        r = n @ params[:3] - d              # 残差
        values[:r.shape[0]] = r
        return float(np.dot(r, r))

    def Derivatives(self, params: np.ndarray, begin: int, end: int,
                    values: np.ndarray, temp: np.ndarray,
                    matrix: np.ndarray) -> None:
        P = self.planes[begin:end]
        n = P[:, :3]
        matrix[:, :] = n  # 每行就是对三个参数的梯度

    def Normalize(self, param: np.ndarray) -> None:
        # 平移未知量，不需要规范化
        return


class Cone:
    # --------- 与 C++ 一致的内嵌结构/异常/常量 ----------
    @dataclass
    class ConeInfo:
        center: Vec3f
        axisDirection: Vec3f
        angle: float
        minPoint: Vec3f
        maxPoint: Vec3f
        height: float
        minHeight: float
        maxHeight: float
        minRadius: float
        maxRadius: float

    class ParallelPlanesError(RuntimeError):
        def __init__(self):
            super().__init__("Parallel planes in cone construction")

    RequiredSamples = 3  # enum { RequiredSamples = 3 };

    # ---- __init__：把 .copy() 改为 _vclone(...) ----
    def __init__(self, center: Optional[Vec3f] = None, axisDir: Optional[Vec3f] = None, angle: Optional[float] = None):
        self.m_center = _vclone(center) if center is not None else Vec3f(0, 0, 0)
        self.m_axisDir = _vclone(axisDir) if axisDir is not None else Vec3f(0, 0, 1)
        self.m_angle = float(angle) if angle is not None else 0.0
        self.m_normal = Vec3f(1, 0, 0)
        self.m_normalY = Vec3f(0, 0, 0)
        self.m_n2d = [1.0, 0.0]
        self.m_hcs0 = Vec3f(1, 0, 0)
        self.m_hcs1 = Vec3f(0, 1, 0)
        self.m_angularRotatedRadians = 0.0
        self._update_precomp()

    # ---------- 内部工具：与 C++ 完全一致的预计算 ----------
    def _update_precomp(self):
        # m_normal = (cos(-angle), sin(-angle), 0)
        self.m_normal = Vec3f(math.cos(-self.m_angle), math.sin(-self.m_angle), 0.0)
        self.m_normalY = self.m_normal[1] * self.m_axisDir
        self.m_n2d[0] = math.cos(self.m_angle)
        self.m_n2d[1] = -math.sin(self.m_angle)
        self.m_hcs0, self.m_hcs1 = _build_hcs_from_normal(self.m_axisDir)

    # —— 这些 inline getter 在 C++ 是内联，先直接实现，其他复杂函数等你贴上来再实现 ——
    def Init(self, samples) -> bool:
        # samples = [p1,p2,p3,n1,n2,n3]
        if len(samples) < 6:
            return False
        c = len(samples)//2
        return self.Init_pn(samples[0], samples[1], samples[2],
                            samples[c], samples[c+1], samples[c+2])

    # ---------- C++: bool Init(const Vec3f& p1,...,const Vec3f& n1,...) ----------
    def Init_pn(self, p1: Vec3f, p2: Vec3f, p3: Vec3f,
                n1: Vec3f, n2: Vec3f, n3: Vec3f) -> bool:
        # 解三平面交点：A * C = b，A 行为 n1,n2,n3，b 为 p·n
        A = np.array([[n1[0], n1[1], n1[2]],
                      [n2[0], n2[1], n2[2]],
                      [n3[0], n3[1], n3[2]]], dtype=np.float64)
        b = np.array([p1.dot(n1), p2.dot(n2), p3.dot(n3)], dtype=np.float64)
        try:
            C = np.linalg.solve(A, b)
        except np.linalg.LinAlgError:
            return False
        self.m_center = Vec3f(float(C[0]), float(C[1]), float(C[2]))

        # 轴向：三点相对中心的单位向量做一个平面，取法向
        s1 = (p1 - self.m_center)
        _safe_normalize(s1)
        s2 = (p2 - self.m_center)
        _safe_normalize(s2)
        s3 = (p3 - self.m_center)
        _safe_normalize(s3)
        # Plane(s1+m_center, s2+m_center, s3+m_center) 的法向：
        n = (s2 - s1).cross(s3 - s1)
        if _safe_normalize(n) == 0.0:
            return False
        self.m_axisDir = n
        # 使轴指向圆锥内部：与 s1 同向（C++：if dot<0 取反）
        if self.m_axisDir.dot(s1) < 0:
            self.m_axisDir *= -1.0

        # 开角：对 3 个法线取平均（完全照搬 C++ 的“分段公式”）
        ang = 0.0
        for ni in (n1, n2, n3):
            c = self.m_axisDir.dot(ni)
            if c < -1.0:
                c = -1.0
            elif c > 1.0:
                c = 1.0
            if c < 0.0:
                val = math.acos(c) - math.pi / 2.0
            else:
                val = math.pi / 2.0 - math.acos(c)
            ang += val
        self.m_angle = ang / 3.0

        # 合法性与上限（85°）
        if self.m_angle < 1.0e-6 or self.m_angle > (math.pi / 2.0 - 1.0e-6):
            return False
        if self.m_angle > 1.4835298641951802:  # 85°
            return False

        self._update_precomp()
        self.m_angularRotatedRadians = 0.0
        return True

    # ---------- C++: bool Init(center, axis, angle) ----------
    def Init_caa(self, center: Vec3f, axisDir: Vec3f, angle: float) -> bool:
        if angle > 1.4835298641951802:
            return False
        self.m_center = _vclone(center)
        self.m_axisDir = _vclone(axisDir)
        self.m_angle = float(angle)
        self._update_precomp()
        self.m_angularRotatedRadians = 0.0
        return True

    def Angle(self) -> float:
        return self.m_angle

    def Center(self) -> Vec3f:
        return self.m_center

    def AxisDirection(self) -> Vec3f:
        return self.m_axisDir

    def AngularDirection(self) -> Vec3f:
        return self.m_hcs0

    # ---------- 跟 C++ 完全一样的几何查询 ----------
    def Distance(self, p: Vec3f) -> float:
        s = p - self.m_center
        g = s.dot(self.m_axisDir)
        sqrS = s.sqrLength()
        f = sqrS - g * g
        f = 0.0 if f <= 0.0 else math.sqrt(f)
        da = self.m_n2d[0] * f
        db = self.m_n2d[1] * g
        if g < 0.0 and (da - db) < 0.0:
            return math.sqrt(sqrS)  # 另一侧，返回到顶点距离
        return abs(da + db)

    # ---- Normal / DistanceAndNormal / SignedDistanceAndNormal：支持“可选出参” ----
    def Normal(self, p: Vec3f, n_out: Optional[Vec3f] = None):
        s = p - self.m_center
        pln = s.cross(self.m_axisDir)
        plx = self.m_axisDir.cross(pln)
        _safe_normalize(plx)
        n = self.m_normal[0] * plx + self.m_normalY
        if n_out is None:
            return n
        n_out[0], n_out[1], n_out[2] = n[0], n[1], n[2]

    def _Normal_impl(self, p: Vec3f, n: Vec3f) -> None:
        s = p - self.m_center
        pln = s.cross(self.m_axisDir)
        plx = self.m_axisDir.cross(pln)
        plx.normalize()
        n[0] = self.m_normal[0] * plx[0] + self.m_normalY[0]
        n[1] = self.m_normal[0] * plx[1] + self.m_normalY[1]
        n[2] = self.m_normal[0] * plx[2] + self.m_normalY[2]

    # --- DistanceAndNormal ---
    def DistanceAndNormal(self, p: Vec3f, n_out: Optional[Vec3f] = None):
        s = p - self.m_center
        g = s.dot(self.m_axisDir)
        sqrS = s.sqrLength()
        f = sqrS - g * g
        f = 0.0 if f <= 0.0 else math.sqrt(f)
        da = self.m_n2d[0] * f
        db = self.m_n2d[1] * g
        dist = math.sqrt(sqrS) if (g < 0.0 and (da - db) < 0.0) else abs(da + db)
        plx = s - g * self.m_axisDir
        _safe_normalize(plx)
        n = self.m_normal[0] * plx + self.m_normalY
        if n_out is None:
            return dist, n
        n_out[0], n_out[1], n_out[2] = n[0], n[1], n[2]
        return dist

    def _DistanceAndNormal_impl(self, p: Vec3f, n: Vec3f) -> float:
        s = p - self.m_center
        g = s.dot(self.m_axisDir)
        sqrS = s.sqrLength()
        f = sqrS - (g * g)
        if f <= 0:
            f = 0.0
        else:
            f = math.sqrt(f)
        da = self.m_n2d[0] * f
        db = self.m_n2d[1] * g
        if g < 0 and (da - db) < 0:  # 单侧圆锥，另一侧不允许
            dist = math.sqrt(sqrS)
        else:
            dist = abs(da + db)
        plx = s - g * self.m_axisDir
        plx.normalize()
        n[0] = self.m_normal[0] * plx[0] + self.m_normalY[0]
        n[1] = self.m_normal[0] * plx[1] + self.m_normalY[1]
        n[2] = self.m_normal[0] * plx[2] + self.m_normalY[2]
        return dist

    def SignedDistance(self, p: Vec3f) -> float:
        s = p - self.m_center
        g = s.dot(self.m_axisDir)
        sqrS = s.sqrLength()
        f = sqrS - g*g
        f = 0.0 if f <= 0.0 else math.sqrt(f)
        da = self.m_n2d[0]*f
        db = self.m_n2d[1]*g
        if g < 0.0 and (da - db) < 0.0:
            return math.sqrt(sqrS)
        return da + db

    # --- SignedDistanceAndNormal ---
    def SignedDistanceAndNormal(self, p: Vec3f, n_out: Optional[Vec3f] = None):
        s = p - self.m_center
        g = s.dot(self.m_axisDir)
        sqrS = s.sqrLength()
        f = sqrS - g * g
        f = 0.0 if f <= 0.0 else math.sqrt(f)
        da = self.m_n2d[0] * f
        db = self.m_n2d[1] * g
        dist = math.sqrt(sqrS) if (g < 0.0 and (da - db) < 0.0) else (da + db)
        plx = s - g * self.m_axisDir
        _safe_normalize(plx)
        n = self.m_normal[0] * plx + self.m_normalY
        if n_out is None:
            return dist, n
        n_out[0], n_out[1], n_out[2] = n[0], n[1], n[2]
        return dist

    def _SignedDistanceAndNormal_impl(self, p: Vec3f, n: Vec3f) -> float:
        s = p - self.m_center
        g = s.dot(self.m_axisDir)
        sqrS = s.sqrLength()
        f = sqrS - (g * g)
        if f <= 0:
            f = 0.0
        else:
            f = math.sqrt(f)
        da = self.m_n2d[0] * f
        db = self.m_n2d[1] * g
        if g < 0 and (da - db) < 0:
            dist = math.sqrt(sqrS)
        else:
            dist = da + db
        plx = s - g * self.m_axisDir
        plx.normalize()
        n[0] = self.m_normal[0] * plx[0] + self.m_normalY[0]
        n[1] = self.m_normal[0] * plx[1] + self.m_normalY[1]
        n[2] = self.m_normal[0] * plx[2] + self.m_normalY[2]
        return dist

    def Project(self, p: Vec3f, pp: Vec3f) -> None:
        # one-sided cone
        s = p - self.m_center
        g = s.dot(self.m_axisDir)  # 到轴向正交平面的有符号距离
        sqrS = s.sqrLength()
        f = sqrS - (g * g)  # 到轴线的平方距离
        if f <= 0.0:
            f = 0.0
        else:
            f = math.sqrt(f)
        da = float(self.m_n2d[0]) * f
        db = float(self.m_n2d[1]) * g
        # 在圆锥反侧且“内侧”，不允许 —— 投影到顶点
        if g < 0.0 and da - db < 0.0:
            pp.setValue(self.m_center)
            return
        # 沿法向推进
        dist = -(da + db)
        plx = s - g * self.m_axisDir
        plx.normalize()
        n = self.m_normal[0] * plx + self.m_normalY
        pp.setValue(p + dist * n)

        # ---------- C++: void Parameters(const Vec3f& p, pair<float,float>*) ----------

    def Parameters(self, p: Vec3f) -> Tuple[float, float]:
        s = p - self.m_center
        height = self.m_axisDir.dot(s)
        planex = s.dot(self.m_hcs0)
        planey = s.dot(self.m_hcs1)
        l = planex * planex + planey * planey
        if l > 0.0:
            planex /= l
            planey /= l
        angle = math.atan2(planey, planex)
        if angle < 0.0:
            angle += 2.0 * math.pi
        # length（C++ 的“更精确版本”，非简单 height/cos）
        sqrS = s.sqrLength()
        f = sqrS - height * height
        if f <= 0.0:
            f = 0.0
        else:
            f = math.sqrt(f)
        sdist = abs(self.m_n2d[0] * f + ((-1.0 if height < 0.0 else 1.0) * self.m_n2d[1] * height))
        length = math.sqrt(sqrS + sdist * sdist)
        return length, angle

    def Height(self, p: Vec3f) -> float:
        return self.m_axisDir.dot(p - self.m_center)

    # ---------- C++: void RotateAngularDirection(float radians) ----------
    def RotateAngularDirection(self, radians: float) -> None:
        # 罗德里格旋转：围绕 m_axisDir 旋转 m_hcs0
        axis = _vclone(self.m_axisDir)
        _safe_normalize(axis)
        v = _vclone(self.m_hcs0)
        c = math.cos(radians)
        s = math.sin(radians)
        k = axis
        v_rot = v * c + k.cross(v) * s + k * (k.dot(v)) * (1.0 - c)
        self.m_hcs0 = v_rot
        self.m_hcs1 = self.m_axisDir.cross(self.m_hcs0)
        _safe_normalize(self.m_hcs1)
        self.m_angularRotatedRadians += radians

    def RadiusAtLength(self, length: float) -> float:
        return math.sin(self.m_angle) * abs(length)

    # 反序列化（保持兼容）：Cone.Init(bool binary, std::istream*)
    def Init_stream(self, binary: bool, i: IO[bytes]) -> None:
        import struct
        if binary:
            data = i.read(3*4 + 3*4 + 4 + 4)
            cx, cy, cz, ax, ay, az, ang, rot = struct.unpack("<8f", data)
        else:
            txt = i.read().decode("utf-8").strip().split()
            cx,cy,cz, ax,ay,az, ang, rot = map(float, txt[:8])
        self.m_center = Vec3f(cx,cy,cz)
        self.m_axisDir = Vec3f(ax,ay,az)
        self.m_angle = float(ang)
        self._update_precomp()
        self.m_angularRotatedRadians = 0.0
        self.RotateAngularDirection(float(rot))

    def _from_normal(self, axis: Vec3f) -> None:  # 新添加的小工具，用轴向构造正交超平面基
        """替代 m_hcs.FromNormal(axis)：构造与 axis 正交的两个单位基向量，写入 self.m_hcs 的两行。"""
        a = axis.view_numpy()
        a = a / (np.linalg.norm(a) + 1e-12)
        # 选一个不平行的参考向量
        ref = np.array([1.0, 0.0, 0.0], dtype=np.float32) if abs(a[0]) < 0.9 else np.array([0.0, 1.0, 0.0],
                                                                                           dtype=np.float32)
        u = np.cross(a, ref)
        nu = np.linalg.norm(u)
        if nu < 1e-12:
            ref = np.array([0.0, 0.0, 1.0], dtype=np.float32)
            u = np.cross(a, ref)
            nu = np.linalg.norm(u)
        u = u / (nu + 1e-12)
        v = np.cross(a, u)
        v = v / (np.linalg.norm(v) + 1e-12)
        self.m_hcs0 = Vec3f(float(u[0]), float(u[1]), float(u[2]))
        self.m_hcs1 = Vec3f(float(v[0]), float(v[1]), float(v[2]))

    def LeastSquaresFit(self, *args):
        """
        重载分发：
        - LeastSquaresFit(samples)                         —— 样本版（list[Vec3f]/(N,3) ndarray）
        - LeastSquaresFit(pc: PointCloud, begin, end)     —— 点云+索引版（与 C++ 对齐）
        """
        if len(args) == 1:
            return self._least_squares_fit_samples(args[0])
        if len(args) == 3 and isinstance(args[0], PointCloud):
            pc, begin, end = args
            # begin/end：期望是可迭代（C++ 为 iterator pair）
            indices = list(begin)
            if end is not None:
                # 如果 end 也是迭代器区间的“终点”，上面 list(begin) 已经包含了想要的索引集；
                # 若传入的是 (begin, end) 两个迭代器“差值”，可根据需要调整。
                pass
            # 取点坐标
            P = pc.pos[np.asarray(indices, dtype=int), :]
            return self._least_squares_fit_samples(P)
        raise TypeError("LeastSquaresFit 参数不匹配：传 samples 或 (PointCloud, begin, end)")

    def _least_squares_fit_samples(self, samples) -> bool:
        # —— 这是你之前的样本版实现（原封不动搬过来） ——
        if isinstance(samples, np.ndarray):
            P = samples.astype(np.float32, copy=False)
            if P.ndim == 1:
                P = P.reshape(-1, 3)
        else:
            arr = []
            for v in samples:
                if isinstance(v, Vec3f):
                    arr.append(v.view_numpy())
                else:
                    arr.append(np.asarray(v, dtype=np.float32).reshape(3))
            P = np.asarray(arr, dtype=np.float32)

        if P.size == 0:
            return False

        param = np.empty(7, dtype=float)
        for i in range(3):
            param[i] = self.m_center[i]
            param[i + 3] = self.m_axisDir[i]
        param[6] = float(self.m_angle)

        levmar_obj = Cone.LevMarCone(P)
        ok = LevMar(0, len(P), levmar_obj, param, True)
        if not ok:
            return False

        if param[6] < 1.0e-6 or param[6] > (math.pi / 2.0 - 1.0e-6):
            return False

        for i in range(3):
            self.m_center[i] = float(param[i])
            self.m_axisDir[i] = float(param[i + 3])
        self.m_angle = float(param[6])

        self._recompute_derived()

        heightSum = 0.0
        for i in range(P.shape[0]):
            heightSum += self.Height(Vec3f.from_array(P[i]))
        if heightSum < 0.0:
            self.m_axisDir *= -1.0
            self._from_normal(self.m_axisDir)
        return True

    def Intersect(self, p: Vec3f, r: Vec3f, lambda_out, interPts_out) -> int:
        """
        完全对应 C++ 版：
          输入：p（射线起点）、r（单位方向）
          输出：在 lambda_out[0..] 写入根，在 interPts_out[0..] 写入交点（Vec3f）
          返回：交点个数（0,1,2）
        仅保留“位于 A 指向半空间”的交点（one-sided）。
        """
        fAdD = self.m_axisDir.dot(r)
        tmp = math.cos(self.m_angle)
        fCosSqr = tmp * tmp
        kE = p - self.m_center
        fAdE = self.m_axisDir.dot(kE)
        fDdE = r.dot(kE)
        fEdE = kE.dot(kE)
        fC2 = fAdD * fAdD - fCosSqr
        fC1 = fAdD * fAdE - fCosSqr * fDdE
        fC0 = fAdE * fAdE - fCosSqr * fEdE

        interCount = 0
        # 判别式情况
        if abs(fC2) >= 1e-7:
            fDiscr = fC1 * fC1 - fC0 * fC2
            if fDiscr < 0.0:
                return 0
            elif fDiscr > 1e-7:
                fRoot = math.sqrt(fDiscr)
                fInvC2 = 1.0 / fC2

                fT = (-fC1 - fRoot) * fInvC2
                if fT > 0.0:
                    pt = p + fT * r
                    kE = pt - self.m_center
                    fdot = kE.dot(self.m_axisDir)
                    if fdot > 0.0:
                        if lambda_out is not None:
                            lambda_out[interCount] = float(fT)
                        if interPts_out is not None:
                            interPts_out[interCount] = Vec3f.from_array(pt.view_numpy())
                        interCount += 1

                fT = (-fC1 + fRoot) * fInvC2
                if fT > 0.0:
                    pt = p + fT * r
                    kE = pt - self.m_center
                    fdot = kE.dot(self.m_axisDir)
                    if fdot > 0.0:
                        if lambda_out is not None:
                            lambda_out[interCount] = float(fT)
                        if interPts_out is not None:
                            interPts_out[interCount] = Vec3f.from_array(pt.view_numpy())
                        interCount += 1

            elif (fC1 / fC2) < 0.0:
                # 重根（切线）
                fT = -(fC1 / fC2)
                pt = p + fT * r
                if lambda_out is not None:
                    lambda_out[0] = float(fT)
                if interPts_out is not None:
                    interPts_out[0] = Vec3f.from_array(pt.view_numpy())
                kE = pt - self.m_center
                if kE.dot(self.m_axisDir) > 0.0:
                    interCount = 1
                else:
                    interCount = 0

        elif abs(fC1) >= 1e-7:
            # c2 = 0, c1 != 0（方向沿边界）
            fT = -(0.5 * fC0 / fC1)
            if fT < 0.0:
                return 0
            pt = p + fT * r
            if lambda_out is not None:
                lambda_out[0] = float(fT)
            if interPts_out is not None:
                interPts_out[0] = Vec3f.from_array(pt.view_numpy())
            kE = pt - self.m_center
            fdot = kE.dot(self.m_axisDir)
            interCount = 1 if fdot > 0.0 else 0

        elif abs(fC0) >= 1e-7:
            interCount = 0

        else:
            # 射线通过顶点并且方向在圆锥内
            interCount = 1
            if lambda_out is not None:
                lambda_out[0] = (self.m_center - p).dot(r)
            if interPts_out is not None:
                interPts_out[0] = self.m_center

        return interCount

    def _recompute_derived(self) -> None:
        """等价于 C++ 构造里设置的派生量：m_normal/m_normalY/m_n2d/m_hcs 等。"""
        self.m_normal = Vec3f(math.cos(-self.m_angle), math.sin(-self.m_angle), 0.0)
        self.m_normalY = float(self.m_normal[1]) * self.m_axisDir
        self.m_n2d[0] = math.cos(self.m_angle)
        self.m_n2d[1] = -math.sin(self.m_angle)
        self._from_normal(self.m_axisDir)
        self.m_angularRotatedRadians = 0.0

    def _recompute_internals(self) -> None:
        """完全对齐 C++ 在 LeastSquaresFit 末尾的内部重建。"""
        # m_normal = (cos(-angle), sin(-angle), 0)
        self.m_normal = Vec3f(math.cos(-self.m_angle),
                              math.sin(-self.m_angle), 0.0)
        # m_normalY = m_normal[1] * axisDir
        self.m_normalY = self.m_normal[1] * self.m_axisDir
        # m_n2d[0] = cos(angle); m_n2d[1] = -sin(angle)
        self.m_n2d = [math.cos(self.m_angle), -math.sin(self.m_angle)]
        # 重建超平面坐标系
        self.m_hcs0, self.m_hcs1 = _build_hcs_from_normal(self.m_axisDir)
        # 角向累计旋转清零
        self.m_angularRotatedRadians = 0.0

    def InitAverage(self, samples) -> bool:
        """
        等价 C++: bool Cone::InitAverage(const MiscLib::Vector<Vec3f>& samples)
        samples: 长度为 2c 的序列，约定与 C++ 一致（保持原代码次序与用法）：
          - 前 c 个：samples[i]
          - 后 c 个：samples[i + c]
        注意：我们按原 C++ 赋值规则逐行搬运，不改变语义。
        """
        # —— 准备数据：转 Vec3f 列表，便于 dot 与索引一致 ——
        smp = list(samples)
        if isinstance(samples, np.ndarray):
            smp = [Vec3f.from_array(row) for row in samples]
        if len(smp) < 6:
            return False
        c = len(smp) // 2

        # —— 1) 构造 planes: 每行 [nx,ny,nz,d]，照 C++ 原式 ——
        planes = np.zeros((c, 4), dtype=np.float32)
        for i in range(c):
            # planes[i][j] = samples[i][j]
            planes[i, 0] = smp[i][0]
            planes[i, 1] = smp[i][1]
            planes[i, 2] = smp[i][2]
            # planes[i][3] = samples[i].dot(samples[i + c]);
            planes[i, 3] = smp[i].dot(smp[i + c])

        # —— 2) 由三组 (p, n) 解线性方程得到初始 center ——
        # d1 = samples[0].dot(samples[c+0]); 等
        d1 = smp[0].dot(smp[c + 0])
        d2 = smp[1].dot(smp[c + 1])
        d3 = smp[2].dot(smp[c + 2])
        # 列主序赋值的 3x3 系数矩阵，按 C++ a[...] 方式等价构造：
        # a(row i, col j) = samples[c + i][j]
        A = np.array([[smp[c + 0][0], smp[c + 0][1], smp[c + 0][2]],
                      [smp[c + 1][0], smp[c + 1][1], smp[c + 1][2]],
                      [smp[c + 2][0], smp[c + 2][1], smp[c + 2][2]]], dtype=np.float64)
        b = np.array([d1, d2, d3], dtype=np.float64)
        try:
            x = np.linalg.solve(A, b)  # 直接等价于 dmat_solve 成功的情况
        except np.linalg.LinAlgError:
            return False
        self.m_center[0] = float(x[0])
        self.m_center[1] = float(x[1])
        self.m_center[2] = float(x[2])

        # —— 3) 用 LM(平面距离) 进一步精化 center ——
        planeDistance = LevMarPlaneDistance(planes)
        param_center = np.array([self.m_center[0], self.m_center[1], self.m_center[2]], dtype=float)
        LevMar(0, planes.shape[0], planeDistance, param_center, True)
        self.m_center[0] = float(param_center[0])
        self.m_center[1] = float(param_center[1])
        self.m_center[2] = float(param_center[2])

        # —— 4) 估计轴向：将前 c 个样本指向（samples[i] - center）单位化后取“法向均值” ——
        spoints = np.zeros((c, 3), dtype=np.float32)
        for i in range(c):
            v = (smp[i] - self.m_center).view_numpy()
            n = v / (np.linalg.norm(v) + 1e-12)
            spoints[i, :] = n
        axis = spoints.mean(axis=0)
        nrm = np.linalg.norm(axis)
        if nrm < 1e-12:
            return False
        axis = axis / nrm
        self.m_axisDir = Vec3f.from_array(axis)

        # —— 5) 轴向朝向修正：one-sided 要让轴向指向“内部” ——
        heightSum = 0.0
        for i in range(c):
            heightSum += self.Height(smp[i])
        if heightSum < 0.0:
            self.m_axisDir *= -1.0

        # —— 6) 角度估计：按原 C++ 的“angleReduction”公式 ——
        angleReduction = 0.0
        for i in range(c):
            angle = self.m_axisDir.dot(smp[i + c])  # dot(axisDir, normal)
            if angle < -1.0:
                angle = -1.0
            elif angle > 1.0:
                angle = 1.0
            if angle < 0.0:
                angle = math.acos(angle) - math.pi * 0.5  # ω+90°
            else:
                angle = math.pi * 0.5 - math.acos(angle)  # 90°-ω
            angleReduction += angle
        angleReduction /= float(c)
        self.m_angle = float(angleReduction)

        # —— 7) 角度有效性检查（同 C++） ——
        if self.m_angle < 1.0e-6 or self.m_angle > (math.pi * 0.5 - 1.0e-6):
            return False
        # 不允许“过平”的锥（>85°）
        if self.m_angle > 1.4835298641951801403851371532153:  # 85°
            return False

        # —— 8) 预计算量 ——
        self._recompute_derived()
        return True

    @staticmethod
    def Interpolate(cones, weights, ic) -> bool:
        center = Vec3f(0, 0, 0)
        axis = Vec3f(0, 0, 0)
        omega = 0.0
        for c, w in zip(cones, weights):
            center += Vec3f(w, w, w) * c.Center()
            axis   += Vec3f(w, w, w) * c.AxisDirection()
            omega  += float(w) * c.Angle()
        axis.normalize()
        return ic.Init_caa(center, axis, omega)  # ← 这里改成 Init_caa

    def Serialize(self, *args):
        """
        重载分发：
        - Serialize(binary: bool, o: stream) —— 文本/二进制到 ostream
        - Serialize(o: stream)               —— 二进制到 FILE*（C++ 另一重载）
        - Serialize(array: array-like)       —— 写入 float[8]
        """
        if len(args) == 2 and isinstance(args[0], bool) and hasattr(args[1], "write"):
            binary, o = args
            if binary:
                buf = struct.pack(
                    "<3f3fff",
                    float(self.m_center[0]), float(self.m_center[1]), float(self.m_center[2]),
                    float(self.m_axisDir[0]), float(self.m_axisDir[1]), float(self.m_axisDir[2]),
                    float(self.m_angle),
                    float(self.m_angularRotatedRadians),
                )
                o.write(buf)
            else:
                s = f"{self.m_center[0]} {self.m_center[1]} {self.m_center[2]} " \
                    f"{self.m_axisDir[0]} {self.m_axisDir[1]} {self.m_axisDir[2]} " \
                    f"{self.m_angle} {self.m_angularRotatedRadians} "
                o.write(s)
            return

        if len(args) == 1 and hasattr(args[0], "write"):
            o = args[0]
            buf = struct.pack(
                "<3f3fff",
                float(self.m_center[0]), float(self.m_center[1]), float(self.m_center[2]),
                float(self.m_axisDir[0]), float(self.m_axisDir[1]), float(self.m_axisDir[2]),
                float(self.m_angle),
                float(self.m_angularRotatedRadians),
            )
            o.write(buf)
            return

        if len(args) == 1 and isinstance(args[0], (list, tuple, np.ndarray)):
            arr = np.asarray(args[0], dtype=float)
            if arr.size < 8:
                raise ValueError("Serialize(float*): 目标数组长度至少为 8")
            arr[0] = float(self.m_center[0]);
            arr[1] = float(self.m_center[1]);
            arr[2] = float(self.m_center[2])
            arr[3] = float(self.m_axisDir[0]);
            arr[4] = float(self.m_axisDir[1]);
            arr[5] = float(self.m_axisDir[2])
            arr[6] = float(self.m_angle)
            arr[7] = float(self.m_angularRotatedRadians)
            return

        raise TypeError("Serialize(...) 参数不匹配")

    @staticmethod
    def SerializedSize() -> int:
        # sizeof(Vec3f)+sizeof(Vec3f)+sizeof(float)+sizeof(float) = 3*4+3*4+4+4 = 32
        return 32

    @staticmethod
    def SerializedFloatSize() -> int:
        """等价 C++: 8"""
        return 8

    def Transform(self, *args):
        """
        重载分发：
        - Transform(scale: float, translate: Vec3f)
        - Transform(rot: 3x3, trans: 3)   # rot 可为 np.ndarray(3,3)，trans 为 np.ndarray(3,) 或 Vec3f
        """
        # 1) 缩放+平移
        if len(args) == 2 and isinstance(args[0], (int, float)) and isinstance(args[1], Vec3f):
            scale = float(args[0]);
            translate = args[1]
            self.m_center *= scale
            self.m_center += translate
            # 其它派生量（法向、hcs）按 C++：此重载不改变轴向与角度，无需重算
            return

        # 2) 旋转+平移
        if len(args) == 2:
            rot, trans = args
            R = np.asarray(rot, dtype=np.float32).reshape(3, 3)
            t = trans.view_numpy() if isinstance(trans, Vec3f) else np.asarray(trans, dtype=np.float32).reshape(3)
            # center'
            c = self.m_center.view_numpy()
            self.m_center = Vec3f.from_array(R @ c + t)
            # axis'
            a = self.m_axisDir.view_numpy()
            self.m_axisDir = Vec3f.from_array(R @ a)
            # hcs'
            self.m_hcs0 = Vec3f.from_array((R @ self.m_hcs0.view_numpy()))
            self.m_hcs1 = Vec3f.from_array((R @ self.m_hcs1.view_numpy()))
            # normalY 依赖 m_axisDir 与 m_normal[1]
            self.m_normalY = float(self.m_normal[1]) * self.m_axisDir
            return

        raise TypeError("Transform(...) 参数不匹配")

    def GetInfo(self, *args):
        """
        重载分发：
        - GetInfo(pc: PointCloud, startingIndx: int, endingIndx: int) -> Cone.ConeInfo
        - GetInfo(samples: Sequence[Vec3f or (3,) array]) -> Cone.ConeInfo
        """
        # 1) 点云 + 索引范围
        if len(args) == 3 and hasattr(args[0], "__getitem__"):
            pc, start, end = args
            # 纠正范围
            if start > end:
                start, end = end, start
            if not hasattr(pc, "__len__"):
                raise ValueError("PointCloud 缺少长度信息")
            if end >= len(pc) or (end - start) >= len(pc):
                return Cone.ConeInfo(
                    center=self.Center(), axisDirection=self.AxisDirection(), angle=self.Angle(),
                    minPoint=Vec3f(0, 0, 0), maxPoint=Vec3f(0, 0, 0),
                    height=0.0, minHeight=0.0, maxHeight=0.0,
                    minRadius=0.0, maxRadius=0.0
                )

            # 取第一个点
            p0 = self._pc_pos(pc, start)
            r = Cone.ConeInfo(
                center=self.Center(), axisDirection=self.AxisDirection(), angle=self.Angle(),
                minPoint=p0, maxPoint=p0,
                height=0.0, minHeight=self.Height(p0), maxHeight=self.Height(p0),
                minRadius=0.0, maxRadius=0.0
            )

            for i in range(start, end + 1):
                pi = self._pc_pos(pc, i)
                h = self.Height(pi)
                if h < r.minHeight:
                    r.minHeight = h;
                    r.minPoint = pi
                elif h > r.maxHeight:
                    r.maxHeight = h;
                    r.maxPoint = pi

            r.height = r.maxHeight - r.minHeight
            r.minRadius = math.tan(r.angle) * r.minHeight
            r.maxRadius = math.tan(r.angle) * r.maxHeight
            return r

        # 2) 采样点序列
        if len(args) == 1:
            samples = args[0]
            smp = list(samples)
            if isinstance(samples, np.ndarray):
                smp = [Vec3f.from_array(row) for row in samples.reshape(-1, 3)]

            r = Cone.ConeInfo(
                center=self.Center(), axisDirection=self.AxisDirection(), angle=self.Angle(),
                minPoint=smp[0], maxPoint=smp[0],
                height=0.0, minHeight=self.Height(smp[0]), maxHeight=self.Height(smp[0]),
                minRadius=0.0, maxRadius=0.0
            )
            for i in range(len(smp)):
                h = self.Height(smp[i])
                if h < r.minHeight:
                    r.minHeight = h;
                    r.minPoint = smp[i]
                elif h > r.maxHeight:
                    r.maxHeight = h;
                    r.maxPoint = smp[i]
            r.height = r.maxHeight - r.minHeight
            r.minRadius = math.tan(r.angle) * r.minHeight
            r.maxRadius = math.tan(r.angle) * r.maxHeight
            return r

        raise TypeError("GetInfo(...) 参数不匹配")

    def _pc_pos(self, pc, i: int) -> Vec3f:
        """兼容多种 PointCloud 表达：返回第 i 个点的 Vec3f。"""
        # 优先使用 pc.pos
        if hasattr(pc, "pos"):
            arr = pc.pos[i]
            return arr if isinstance(arr, Vec3f) else Vec3f.from_array(arr)
        # 否则走索引
        item = pc[i]
        if hasattr(item, "pos"):
            return item.pos if isinstance(item.pos, Vec3f) else Vec3f.from_array(item.pos)
        # item 本身就是坐标
        return item if isinstance(item, Vec3f) else Vec3f.from_array(item)

    # 拟合、序列化、变换、相交、GetInfo 等也按你贴的顺序逐个迁移

    # --------- 关键：LevMar 拟合所需的“函数对象”实现（与 C++ 完全对齐） ----------
    class LevMarCone:
        """
        Python 版等价于 C++: template<class WeightT> class LevMarCone : public WeightT
        - 为了简洁，这里用组合而不是继承：传入 weight 对象，提供 Weigh / DerivWeigh。
        - 样本存 numpy (N,3)，与 C++ 的 MiscLib::Vector<Vec3f> 等价。
        """
        NumParams = 7
        ScalarType = float

        def __init__(self, samples: np.ndarray, weight: LevMarLSWeight | None = None):
            self.samples = np.asarray(samples, dtype=np.float32).reshape(-1, 3)
            self.weight = weight if weight is not None else LevMarLSWeight()

        # --- 对应 C++：ScalarType Chi(const ScalarType* params, begin, end, values, temp) const
        def Chi(self, params: np.ndarray, begin: int, end: int,
                values: np.ndarray, temp: np.ndarray) -> float:
            """
            params: [cx,cy,cz, ax,ay,az, phi]
            values: 输出（逐点加权后的残差）
            temp:   输出 f = sqrt(max(||s||^2 - g^2, 0))
            返回:   chi = sum(values^2)
            """
            phi = float(params[6])
            cosPhi = math.cos(phi)
            sinPhi = math.sin(phi)  # 注意：C++ 中在 Derivatives 里用的是 -sin；这里先保留原值
            # 片段数据
            P = self.samples[begin:end]  # (M,3)
            s = P - np.asarray(params[:3], dtype=np.float32)  # (M,3)
            a = np.asarray(params[3:6], dtype=np.float32)  # (3,)
            g = np.abs(s @ a)  # (M,)
            f2 = np.einsum('ij,ij->i', s, s) - g * g  # (M,)
            f = np.sqrt(np.maximum(f2, 0.0, dtype=np.float32))
            temp[:len(f)] = f  # 与 C++ 一样，把 f 缓存给 Derivatives 用

            # values[i] = Weigh(cosPhi * f - sinPhi * g)
            # C++ 这里的 sinPhi 是正的；Derivatives 里另行做了负号处理
            chi = 0.0
            M = f.shape[0]
            for i in range(M):
                v = self.weight.Weigh(cosPhi * float(f[i]) - sinPhi * float(g[i]))
                values[i] = v
                chi += v * v
            return float(chi)

        # --- 对应 C++：void Derivatives(...)
        def Derivatives(self, params: np.ndarray, begin: int, end: int,
                        values: np.ndarray, temp: np.ndarray, matrix: np.ndarray) -> None:
            """
            matrix: (M, NumParams) —— 每一行为该点残差对 7 个参数的导数
            注意：这里使用与 C++ 一致的“把 -sin(phi) 预先存入变量”的写法。
            """
            M = end - begin
            assert matrix.shape == (M, self.NumParams)

            sinPhi = -math.sin(float(params[6]))  # 与 C++ 一致：事先取负
            cosPhi = math.cos(float(params[6]))
            P = self.samples[begin:end]  # (M,3)
            s = P - np.asarray(params[:3], dtype=np.float32)  # (M,3)
            a = np.asarray(params[3:6], dtype=np.float32)  # (3,)
            g = np.abs(s @ a).astype(np.float32)  # (M,)

            # 逐点构造梯度（按 C++ 推导，保持一字不差的公式）
            for idx in range(M):
                sx, sy, sz = float(s[idx, 0]), float(s[idx, 1]), float(s[idx, 2])
                ax, ay, az = float(params[3]), float(params[4]), float(params[5])
                gi = float(g[idx])
                fi = float(temp[idx])  # temp[idx] = f

                # ggradient[0..2] = -a
                ggradient0 = -ax
                ggradient1 = -ay
                ggradient2 = -az
                # ggradient[3..5] = s - a * g
                ggradient3 = sx - ax * gi
                ggradient4 = sy - ay * gi
                ggradient5 = sz - az * gi

                # fgradient
                if fi < 1.0e-6:
                    # C++ 的近似处理
                    fgradient0 = math.sqrt(max(1.0 - ax * ax, 0.0))
                    fgradient1 = math.sqrt(max(1.0 - ay * ay, 0.0))
                    fgradient2 = math.sqrt(max(1.0 - az * az, 0.0))
                else:
                    invf = 1.0 / fi
                    fgradient0 = (ax * gi - sx) * invf
                    fgradient1 = (ay * gi - sy) * invf
                    fgradient2 = (az * gi - sz) * invf
                fgradient3 = gi * fgradient0
                fgradient4 = gi * fgradient1
                fgradient5 = gi * fgradient2

                # 组装雅可比的前 6 列
                J0 = cosPhi * fgradient0 + sinPhi * ggradient0
                J1 = cosPhi * fgradient1 + sinPhi * ggradient1
                J2 = cosPhi * fgradient2 + sinPhi * ggradient2
                J3 = cosPhi * fgradient3 + sinPhi * ggradient3
                J4 = cosPhi * fgradient4 + sinPhi * ggradient4
                J5 = cosPhi * fgradient5 + sinPhi * ggradient5
                # 对角度参数的导数（注意 sinPhi 已带负号）
                J6 = fi * sinPhi - gi * cosPhi

                row = np.array([J0, J1, J2, J3, J4, J5, J6], dtype=np.float64)
                # 与 C++ 一致：应用权函数的导数修正（默认不改动）
                # 传入的“残差值”应与 Chi 里传给 Weigh 的一致：cosPhi*f - sin(params[6])*g
                # 由于这里 sinPhi = -sin(phi)，故 cosPhi*f + sinPhi*g = cosPhi*f - sin(phi)*g
                self.weight.DerivWeigh(cosPhi * fi + sinPhi * gi, row)

                matrix[idx, :] = row

        # --- 对应 C++：Normalize(float* params) const
        def Normalize(self, params: np.ndarray) -> None:
            # 先归一化方向
            l = math.sqrt(float(params[3] * params[3] + params[4] * params[4] + params[5] * params[5]))
            if l > 0:
                params[3] /= l
                params[4] /= l
                params[5] /= l

            # 角度规约到 [0, 2π)
            two_pi = 2.0 * math.pi
            phi = float(params[6])
            # params[6] -= floor(params[6]/(2π)) * (2π)
            phi -= math.floor(phi / two_pi) * two_pi

            # 若 > π，则再规约到 [0, π)，并翻转轴向
            if phi > math.pi:
                phi -= math.floor(phi / math.pi) * math.pi
                params[3] *= -1
                params[4] *= -1
                params[5] *= -1

            # 将角度最终限制在 [0, π/2]
            if phi > 0.5 * math.pi:
                phi = math.pi - phi

            params[6] = phi
    # —— end of class LevMarCone ——


def ConeDistance(param, x) -> float:
    """
    等价 C++: float ConeDistance(const float* param, const float* x)
    param: [cx,cy,cz, ax,ay,az, phi]（与 LM 使用一致）
    x:      点坐标 (3,)
    返回：cos(phi)*f - sin(phi)*g （one-sided 圆锥的有符号“代价”）
    """
    param = np.asarray(param, dtype=float)
    x = np.asarray(x, dtype=float)
    s = x[:3] - param[:3]
    g = abs(s[0] * param[3] + s[1] * param[4] + s[2] * param[5])
    f2 = float(np.dot(s, s)) - g * g
    if f2 <= 0.0:
        f = 0.0
    else:
        f = math.sqrt(f2)
    return math.cos(float(param[6])) * f - math.sin(float(param[6])) * g


def ConeDistanceDerivatives(param, x, gradient=None):
    """
    等价 C++: void ConeDistanceDerivatives(const float* param, const float* x, float* gradient)
    param: [cx,cy,cz, ax,ay,az, phi]
    x:     (3,) 点
    gradient: (可选) 传入长度>=7的一维数组作输出；若省略则返回一个新的 ndarray
    """
    param = np.asarray(param, dtype=float).ravel()
    x = np.asarray(x, dtype=float).ravel()
    s = x[:3] - param[:3]
    g = abs(s[0] * param[3] + s[1] * param[4] + s[2] * param[5])
    f2 = float(np.dot(s, s)) - g * g
    if f2 <= 0.0:
        f = 0.0
    else:
        f = math.sqrt(f2)

    # ggradient[0..2] = -a
    ggradient = np.empty(6, dtype=float)
    ggradient[0:3] = -param[3:6]
    # ggradient[3..5] = s - a*g
    ggradient[3:6] = s - param[3:6] * g

    # fgradient
    fgradient = np.empty(6, dtype=float)
    if f < 1.0e-6:
        fgradient[0] = math.sqrt(max(1.0 - param[3] * param[3], 0.0))
        fgradient[1] = math.sqrt(max(1.0 - param[4] * param[4], 0.0))
        fgradient[2] = math.sqrt(max(1.0 - param[5] * param[5], 0.0))
    else:
        invf = 1.0 / f
        fgradient[0] = (param[3] * g - s[0]) * invf
        fgradient[1] = (param[4] * g - s[1]) * invf
        fgradient[2] = (param[5] * g - s[2]) * invf
    fgradient[3] = g * fgradient[0]
    fgradient[4] = g * fgradient[1]
    fgradient[5] = g * fgradient[2]

    sinPhi = -math.sin(float(param[6]))  # 注意这里先取负，和 C++ 保持一致
    cosPhi =  math.cos(float(param[6]))

    grad = np.empty(7, dtype=float)
    grad[:6] = cosPhi * fgradient[:6] + sinPhi * ggradient[:6]
    grad[6] = f * sinPhi - g * cosPhi
    # grad[7] 在 C++ 被注释掉

    if gradient is not None:
        gradient[:7] = grad
        return gradient
    return grad


def NormalizeConeParams(param):
    """
    等价 C++: void NormalizeConeParams(float* param)
    原地规范化方向与角度。
    """
    param = np.asarray(param, dtype=float)
    # 方向单位化
    l = math.sqrt(float(np.dot(param[3:6], param[3:6])))
    if l > 0:
        param[3:6] /= l
    # 角度规约到 [0, 2π)
    two_pi = 2.0 * math.pi
    phi = float(param[6]) - math.floor(float(param[6]) / two_pi) * two_pi
    if phi > math.pi:
        phi -= math.floor(phi / math.pi) * math.pi
        param[3:6] *= -1.0
    if phi > 0.5 * math.pi:
        phi = math.pi - phi
    param[6] = phi
