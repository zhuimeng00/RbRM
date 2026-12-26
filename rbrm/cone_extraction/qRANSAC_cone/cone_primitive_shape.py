# cone_primitive_shape.py
from __future__ import annotations
import math
import numpy as np
from typing import List, Tuple, Optional, Sequence

from cone_extraction.qRANSAC_cone.bitmap_primitive_shape import BitmapPrimitiveShape, AABox2Df
from cone_extraction.qRANSAC_cone.base_primitive_shape import BasePrimitiveShape
from cone_extraction.qRANSAC_cone.cone import Cone
from cone_extraction.qRANSAC_cone.basic_py import Vec3f

# 你如果有 PrimitiveShape / PrimitiveShapeVisitor 的基类，也可以在这里导入占位
PrimitiveShape = BitmapPrimitiveShape
PrimitiveShapeVisitor = object


# ---------- 小工具：数值夹取 ----------
def _clampi(x: int, lo: int, hi: int) -> int:
    return lo if x < lo else hi if x > hi else x


# ---------- ConePrimitiveShape 等名实现 ----------
class ConePrimitiveShape(BitmapPrimitiveShape):
    """
    对应 C++: class ConePrimitiveShape : public BitmapPrimitiveShape
    说明：
      - 大部分几何查询直接委托给 m_cone（我们已严格等价实现）
      - 位图参数化的“显示坐标”部分（BitmapExtent/InBitmap/InSpace等）先按头文件注释给出可用实现，
        待你提供 ConePrimitiveShape.cpp 后，再逐式对齐细节（环绕/边界/采样密度）。
    """
    # —— 构造 —— #
    def __init__(self, cone: Cone,
                 maxRadius: float = float("inf"),
                 maxAngle: float = float("inf"),
                 maxLength: float = float("inf")):
        # 父类没有显式 __init__，这里初始化需要的成员
        self.m_cone = cone
        self.m_maxRadius = float(maxRadius)
        self.m_maxAngle = float(maxAngle)
        self.m_maxLength = float(maxLength)
        # 供 BitmapPrimitiveShape::CheckGeneratedShapeWithinLimits 使用
        self.m_extBbox = AABox2Df()

    # —— 与 .h 同名方法 —— #
    def Identifier(self) -> int:
        # C++: return 3;
        return 3

    def RequiredSamples(self) -> int:
        return Cone.RequiredSamples

    def Clone(self) -> PrimitiveShape:
        # 深拷贝 m_cone
        arr = np.zeros(8, dtype=float)
        self.m_cone.Serialize(arr)
        new_cone = Cone()
        new_cone.Init(arr)
        return ConePrimitiveShape(new_cone, self.m_maxRadius, self.m_maxAngle, self.m_maxLength)

    # —— 几何度量委托 —— #
    def Distance(self, p: Vec3f) -> float:
        return self.m_cone.Distance(p)

    def SignedDistance(self, p: Vec3f) -> float:
        return self.m_cone.SignedDistance(p)

    def Normal(self, p: Vec3f, n: Vec3f) -> None:
        self.m_cone.Normal(p, n)

    def Project(self, p: Vec3f, pp: Vec3f) -> None:
        self.m_cone.Project(p, pp)

    def NormalDeviation(self, p: Vec3f, n: Vec3f) -> float:
        normal = Vec3f(0, 0, 0)
        self.m_cone.Normal(p, normal)
        return float(n.dot(normal))

    def DistanceAndNormalDeviation(self, p: Vec3f, n: Vec3f) -> Tuple[float, float]:
        normal = Vec3f(0, 0, 0)
        d = self.m_cone.DistanceAndNormal(p, normal)
        return float(d), float(n.dot(normal))

    # —— 置信度/拟合/建议/访问者：需要 .cpp 细节，先给保守实现 —— #
    def ConfidenceTests(self, numTests, epsilon, normalThresh, rms, pc, indices):
        return BasePrimitiveShape.ConfidenceTests_T(
            self, Cone, numTests, epsilon, normalThresh, rms, pc, indices
        )

    def Description(self, s) -> None:
        if isinstance(s, list):
            s[:] = ["Cone"]
        else:
            try:
                s.clear()
                s.append("Cone")
            except Exception:
                pass

    def Fit(self, pc, epsilon: float, normalThresh: float, begin, end) -> bool:
        fit = Cone(self.m_cone.Center(), self.m_cone.AxisDirection(), self.m_cone.Angle())
        ok = fit.LeastSquaresFit(pc, begin, end)
        if ok:
            self.m_cone = fit
            return True
        return False

    def LSFit(self, pc, epsilon: float, normalThresh: float, begin, end, score=None):
        fit = Cone(self.m_cone.Center(), self.m_cone.AxisDirection(), self.m_cone.Angle())
        ok = fit.LeastSquaresFit(pc, begin, end)
        if ok:
            if score is not None:
                try:
                    score.clear()
                    score.append((-1, 0.0))
                except Exception:
                    pass
            return ConePrimitiveShape(fit, self.m_maxRadius, self.m_maxAngle, self.m_maxLength)
        else:
            if score is not None:
                try:
                    score.clear()
                    score.append((0, 0.0))
                except Exception:
                    pass
            return None

    # —— LM 支持：返回“点到圆锥有符号距离”的 functor —— #
    class _ConeLevMarFunc:
        def __init__(self, cone: Cone):
            self.cone = cone
        # 供我们之前的 LevMar 第二重载使用的接口
        def residual(self, x: np.ndarray) -> float:
            # x 是参数数组；这里按 header 语义，输入应是 3D 点
            v = Vec3f(float(x[0]), float(x[1]), float(x[2]))
            return float(self.cone.SignedDistance(v))
        def gradient(self, x: np.ndarray) -> np.ndarray:
            v = Vec3f(float(x[0]), float(x[1]), float(x[2]))
            g = Vec3f(0, 0, 0)
            self.cone.Normal(v, g)
            return np.array([g[0], g[1], g[2]], dtype=float)

    def SignedDistanceFunc(self):
        # C++: return new ConeLevMarFunc(m_cone);
        return ConePrimitiveShape._ConeLevMarFunc(self.m_cone)

    # —— 序列化/尺寸 —— #
    def Serialize(self, o, binary: bool = True) -> None:
        if binary:
            # 写入一个字节 id=3，然后序列化内部的 Cone
            o.write(bytes([3]))
        else:
            o.write("3 ")
        self.m_cone.Serialize(binary, o)
        if not binary:
            o.write("\n")

    def SerializedSize(self) -> int:
        # C++: m_cone.SerializedSize() + 1  （多出的 1 是“id”字节）
        return self.m_cone.SerializedSize() + 1

    def SerializeFloat(self, array: np.ndarray) -> None:
        self.m_cone.Serialize(array)

    def SerializedFloatSize(self) -> int:
        return self.m_cone.SerializedFloatSize()

    # —— 变换/访问者/简化建议/相似性 —— #
    def Transform(self, *args):
        if len(args) == 2 and isinstance(args[0], (int, float)) and isinstance(args[1], Vec3f):
            self.m_cone.Transform(float(args[0]), args[1])
            return
        if len(args) == 2:
            rot, trans = args
            self.m_cone.Transform(np.asarray(rot, dtype=np.float32).reshape(3, 3),
                                  trans if isinstance(trans, Vec3f) else Vec3f.from_array(trans))
            return
        raise TypeError("Transform(...) 参数不匹配")

    def Visit(self, visitor) -> None:
        # C++: visitor->Visit(*this);
        if hasattr(visitor, "Visit"):
            visitor.Visit(self)

    def SuggestSimplifications(self, pc, begin, end, distThresh: float, suggestions) -> None:
        # 采样参数包围盒 5x5 网格，共 25 个点（与 C++ 一致）
        samples_pos: List[Vec3f] = [Vec3f(0, 0, 0) for _ in range(25)]
        samples_nrm: List[Vec3f] = [Vec3f(0, 0, 0) for _ in range(25)]
        u_step = float(self.m_extBbox.Max()[0] - self.m_extBbox.Min()[0]) / 4.0
        v_step = float(self.m_extBbox.Max()[1] - self.m_extBbox.Min()[1]) / 4.0
        u = float(self.m_extBbox.Min()[0])

        idx = 0
        for _i in range(5):
            v = float(self.m_extBbox.Min()[1])
            for _j in range(5):
                if self.m_cone.Angle() >= math.pi / 4.0:
                    bmpu = math.sin(v) * u
                    bmpv = math.cos(v) * u
                else:
                    bmpu = u
                    r = self.m_cone.RadiusAtLength(u)
                    bmpv = (v - math.pi) * r
                ok, p, n = self.InSpace(float(bmpu), float(bmpv))
                samples_pos[idx] = Vec3f.from_array(p)
                samples_nrm[idx] = Vec3f.from_array(n)
                idx += 1
                v += v_step
            u += u_step

        # 误差基线（对当前圆锥）
        bestSum = 0.0
        for i in range(25):
            bestSum += self.m_cone.Distance(samples_pos[i])

        # NOTE:
        # 这里本应尝试 Cylinder/Sphere/Plane 并生成更简化的建议，但这些类型及其 PrimitiveShape
        # 目前尚未移植到 Python。为避免“无中生有”，先保持空实现。
        # 等你提供：
        #   - Cylinder.h/.cpp, Sphere.h/.cpp, Plane.h/.cpp
        #   - CylinderPrimitiveShape.h/.cpp, SpherePrimitiveShape.h/.cpp, PlanePrimitiveShape.h/.cpp
        # 我会把这段按 C++ 完整迁回。
        return

    def Similar(self, tolerance: float, shape: "ConePrimitiveShape") -> bool:
        # C++: 只比较 angle，在相对容差 (1±tolerance) 范围内则相似
        a1 = self.m_cone.Angle()
        a2 = shape.m_cone.Angle()
        return (a1 <= (1.0 + tolerance) * a2) and ((1.0 + tolerance) * a1 >= a2)

    def Internal(self) -> Cone:
        return self.m_cone

    # ========= BitmapPrimitiveShape 抽象接口的等名实现 ========= #

    # （1）单点参数化：返回 (u,v)
    def Parameters(self, p) -> Tuple[float, float]:
        # p 可以是 Vec3f 或 (3,) 数组
        if not isinstance(p, Vec3f):
            p = Vec3f.from_array(np.asarray(p, dtype=np.float32).reshape(3))
        l, theta = self.m_cone.Parameters(p)  # (length, angle in [0,2π))
        # 和 .h 里 ParametersImpl 一致的“显示坐标”变换：
        if self.m_cone.Angle() < (math.pi / 4.0):
            r = self.m_cone.RadiusAtLength(l)
            v = (theta - math.pi) * r   # 以 π 为中心的弧长
            return float(l), float(v)
        else:
            x = math.sin(theta) * l
            y = math.cos(theta) * l
            return float(x), float(y)

    # （2）批量版本：按 .h 中模板 ParametersImpl 的语义实现
    def _ParametersImpl_list(self, pts: Sequence[Vec3f]) -> List[Tuple[float, float]]:
        out: List[Tuple[float, float]] = []
        if self.m_cone.Angle() < (math.pi / 4.0):
            for p in pts:
                l, theta = self.m_cone.Parameters(p)
                r = self.m_cone.RadiusAtLength(l)
                out.append((float(l), float((theta - math.pi) * r)))
        else:
            for p in pts:
                l, theta = self.m_cone.Parameters(p)
                out.append((float(math.sin(theta) * l),
                            float(math.cos(theta) * l)))
        return out

    # （3）InSpace(u,v) —— 从“显示坐标”反推 3D 点与法向（可用近似，等 .cpp 再严丝合缝）
    def InSpace(self, length: float, arcLength: float):
        # 根据开角选择 angle/length
        if self.m_cone.Angle() >= (math.pi / 4.0):
            angle = math.atan2(length, arcLength)  # 这里 length=“x”，arcLength=“y”
            length = math.sqrt(length * length + arcLength * arcLength)
        else:
            r = self.m_cone.RadiusAtLength(length)
            angle = (arcLength / (r + 1e-12)) + math.pi

        # 方向：将 AngularDirection 绕轴旋转 angle
        u0 = self.m_cone.AngularDirection().view_numpy()
        v0 = self.m_cone.AxisDirection().cross(self.m_cone.AngularDirection()).view_numpy()
        v0 = v0 / (np.linalg.norm(v0) + 1e-12)
        dir_az = math.cos(angle) * u0 + math.sin(angle) * v0
        dir_az = dir_az / (np.linalg.norm(dir_az) + 1e-12)

        # === 关键修正：生成点 ===
        alpha = self.m_cone.Angle()
        a = self.m_cone.AxisDirection().view_numpy()
        c = self.m_cone.Center().view_numpy()
        rlen = math.sin(alpha) * abs(length)
        p = c + length * a + rlen * dir_az  # ←← 正确式子（轴向=length，不乘 cos(alpha)）

        nvec = Vec3f(0, 0, 0)
        self.m_cone.Normal(Vec3f.from_array(p), nvec)
        n = np.array([nvec[0], nvec[1], nvec[2]], dtype=np.float32)
        return True, np.asarray(p, dtype=np.float32), n

    # （4）位图范围：给出像素网格大小（粗实现，等 .cpp 再微调）
    def BitmapExtent(self, epsilon: float,
                     bbox: AABox2Df,
                     params: List[Tuple[float, float]]) -> Tuple[int, int]:
        # 初始分辨率（与 C++ 完全一致）
        uextent = int(math.ceil((bbox.Max()[0] - bbox.Min()[0]) / float(epsilon)))
        vextent = int(math.ceil((bbox.Max()[1] - bbox.Min()[1]) / float(epsilon))) + 1

        # 若像素数过大且开角 < 45°，尝试重参数化（与 C++ 一致）
        if (uextent * vextent) > 1e6 and (self.m_cone.Angle() < (math.pi / 4.0)):
            # 收集外带区域的角度参数（转回角度再 +π）
            angularParams: List[float] = []
            outer = 3.0 * max(abs(float(bbox.Min()[0])), abs(float(bbox.Max()[0]))) / 4.0
            for (l, arclen) in params:
                if l > outer:
                    r = self.m_cone.RadiusAtLength(l)
                    if r > 1e-20:
                        ang = (arclen / r) + math.pi
                        angularParams.append(float(ang))
            angularParams.sort()

            # 找最大缺口
            if len(angularParams) >= 2:
                maxGap = 0.0
                lower = angularParams[0]
                upper = angularParams[0]
                for i in range(1, len(angularParams)):
                    gap = angularParams[i] - angularParams[i - 1]
                    if gap > maxGap:
                        maxGap = gap
                        lower = angularParams[i - 1]
                        upper = angularParams[i]
                newCut = (lower + upper) / 2.0

                # 旋转角向基
                self.m_cone.RotateAngularDirection(float(newCut))

                # 重新计算 v 向（弧长）并更新 bbox.v
                bbox.Min()[1] = np.float32(np.inf)
                bbox.Max()[1] = np.float32(-np.inf)
                new_params: List[Tuple[float, float]] = []
                for (l, arclen) in params:
                    r = self.m_cone.RadiusAtLength(l)
                    if r < 1e-20:
                        new_params.append((l, 0.0))
                        continue
                    # 先还原角度，再减新 cut，再把角度映回 [0,2π)
                    ang = (arclen / r) + math.pi - float(newCut)
                    if ang < 0.0:
                        ang = 2.0 * math.pi + ang
                    # 再转为以 π 为中心的弧长
                    new_v = (ang - math.pi) * r
                    new_params.append((l, float(new_v)))
                    # 更新 bbox
                    if new_v < bbox.Min()[1]:
                        bbox.Min()[1] = np.float32(new_v)
                    if new_v > bbox.Max()[1]:
                        bbox.Max()[1] = np.float32(new_v)
                # 写回 params
                params[:] = new_params
                # 重算 vextent（注意这里是 floor + 1）
                vextent = int(math.floor((bbox.Max()[1] - bbox.Min()[1]) / float(epsilon))) + 1

        # 保底（与 BuildBitmap 的下限 2 保持一致）
        if uextent < 2: uextent = 2
        if vextent < 2: vextent = 2
        return uextent, vextent

    # （5）将 (u,v) 落到位图整数坐标（线性映射）
    def InBitmap(self, param_uv: Tuple[float, float], epsilon: float,
                 bbox: AABox2Df, uextent: int, vextent: int) -> Tuple[int, int]:
        u, v = float(param_uv[0]), float(param_uv[1])
        ui = int(math.floor((u - float(bbox.Min()[0])) / float(epsilon)))
        vi = int(math.floor((v - float(bbox.Min()[1])) / float(epsilon)))
        # 这里不在函数里 clamp；由 BuildBitmap 统一 clamp
        return ui, vi

    # （6）位图预处理/环绕/连通域：先按默认不环绕
    def PreWrapBitmap(self, bbox: AABox2Df, epsilon: float,
                      uextent: int, vextent: int, bmp: List[bool]) -> None:
        if self.m_cone.Angle() >= (math.pi / 4.0):
            return
        # 对每一列 u，把列首像素（v=0）复制到列的“封口”像素 v
        for u in range(uextent):
            r = self.m_cone.RadiusAtLength(u * float(epsilon) + float(bbox.Min()[0]))
            v = int(math.floor((2.0 * math.pi * r - float(bbox.Min()[1])) / float(epsilon))) + 1
            if v >= vextent:
                continue
            if bmp[u]:
                bmp[v * uextent + u] = bmp[u]

    def WrapBitmap(self, bbox: AABox2Df, epsilon: float) -> Tuple[bool, bool]:
        return (False, False)

    def WrapComponents(self, bbox: AABox2Df, epsilon: float,
                       uextent: int, vextent: int,
                       componentImg: List[int],
                       labels: List[Tuple[int, int]]) -> None:
        if self.m_cone.Angle() >= (math.pi / 4.0):
            return

        # 1) 复制列首像素到封口像素
        for u in range(uextent):
            r = self.m_cone.RadiusAtLength(u * float(epsilon) + float(bbox.Min()[0]))
            v = int(math.floor((2.0 * math.pi * r - float(bbox.Min()[1])) / float(epsilon))) + 1
            if v >= vextent:
                continue
            if componentImg[u]:
                componentImg[v * uextent + u] = componentImg[u]

        # 2) 基于封口像素与其 8 邻域的“标签合并”
        #    我们实现与 C++ 等价的并查集（AssociateLabel / ReduceLabel）
        #    labels: List[(parent, count)]
        # 先拷贝一份可变 labels
        temp = [[int(a), int(b)] for (a, b) in labels]

        def uf_find(x: int) -> int:
            while temp[x][0] != x:
                temp[x][0] = temp[temp[x][0]][0]
                x = temp[x][0]
            return x

        def uf_union(a: int, b: int) -> None:
            ra, rb = uf_find(a), uf_find(b)
            if ra == rb:
                return
            # 合并到较小编号（与常见实现无关紧要，只要一致）
            if ra < rb:
                temp[rb][0] = ra
            else:
                temp[ra][0] = rb

        # 针对每一列的封口像素，合并与其邻域的标签
        for u in range(uextent):
            r = self.m_cone.RadiusAtLength(u * float(epsilon) + float(bbox.Min()[0]))
            v = int(math.floor((2.0 * math.pi * r - float(bbox.Min()[1])) / float(epsilon))) + 1
            if v >= vextent:
                continue
            idx = v * uextent + u
            if componentImg[idx] == 0:
                continue
            # 8 邻域
            neigh = []
            if v >= 1:
                pr = (v - 1) * uextent
                if u >= 1:       neigh.append(componentImg[pr + u - 1])
                neigh.append(componentImg[pr + u])
                if u < uextent - 1: neigh.append(componentImg[pr + u + 1])
            r0 = v * uextent
            if u >= 1:           neigh.append(componentImg[r0 + u - 1])
            if u < uextent - 1:  neigh.append(componentImg[r0 + u + 1])
            if v < vextent - 1:
                nr = (v + 1) * uextent
                if u >= 1:       neigh.append(componentImg[nr + u - 1])
                neigh.append(componentImg[nr + u])
                if u < uextent - 1: neigh.append(componentImg[nr + u + 1])

            L = componentImg[idx]
            for lab in neigh:
                if lab:
                    uf_union(L, lab)

        # 3) 压缩：把每个标签指向最终代表元，并聚合计数（与 C++ 逻辑一致）
        # temp[i][0] = root(i)
        # temp[i][1] = count(i)
        # 先做路径压缩
        for i in range(len(temp) - 1, 0, -1):
            temp[i][0] = uf_find(i)

        # 新的“代表标签”连续编号
        condensed = [-1] * len(temp)
        new_labels: List[Tuple[int, int]] = []
        count = 0
        for i in range(len(temp)):
            if i == temp[i][0]:  # 自己是代表元
                new_labels.append((count, temp[i][1]))
                condensed[i] = count
                count += 1
            else:
                root = temp[i][0]
                if condensed[root] == -1:
                    # 正常不会出现，该 root 应该已被分配
                    condensed[root] = count
                    new_labels.append((count, 0))
                    count += 1
                # 聚合计数到代表元
                ridx = condensed[root]
                new_labels[ridx] = (new_labels[ridx][0], new_labels[ridx][1] + temp[i][1])

        # 覆盖 labels
        labels[:] = new_labels

        # 4) 把 componentImg 里的旧标签映射到新的“连续标签”
        for i in range(len(componentImg)):
            lab = componentImg[i]
            if lab:
                root = temp[uf_find(lab)][0]  # find root
                componentImg[i] = condensed[root]
            else:
                componentImg[i] = 0

    # （7）设置显示范围（重载）
    def SetExtent(self, bbox: AABox2Df,
                  componentsImg: Optional[List[int]] = None,
                  uextent: Optional[int] = None,
                  vextent: Optional[int] = None,
                  epsilon: Optional[float] = None,
                  label: Optional[int] = None) -> None:
        # C++ 版本为空实现
        return

    # （8）按像素坐标反算（调用 InSpace(u,v)）
    def InSpace_pix(self, u: int, v: int, epsilon: float,
                    bbox: AABox2Df, uextent: int, vextent: int):
        if self.m_cone.Angle() >= (math.pi / 4.0):
            uf = (float(u) + 0.5) * float(epsilon) + float(bbox.Min()[0])
            vf = (float(v) + 0.5) * float(epsilon) + float(bbox.Min()[1])
            length = math.sqrt(uf * uf + vf * vf)
            angle = math.atan2(uf, vf)  # 与大角度 Parameters 一致
        else:
            length = (float(u) + 0.5) * float(epsilon) + float(bbox.Min()[0])
            arcLength = (float(v) + 0.5) * float(epsilon) + float(bbox.Min()[1])
            r = self.m_cone.RadiusAtLength(length)
            angle = (arcLength / (r + 1e-12)) + math.pi

        if angle > 2.0 * math.pi:
            return False, Vec3f(0, 0, 0), Vec3f(0, 0, 0)

        u0 = self.m_cone.AngularDirection().view_numpy()
        v0 = self.m_cone.AxisDirection().cross(self.m_cone.AngularDirection()).view_numpy()
        v0 = v0 / (np.linalg.norm(v0) + 1e-12)
        dir_az = math.cos(angle) * u0 + math.sin(angle) * v0
        dir_az = dir_az / (np.linalg.norm(dir_az) + 1e-12)

        # === 关键修正：生成点 ===
        alpha = self.m_cone.Angle()
        a = self.m_cone.AxisDirection().view_numpy()
        c = self.m_cone.Center().view_numpy()
        rlen = math.sin(alpha) * abs(length)
        p = c + length * a + rlen * dir_az  # ←← 正确式子

        nvec = Vec3f(0, 0, 0)
        self.m_cone.Normal(Vec3f.from_array(p), nvec)
        return True, Vec3f.from_array(p), nvec

    # 兼容 .h 的签名（名称相同，但 Python 不能重载；提供一个别名）
    def InSpace_uv_indexed(self, u: int, v: int, epsilon: float,
                           bbox: AABox2Df, uextent: int, vextent: int) -> Tuple[bool, Vec3f, Vec3f]:
        return self.InSpace_pix(u, v, epsilon, bbox, uextent, vextent)

    def ConnectedComponent(self, pc, bitmapEpsilon: float, indices, doFiltering: bool = True, borderRatio=None) -> int:
        import math, numpy as np
        eps = float(bitmapEpsilon)
        if not indices:
            if borderRatio is not None:
                if isinstance(borderRatio, list): borderRatio[:] = [1.0]
            return 0

        # 1) 参数化 & bbox
        params_uv = []
        bbox = AABox2Df()
        for idx in indices:
            u, v = self.Parameters(pc[idx].pos)
            params_uv.append((float(u), float(v)))
            if u < bbox.Min()[0]: bbox.Min()[0] = np.float32(u)
            if v < bbox.Min()[1]: bbox.Min()[1] = np.float32(v)
            if u > bbox.Max()[0]: bbox.Max()[0] = np.float32(u)
            if v > bbox.Max()[1]: bbox.Max()[1] = np.float32(v)

        # 2) 位图尺寸（与 BitmapExtent 一致）
        uextent, vextent = self.BitmapExtent(eps, bbox, params_uv.copy())
        if uextent < 2: uextent = 2
        if vextent < 2: vextent = 2

        # 3) 位图与 cell->points
        bmp = [False] * (uextent * vextent)
        cell_points = [[] for _ in range(uextent * vextent)]
        for (u, v), idx in zip(params_uv, indices):
            ui = int(math.floor((u - float(bbox.Min()[0])) / eps))
            vi = int(math.floor((v - float(bbox.Min()[1])) / eps))
            if 0 <= ui < uextent and 0 <= vi < vextent:
                off = vi * uextent + ui
                bmp[off] = True
                cell_points[off].append(idx)

        # 4) 圆锥封口复制（开角 < 45°）
        if self.m_cone.Angle() < (math.pi / 4.0):
            for u in range(uextent):
                length_u = (u + 0.5) * eps + float(bbox.Min()[0])
                r = self.m_cone.RadiusAtLength(length_u)
                v_seam = int(math.floor((2.0 * math.pi * r - float(bbox.Min()[1])) / eps)) + 1
                if 0 <= v_seam < vextent:
                    top = 0 * uextent + u
                    seam = v_seam * uextent + u
                    if bmp[top]:
                        bmp[seam] = True
                        # 复制映射，相当于 C++ 的封口标签合并
                        if cell_points[top]:
                            cell_points[seam].extend(cell_points[top])

        # 5) 8 邻域连通（不跨边环绕；封口已经复制）
        labels = [-1] * (uextent * vextent)
        comp_sizes = []
        comp_cells = []
        cur = 0

        def neighbors(u, v):
            for du in (-1, 0, 1):
                for dv in (-1, 0, 1):
                    if du == 0 and dv == 0: continue
                    uu, vv = u + du, v + dv
                    if 0 <= uu < uextent and 0 <= vv < vextent:
                        yield uu, vv

        for v in range(vextent):
            for u in range(uextent):
                off = v * uextent + u
                if not bmp[off] or labels[off] != -1:
                    continue
                stack = [(u, v)]
                labels[off] = cur
                size = 0
                cells = []
                while stack:
                    uu, vv = stack.pop()
                    oi = vv * uextent + uu
                    cells.append(oi)
                    size += len(cell_points[oi]) if cell_points[oi] else 1
                    for nu, nv in neighbors(uu, vv):
                        ni = nv * uextent + nu
                        if bmp[ni] and labels[ni] == -1:
                            labels[ni] = cur
                            stack.append((nu, nv))
                comp_sizes.append(size)
                comp_cells.append(cells)
                cur += 1

        if not comp_sizes:
            indices[:] = []
            if borderRatio is not None and isinstance(borderRatio, list):
                borderRatio[:] = [1.0]
            return 0

        # 6) 选最大分量
        best_k = int(np.argmax(np.asarray(comp_sizes, dtype=np.int64)))
        best_cells = set(comp_cells[best_k])

        # 7) 边界像素比例（4 邻）
        if borderRatio is not None and isinstance(borderRatio, list):
            border = 0
            total = len(best_cells)
            for ci in best_cells:
                u = ci % uextent
                v = ci // uextent
                is_border = False
                for du, dv in ((-1, 0), (1, 0), (0, -1), (0, 1)):
                    uu, vv = u + du, v + dv
                    if not (0 <= uu < uextent and 0 <= vv < vextent):
                        is_border = True;
                        break
                    if (vv * uextent + uu) not in best_cells:
                        is_border = True;
                        break
                if is_border: border += 1
            borderRatio[:] = [float(border) / float(max(1, total))]

        # 8) 汇总最大分量点，并把 indices 就地重排（最大分量在前）
        in_comp = []
        for ci in best_cells:
            if cell_points[ci]:
                in_comp.extend(cell_points[ci])
        in_set = set(in_comp)
        # 保原有相对次序：把已在 in_comp 的点按 indices 顺序去重补全
        ordered_in = []
        seen = set()
        for idx in indices:
            if idx in in_set and idx not in seen:
                ordered_in.append(idx);
                seen.add(idx)
        k = len(ordered_in)
        if k == 0:
            indices[:] = []
            return 0
        indices[:] = ordered_in + [idx for idx in indices if idx not in seen]
        return k
