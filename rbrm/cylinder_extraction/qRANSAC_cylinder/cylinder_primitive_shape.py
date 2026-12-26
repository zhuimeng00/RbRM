from __future__ import annotations
import math
import numpy as np
from typing import List, Tuple, Optional, Any

from cone_extraction.qRANSAC_cone.basic_py import Vec3f
from cone_extraction.qRANSAC_cone.bitmap_primitive_shape import AABox2Df
from cone_extraction.qRANSAC_cone.bitmap_primitive_shape import BitmapPrimitiveShape
from cone_extraction.qRANSAC_cone.base_primitive_shape import BasePrimitiveShape

# ✅ 第5步新增：对齐 C++ ConnectedComponent 的形态学 closing
from cone_extraction.qRANSAC_cone.bitmap import DilateCross, ErodeCross

from cylinder_extraction.qRANSAC_cylinder.cylinder import Cylinder


def _clamp(x: int, lo: int, hi: int) -> int:
    return lo if x < lo else (hi if x > hi else x)


class CylinderPrimitiveShape(BitmapPrimitiveShape):
    def __init__(self,
                 cylinder: Optional[Cylinder] = None,
                 minRadius: float = float("-inf"),
                 maxRadius: float = float("inf"),
                 maxLength: float = float("inf")):
        super().__init__()
        self.m_cylinder = cylinder if cylinder is not None else Cylinder()

        # C++ members
        self.m_clip = False
        self.m_minPhi = 0.0
        self.m_maxPhi = 0.0
        self.m_minRadius = float(minRadius)
        self.m_maxRadius = float(maxRadius)
        self.m_maxLength = float(maxLength)

        # ext bbox（用于 Height() / 可选裁剪）
        self.m_ext_bbox = AABox2Df()

    # ---- 基础接口 ----
    def Internal(self) -> Cylinder:
        return self.m_cylinder

    def Identifier(self) -> int:
        return 2

    def Distance(self, p: Vec3f) -> float:
        return float(self.m_cylinder.Distance(p))

    def SignedDistance(self, p: Vec3f) -> float:
        return float(self.m_cylinder.SignedDistance(p))

    def NormalDeviation(self, p: Vec3f, n: Vec3f) -> float:
        nn = Vec3f(0.0, 0.0, 0.0)
        self.m_cylinder.Normal(p, nn)
        return float(n.dot(nn))

    def DistanceAndNormalDeviation(self, p: Vec3f, n: Vec3f) -> Tuple[float, float]:
        nn = Vec3f(0.0, 0.0, 0.0)
        d = float(self.m_cylinder.DistanceAndNormal(p, nn))
        return d, float(n.dot(nn))

    def Project(self, p: Vec3f, pp: Vec3f) -> None:
        self.m_cylinder.Project(p, pp)

    # 关键：签名必须是 (p, n_out)
    def Normal(self, p: Vec3f, n: Vec3f) -> None:
        self.m_cylinder.Normal(p, n)

    def ConfidenceTests(self, numTests: int, epsilon: float, normalThresh: float,
                        rms: float, pc, indices) -> int:
        return BasePrimitiveShape.ConfidenceTests_CylinderLike(
            self.m_cylinder, numTests, epsilon, normalThresh, rms, pc, indices
        ) if hasattr(BasePrimitiveShape, "ConfidenceTests_CylinderLike") else 0

    def Fit(self, pc, epsilon: float, normalThresh: float, begin, end) -> bool:
        fit = Cylinder()
        fit.Init(self.m_cylinder.AxisDirection(),
                 self.m_cylinder.AxisPosition(),
                 float(self.m_cylinder.Radius()))
        try:
            ok = bool(fit.LeastSquaresFit(pc, begin, end))
        except Exception:
            ok = False
        if ok:
            self.m_cylinder = fit
            return True
        return False

    def LSFit(self, pc, epsilon: float, normalThresh: float, begin, end, score=None):
        fit = Cylinder()
        fit.Init(self.m_cylinder.AxisDirection(),
                 self.m_cylinder.AxisPosition(),
                 float(self.m_cylinder.Radius()))
        try:
            ok = bool(fit.LeastSquaresFit(pc, begin, end))
        except Exception:
            ok = False
        if ok:
            if score is not None:
                try:
                    score.clear()
                    score.append((-1, 0.0))
                except Exception:
                    pass
            return CylinderPrimitiveShape(fit,
                                          minRadius=self.m_minRadius,
                                          maxRadius=self.m_maxRadius,
                                          maxLength=self.m_maxLength)
        else:
            if score is not None:
                try:
                    score.clear()
                    score.append((0, 0.0))
                except Exception:
                    pass
            return None

    # ---- 参数化：对齐 C++ CylinderPrimitiveShape::Parameters（angle -> arc length）----
    def Parameters(self, p: Vec3f) -> Tuple[float, float]:
        u, ang = self.m_cylinder.Parameters(p)  # (u, angle in [0,2pi))
        v = float(ang) * float(self.m_cylinder.Radius())
        return float(u), float(v)

    def Height(self) -> float:
        return float(abs(self.m_ext_bbox.Max()[0] - self.m_ext_bbox.Min()[0]))

    def MinHeight(self) -> float:
        return float(self.m_ext_bbox.Min()[0])

    def MaxHeight(self) -> float:
        return float(self.m_ext_bbox.Max()[0])

    # ---- BitmapExtent：对齐 C++（>1e6 时做 angular cut 重参数化）----
    def BitmapExtent(self, epsilon: float, bbox: AABox2Df, params: List[Tuple[float, float]]) -> Tuple[int, int]:
        eps = float(epsilon)
        uextent = int(math.ceil((bbox.Max()[0] - bbox.Min()[0]) / eps))
        vextent = int(math.ceil((bbox.Max()[1] - bbox.Min()[1]) / eps))

        if (uextent * vextent) > 1e6:
            R = float(self.m_cylinder.Radius())
            full = 2.0 * math.pi * R

            # 若没有 wrapping（完全落在中间），无法处理，直接返回
            if bbox.Min()[1] > eps and bbox.Max()[1] < full - eps:
                return uextent, vextent

            angularParams = sorted([v for (_, v) in params])
            if len(angularParams) >= 2:
                maxGap = -1.0
                lower = angularParams[0]
                upper = angularParams[1]
                for i in range(1, len(angularParams)):
                    gap = angularParams[i] - angularParams[i - 1]
                    if gap > maxGap:
                        maxGap = gap
                        lower, upper = angularParams[i - 1], angularParams[i]

                if maxGap > eps:
                    newCut = 0.5 * (lower + upper)

                    self.m_cylinder.RotateAngularDirection(newCut / R)

                    bbox.Min()[1] = np.float32(float("inf"))
                    bbox.Max()[1] = np.float32(-float("inf"))
                    for i in range(len(params)):
                        u, v = params[i]
                        v2 = v - newCut
                        if v2 < 0.0:
                            v2 = full + v2
                        params[i] = (u, v2)
                        if v2 < bbox.Min()[1]:
                            bbox.Min()[1] = np.float32(v2)
                        if v2 > bbox.Max()[1]:
                            bbox.Max()[1] = np.float32(v2)

                    vextent = int(math.ceil((bbox.Max()[1] - bbox.Min()[1]) / eps))

        return uextent, vextent

    # ---- wrap 判定：只在 v 方向 wrap（圆柱周向）----
    def _vwrap(self, bbox: AABox2Df, epsilon: float) -> bool:
        R = float(self.m_cylinder.Radius())
        full = 2.0 * math.pi * R
        return (bbox.Max()[1] - bbox.Min()[1]) >= (full - 2.0 * float(epsilon))

    # ✅ 第5步：ConnectedComponent 更贴近 C++ BitmapPrimitiveShape::ConnectedComponent
    def ConnectedComponent(self, pc, bitmapEpsilon: float, indices,
                           doFiltering: bool = True, borderRatio=None) -> int:
        eps = float(bitmapEpsilon)
        if not indices:
            if borderRatio is not None and isinstance(borderRatio, list):
                borderRatio[:] = [1.0]
            return 0

        # 1) 参数化 & bbox（注意：bbox 用真实参数）
        params_uv: List[Tuple[float, float]] = []
        bbox = AABox2Df()
        for idx in indices:
            u, v = self.Parameters(pc[idx].pos)
            params_uv.append((u, v))
            if u < bbox.Min()[0]: bbox.Min()[0] = np.float32(u)
            if v < bbox.Min()[1]: bbox.Min()[1] = np.float32(v)
            if u > bbox.Max()[0]: bbox.Max()[0] = np.float32(u)
            if v > bbox.Max()[1]: bbox.Max()[1] = np.float32(v)

        # 2) BitmapExtent（可能会重参数化：会修改 params_uv & bbox）
        uextent, vextent = self.BitmapExtent(eps, bbox, params_uv)
        uextent = max(1, int(uextent))
        vextent = max(1, int(vextent))
        total = uextent * vextent

        # 3) 建 bitmap + cell_points + 每个点的 bmpIdx（对齐 C++ bitmapInfo.bmpIdx）
        bmp = [0] * total
        cell_points: List[List[int]] = [[] for _ in range(total)]
        bmpIdx_of_point = [0] * len(indices)

        for k, (u, v) in enumerate(params_uv):
            ui = int(math.floor((u - float(bbox.Min()[0])) / eps))
            vi = int(math.floor((v - float(bbox.Min()[1])) / eps))
            ui = _clamp(ui, 0, uextent - 1)
            vi = _clamp(vi, 0, vextent - 1)
            pid = vi * uextent + ui
            bmp[pid] = 1
            cell_points[pid].append(indices[k])
            bmpIdx_of_point[k] = pid

        # 4) vwrap（圆柱只在 v 方向 wrap，uwrap 固定 False）
        vwrap = self._vwrap(bbox, eps)
        uwrap = False

        # ✅ 5) C++ 对齐：doFiltering=True 时做形态学 closing（DilateCross → ErodeCross）
        if doFiltering:
            dil = [0] * total
            ero = [0] * total
            DilateCross(bmp, uextent, vextent, uwrap, vwrap, dil)
            ErodeCross(dil, uextent, vextent, uwrap, vwrap, ero)
            bmp = ero  # 使用 closing 后的 bitmap

        # 6) 8 邻域 BFS 求连通域（与 C++ Components: eight neighborhood 保持一致）
        labels = [-1] * total
        comp_cells: List[List[int]] = []
        comp_sizes: List[int] = []

        def neigh8(u: int, v: int):
            for dv in (-1, 0, 1):
                for du in (-1, 0, 1):
                    if du == 0 and dv == 0:
                        continue
                    uu = u + du
                    vv = v + dv
                    if vwrap:
                        vv %= vextent
                    if 0 <= uu < uextent and 0 <= vv < vextent:
                        yield uu, vv

        cur = 0
        for vv in range(vextent):
            base = vv * uextent
            for uu in range(uextent):
                pid = base + uu
                if bmp[pid] == 0 or labels[pid] != -1:
                    continue
                q = [(uu, vv)]
                labels[pid] = cur
                cells = [pid]
                size_pts = len(cell_points[pid])

                while q:
                    x, y = q.pop()
                    for nx, ny in neigh8(x, y):
                        nid = ny * uextent + nx
                        if bmp[nid] != 0 and labels[nid] == -1:
                            labels[nid] = cur
                            q.append((nx, ny))
                            cells.append(nid)
                            size_pts += len(cell_points[nid])

                comp_cells.append(cells)
                comp_sizes.append(size_pts)
                cur += 1

        if not comp_sizes:
            if borderRatio is not None and isinstance(borderRatio, list):
                borderRatio[:] = [1.0]
            return 0

        best = int(np.argmax(np.array(comp_sizes, dtype=np.int64)))
        best_cells = comp_cells[best]
        best_label = best
        best_size = int(comp_sizes[best])

        # ✅ 7) C++ 对齐：borderRatio 按 BitmapPrimitiveShape.cpp 的算法算
        if borderRatio is not None and isinstance(borderRatio, list):
            borderPixels = 0
            ccSize = 0

            # interior：仅对属于该组件的像素计数 ccSize，并检查 8 邻域占用是否满 8
            if uextent >= 3 and vextent >= 3:
                row = uextent
                for v in range(1, vextent - 1):
                    for u in range(1, uextent - 1):
                        pos = row + u
                        if labels[pos] == best_label:
                            ccSize += 1
                            numN = (
                                bmp[pos - 1] + bmp[pos + 1] +
                                bmp[pos - uextent - 1] + bmp[pos - uextent + 1] +
                                bmp[pos + uextent - 1] + bmp[pos + uextent + 1] +
                                bmp[pos - uextent] + bmp[pos + uextent]
                            )
                            if numN != 8:
                                borderPixels += 1
                    row += uextent

            # left/right margins：C++ 里 ccSize 是“测试像素数”，这里照抄
            row = uextent
            for _v in range(1, max(1, vextent - 1) - 1):
                ccSize += 1
                if labels[row] == best_label:
                    borderPixels += 1
                ccSize += 1
                if labels[row + uextent - 1] == best_label:
                    borderPixels += 1
                row += uextent

            # top/bottom margins
            row = (vextent - 1) * uextent
            for u in range(0, uextent):
                ccSize += 1
                if labels[u] == best_label:
                    borderPixels += 1
                ccSize += 1
                if labels[row + u] == best_label:
                    borderPixels += 1

            borderRatio[:] = [float(borderPixels) / float(max(1, ccSize))]

        # ✅ 8) indices 只保留最大连通分量（与 C++ ConnectedComponent 的效果一致）
        kept: List[int] = []
        kept_uv: List[Tuple[float, float]] = []
        # 通过每个点对应的 bmpIdx 判断其像素 label 是否属于 best
        for k, idx in enumerate(indices):
            pid = bmpIdx_of_point[k]
            if 0 <= pid < total and labels[pid] == best_label:
                kept.append(idx)
                kept_uv.append(params_uv[k])

        indices[:] = kept

        # ✅ 9) m_ext_bbox 用“真实参数”更新（对齐 C++ 用 bitmapInfo.params 更新 bbox）
        if kept_uv:
            umin = min(u for (u, _) in kept_uv)
            umax = max(u for (u, _) in kept_uv)
            vmin = min(v for (_, v) in kept_uv)
            vmax = max(v for (_, v) in kept_uv)
            self.m_ext_bbox.Min()[0] = np.float32(umin)
            self.m_ext_bbox.Max()[0] = np.float32(umax)
            self.m_ext_bbox.Min()[1] = np.float32(vmin)
            self.m_ext_bbox.Max()[1] = np.float32(vmax)
        else:
            # 兜底
            self.m_ext_bbox = bbox

        return best_size
