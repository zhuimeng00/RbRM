from __future__ import annotations
import math
import numpy as np
from dataclasses import dataclass
from typing import Iterable, List, Tuple, Sequence, Optional, Union
from cone_extraction.qRANSAC_cone.base_primitive_shape import BasePrimitiveShape


class AABox2Df:
    """
    替代 GfxTL::AABox< GfxTL::Vector2Df >
    - Min()/Max() 返回**可修改**的 numpy 向量（2,）
    """

    def __init__(self, minv: Optional[Sequence[float]] = None, maxv: Optional[Sequence[float]] = None):
        if minv is None:
            self._min = np.array([np.inf, np.inf], dtype=np.float32)
        else:
            self._min = np.array(minv, dtype=np.float32).reshape(2)
        if maxv is None:
            self._max = -self._min.copy()
        else:
            self._max = np.array(maxv, dtype=np.float32).reshape(2)

    def Min(self) -> np.ndarray:
        return self._min

    def Max(self) -> np.ndarray:
        return self._max


def _clamp(x: int, lo: int, hi: int) -> int:
    return lo if x < lo else hi if x > hi else x


@dataclass
class BitmapInfo:
    params: List[Tuple[float, float]]
    bitmap: List[bool]
    bbox: AABox2Df
    bmpIdx: List[int]
    uextent: int
    vextent: int


# ---- 核心抽象：BitmapPrimitiveShape ----------------------------------------

class BitmapPrimitiveShape(BasePrimitiveShape):
    """
    Python 版抽象接口，供 ConePrimitiveShape 等形状继承。
    关键点：
    - 单点参数化：Parameters(p) -> (u,v)   （**必须**由子类实现）
    - 位图坐标换算：InBitmap(param, epsilon, bbox, uextent, vextent) -> (ui,vi)  （**必须**）
    - 位图范围/步长：BitmapExtent(epsilon, bbox, params) -> (uextent, vextent)   （**必须**）
    其余复杂接口（多种 Parameters 重载、WrapXXX 等）后续需要时再补。
    """

    # ---------------- 子类必须实现的接口 ----------------
    def Parameters(self, p) -> Tuple[float, float]:
        """单点参数化：输入 3D 点 p（Vec3f 或 (3,) ndarray），返回 (u,v)。"""
        raise NotImplementedError

    def InSpace(self, u: float, v: float) -> Tuple[bool, np.ndarray, np.ndarray]:
        """给定 (u,v) 反算 3D 点和法向：返回 (ok, p(3,), n(3,))。"""
        raise NotImplementedError

    def BitmapExtent(self, epsilon: float, bbox: AABox2Df,
                     params: List[Tuple[float, float]]) -> Tuple[int, int]:
        """
        决定位图分辨率：返回 (uextent, vextent)。
        注意：C++ 版本用指针输出；Python 直接 return。
        """
        raise NotImplementedError

    def InBitmap(self, param_uv: Tuple[float, float], epsilon: float,
                 bbox: AABox2Df, uextent: int, vextent: int) -> Tuple[int, int]:
        """把 (u,v) 映射为位图整数坐标 (ui,vi)。"""
        raise NotImplementedError

    # ---------------- 可选：按需覆盖的接口 ----------------
    def PreWrapBitmap(self, bbox: AABox2Df, epsilon: float, uextent: int, vextent: int,
                      bmp: List[bool]) -> None:
        """C++ 缺省实现：不做处理。"""
        return

    def WrapBitmap(self, bbox: AABox2Df, epsilon: float) -> Tuple[bool, bool]:
        """是否在 u/v 方向需要环绕（子类按需实现）。"""
        return (False, False)

    def WrapComponents(self, bbox: AABox2Df, epsilon: float, uextent: int, vextent: int,
                       componentImg, labels) -> None:
        """连通域环绕处理（按需实现）。"""
        return

    # ---------------- BuildBitmap：等名实现两套重载 ----------------
    def BuildBitmap(self, pc,
                    epsilon: float,
                    begin: Union[Iterable[int], Sequence[int]],
                    end: Optional[Iterable[int]],
                    params: List[Tuple[float, float]],
                    bbox: AABox2Df,
                    bitmap: List[bool],
                    uextent_out: List[int],
                    vextent_out: List[int],
                    bmpIdx: List[int]) -> None:
        """
        C++ 模板重载 1 的 Python 版：
        - 输入：pc（PointCloud 或等价结构），indices（用 begin 传入，end 可忽略或 None）
        - 输出：params/bbox/bitmap/uextent/vextent/bmpIdx
        注：这里不依赖“批量 Parameters”，直接逐点调用 self.Parameters(p) 保证功能可用。
        """
        # 1) 收集索引 & 计算参数
        indices = list(begin) if end is None else list(begin)  # end 仅为占位，与 C++ 接口对齐
        params.clear()
        params.extend(self._parameters_from_pc(pc, indices))

        # 2) bbox in parameter space
        if not params:
            raise ValueError("BuildBitmap: 空参数集")
        bbox.Min()[:] = [np.inf, np.inf]
        bbox.Max()[:] = [-np.inf, -np.inf]
        for (u, v) in params:
            if u < bbox.Min()[0]: bbox.Min()[0] = u
            if u > bbox.Max()[0]: bbox.Max()[0] = u
            if v < bbox.Min()[1]: bbox.Min()[1] = v
            if v > bbox.Max()[1]: bbox.Max()[1] = v

        # 3) 决定位图分辨率
        uext, vext = self.BitmapExtent(epsilon, bbox, params)
        if uext < 2: uext = 2
        if vext < 2: vext = 2
        uextent_out[:] = [int(uext)]
        vextent_out[:] = [int(vext)]

        # 4) 填充位图
        bitmap.clear()
        bitmap.extend([False] * (uext * vext))
        bmpIdx.clear()
        bmpIdx.extend([0] * len(params))
        for i, (u, v) in enumerate(params):
            ui, vi = self.InBitmap((u, v), epsilon, bbox, uext, vext)
            ui = _clamp(int(ui), 0, uext - 1)
            vi = _clamp(int(vi), 0, vext - 1)
            idx = ui + vi * uext
            bmpIdx[i] = idx
            bitmap[idx] = True

    def BuildBitmap_with_border(self, pc,
                                epsilon: float,
                                begin: Union[Iterable[int], Sequence[int]],
                                end: Optional[Iterable[int]],
                                params: List[Tuple[float, float]],
                                bbox: AABox2Df,
                                bitmap: List[bool],
                                uextent_out: List[int],
                                vextent_out: List[int],
                                bmpIdx: List[int],
                                border: int) -> None:
        """
        C++ 模板重载 2 的 Python 版（带 border）：
        行宽 = uextent + 2*border；位图尺寸 = (uextent+2b)×(vextent+2b)
        """
        # 1) 收集索引 & 计算参数
        indices = list(begin) if end is None else list(begin)
        params.clear()
        params.extend(self._parameters_from_pc(pc, indices))

        # 2) bbox in parameter space
        if not params:
            raise ValueError("BuildBitmap_with_border: 空参数集")
        bbox.Min()[:] = [params[0][0], params[0][1]]
        bbox.Max()[:] = [params[0][0], params[0][1]]
        for (u, v) in params[1:]:
            if u < bbox.Min()[0]:
                bbox.Min()[0] = u
            elif u > bbox.Max()[0]:
                bbox.Max()[0] = u
            if v < bbox.Min()[1]:
                bbox.Min()[1] = v
            elif v > bbox.Max()[1]:
                bbox.Max()[1] = v

        # 3) 决定位图分辨率
        uext, vext = self.BitmapExtent(epsilon, bbox, params)
        if uext < 2:
            uext = 2
        if vext < 2:
            vext = 2
        uextent_out[:] = [int(uext)]
        vextent_out[:] = [int(vext)]

        # 4) 填充位图（带 border）
        line_width = uext + 2 * border
        height = vext + 2 * border
        bitmap.clear()
        bitmap.extend([False] * (line_width * height))
        bmpIdx.clear()
        bmpIdx.extend([0] * len(params))

        for i, (u, v) in enumerate(params):
            ui, vi = self.InBitmap((u, v), epsilon, bbox, uext, vext)
            ui = _clamp(int(ui), 0, uext - 1)
            vi = _clamp(int(vi), 0, vext - 1)
            idx = (ui + border) + (vi + border) * line_width
            bmpIdx[i] = idx
            bitmap[idx] = True

    # ---- 内部工具：从 PointCloud 提取坐标并做单点参数化 ----------------
    def _parameters_from_pc(self, pc, indices: Sequence[int]) -> List[Tuple[float, float]]:
        out: List[Tuple[float, float]] = []
        # 兼容 PointCloud 两种形态：pc.pos 或 pc[i].pos / pc[i]
        for idx in indices:
            if hasattr(pc, "pos"):
                p = pc.pos[idx]
            else:
                pi = pc[idx]
                p = getattr(pi, "pos", pi)
            u, v = self.Parameters(p)
            out.append((float(u), float(v)))
        return out
