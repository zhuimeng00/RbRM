# cylinder_extraction/qRANSAC_cylinder/qransac_sd_adapter_cylinder.py
from __future__ import annotations

import math
from typing import List, Tuple, Optional, Any

from cone_extraction.qRANSAC_cone.qransac_sd_adapter import (
    RansacParams,
    RANSAC_PRIMITIVE_TYPES,
    _normal_thresh_from_deg,
)
from cone_extraction.qRANSAC_cone.ransac_shape_detector import RansacShapeDetector

from cylinder_extraction.qRANSAC_cylinder.cylinder_primitive_shape_constructor import (
    CylinderPrimitiveShapeConstructor,
)
from cylinder_extraction.qRANSAC_cylinder.cylinder_primitive_shape import (
    CylinderPrimitiveShape,
)

try:
    from cone_extraction.qRANSAC_cone.pointcloud import PointCloud
except Exception:
    PointCloud = Any


def _add_cylinder_constructor_from_params(det: RansacShapeDetector, p: RansacParams) -> None:
    """严格对齐 C++ CylinderPrimitiveShapeConstructor(minR,maxR,maxLen)"""
    if not p.primEnabled[RANSAC_PRIMITIVE_TYPES.RPT_CYLINDER]:
        return

    minR = float(p.minCylinderRadius) if math.isfinite(p.minCylinderRadius) else float("-inf")
    maxR = float(p.maxCylinderRadius) if math.isfinite(p.maxCylinderRadius) else float("inf")
    maxL = float(p.maxCylinderLength) if math.isfinite(p.maxCylinderLength) else float("inf")

    # 兼容你当前 python ctor 的 __init__ 签名
    try:
        ctor = CylinderPrimitiveShapeConstructor(minR, maxR, maxL)
    except TypeError:
        # 若你 ctor 还没加参数，就先用无参，后面我们再补齐 ctor 的 __init__
        ctor = CylinderPrimitiveShapeConstructor()

    det.Add(ctor)

def compute_cylinder_inliers_and_height(
    pc: PointCloud,
    shape: CylinderPrimitiveShape,
    epsilon: float,
    normalThresh: float,
    candidate_indices: Optional[List[int]] = None,   # ✅ 新增
) -> Tuple[List[int], int, float, float, float]:
    """
    给定点云 + 圆柱形状，重新回扫 inlier，并估计圆柱高度范围。

    返回：
        inlier_indices : 支持点索引列表
        support        : 支持点数量
        h_min          : 沿轴方向的最小高度
        h_max          : 沿轴方向的最大高度
        height         : h_max - h_min
    """
    cyl = shape.Internal()
    axis_dir = cyl.AxisDirection()   # Vec3f
    axis_pos = cyl.AxisPosition()    # Vec3f

    inlier_indices: List[int] = []
    heights: List[float] = []

    idxs = candidate_indices if candidate_indices is not None else range(pc.size())
    eps = float(epsilon)
    nt = float(normalThresh)

    for i in idxs:
        p = pc[i].pos
        n = pc[i].normal
        d, ndot = shape.DistanceAndNormalDeviation(p, n)
        if d < eps and abs(ndot) > nt:
            inlier_indices.append(i)
            # 高度 = 轴向投影
            dh = p - axis_pos
            h = axis_dir.dot(dh)
            heights.append(float(h))

    support = len(inlier_indices)

    if heights:
        h_min = min(heights)
        h_max = max(heights)
        height = h_max - h_min
    else:
        h_min = h_max = height = 0.0

    return inlier_indices, support, h_min, h_max, height

def executeRANSAC_cylinder(
    pc: PointCloud,
    params: Optional[RansacParams] = None,
) -> List[Tuple[CylinderPrimitiveShape, int]]:
    """
    只做圆柱检测，复用 cone 的 RansacShapeDetector。
    返回: [(CylinderPrimitiveShape, support_size), ...]
    """
    if params is None:
        params = RansacParams()

    if not params.primEnabled[RANSAC_PRIMITIVE_TYPES.RPT_CYLINDER]:
        return []

    det = RansacShapeDetector()
    det.m_options.m_epsilon = float(params.epsilon)
    det.m_options.m_bitmapEpsilon = float(params.bitmapEpsilon)
    det.m_options.m_minSupport = int(params.supportPoints)
    det.m_options.m_normalThresh = _normal_thresh_from_deg(params.maxNormalDev_deg)
    det.m_options.m_probability = float(params.probability)
    det.m_options.m_allowSimplification = bool(params.allowSimplification)
    det._max_iters = int(params.maxIters)

    _add_cylinder_constructor_from_params(det, params)

    out: List[Tuple[Any, int]] = []
    _ = det.Detect(pc, 0, pc.size(), out)

    results: List[Tuple[CylinderPrimitiveShape, int]] = []
    for shp, sup in out:
        if isinstance(shp, CylinderPrimitiveShape):
            results.append((shp, sup))
    return results
