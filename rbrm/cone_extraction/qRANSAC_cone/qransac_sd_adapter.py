# qransac_sd_adapter.py
from __future__ import annotations
import math
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Any

# 依赖：你前面已迁好的模块
from cone_extraction.qRANSAC_cone.ransac_shape_detector import RansacShapeDetector
from cone_extraction.qRANSAC_cone.cone_primitive_shape_constructor import ConePrimitiveShapeConstructor
from cone_extraction.qRANSAC_cone.cone_primitive_shape import ConePrimitiveShape

try:
    from cone_extraction.qRANSAC_cone.pointcloud import PointCloud  # 你的点云类型: pc[i].pos / pc[i].normal / size()
except Exception:
    PointCloud = Any  # 兜底


# ---- 与 C++ 枚举一致 ----
class RANSAC_PRIMITIVE_TYPES:
    RPT_PLANE    = 0
    RPT_SPHERE   = 1
    RPT_CYLINDER = 2
    RPT_CONE     = 3
    RPT_TORUS    = 4


# ---- 与 C++ qRansacSD::RansacParams 字段名/默认值严格对齐 ----
@dataclass
class RansacParams:
    epsilon: float = 0.005
    bitmapEpsilon: float = 0.001
    supportPoints: int = 500
    maxNormalDev_deg: float = 25.0
    probability: float = 0.01
    randomColor: bool = True
    createCloudFromLeftOverPoints: bool = True
    primEnabled: List[bool] = field(default_factory=lambda: [True, True, True, True, False])
    allowSimplification: bool = True
    allowFitting: bool = True
    minSphereRadius: float = float("-inf")
    maxSphereRadius: float = float("inf")
    minCylinderRadius: float = float("-inf")
    maxCylinderRadius: float = float("inf")
    maxCylinderLength: float = float("inf")
    maxConeRadius: float = float("inf")
    maxConeAngle_deg: float = float("inf")
    maxConeLength: float = float("inf")
    minTorusMinorRadius: float = float("inf")
    minTorusMajorRadius: float = float("inf")
    maxTorusMinorRadius: float = float("inf")
    maxTorusMajorRadius: float = float("inf")

    # 纯 Python 版补充：RANSAC 最大迭代（C++ 里由概率等机制间接控制）
    maxIters: int = 2000


def _normal_thresh_from_deg(deg: float) -> float:
    """把 '最大法线偏差角' 转成 C++ Options.m_normalThresh（即 |n·n_model| 阈值）。"""
    return float(math.cos(math.radians(deg)))


def _add_cone_constructor_from_params(det: RansacShapeDetector, p: RansacParams) -> None:
    """仅根据 RansacParams 加载圆锥构造器（其余图元此处不挂载）。"""
    if not p.primEnabled[RANSAC_PRIMITIVE_TYPES.RPT_CONE]:
        return
    maxRadius = p.maxConeRadius if math.isfinite(p.maxConeRadius) else float("inf")
    maxLength = p.maxConeLength if math.isfinite(p.maxConeLength) else float("inf")
    maxAngleR = (math.radians(p.maxConeAngle_deg)
                 if math.isfinite(p.maxConeAngle_deg) else float("inf"))
    ctor = ConePrimitiveShapeConstructor(
        maxConeRadius=maxRadius,
        maxAngleRadians=maxAngleR,
        maxConeLength=maxLength,
    )
    det.Add(ctor)


def executeRANSAC_cone(
    pc: PointCloud,
    params: Optional[RansacParams] = None,
) -> List[Tuple[ConePrimitiveShape, int]]:
    """
    只做圆锥的 RANSAC 检测（与插件“执行一次检测”语义一致）。
    返回: [(ConePrimitiveShape, support_size), ...]
    """
    if params is None:
        params = RansacParams()

    # 配置检测器选项（严格映射 C++ Options）
    det = RansacShapeDetector()
    det.m_options.m_epsilon = float(params.epsilon)
    det.m_options.m_bitmapEpsilon = float(params.bitmapEpsilon)
    det.m_options.m_minSupport = int(params.supportPoints)
    det.m_options.m_normalThresh = _normal_thresh_from_deg(params.maxNormalDev_deg)
    # allowSimplification / allowFitting / probability 在你当前 Python Detect 里不参与
    det._max_iters = int(params.maxIters)

    # 只挂载圆锥构造器（其余图元先忽略）
    _add_cone_constructor_from_params(det, params)

    out: List[Tuple[ConePrimitiveShape, int]] = []
    _ = det.Detect(pc, 0, pc.size(), out)
    # 保险过滤：只留圆锥
    return [(s, sup) for (s, sup) in out if isinstance(s, ConePrimitiveShape)]
