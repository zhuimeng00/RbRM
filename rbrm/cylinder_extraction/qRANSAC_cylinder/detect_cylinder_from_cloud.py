from __future__ import annotations
import numpy as np
import open3d as o3d
import math
import time
from typing import Optional, List, Tuple

from cone_extraction.qRANSAC_cone.pointcloud import PointCloud
from cone_extraction.qRANSAC_cone.qransac_sd_adapter import RansacParams
from cylinder_extraction.qRANSAC_cylinder.qransac_sd_adapter_cylinder import (
    executeRANSAC_cylinder,
    compute_cylinder_inliers_and_height,
)


def _bbox_scale(pts: np.ndarray) -> float:
    """计算点云的边界框尺度（最大边长）。"""
    mn = pts.min(axis=0)
    mx = pts.max(axis=0)
    return float(np.max(np.abs(mx - mn)))


def load_pointcloud_with_normals(pcd) -> PointCloud:
    """加载点云并计算法线，模拟 C++ 插件中的行为。"""
    pts = np.asarray(pcd.points, dtype=np.float32)
    print(f"[INFO] Loaded points: {pts.shape[0]}")

    pc = PointCloud(points=pts, normals=None)

    # C++: cloud.calcNormals(.01f * scale)
    scale = _bbox_scale(pts.astype(np.float64))
    if getattr(pcd, "has_normals", lambda: False)() and len(pcd.normals) == len(pcd.points):
        pc.normal[:] = np.asarray(pcd.normals, dtype=np.float32)
    else:
        pc.calcNormals(0.01 * float(scale))

    return pc


def detect_cylinder(
    pc,
    epsilon: float = 0.005,  # 0.005 * scale
    bitmap_eps: float = 0.01,  # 0.01 * scale
    support_points: int = 300,
    max_normal_dev_deg: float = 25.0,
    max_iters: int = 2000,
    min_radius: float = 0.0,  # 0.01 * scale
    max_radius: float = 2.00,  # 2.00 * scale
    max_length: float = float("inf"),
) -> List[Tuple[float, float, float, float, float, Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]]:
    """
    检测点云中的圆柱体，返回圆柱特征参数（半径，轴线，支持点数量，高度等）。
    包括底面圆心、顶面圆心和轴上一点坐标。

    :param ply_path: 输入点云文件路径
    :param epsilon: 点云距离阈值尺度
    :param bitmap_eps: 位图精度尺度
    :param support_points: 最小支持点数
    :param max_normal_dev_deg: 最大法向偏差角度
    :param max_iters: 最大迭代次数
    :param min_radius: 圆柱最小半径尺度
    :param max_radius: 圆柱最大半径尺度
    :param max_length: 圆柱最大长度
    :return: 包含圆柱特征的元组列表
    """

    # 计算比例和参数
    pts = np.asarray([pc[i].pos.to_array() if hasattr(pc[i].pos, "to_array") else np.array(pc[i].pos)
                      for i in range(pc.size())], dtype=np.float64)
    scale = _bbox_scale(pts)
    epsilon = epsilon * scale
    bitmap_eps = bitmap_eps * scale

    params = RansacParams()
    params.primEnabled = [False, False, True, False, False]  # 只启用 Cylinder
    params.supportPoints = support_points
    params.maxNormalDev_deg = max_normal_dev_deg
    params.maxIters = max_iters

    params.epsilon = epsilon
    params.bitmapEpsilon = bitmap_eps
    params.minCylinderRadius = min_radius * scale
    params.maxCylinderRadius = max_radius * scale
    params.maxCylinderLength = max_length

    print(f"[INFO] scale={scale:.6g}, epsilon={params.epsilon:.6g}, bitmap_eps={params.bitmapEpsilon:.6g}")
    print(f"[INFO] cyl radius range = [{params.minCylinderRadius}, {params.maxCylinderRadius}]")

    shapes = executeRANSAC_cylinder(pc, params)

    # 与 C++ 一致：normalThresh = cos(maxNormalDev_deg)
    normalThresh = math.cos(math.radians(float(params.maxNormalDev_deg)))

    results = []
    for i, (shp, sup) in enumerate(shapes):
        support_pool = getattr(shp, "_support_idx", None)
        print("support_pool size:", None if support_pool is None else len(support_pool))

        # 1) 先回扫一次 inliers，并用最大连通域更新 extent（对齐 C++ 的 bitmap 思路）
        inliers, support, _, _, _ = compute_cylinder_inliers_and_height(
            pc, shp, params.epsilon, normalThresh, candidate_indices=support_pool
        )
        br = [1.0]
        shp.ConnectedComponent(pc, params.bitmapEpsilon, inliers, doFiltering=True, borderRatio=br)

        h_min = shp.MinHeight()
        h_max = shp.MaxHeight()
        height = shp.Height()

        # 获取圆柱的相关特征
        c = shp.Internal()
        axis_pos = c.AxisPosition()
        axis_dir = c.AxisDirection()

        results.append((
            c.Radius(), tuple(axis_dir), support, h_min, h_max, height,
            tuple(axis_pos), br[0]
        ))

    return results
