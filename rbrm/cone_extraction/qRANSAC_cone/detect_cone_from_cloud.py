# detect_cone_from_cloud.py
import math
import numpy as np
import open3d as o3d
from cone_extraction.qRANSAC_cone.basic_py import Vec3f
from cone_extraction.qRANSAC_cone.cone import Cone


def _estimate_normals_bruteforce(P: np.ndarray, k: int = 20) -> np.ndarray:
    """简易版法线估计（PCA），无第三方库；点数大时会慢，但不依赖额外包。"""
    N = np.zeros_like(P, dtype=np.float32)
    centroid = P.mean(axis=0)
    for i in range(P.shape[0]):
        d2 = np.sum((P - P[i])**2, axis=1)
        nn = np.argpartition(d2, k+1)[:k+1]  # 自身+近邻
        Q = P[nn]
        Q = Q - Q.mean(axis=0)
        C = (Q.T @ Q) / max(1, Q.shape[0]-1)  # 3x3 协方差
        w, V = np.linalg.eigh(C)              # 最小特征向量对应法线
        n = V[:, 0]
        # 粗略定向：朝向点云外部（相对整体质心）
        if np.dot(n, P[i] - centroid) < 0: n = -n
        N[i] = n
    return N


def vectorized_cone_inliers(cone,  # Cone 实例
                            P: np.ndarray,  # Nx3 points
                            N: np.ndarray,  # Nx3 normals (建议单位向量；若不确定会自动单位化)
                            epsilon: float,
                            cos_thresh: float):
    """
    返回: inlier 索引（np.ndarray[int]），以及调试用的距离 dist 与法线一致性 ndot（可按需返回/注释）
    逻辑与逐点版本保持一致：
      - 距离: 与 C++ Cone::Distance 同公式（one-sided 规则）
      - 法线一致性: 与 Normal(p) 的点法线夹角余弦阈值比较
    """
    # 取圆锥参数（用 angle 直接算，避免依赖 m_n2d/m_normalY 的实现细节）
    C = np.array([cone.m_center[0], cone.m_center[1], cone.m_center[2]], dtype=np.float64)   # 顶点
    A = np.array([cone.m_axisDir[0], cone.m_axisDir[1], cone.m_axisDir[2]], dtype=np.float64)  # 轴向
    An = np.linalg.norm(A);  A = A / (An if An > 0 else 1.0)  # 保险单位化
    ang = float(cone.m_angle)
    cosA, sinA = math.cos(ang), math.sin(ang)

    P = np.asarray(P, dtype=np.float64).reshape(-1, 3)
    N = np.asarray(N, dtype=np.float64).reshape(-1, 3)
    # 法线单位化（避免上游法线非单位导致余弦阈值偏差）
    N_norm = np.linalg.norm(N, axis=1, keepdims=True)
    N = N / np.clip(N_norm, 1e-12, None)

    # s = p - center
    S = P - C[None, :]
    # g = <s, axis>
    g = S @ A
    # ||s||^2
    sqrS = np.einsum('ij,ij->i', S, S)
    # f = sqrt(max(||s||^2 - g^2, 0))
    f = np.sqrt(np.clip(sqrS - g * g, 0.0, None))

    # 与 C++ 完全一致的距离公式（one-sided 分支）
    # da = cos(angle) * f
    # db = -sin(angle) * g   （注意 C++: m_n2d[1] = -sin(angle)）
    da = cosA * f
    db = -sinA * g
    # 另一侧且“内侧” -> 距离 = 到顶点距离
    cond_other_side = (g < 0.0) & ((da - db) < 0.0)
    dist = np.where(cond_other_side, np.sqrt(sqrS), np.abs(da + db))

    # 法线：plx = s - g * axis；unit(plx)
    plx = S - g[:, None] * A[None, :]
    plx_len = np.linalg.norm(plx, axis=1, keepdims=True)
    plx_unit = plx / np.clip(plx_len, 1e-12, None)
    # n = cos(angle) * plx_unit + (-sin(angle)) * axis
    nvec = cosA * plx_unit + (-sinA) * A[None, :]
    # 与观测法线的一致性
    ndot = np.abs(np.einsum('ij,ij->i', nvec, N))

    # inlier 条件
    mask = (dist <= float(epsilon)) & (ndot >= float(cos_thresh))
    inlier_idx = np.flatnonzero(mask)

    return inlier_idx, dist, ndot


def detect_cone(points: np.ndarray,
                normals: np.ndarray | None = None,
                trials: int = 2000,
                epsilon_scale: float = 0.005,
                max_normal_dev_deg: float = 25.0,
                min_support: int = 300,
                min_radius_delta: float = 0.1,      # <--- 新增：最小半径限制
                max_radius_delta: float = 1.5, # <--- 新增：最大半径限制
                rng_seed: int = 0):
    """
    points:  Nx3 numpy 数组
    normals: Nx3 numpy 数组（可选）。若不给会用简易 PCA 估计
    min_radius: 圆锥截面允许的最小半径 (mm)
    max_radius: 圆锥截面允许的最大半径 (mm)
    返回:    dict，包含圆锥几何参数与一些评估指标
    """
    P = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    N = None if normals is None else np.asarray(normals, dtype=np.float32).reshape(-1, 3)
    if N is None:
        N = _estimate_normals_bruteforce(P, k=20)

    # 距离阈值用点云包围盒尺度
    bb_min = P.min(axis=0); bb_max = P.max(axis=0)
    scale = float(np.max(bb_max - bb_min))
    min_radius = min_radius_delta * scale
    max_radius = max_radius_delta * scale
    epsilon = epsilon_scale * scale
    cos_thresh = math.cos(math.radians(max_normal_dev_deg))

    print(f"[INFO] scale={scale:.6g}, cone radius range = [{min_radius}, {max_radius}]")

    best = dict(support=0, cone=None, inlier_idx=None)
    rng = np.random.default_rng(rng_seed)

    # —— RANSAC：三点+法线初始化 ——
    n = P.shape[0]
    if n < 3:
        raise ValueError("点数不足 3")

    for _ in range(trials):
        i1, i2, i3 = rng.choice(n, size=3, replace=False)
        p1, p2, p3 = (Vec3f.from_array(P[i1]),
                      Vec3f.from_array(P[i2]),
                      Vec3f.from_array(P[i3]))
        n1, n2, n3 = (Vec3f.from_array(N[i1]),
                      Vec3f.from_array(N[i2]),
                      Vec3f.from_array(N[i3]))
        c = Cone()
        # 初始化圆锥模型，若三点共线或法线异常会导致初始化失败
        if not c.Init_pn(p1, p2, p3, n1, n2, n3):
            continue

        # 计算内点 (向量化加速)
        inliers, _, _ = vectorized_cone_inliers(c, P, N, epsilon, cos_thresh)

        # --- [新增逻辑] 自适应半径筛选 ---
        # 只有当当前内点数比已有的最好结果多，或者是一个潜在的有效模型时，才进行半径检查
        # 这样避免对每个失败的 trial 都做耗时的 GetInfo
        if len(inliers) > best["support"] and len(inliers) > min_support:

            # 为了检查半径，我们需要获取当前模型的几何信息
            # 注意：GetInfo 可能会比较耗时，所以我们只在有希望成为 Best 时调用
            # 也可以只用随机采样的3个点做快速检查，但用内点检查更鲁棒
            temp_inlier_pts = P[inliers]

            # 这里的 GetInfo 会计算内点在圆锥轴上的分布范围，从而得到 minRadius 和 maxRadius
            temp_info = c.GetInfo(temp_inlier_pts)

            # 获取当前拟合片段的半径范围
            current_min_r = float(temp_info.minRadius)
            current_max_r = float(temp_info.maxRadius)

            # 检查：拟合出的圆锥片段，其半径必须在用户设定的范围内
            # 逻辑：只要圆锥片段的“主体”超出了范围就算失败
            # 这里采用较为严格的逻辑：片段的最大半径不能超过 max_radius，最小半径不能小于 min_radius
            # (允许 10% 的容差以应对噪声)
            radius_tolerance = 0.1

            if current_max_r > max_radius * (1.0 + radius_tolerance) and current_max_r < min_radius * (1.0 - radius_tolerance):
                continue
            if current_min_r > max_radius * (1.0 - radius_tolerance):
                continue

            # 如果通过半径检查，且内点更多，则更新最佳模型
            best.update(support=len(inliers), cone=c, inlier_idx=inliers)

            # 小加速：如果已经很大一批内点，减少后续试验
            if best["support"] > max(min_support*2, n*0.6):
                break

    if best["cone"] is None or best["support"] < min_support:
        return dict(ok=False,
                    reason=f"未找到足够支持且满足半径约束的圆锥 (best_support={best['support']}, min_support={min_support})")

    # —— 用内点做一次最小二乘精修（LevMar）——
    inlier_pts = P[best["inlier_idx"]]
    c = best["cone"]
    ok_refine = c.LeastSquaresFit(inlier_pts)
    if not ok_refine:
        ok_refine = False

    # —— 组装几何特征 ——
    info = c.GetInfo(inlier_pts)

    # 归一化轴，取 apex、半角
    apex = np.asarray(info.center, dtype=float)
    axis = np.asarray(info.axisDirection, dtype=float)
    axis /= (np.linalg.norm(axis) + 1e-12)
    phi = float(info.angle)

    # 沿轴的高度
    h_min = float(info.minHeight)
    h_max = float(info.maxHeight)

    # 两个截面圆心
    center_min = apex + axis * h_min
    center_max = apex + axis * h_max

    # 半径
    r_min = float(info.minRadius)
    r_max = float(info.maxRadius)
    if r_min < 0: r_min = 1e-6
    if r_max < 0: r_max = 1e-6

    # 再次检查精修后的半径（防止优化跑偏）
    if r_max > max_radius * 1.1 or r_min < min_radius * 0.9:
        print(f"[Warning] 精修后的圆锥半径 ({r_min:.2f}, {r_max:.2f}) 超出限制 [{min_radius}, {max_radius}]")
        # 根据需求，这里可以选择返回失败，或者仅仅是警告。目前保留结果但打印警告。

    # 约定：半径较小者为“顶面”，较大者为“底面”
    if r_max >= r_min:
        top_center = center_min
        top_radius = r_min
        base_center = center_max
        base_radius = r_max
    else:
        top_center = center_max
        top_radius = r_max
        base_center = center_min
        base_radius = r_min

    out = dict(
        ok=True,
        refined=bool(ok_refine),
        support=int(best["support"]),
        epsilon=epsilon,
        max_normal_dev_deg=max_normal_dev_deg,
        min_radius_setting=min_radius,
        max_radius_setting=max_radius,

        # 基本参数
        center=(float(info.center[0]), float(info.center[1]), float(info.center[2])),
        axis=(float(axis[0]), float(axis[1]), float(axis[2])),
        angle_deg=float(math.degrees(phi)),
        height=float(info.height),
        min_height=h_min,
        max_height=h_max,
        min_radius=r_min,
        max_radius=r_max,

        # 特征坐标
        apex=(float(apex[0]), float(apex[1]), float(apex[2])),
        top_center=(float(top_center[0]), float(top_center[1]), float(top_center[2])),
        base_center=(float(base_center[0]), float(base_center[1]), float(base_center[2])),
        top_radius=float(top_radius),
        base_radius=float(base_radius),

        inliers=best["inlier_idx"],
    )
    print(f"圆锥拟合完成: 内点数={len(best['inlier_idx'])}")
    return out
