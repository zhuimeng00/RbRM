# 环境
import faulthandler
# 开启故障处理，当发生 C++ 崩溃时强制打印堆栈
faulthandler.enable()

# 强制 Python 的 print 立即输出，不要缓存
import functools
print = functools.partial(print, flush=True)

import time
import numpy as np
import open3d as o3d
import os
# cadquery removed; native pythonocc-core is used
import gc # 在文件头部导入
import pyransac3d as pyrsc
import math
from openpyxl import Workbook
# 代码
import cylinder_extraction.ransac_fit_cylinder as Cf
import prism_extraction.prsim_extraction as Pf_full
import prism_extraction.prism_extraction_without_bottom as Pf_lack
import cone_extraction.ransac_fit_cone as Cof
import torus_extraction.plane_fit_torus as Tf
import sphere_extraction.ransac_ls_fit_sphere as Sf
import reverse_modeling.reverse_modeling_opt as Nx
import cone_extraction.qRANSAC_cone.detect_cone_from_cloud as dCofc
import cylinder_extraction.qRANSAC_cylinder.detect_cylinder_from_cloud as dCyfc
import utils.global_optimization as GO

class PartFeatureModel:
    def __init__(self):
        self.type = None  # cylinder、prism、cone、torus、sphere
        self.name = None  # dtype=str，零部件编号（0001，第一位数字代表类型，0：cylinder，1：prism；后三位数字代表提取的第几个该类型的零部件）
        self.topology = None  # cylinder、棱柱之间的拓扑关系：用于交、并、差集运算 0：new 1：交 2：并 3：差 4：圆角 5：倒角
        self.data = None  # 点云数据(数组类型)
        self.side_n = None  # 侧面数量
        self.point_on_axis = None  # 轴线上的一点
        self.side_plane_length = None  # 底面长度的方向向量
        self.side_plane_width = None  # 底面宽度的方向向量
        self.axis_vector = None  # 轴线方向向量
        self.radius = None  # 半径、圆环大圆半径
        self.length = None  # 棱柱底面长
        self.width = None  # 棱柱底面宽
        self.height = None  # 高度
        self.bottom_center = None  # 圆柱、棱柱底面中心，球心、圆环中心
        self.top_center = None  # 顶面中心
        self.prism_type = None  # 棱柱是否缺底面标志，默认不缺底面：0；缺底面：1
        self.cone_vertex = None  # 圆台顶点
        self.cone_angle = None  # 圆台开口角度
        self.cone_r_top = None  # 圆台顶面半径
        self.radius = None  # 圆环大圆半径
        self.torus_minor_r = None  # 圆环小圆半径
        # === 新增：可见性标志 ===
        # True: 该面由RANSAC直接拟合得到（存在真实点云），禁止膨胀
        # False: 该面由几何推断得到（可能是空气/盲区），允许膨胀
        self.bottom_visible = False
        self.top_visible = False

def detect_single_face(
    points, normals, axis,
    expected_dist, max_radius, margin_dist,
    half_cone_angle_sin=0.0,  # 侧壁倾斜度 sin(alpha)
    end_sign=0,
    min_points_absolute=15    # 绝对最小点数限制
):
    """
    通用型端面检测算法 (自适应处理残缺、遮挡、空洞)
    核心思想：
    1. 动态法向阈值：物理上区分侧壁和端面。
    2. 径向离散度分析：统计上区分“线/环”(侧壁误判) 和 “面”(真实端面)。
    """
    # --- 1. 空间切片筛选 ---
    proj_dists = np.dot(points, axis)
    # 使用较宽的 margin 先把点圈进来，后续靠法向精滤
    pos_mask = np.abs(proj_dists - expected_dist) < margin_dist

    # 极少点直接退出
    if np.sum(pos_mask) < min_points_absolute:
        return False, None

    subset_pts = points[pos_mask]
    subset_nrm = normals[pos_mask]
    subset_proj = proj_dists[pos_mask]

    # --- 2. 几何预处理 ---
    # 计算所有点到轴线的垂直距离 (Radius)
    vecs = subset_pts - np.outer(subset_proj, axis)
    rs = np.linalg.norm(vecs, axis=1)

    # 粗略半径过滤：允许一定的噪声外溢 (1.1倍或 +1mm)
    r_limit = max_radius * 1.05 + 0.5
    r_mask = rs < r_limit

    cand_pts = subset_pts[r_mask]
    cand_nrm = subset_nrm[r_mask]
    cand_rs  = rs[r_mask]

    if len(cand_pts) < min_points_absolute:
        return False, None

    # --- 3. 核心机制 A: 动态法向阈值 (根本上的物理区分) ---
    # 侧壁法向投影理论值 = half_cone_angle_sin
    # 端面法向投影理论值 = 1.0
    # 我们取二者的分位点。为了鲁棒，偏向 1.0 一侧。
    # 例：扁圆锥 sin=0.8, 阈值设为 0.92; 圆柱 sin=0, 阈值设为 0.85
    base_threshold = 0.85
    if half_cone_angle_sin > 0.5: # 针对扁圆锥/圆台
        # 阈值 = 侧壁投影 + (1 - 侧壁投影) * 0.6
        # 意味着法向必须比侧壁“更直”60%
        dynamic_threshold = half_cone_angle_sin + (1.0 - half_cone_angle_sin) * 0.6
    else:
        dynamic_threshold = base_threshold

    dots = np.dot(cand_nrm, axis)
    if end_sign != 0:
        n_mask = (dots * end_sign) > dynamic_threshold
    else:
        n_mask = np.abs(dots) > dynamic_threshold

    final_pts = cand_pts[n_mask]
    final_rs  = cand_rs[n_mask]

    if len(final_pts) < min_points_absolute:
        return False, None

    # --- 4. 核心机制 B: 径向离散度分析 (区分“环”与“面”) ---
    # 如果是侧壁误判，剩下的点虽然法向勉强达标，但位置一定都在 max_radius 附近，形成一个圆环。
    # 如果是真实端面（哪怕是残缺的），点在径向上会有分布。

    # 计算半径的标准差 (Standard Deviation)
    r_std = np.std(final_rs)
    r_range = np.max(final_rs) - np.min(final_rs)

    # 判定逻辑：
    # 1. 如果 r_std 极小 (例如 < 0.2mm 或 < 2% 半径)，说明点极度集中在一条线上 -> 侧壁环/噪声。
    # 2. 如果是小半径圆柱(R<2mm)，std本身就很小，需要放宽限制。

    is_solid_face = True

    if max_radius > 3.0: # 仅对大半径特征做此检查
        # 阈值经验值：如果是面，标准差通常 > 0.15 * R (均匀分布时是 ~0.29R)
        # 考虑到残缺，我们设一个较低的下限，比如 0.05 * R
        # 同时设一个绝对下限，比如 0.5mm (扫描仪噪声引起的抖动通常<0.1mm)
        std_threshold = max(0.04 * max_radius, 0.4)

        if r_std < std_threshold:
            # 再次确认：如果 range 也很小，那肯定是环了
            if r_range < std_threshold * 2.5:
                # [Debug] print(f"Rejected: Ring detected. Std={r_std:.3f}, Range={r_range:.3f}")
                return False, None

    # --- 5. RANSAC 最终拟合 (平面度检查) ---
    # 只有通过了上述检查，才进行平面拟合
    plane_eq, inliers = pyrsc.Plane().fit(
        final_pts,
        thresh=0.2, # 平面厚度容差 0.2mm
        minPoints=min_points_absolute,
        maxIteration=100
    )

    # 检查内点比例，防止拟合到离群噪声
    if inliers is None or len(inliers) < len(final_pts) * 0.4:
        return False, None

    return True, plane_eq

def _estimate_spacing_mm(pcd: o3d.geometry.PointCloud, sample_n: int = 2000) -> float:
    """估计点云平均点间距（近似）：随机采样点，取最近邻距离的中位数。"""
    pts = np.asarray(pcd.points)
    n = len(pts)
    if n < 5:
        return 0.0

    idx = np.random.choice(n, size=min(sample_n, n), replace=False)
    kdtree = o3d.geometry.KDTreeFlann(pcd)

    dists = []
    for i in idx:
        _, nn_idx, nn_d2 = kdtree.search_knn_vector_3d(pcd.points[i], 2)  # self + nearest
        if len(nn_idx) >= 2:
            dists.append(math.sqrt(nn_d2[1]))
    if not dists:
        return 0.0
    return float(np.median(dists))

def random_sample_exact(pcd: o3d.geometry.PointCloud, n: int, seed: int = 0):
    """从点云中不放回随机抽取 n 个点（同时尽量同步 normals/colors）。"""
    P = np.asarray(pcd.points)
    N = P.shape[0]
    if N <= n:
        return pcd  # 点本来就不够，无法抽到n

    rng = np.random.default_rng(seed)
    idx = rng.choice(N, size=n, replace=False)

    out = o3d.geometry.PointCloud()
    out.points = o3d.utility.Vector3dVector(P[idx])

    # 同步 colors（如果存在）
    C = np.asarray(pcd.colors) if len(pcd.colors) == N else None
    if C is not None and C.size > 0:
        out.colors = o3d.utility.Vector3dVector(C[idx])

    # 同步 normals（如果存在）
    Nor = np.asarray(pcd.normals) if len(pcd.normals) == N else None
    if Nor is not None and Nor.size > 0:
        out.normals = o3d.utility.Vector3dVector(Nor[idx])

    return out

def _axial_radial_decompose(points_centered: np.ndarray, axis_unit: np.ndarray):
    """返回 t(轴向坐标) 和 r(到轴线的径向距离)"""
    t = points_centered @ axis_unit  # (N,)
    proj = np.outer(t, axis_unit)    # (N,3)
    radial_vec = points_centered - proj
    r = np.linalg.norm(radial_vec, axis=1)
    return t, r


def _detect_end_by_normals(points_centered, normals, axis_unit,
                           expected_dist, slab, r_gate,
                           cos_min=math.cos(math.radians(30)),
                           min_pts=50):
    """
    用法向一致性判定“端面端盖”是否存在：
    端面点的法向应当接近 ±axis_unit => |n·axis| 较大
    """
    t, r = _axial_radial_decompose(points_centered, axis_unit)
    mask = (np.abs(t - expected_dist) <= slab) & (r <= r_gate)
    if np.count_nonzero(mask) < min_pts:
        return False

    nn = normals[mask]
    dots = np.abs(nn @ axis_unit)
    return (np.count_nonzero(dots >= cos_min) >= min_pts)


def _detect_end_by_tip_presence(points_centered, axis_unit,
                                expected_dist, slab, r_tip,
                                min_pts=30):
    """
    尖顶存在性：在端部 slab 内，是否存在足够多“靠近轴线”的点（r 很小）。
    """
    t, r = _axial_radial_decompose(points_centered, axis_unit)
    mask = (np.abs(t - expected_dist) <= slab) & (r <= r_tip)
    return (np.count_nonzero(mask) >= min_pts)


def robust_end_detection(
    pcd,
    primitive_type,
    axis_vector,
    geometric_center,
    height,
    radius_params,
    threshold=0.5,
    expected_bottom_dist=None,   # 新增：更准确的底面期望轴向位置
    expected_top_dist=None       # 新增：更准确的顶面期望轴向位置
):
    """
    更稳健的底面/顶面可见性检测：
    - 对 cone 的“半径趋近 0 的端”做尖顶/小端盖的专门判别
    - 可传入 expected_bottom_dist / expected_top_dist 以避免 ±h/2 偏差
    """
    axis_vector = np.array(axis_vector, dtype=float)
    geometric_center = np.array(geometric_center, dtype=float)

    norm = np.linalg.norm(axis_vector)
    if norm <= 1e-6:
        return False, False
    axis_unit = axis_vector / norm

    if len(pcd.points) == 0:
        return False, False

    # 确保法向存在
    if len(pcd.normals) == 0:
        # 这里不给很重的参数，让上游自己先估法向更好；但为了鲁棒性加一手
        pcd.estimate_normals()

    points_raw = np.asarray(pcd.points)
    normals_raw = np.asarray(pcd.normals)
    if len(normals_raw) != len(points_raw):
        return False, False

    # 中心化
    points_centered = points_raw - geometric_center

    # 估计点间距（用于自适应阈值/端部 slab）
    spacing = _estimate_spacing_mm(pcd, sample_n=2000)
    if spacing <= 0:
        spacing = threshold * 0.2  # 兜底

    h = float(height) if height is not None else 0.0
    if h <= 1e-9:
        return False, False

    h_half = h * 0.5

    # 默认端面位置仍用 ±h/2，但优先使用外部传入
    bot_expected = (-h_half if expected_bottom_dist is None else float(expected_bottom_dist))
    top_expected = ( h_half if expected_top_dist    is None else float(expected_top_dist))

    # 搜索 slab / margin：既要覆盖端部噪声，又要避免搜太宽误检
    # slab 越大越容易把侧面卷入端面检测，所以加上上限
    slab = max(h * 0.06, 3.0 * spacing, 2.0 * threshold)
    slab = min(slab, h_half * 0.8 + 2.0 * threshold)

    # 半径解析
    if primitive_type == 'cylinder':
        r_bot_limit = float(radius_params)
        r_top_limit = float(radius_params)
    elif primitive_type == 'cone':
        r_bot_limit = float(radius_params[0])
        r_top_limit = float(radius_params[1])
    elif primitive_type == 'prism':
        r_bot_limit = float(radius_params)
        r_top_limit = float(radius_params)
    else:
        return False, False

    # 给端面半径一点 slack，避免 r 太紧导致“端面点全被筛掉”
    radial_slack = max(2.0 * spacing, 2.0 * threshold)

    # 端面“过小”判定阈值：小于这个半径时，平面端盖极易被漏检
    # 经验：>= (3~5)*spacing 才像“可稳定检测的面”
    r_small_cap = max(5.0 * spacing, 2.0 * threshold)

    # ========= Bottom =========
    has_bottom = False
    if primitive_type != 'cone' or r_bot_limit >= r_small_cap:
        # 常规端面平面检测
        has_bottom, _ = detect_single_face(
            points_centered, normals_raw, axis_unit,
            expected_dist=bot_expected,
            max_radius=r_bot_limit + radial_slack,
            margin_dist=slab,
            half_cone_angle_sin=0.0,  # 新增：圆锥侧壁的倾斜度
            end_sign=0,
            min_points_absolute=15    # 绝对最小点数限制
        )
    else:
        # cone 的“小端”专门判定：先看是否有端盖（法向接近±axis），否则看是否有尖顶存在
        has_bottom = _detect_end_by_normals(
            points_centered, normals_raw, axis_unit,
            expected_dist=bot_expected,
            slab=slab,
            r_gate=r_small_cap + radial_slack,
            min_pts=40
        ) or _detect_end_by_tip_presence(
            points_centered, axis_unit,
            expected_dist=bot_expected,
            slab=slab,
            r_tip=max(2.0 * spacing, 0.5 * threshold),
            min_pts=20
        )

    # ========= Top =========
    has_top = False
    if primitive_type != 'cone' or r_top_limit >= r_small_cap:
        has_top, _ = detect_single_face(
            points_centered, normals_raw, axis_unit,
            expected_dist=top_expected,
            max_radius=r_top_limit + radial_slack,
            margin_dist=slab,
            half_cone_angle_sin=0.0,  # 新增：圆锥侧壁的倾斜度
            end_sign=0,
            min_points_absolute=15    # 绝对最小点数限制
        )
    else:
        has_top = _detect_end_by_normals(
            points_centered, normals_raw, axis_unit,
            expected_dist=top_expected,
            slab=slab,
            r_gate=r_small_cap + radial_slack,
            min_pts=40
        ) or _detect_end_by_tip_presence(
            points_centered, axis_unit,
            expected_dist=top_expected,
            slab=slab,
            r_tip=max(2.0 * spacing, 0.5 * threshold),
            min_pts=20
        )

    return bool(has_bottom), bool(has_top)

def cylinder_feature_exact(path, voxel_size, minPoints, min_r, max_r, maxIteration, threshold, visualization, noise_level=0.0, outlier_ratio=0.0):
    if not os.path.isdir(path):
        print(f"错误：'{path}' 不是一个有效的目录。")
        return
    cylinder_models = []
    for filename in os.listdir(path):
        file_path = os.path.join(path, filename)
        print(f"\n处理具体文件{file_path}")
        try:
            if os.path.isfile(file_path):
                model = PartFeatureModel()
                model.type = "cylinder"
                model.name = filename.split('.')[0]
                model.topology = model.name.split('-')[2]
                pcd = o3d.io.read_point_cloud(file_path, format="xyz")

                # =================== 【修改此处】 ===================
                # 调用新的增强函数
                pcd = add_noise_and_outliers(pcd, sigma=noise_level, outlier_ratio=outlier_ratio)
                # ===================================================

                if voxel_size != 0:
                    model.data = pcd.voxel_down_sample(voxel_size=voxel_size)  # 下采样  # cadparser:0.1最好，针对不同情况不同分析
                else:
                    model.data = pcd

                # 数据预处理
                print("*****开始圆柱法向量估计*****")
                Cf.estimate_normals(model.data, k_neighbors=20, visualization=visualization)  # 重定义法向量
                # pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2.0)  # 去噪

                # 获取圆柱参数
                points = np.array(model.data.points)

                # === 核心修改：智能策略选择 ===
                cylinder_model = None

                # 1. 尝试"扁平圆柱"策略 (基于平面投影)
                # 这对于硬币、法兰等特别有效
                # 我们可以先简单判断一下点云的长宽比，或者直接跑一下看结果
                try:
                    print("尝试基于平面投影提取(针对扁平圆柱)...")
                    cylinder_model = Cf.fit_cylinder_via_plane_projection(
                        model.data, threshold=threshold, max_r=max_r, visualization=visualization
                    )
                except Exception as e:
                    print(f"平面策略失败: {e}")

                # 2. 如果平面策略没找到 (或者这不是一个扁圆柱)，回退到常规侧面拟合
                if cylinder_model is None:
                    print("平面策略未生效，回退到常规侧面RANSAC...")
                    cylinder_model = Cf.fit_cylinder_ransac(
                        model.data, sigma=threshold, min_r=min_r, max_r=max_r,
                        sample_num=3, maxIteration=maxIteration, visualization=visualization
                    )

                axis = cylinder_model.direction
                center_on_axis = cylinder_model.point

                # 2. 计算几何中心和高度
                # 注意：这里计算的是基于所有点投影的包围盒，包含底面点
                bottom_center, top_center, height = Cf.compute_base_and_top_centers(
                    points, center_on_axis, axis
                )

                # 计算几何中心点
                geo_center = (bottom_center + top_center) / 2.0

                # 3. 专门检测端面 (使用新函数)
                is_bot, is_top = robust_end_detection(
                    model.data, 'cylinder',
                    cylinder_model.direction,
                    geo_center,
                    height,
                    cylinder_model.radius, # 传入半径
                    threshold=threshold
                )

                # 3. 赋值
                model.bottom_visible = is_bot
                model.top_visible = is_top
                print(f"  [Cylinder Vis] Bottom={is_bot}, Top={is_top}")

                model.axis_vector = cylinder_model.direction
                model.bottom_center = bottom_center
                model.top_center = top_center
                model.height = height
                model.point_on_axis = cylinder_model.point
                model.radius = cylinder_model.radius
                model.side_n = np.Inf
                print("底面中心", model.bottom_center)
                print("轴向量", model.axis_vector)
                print("底面半径", model.radius)
                print("高度", model.height)
                cylinder_models.append(model)

        except Exception as e:
            print(f"文件{file_path}处理出错{e}， 跳过该文件处理下一个")
    return cylinder_models

def cylinder_qransac_feature_exact(path, voxel_size, minPoints, min_r, max_r, maxIteration, threshold, visualization, noise_level=0.0, outlier_ratio=0.0):
    if not os.path.isdir(path):
        print(f"错误：'{path}' 不是一个有效的目录。")
        return
    cylinder_models = []
    for filename in os.listdir(path):
        file_path = os.path.join(path, filename)
        print(f"\n处理具体文件{file_path}")
        try:
            if os.path.isfile(file_path):
                model = PartFeatureModel()
                model.type = "cylinder"
                model.name = filename.split('.')[0]
                model.topology = model.name.split('-')[2]
                pcd = o3d.io.read_point_cloud(file_path, format="xyz")

                # =================== 【修改此处】 ===================
                # 调用新的增强函数
                pcd = add_noise_and_outliers(pcd, sigma=noise_level, outlier_ratio=outlier_ratio)
                # ===================================================

                if voxel_size != 0:
                    model.data = pcd.voxel_down_sample(voxel_size=voxel_size)  # 下采样  # cadparser:0.1最好，针对不同情况不同分析
                else:
                    model.data = pcd

                points = np.array(model.data.points)
                # 数据预处理
                print("*****开始圆柱法向量估计*****")
                # Cf.estimate_normals(model.data, k_neighbors=20, visualization=visualization)  # 重定义法向量
                pc = dCyfc.load_pointcloud_with_normals(model.data)
                # pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2.0)  # 去噪

                # 获取圆柱参数
                cylinders = dCyfc.detect_cylinder(pc, bitmap_eps=0.01, support_points=minPoints,
                                            max_normal_dev_deg=25, max_iters=maxIteration,
                                            min_radius=0.0, max_radius=1.5)

                radius = float(cylinders[0][0])
                axis = np.array(cylinders[0][1])
                center_on_axis = np.array(cylinders[0][6])
                # height = float(cylinders[0][5])

                # 2. 计算几何中心和高度
                # 注意：这里计算的是基于所有点投影的包围盒，包含底面点
                bottom_center, top_center, height = Cf.compute_base_and_top_centers(
                    points, center_on_axis, axis
                )

                # 计算几何中心点
                geo_center = (bottom_center + top_center) / 2.0

                # 3. 专门检测端面 (使用新函数)
                is_bot, is_top = robust_end_detection(
                    model.data, 'cylinder',
                    axis,
                    geo_center,
                    height,
                    radius, # 传入半径
                    threshold=threshold
                )

                # 3. 赋值
                model.bottom_visible = is_bot
                model.top_visible = is_top
                print(f"  [Cylinder Vis] Bottom={is_bot}, Top={is_top}")

                model.axis_vector = axis
                model.bottom_center = bottom_center
                model.top_center = top_center
                model.height = height
                model.point_on_axis = center_on_axis
                model.radius = radius
                model.side_n = np.Inf
                print("底面中心", model.bottom_center)
                print("轴向量", model.axis_vector)
                print("底面半径", model.radius)
                print("高度", model.height)
                cylinder_models.append(model)

        except Exception as e:
            print(f"文件{file_path}处理出错{e}， 跳过该文件处理下一个")
    return cylinder_models

def cone_feature_exact(path, voxel_size, sigma, cone_iter, threshold, visualization, noise_level=0.0, outlier_ratio=0.0):
    if not os.path.isdir(path):
        print(f"错误：'{path}' 不是一个有效的目录。")
        return

    cone_models = []
    for filename in os.listdir(path):
        file_path = os.path.join(path, filename)
        print(f"\n处理具体文件{file_path}")
        try:
            if os.path.isfile(file_path):
                model = PartFeatureModel()
                model.type = "cone"
                model.name = filename.split('.')[0]
                model.topology = model.name.split('-')[2]
                pcd = o3d.io.read_point_cloud(file_path, format="xyz")

                # =================== 【修改此处】 ===================
                # 调用新的增强函数
                pcd = add_noise_and_outliers(pcd, sigma=noise_level, outlier_ratio=outlier_ratio)
                # ===================================================

                if voxel_size != 0:
                    model.data = pcd.voxel_down_sample(voxel_size=voxel_size)  # 下采样
                else:
                    model.data = pcd

                print(model.data)
                # 数据预处理
                Cof.estimate_normals(model.data, k_neighbors=20, visualization=visualization)  # 重定义法向量

                # 平面拟合（用于辅助判断，但逻辑已主要依赖 robust_end_detection）
                extracted_plane, model.data = Cof.plane_ransac_fit2(pcd=model.data, threshold=threshold, minPoints=1000,
                                                                 maxIteration=1000, visualization=visualization)
                if extracted_plane is not None and len(extracted_plane) == 4:
                    print("检测到圆台端面，参数:", extracted_plane)
                else:
                    print("未检测到圆台端面，仅基于侧面拟合")

                # 圆台拟合
                points = np.array(model.data.points)
                cone_model = Cof.inliers_fit_cone(model.data, sigma=sigma, iter=cone_iter, visualization=visualization)

                # 计算几何参数
                # TODO 只使用侧面点云计算底面、顶面中心和高度，会导致高度有所损失
                top_center, base_center, height = Cof.compute_base_and_top_centers(points, cone_model.vertex, cone_model.axis)
                r_top1 = Cof.circle_fit_radius(points, top_center, cone_model.axis, threshold=threshold)
                r_bottom1 = Cof.circle_fit_radius(points, base_center, cone_model.axis, threshold=threshold)

                r_top2 = Cof.mean_distance_radius(points, top_center, cone_model.axis, threshold=threshold)
                r_bottom2 = Cof.mean_distance_radius(points, base_center, cone_model.axis, threshold=threshold)

                # 半径平滑处理
                if np.abs(r_top1 - r_top2) < 1 and np.abs(r_bottom1 - r_bottom2) < 1:
                    r_bottom = (r_bottom1 + r_bottom2) / 2
                    r_top = (r_top1 + r_top2) / 2
                else:
                    r_bottom = r_bottom2
                    r_top = r_top2

                # 1. 计算几何中心
                geo_center = (base_center + top_center) / 2.0

                # =========================================================
                # 【核心修改】：强制轴向对齐 (Bottom -> Top)
                # =========================================================
                vec_bot_to_top = top_center - base_center
                axis_aligned = np.array(cone_model.axis)

                # 检查方向一致性
                if np.dot(vec_bot_to_top, axis_aligned) < 0:
                    axis_aligned = -axis_aligned
                    print("  [Info] 检测到轴向反转，已校正为 Bottom->Top")

                # 2. 调用通用检测 (传入校正后的 axis_aligned)
                is_bot, is_top = robust_end_detection(
                    model.data, 'cone',
                    axis_aligned,  # <--- 使用校正后的轴
                    geo_center,
                    height,
                    (r_bottom, r_top), # 传入半径元组 (r_bot, r_top)
                    threshold=threshold
                )

                # 3. 赋值可见性
                model.bottom_visible = is_bot
                model.top_visible = is_top
                print(f"  [Cone Vis] Bottom={is_bot}, Top={is_top}")

                # 拓扑微调（这部分原有逻辑如果不需要可注释，现在主要依赖膨胀算法）
                # if model.topology == '3': ...

                # 4. 保存模型参数
                model.axis_vector = axis_aligned  # <--- 关键：保存校正后的轴
                model.bottom_center = base_center
                model.top_center = top_center
                model.cone_vertex = cone_model.vertex
                model.cone_angle = cone_model.angle
                model.height = height
                model.radius = r_bottom
                model.cone_r_top = r_top

                print("底面中心", model.bottom_center)
                print("轴向量", model.axis_vector)
                print("底面半径", model.radius)
                print("高度", model.height)
                print("开口角度", model.cone_angle)

                cone_models.append(model)

        except Exception as e:
            print(f"文件{file_path}处理出错{e}， 跳过该文件处理下一个")
            import traceback
            traceback.print_exc()

    return cone_models


#  ******qRANSAC_SD*******  #
def cone_qransac_feature_exact(path, voxel_size, sigma, cone_iter, threshold, visualization, noise_level=0.0, outlier_ratio=0.0):
    if not os.path.isdir(path):
        print(f"错误：'{path}' 不是一个有效的目录。")
        return

    cone_models = []
    for filename in os.listdir(path):
        file_path = os.path.join(path, filename)
        print(f"\n处理具体文件{file_path}")
        try:
            if os.path.isfile(file_path):
                model = PartFeatureModel()
                model.type = "cone"
                model.name = filename.split('.')[0]
                model_number = model.name.split('-')[1]
                model.topology = model.name.split('-')[2]
                pcd = o3d.io.read_point_cloud(file_path, format="xyz")

                # =================== 【修改此处】 ===================
                # 调用新的增强函数
                pcd = add_noise_and_outliers(pcd, sigma=noise_level, outlier_ratio=outlier_ratio)
                # ===================================================

                if voxel_size != 0:
                    model.data = pcd.voxel_down_sample(voxel_size=voxel_size)  # 下采样
                else:
                    model.data = pcd

                print(model.data)

                # 数据预处理
                Cof.estimate_normals(model.data, k_neighbors=20, visualization=visualization)  # 重定义法向量
                # pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2.0)  # 去噪

                all_points = np.asarray(model.data.points)
                all_normals = np.asarray(model.data.normals)

                res = dCofc.detect_cone(all_points, all_normals, trials=3000, epsilon_scale=0.004,
                                    max_normal_dev_deg=25, min_support=300)

                if res["ok"]:
                    # =========================================================
                    # 【核心修复】：将 tuple 转为 numpy array 进行向量运算
                    # =========================================================
                    raw_base = np.array(res["base_center"], dtype=float)
                    raw_top = np.array(res["top_center"], dtype=float)
                    raw_axis = np.array(res["axis"], dtype=float)

                    # 1. 计算几何参数 (现在可以正常加减除了)
                    geo_center = (raw_base + raw_top) / 2.0
                    vec_bot_to_top = raw_top - raw_base
                    # height = abs(res["max_height"] - res["min_height"])
                    # 更稳健的 height（沿轴的实际端点间距）
                    height = abs(np.dot(raw_top - raw_base, raw_axis))
                    height = float(height)

                    # 2. 强制轴向对齐
                    axis_aligned = raw_axis
                    # 归一化以防万一
                    if np.linalg.norm(axis_aligned) > 1e-6:
                        axis_aligned = axis_aligned / np.linalg.norm(axis_aligned)

                    # 确保轴向从 Bottom 指向 Top
                    if np.dot(vec_bot_to_top, axis_aligned) < 0:
                        axis_aligned = -axis_aligned
                        print("  [Info] 检测到轴向反转，已校正为 Bottom->Top")

                    # 3. 调用通用检测
                    # 端点在“中心化坐标系”的轴向位置（更准确）
                    expected_bottom_dist = float(np.dot(raw_base - geo_center, axis_aligned))
                    expected_top_dist    = float(np.dot(raw_top  - geo_center, axis_aligned))

                    is_bot, is_top = robust_end_detection(
                        model.data, 'cone',
                        axis_aligned,
                        geo_center,
                        height,
                        (float(res["base_radius"]), float(res["top_radius"])),
                        threshold=threshold,
                        expected_bottom_dist=expected_bottom_dist,
                        expected_top_dist=expected_top_dist
                    )

                    # 4. 赋值与保存
                    model.bottom_visible = is_bot
                    model.top_visible = is_top
                    print(f"  [Cone Vis] Bottom={is_bot}, Top={is_top}")

                    # 保存为列表格式 (兼容 Excel 导出)
                    model.axis_vector = axis_aligned.tolist() # 使用校正后的轴
                    model.bottom_center = raw_base.tolist()
                    model.top_center = raw_top.tolist()
                    model.cone_vertex = list(res["apex"])
                    model.cone_angle = res["angle_deg"] * 2
                    model.height = height
                    model.radius = res["base_radius"]
                    model.cone_r_top = res["top_radius"]

                    print("底面中心", model.bottom_center)
                    print("轴向量", model.axis_vector)
                    print("底面半径", model.radius)
                    print("顶面半径", model.cone_r_top)
                    print("高度", model.height)

                    cone_models.append(model)
                else:
                    print("FAILED:", res["reason"])

        except Exception as e:
            print(f"文件{file_path}处理出错{e}， 跳过该文件处理下一个")
    return cone_models


def torus_feature_exact(path, voxel_size, threshold, max_iterations, num_planes, visualization, noise_level=0.0, outlier_ratio=0.0):
    if not os.path.isdir(path):
        print(f"错误：'{path}' 不是一个有效的目录。")
        return
    torus_models = []
    for filename in os.listdir(path):
        file_path = os.path.join(path, filename)
        print(f"\n处理具体文件{file_path}")
        try:
            if os.path.isfile(file_path):
                model = PartFeatureModel()
                model.type = "torus"
                model.name = filename.split('.')[0]
                model.topology = model.name.split('-')[2]
                pcd = o3d.io.read_point_cloud(file_path, format="xyz")

                # =================== 【修改此处】 ===================
                # 调用新的增强函数
                pcd = add_noise_and_outliers(pcd, sigma=noise_level, outlier_ratio=outlier_ratio)
                # ===================================================

                if voxel_size != 0:
                    model.data = pcd.voxel_down_sample(voxel_size=voxel_size)  # 下采样
                else:
                    model.data = pcd

                print(model.data)
                # 数据预处理
                Cf.estimate_normals(model.data, k_neighbors=20, visualization=visualization)  # 重定义法向量
                # pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2.0)  # 去噪
                # points = np.array(model.data.points)

                bottom_plane, model.data = Cof.plane_ransac_fit2(pcd=model.data, threshold=threshold, minPoints=1000,
                                                                maxIteration=1000, visualization=visualization)
                print("圆环底面参数", bottom_plane)

                # torus_model = Tf.ransac_fit_torus(model.data, distance_threshold=0.01, num_iterations=1000,
                #                                   num_planes=50, visualization=visualization)
                torus_model = Tf.pca_fit_torus(model.data, distance_threshold=0.01, num_iterations=1000,
                                            num_planes=50, visualization=visualization, plane_thresh=voxel_size/2)

                model.bottom_center = torus_model.center
                model.radius = torus_model.major_r
                model.torus_minor_r = torus_model.minor_r
                model.axis_vector = torus_model.axis
                print("圆环中心", model.bottom_center)
                print("轴向量", model.axis_vector)
                print("大圆半径", model.radius)
                print("小圆半径", model.torus_minor_r)
                torus_models.append(model)

        except Exception as e:
            print(f"文件{file_path}处理出错{e}， 跳过该文件处理下一个")
    return torus_models

def torus_feature_exact_lsfit(path, voxel_size, threshold, max_iterations, num_planes, visualization, noise_level=0.0, outlier_ratio=0.0):
    if not os.path.isdir(path):
        print(f"错误：'{path}' 不是一个有效的目录。")
        return
    torus_models = []
    for filename in os.listdir(path):
        file_path = os.path.join(path, filename)
        print(f"\n处理具体文件{file_path}")
        try:
            if os.path.isfile(file_path):
                model = PartFeatureModel()
                model.type = "torus"
                model.name = filename.split('.')[0]
                model.topology = model.name.split('-')[2]
                pcd = o3d.io.read_point_cloud(file_path, format="xyz")

                # =================== 【修改此处】 ===================
                # 调用新的增强函数
                pcd = add_noise_and_outliers(pcd, sigma=noise_level, outlier_ratio=outlier_ratio)
                # ===================================================

                if voxel_size != 0:
                    model.data = pcd.voxel_down_sample(voxel_size=voxel_size)  # 下采样
                else:
                    model.data = pcd

                print(model.data)
                # 数据预处理
                Cf.estimate_normals(model.data, k_neighbors=20, visualization=visualization)  # 重定义法向量
                # pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2.0)  # 去噪

                bottom_plane, model.data = Cof.plane_ransac_fit2(pcd=model.data, threshold=threshold, minPoints=1000,
                                                                maxIteration=1000, visualization=visualization)
                print("圆环底面参数", bottom_plane)

                points = np.array(model.data.points)
                normals = np.array(model.data.normals)

                # torus_model = Tf.ransac_fit_torus(model.data, distance_threshold=0.01, num_iterations=1000,
                #                                   num_planes=50, visualization=visualization)
                torus_model = Tf.fit_torus_axis(points, N=normals, max_n=100000, max_iter=1000, huber_fscale=0.001, normal_w=0.3, gap_ratio=0.1)

                model.bottom_center = torus_model.center
                model.radius = torus_model.major_r
                model.torus_minor_r = torus_model.minor_r
                model.axis_vector = torus_model.axis
                print("圆环中心", model.bottom_center)
                print("轴向量", model.axis_vector)
                print("大圆半径", model.radius)
                print("小圆半径", model.torus_minor_r)
                torus_models.append(model)

        except Exception as e:
            print(f"文件{file_path}处理出错{e}， 跳过该文件处理下一个")
    return torus_models

def sphere_feature_exact(path, voxel_size, threshold, max_iterations, visualization, noise_level=0.0, outlier_ratio=0.0):
    if not os.path.isdir(path):
        print(f"错误：'{path}' 不是一个有效的目录。")
        return
    sphere_models = []
    for filename in os.listdir(path):
        file_path = os.path.join(path, filename)
        print(f"\n处理具体文件{file_path}")
        try:
            if os.path.isfile(file_path):
                model = PartFeatureModel()
                model.type = "sphere"
                model.name = filename.split('.')[0]
                model.topology = model.name.split('-')[2]
                pcd = o3d.io.read_point_cloud(file_path, format="xyz")

                # =================== 【修改此处】 ===================
                # 调用新的增强函数
                pcd = add_noise_and_outliers(pcd, sigma=noise_level, outlier_ratio=outlier_ratio)
                # ===================================================

                if voxel_size != 0:
                    model.data = pcd.voxel_down_sample(voxel_size=voxel_size)  # 下采样
                    if len(np.array(model.data.points)) < 1000:
                        model.data = random_sample_exact(pcd, n=1000, seed=0)
                else:
                    model.data = pcd

                print(model.data)
                # 数据预处理
                # Cf.normals_define(model.data, k=20, visualization=visualization)  # 重定义法向量
                # pcd, _ = pcd.remove_statistical_outlier(nb_neighbors=50, std_ratio=2.0)  # 去噪
                # points = np.array(model.data.points)

                sphere_model = Sf.ransac_fit_sphere_process(model.data, dist_th=threshold, max_iters=max_iterations)  # dist_th 0.2, max_iters 500
                if visualization:
                    # 可视化拟合结果
                    mesh_circle = o3d.geometry.TriangleMesh.create_sphere(radius=sphere_model.radius, resolution=40)
                    mesh_circle.compute_vertex_normals()
                    mesh_circle.paint_uniform_color([0.9, 0.1, 0.1])
                    mesh_circle = mesh_circle.translate((sphere_model.center[0], sphere_model.center[1], sphere_model.center[2]))
                    o3d.visualization.draw_geometries([pcd, mesh_circle])

                model.bottom_center = sphere_model.center
                model.radius = sphere_model.radius
                print("球心", model.bottom_center)
                print("半径", model.radius)
                sphere_models.append(model)

        except Exception as e:
            print(f"文件{file_path}处理出错{e}， 跳过该文件处理下一个")
    return sphere_models


def four_prism_deal_complete(points, plane_params, planes_pcd, bottom_plane, bottom_pcd, model, visualization):
    # 求取底面中心点
    prism_type = 0
    try:
        obb = bottom_pcd.get_oriented_bounding_box()
        obb.color = [0, 0, 1]
        axis_point = np.array(obb.center)
        if visualization:
            aabb = bottom_pcd.get_axis_aligned_bounding_box()
            o3d.visualization.draw_geometries([bottom_pcd, obb, aabb])
    except Exception as e:
        aabb = bottom_pcd.get_axis_aligned_bounding_box()
        aabb.color = [0, 1, 0]
        axis_point = np.array(aabb.get_center())
        if visualization:
            o3d.visualization.draw_geometries([bottom_pcd, aabb])

    axis_vector = np.array(bottom_plane[:3])

    height, length, width, bottom_plane, side_plane_length, side_plane_width = \
        Pf_full.extract_dimensions(points, plane_params, planes_pcd, axis_point)
    bottom_center, top_center, _ = Pf_lack.compute_base_and_top_centers(points, axis_point, axis_vector)

    model.height = height
    model.length = length
    model.width = width
    model.bottom_center = bottom_center
    model.top_center = top_center
    model.point_on_axis = axis_point
    model.axis_vector = np.array(bottom_plane[:3])
    model.side_plane_length = np.array(side_plane_length[:3])
    model.side_plane_width = np.array(side_plane_width[:3])
    model.prism_type = prism_type


def other_prism_deal_complete(points, rest_planes, side_num, side_planes_num, bottom_plane, bottom_pcd, model,
                              remove_threshold, visualization):
    prism_type = 0
    side_plane_axis = rest_planes[0][:3]
    bottom_points = np.array(bottom_pcd.points)
    side_planes_dict = Pf_full.side_plane_define(num_edge=side_num, planes=rest_planes)
    try:
        # 求取底面中心点
        obb = bottom_pcd.get_oriented_bounding_box()
        axis_point = np.array(obb.center)
        if visualization:
            aabb = bottom_pcd.get_axis_aligned_bounding_box()
            obb.color = [0, 0, 1]
            aabb.color = [0, 1, 0]
            o3d.visualization.draw_geometries([bottom_pcd, obb, aabb])
    except Exception as e:
        aabb = bottom_pcd.get_axis_aligned_bounding_box()
        axis_point = np.array(aabb.get_center())
        if visualization:
            aabb.color = [0, 1, 0]
            o3d.visualization.draw_geometries([bottom_pcd, aabb])
    axis_vector = np.array(bottom_plane[:3])

    try:
        corners_list = Pf_full.corners_compute(side_planes_dict, bottom_plane)
        radius = Pf_full.radius_compute(corners_list=corners_list, num_edge=side_num, side_planes_num=side_planes_num)
        print('radius', radius)
    except:
        side_points = Pf_full.remove_subset_from_point_cloud_kdtree(points, bottom_points, threshold=remove_threshold)
        radius = Pf_full.radius_compute2(side_points, axis_point=axis_point, axis_direction=axis_vector,
                                         top_n=20)
        # print('radius2', radius)
    bottom_center, top_center, height = Pf_lack.compute_base_and_top_centers(points, axis_point, axis_vector)
    model.axis_vector = axis_vector
    model.radius = radius
    model.height = height
    model.bottom_center = bottom_center
    model.top_center = top_center
    model.point_on_axis = axis_point
    model.side_plane_length = side_plane_axis
    model.prism_type = prism_type


def prism_deal_lose_bottom_plane(points, plane_params, planes_pcd, model, minPoints=300, threshold=0.0005,
                                 maxIteration=1000):
    prism_type = 1
    side_num = Pf_full.side_plane_num(plane_params)
    side_plane_axis = plane_params[0][:3]
    # 数据预处理
    voxel_size = 0  # 0.1
    pcd_clean = Pf_lack.preprocess_point_cloud(model.data, voxel_size)
    pcd_clean_points = np.array(pcd_clean.points)
    # feature_points = Pf_lack.find_feature_points(pcd_clean, voxel_size)  # 寻找特征点
    # axis_vector = Pf_lack.fit_axis_from_feature_points(pcd_clean_points)  # 从特征点拟合中心轴向量
    axis_vector = Pf_lack.axis_vector_from_side_planes(plane_params)  # 从侧面法向量拟合中心轴向量
    axis_point = Pf_lack.compute_obb_center(planes_pcd=planes_pcd, planes_params=plane_params, threshold=5)  # 估计中心轴上的点
    if axis_point is None:
        axis_point = np.mean(np.asarray(points), axis=0)
    axis_point = np.array(axis_point)  # 假设棱柱中心轴上一点
    axis_vector = np.array(axis_vector)

    bottom_center, top_center, height = Pf_lack.compute_base_and_top_centers(points, axis_point, axis_vector)

    # 提取底面半径
    # num_points = 100
    # plane_params, rest_pcd = Pf_lack.plane_ransac_fit(model.data, minPoints=minPoints, threshold=threshold, maxIteration=maxIteration)  # 棱柱底面点云
    # rest_points = np.asarray(rest_pcd.points)
    # radius_furthest_points = Pf_lack.find_furthest_points(rest_points, plane_params, num_points=num_points)
    # elif side_num == 6:
    #     radius = radius_furthest_points[int(num_points / 2)][1] / np.sqrt(3)
    mean_dis = Pf_lack.radius_average_distance([bottom_center, top_center], plane_params)
    theta = ((side_num - 2) * 180.0) / (2 * side_num)
    radius = 2 * mean_dis / (np.tan(np.radians(theta)))  # 边长
    # radius1 = mean_dis / (np.cos(np.radians(theta)))  # 外接圆半径
    print("radius", radius)
    # print("radius1", radius1)

    # radius2 = Pf_full.radius_compute2(points, axis_point=axis_point, axis_direction=axis_vector,
    #                                   top_n=20)  # 外接圆半径
    # print("radius2", radius2)

    model.side_n = side_num
    model.axis_vector = axis_vector
    model.radius = radius
    model.height = height
    model.bottom_center = bottom_center
    model.top_center = top_center
    model.point_on_axis = axis_point
    model.side_plane_length = side_plane_axis
    model.prism_type = prism_type


def prism_feature_exact(path, voxel_size, minPoints, threshold, maxIteration, remove_threshold, visualization,
                        statistical_filter, noise_level=0.0, outlier_ratio=0.0):
    if not os.path.isdir(path):
        print(f"错误：'{path}' 不是一个有效的目录。")
        return
    prism_models = []
    for filename in os.listdir(path):
        file_path = os.path.join(path, filename)
        print(f"\n处理具体文件{file_path}")
        try:
            if os.path.isfile(file_path):
                model = PartFeatureModel()
                model.type = "prism"
                model.name = filename.split('.')[0]
                model.topology = model.name.split('-')[2]
                pcd = o3d.io.read_point_cloud(file_path, format="xyz")

                # =================== 【修改此处】 ===================
                # 调用新的增强函数
                pcd = add_noise_and_outliers(pcd, sigma=noise_level, outlier_ratio=outlier_ratio)
                # ===================================================

                if voxel_size != 0:
                    model.data = pcd.voxel_down_sample(voxel_size=voxel_size)  # 下采样
                else:
                    model.data = pcd
                # print(model.type, model.data)

                points = np.array(model.data.points)
                # 尝试使用完整棱柱拟合方法
                plane_params, planes_pcd = Pf_full.side_planes_params(model.data, minPoints=minPoints,
                                                                        threshold=threshold,
                                                                        maxIteration=maxIteration,
                                                                        visualization=visualization,
                                                                        statistical_filter=statistical_filter)
                # prism_deal_lose_bottom_plane(points, plane_params, planes_pcd, model, minPoints=minPoints,
                #                              threshold=threshold, maxIteration=maxIteration)

                try:  # 不缺少底面使用
                    try:
                        bottom_plane, rest_planes = Pf_full.bottom_plane_define(plane_params=plane_params)
                        side_planes_num = np.shape(rest_planes)[0]
                        side_num = Pf_full.side_plane_num(rest_planes)
                        if side_num <= 3:
                            side_num = Pf_full.side_plane_num(plane_params)
                        elif side_planes_num > side_num:
                            side_planes_num = side_num
                    except ValueError:
                        bottom_plane, rest_planes = Pf_full.four_prism_bottom_plane_define(plane_params=plane_params)
                        side_planes_num = np.shape(rest_planes)[0]
                        side_num = Pf_full.side_plane_num(rest_planes)
                        if side_planes_num > side_num:
                            side_planes_num = side_num

                    bottom_points = Pf_full.extract_points_on_plane(points, bottom_plane, tolerance=remove_threshold)
                    # 将点云数据转换为 open3d 的 PointCloud 对象
                    bottom_pcd = o3d.geometry.PointCloud()
                    bottom_pcd.points = o3d.utility.Vector3dVector(bottom_points)

                    model.side_n = side_num
                    if side_num == 4:  # 四棱柱特征提取
                        four_prism_deal_complete(points, plane_params, planes_pcd, bottom_plane, bottom_pcd, model,
                                                    visualization=visualization)
                    # elif side_num == 2:
                    #     prism_deal_lose_bottom_plane(points, plane_params, planes_pcd, model, minPoints=minPoints, threshold=threshold, maxIteration=maxIteration)  # 缺底面的方法执行
                    else:
                        other_prism_deal_complete(points, rest_planes, side_num, side_planes_num, bottom_plane, bottom_pcd,
                                                    model, remove_threshold=remove_threshold, visualization=visualization)

                except TypeError as e:  # 缺底面使用该方法
                    print(e)
                    prism_deal_lose_bottom_plane(points, plane_params, planes_pcd, model, minPoints=minPoints,
                                                    threshold=threshold, maxIteration=maxIteration)

                except ValueError as e:  # 缺底面使用该方法
                    print(e)
                    prism_deal_lose_bottom_plane(points, plane_params, planes_pcd, model, minPoints=minPoints,
                                                    threshold=threshold, maxIteration=maxIteration)

                except IndexError as e:
                    print(e)
                    prism_deal_lose_bottom_plane(points, plane_params, planes_pcd, model, minPoints=minPoints,
                                                    threshold=threshold, maxIteration=maxIteration)

                # 1. 计算几何中心
                geo_center = (model.bottom_center + model.top_center) / 2.0
                axis = model.axis_vector

                # 2. 估算包围半径 (外接圆半径)
                if model.radius is not None:
                    max_r = model.radius * 1.5 # 稍微放宽
                else:
                    # 估算对角线
                    diag = np.sqrt(model.length**2 + model.width**2)
                    max_r = (diag / 2.0) * 1.2

                # 3. 调用通用检测
                is_bot, is_top = robust_end_detection(
                    model.data, 'prism',
                    axis,
                    geo_center,
                    model.height,
                    max_r,
                    threshold=threshold
                )

                # 4. 赋值
                model.bottom_visible = is_bot
                model.top_visible = is_top
                print(f"  [Prism Vis] Bottom={is_bot}, Top={is_top}")

                # if model.topology == '3':
                #     model.bottom_center -= 50 * threshold * model.axis_vector
                #     model.top_center += 25 * threshold * model.axis_vector
                #     model.height += 75 * threshold
                # elif model.topology == '0':
                #     model.bottom_center -= 1 * threshold * model.axis_vector
                #     model.top_center += 1 * threshold * model.axis_vector
                #     model.height += 2 * threshold

                prism_models.append(model)
        except Exception as e:
            print(f"文件{file_path}处理出错{e}， 跳过该文件处理下一个")
    return prism_models


def add_noise_and_outliers(pcd, sigma=0.0, outlier_ratio=0.0):
    """
    对点云添加高斯噪声和随机离群点
    :param pcd: open3d point cloud object
    :param sigma: 高斯噪声标准差 (mm)
    :param outlier_ratio: 离群点比例 (0.0 ~ 1.0)，例如 0.05 代表增加 5% 的噪声点
    :return: 处理后的 pcd
    """
    points = np.asarray(pcd.points)
    n_points = len(points)

    # 1. 添加高斯噪声 (坐标抖动)
    if sigma > 0:
        noise = np.random.normal(0, sigma, size=points.shape)
        points = points + noise
        print(f" [Noise] 添加高斯抖动 (sigma={sigma})")

    # 2. 添加离群点 (模拟分割粘连/背景噪声)
    if outlier_ratio > 0:
        n_outliers = int(n_points * outlier_ratio)

        if n_outliers > 0:
            # 计算包围盒，确定离群点的分布范围
            min_bound = np.min(points, axis=0)
            max_bound = np.max(points, axis=0)
            center = (min_bound + max_bound) / 2
            size = max_bound - min_bound

            # 让离群点分布范围稍微比物体大一点 (例如放大 1.2 倍)
            expand_ratio = 1.2
            new_min = center - (size / 2) * expand_ratio
            new_max = center + (size / 2) * expand_ratio

            # 生成均匀分布的随机噪声点
            outliers = np.random.uniform(new_min, new_max, (n_outliers, 3))

            # 合并点云
            points = np.vstack([points, outliers])
            print(f" [Noise] 添加离群点 (ratio={outlier_ratio}, count={n_outliers})")

    # 更新 Open3D 对象
    pcd.points = o3d.utility.Vector3dVector(points)

    # 注意：添加了新点后，原有的颜色和法向量可能不匹配，需要重置或重新计算
    # 这里为了安全，清空颜色和法向量，让后续流程重新估计
    pcd.colors = o3d.utility.Vector3dVector()
    pcd.normals = o3d.utility.Vector3dVector()

    return pcd

def process_all_subfolders(base_dir, voxel_size, minPoints, min_r, max_r,
                           maxIteration, threshold, visualization, statistical_filter,
                           custom_output_dir, noise_sigma, outlier_ratio):
    # 获取所有子文件夹
    subfolders = [f for f in os.listdir(base_dir) if os.path.isdir(os.path.join(base_dir, f))]

    # --- [新增] 创建用于存放所有 STEP 文件的扁平文件夹 (供 batch_evaluate.py 使用) ---
    # 如果指定了 custom_output_dir，则在其中创建；否则在 base_dir 下创建
    if custom_output_dir:
        eval_flat_dir = os.path.join(custom_output_dir, "predictions_for_eval")
    else:
        eval_flat_dir = os.path.join(base_dir, "predictions_for_eval")

    if not os.path.exists(eval_flat_dir):
        os.makedirs(eval_flat_dir)
        print(f"[Info] 创建统一评价文件夹: {eval_flat_dir}")
    # -----------------------------------------------------------------------

    for subfolder in subfolders:
        subfolder_path = os.path.join(base_dir, subfolder)

        # 确定常规输出路径
        if custom_output_dir:
            output_dir = os.path.join(custom_output_dir, subfolder)
        else:
            output_dir = os.path.join(subfolder_path, "output")

        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        # 传递 eval_flat_dir 到处理函数
        process_point_cloud_data(subfolder_path, output_dir, subfolder, voxel_size, minPoints, min_r, max_r,
                                 maxIteration, threshold, visualization, statistical_filter, noise_sigma, outlier_ratio,
                                 extra_step_dir=eval_flat_dir) # <--- 传入参数


def process_point_cloud_data(subfolder_path, output_dir, subfolder_name, voxel_size, minPoints, min_r, max_r,
                             maxIteration, threshold, visualization, statistical_filter, noise_sigma, outlier_ratio,
                             extra_step_dir=None):
    """
    处理给定文件夹下的点云数据（cylinder和prism）并保存结果。
    :param subfolder_path: 当前子文件夹路径
    :param output_dir: 输出结果目录
    :param subfolder_name: 子文件夹的名字，用于输出文件命名
    """
    cylinder_dir_path = os.path.join(subfolder_path, 'cylinder')
    prism_dir_path = os.path.join(subfolder_path, 'prism')
    cone_dir_path = os.path.join(subfolder_path, 'cone')
    torus_dir_path = os.path.join(subfolder_path, 'torus')
    sphere_dir_path = os.path.join(subfolder_path, 'sphere')

    cylinder_models = []
    prism_models = []
    cone_models = []
    torus_models = []
    sphere_models = []

    all_models = []

    time_start = time.time()
    try:
        # 计算零部件的特征参数
        if os.path.exists(cylinder_dir_path):
            # print(f"开始处理{cylinder_dir_path}文件")
            # cylinder_models = cylinder_feature_exact(cylinder_dir_path, voxel_size=voxel_size, minPoints=2*minPoints,
            #                                             min_r=min_r, max_r=max_r, maxIteration=maxIteration,
            #                                             threshold=threshold, visualization=visualization,
            #                                             noise_level=noise_sigma, outlier_ratio=outlier_ratio)  # 配置为需要的参数

            cylinder_models = cylinder_qransac_feature_exact(cylinder_dir_path, voxel_size=voxel_size, minPoints=2*minPoints,
                                                        min_r=min_r, max_r=max_r, maxIteration=maxIteration,
                                                        threshold=threshold, visualization=visualization,
                                                        noise_level=noise_sigma, outlier_ratio=outlier_ratio)
        if os.path.exists(prism_dir_path):
            # print(f"开始处理{prism_dir_path}文件")
            prism_models = prism_feature_exact(prism_dir_path, voxel_size=voxel_size, minPoints=minPoints,
                                                threshold=threshold, maxIteration=maxIteration, remove_threshold=threshold,
                                                visualization=visualization, statistical_filter=statistical_filter,
                                                noise_level=noise_sigma, outlier_ratio=outlier_ratio)

        if os.path.exists(cone_dir_path):
            # print(f"开始处理{cone_dir_path}文件")
            # cone_models = cone_feature_exact(cone_dir_path, voxel_size=voxel_size, sigma=10*threshold,
            #                                 cone_iter=maxIteration, threshold=threshold, visualization=visualization,
            #                                 noise_level=noise_sigma, outlier_ratio=outlier_ratio)

            cone_models = cone_qransac_feature_exact(cone_dir_path, voxel_size=voxel_size, sigma=10*threshold,
                                                    cone_iter=maxIteration, threshold=threshold,
                                                    visualization=visualization, noise_level=noise_sigma, outlier_ratio=outlier_ratio)

        if os.path.exists(torus_dir_path):
            # print(f"开始处理{torus_dir_path}文件")
            # torus_models = torus_feature_exact(torus_dir_path, voxel_size=voxel_size, threshold=threshold,
            #                                     max_iterations=maxIteration, num_planes=100, visualization=visualization,
            #                                     noise_level=noise_sigma, outlier_ratio=outlier_ratio)

            torus_models = torus_feature_exact_lsfit(torus_dir_path, voxel_size=voxel_size, threshold=threshold,
                                                    max_iterations=maxIteration, num_planes=100, visualization=visualization,
                                                    noise_level=noise_sigma, outlier_ratio=outlier_ratio)

        if os.path.exists(sphere_dir_path):
            # print(f"开始处理{sphere_dir_path}文件")
            sphere_models = sphere_feature_exact(sphere_dir_path, voxel_size=voxel_size, threshold=threshold,
                                                    max_iterations=maxIteration, visualization=visualization,
                                                    noise_level=noise_sigma, outlier_ratio=outlier_ratio)

        if (not os.path.exists(cylinder_dir_path)) and (not os.path.exists(prism_dir_path)) and (not os.path.exists(cone_dir_path)) and \
                (not os.path.exists(torus_dir_path)) and (not os.path.exists(sphere_dir_path)):
            print(f"未找到点云{subfolder_name}文件")

        # =========================================================
        # NEW: 全局几何约束优化 (Global Geometric Optimization)
        # =========================================================
        # 1. 收集所有待优化的模型引用
        # 用于自适应语义膨胀
        min_bound = np.array([np.inf, np.inf, np.inf])
        max_bound = np.array([-np.inf, -np.inf, -np.inf])
        has_valid_pcd = False
        # 注意：这里存的是对象引用，修改 all_models 里的元素，
        # 原始列表 cylinder_models 等也会同步更新，因为它们指向同一个内存地址。
        all_models.extend(cylinder_models)
        all_models.extend(prism_models)
        all_models.extend(cone_models)
        all_models.extend(torus_models)
        # sphere_models 通常不参与共轴优化，除非有特殊约束

        for model in all_models:
            if model.data is not None:
                try:
                    pcd_min = model.data.get_min_bound()
                    pcd_max = model.data.get_max_bound()
                    min_bound = np.minimum(min_bound, pcd_min)
                    max_bound = np.maximum(max_bound, pcd_max)
                    has_valid_pcd = True
                except: pass

        if has_valid_pcd:
            scene_scale = np.linalg.norm(max_bound - min_bound)
            print(f"计算得全局场景尺度 (Diagonal): {scene_scale:.2f} mm")
        else:
            scene_scale = 100.0 # 默认值
            print("无法计算场景尺度，使用默认值 100.0")

        # 2. 实例化优化器
        # 方案 A: 使用自适应阈值 (推荐) -> 自动计算包围盒大小，取1%作为偏差允许值
        optimizer = GO.GeometricConstraintOptimizer(
            use_adaptive=True,
            scale_ratio=0.01,   # 1% 的包围盒对角线
            angle_threshold=5.0 # 5度以内视为共轴
        )

        # 方案 B: 强制使用固定阈值 (如果需要对比实验)
        # optimizer = GO.GeometricConstraintOptimizer(
        #     use_adaptive=False,
        #     base_dist_threshold=2.0, # 固定 2mm
        #     angle_threshold=5.0
        # )

        # # 3. 执行全局几何优化
        optimizer.optimize_opt(all_models)  # TODO:全局几何优化

        # 4. 准备数据导出 Excel (Excel Export)
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)

        output_file_path = os.path.join(output_dir, subfolder_name + ".xlsx")

        wb = Workbook()
        ws = wb.active
        ws.title = "PartFeatures"
        attributes_to_write = ['type', 'name', 'axis_vector', 'bottom_center', 'top_center', 'side_plane_length',
                            'side_plane_width', 'radius', 'height', 'length', 'width', 'side_n', 'point_on_axis',
                            'prism_type', 'topology', 'cone_vertex', 'cone_angle', 'cone_r_top', 'torus_minor_r',
                            'bottom_visible', 'top_visible']
        ws.append(attributes_to_write)

        # 【关键修复点】：初始化内存字典
        data_for_reconstruction = {attr: [] for attr in attributes_to_write}

        # 将 Sphere 加回列表以便导出(如果之前没加)
        export_models = all_models + sphere_models

        for model in export_models:
            row_data = []
            for attr in attributes_to_write:
                val = getattr(model, attr)

                # 1. 写入 Excel 行数据 (转换为字符串)
                row_data.append(str(val) if val is not None else '')

                # 2. 写入 内存字典 (保持原始数据类型，供 reverse_modeling 直接使用)
                #    注意：这里不需要转字符串，直接存 numpy array 或 float，
                #    因为我们修改后的 reverse_modeling.py 里的 ensure_array 能处理原始类型
                data_for_reconstruction[attr].append(val)

            ws.append(row_data)

        # 调整 Excel 列宽
        for column_cells in ws.columns:
            length = max(len(str(cell.value)) for cell in column_cells)
            ws.column_dimensions[column_cells[0].column_letter].width = length + 2

        wb.save(output_file_path)
        print(f"Excel文件已保存到 {output_file_path}")

        # === 5. 调用重建模块 (传入 scene_scale 和 膨胀配置) ===
        try:
            # 复用内存中的字典，无需重读 Excel，但要加上 scene_scale
            Nx.reconstruct_and_export(
                data_dict=data_for_reconstruction,
                output_dir=output_dir,
                file_name=subfolder_name,
                fuzzy_value=threshold,
                save_stl=True,
                visualization=False,
                # 新增配置
                use_expansion=True,           # TODO :开启VEE语义膨胀
                extra_step_dir=extra_step_dir  # <--- 传入统一文件夹路径
            )
        except Exception as e:
            print(f"重建出错: {e}")
            import traceback
            traceback.print_exc()

        print(f"处理完成：{subfolder_name}")
        print(f"总耗时: {time.time() - time_start:.2f} 秒")

    except Exception as e:
        print(f"处理{subfolder_name}出错，{e}")

    finally:
        # === 新增：强制清理内存 ===
        # 清空列表引用
        del cylinder_models, prism_models, cone_models, torus_models
        del all_models
        # 强制垃圾回收
        gc.collect()
        print(f"[System] 内存清理完成")
