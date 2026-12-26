import open3d as o3d
import numpy as np
import pyransac3d as pyrsc
import random
import prism_extraction.prsim_extraction as pf_full
from scipy.optimize import least_squares

class CylinderModel:
    def __init__(self):
        self.point = None  # 轴线上的一点
        self.direction = None  # 轴线方向向量
        self.radius = None  # 圆柱半径
        self.height = None  # 圆柱高度


def estimate_normals(pcd, k_neighbors, visualization):
    if visualization:
        o3d.visualization.draw_geometries([pcd])
    # 1. 估计法线
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=k_neighbors))

    # 2. 核心修改：将法线统一指向质心外部 (对于圆柱/棱柱效果极佳)
    # 这样能保证所有法线一致朝外，满足 RANSAC 数学公式的假设
    pcd.orient_normals_towards_camera_location(camera_location=pcd.get_center())

    # 注意：orient_normals_towards... 实际上是让法线指向 camera。
    # 如果要朝外，且 camera 在中心，法线会指向中心（朝内）。
    # 为了朝外，我们需要反转法线，或者后续计算时统一处理。
    # 这里我们使用 orient_normals_consistent_tangent_plane 作为基础，
    # 但由于它不稳定，我们加一个更强的约束：

    # 方案 B：还是用 MST，但是参数调大一点
    pcd.orient_normals_consistent_tangent_plane(k_neighbors)

    # 检查并统一翻转：随机抽样点，如果法线指向中心，则整体翻转
    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)
    center = pcd.get_center()

    # 向量：中心 -> 点
    vecs = points - center
    # 检查法线与（点-心）向量的点积。如果大部分 < 0，说明法线朝内。
    dot_prods = np.sum(vecs * normals, axis=1)
    if np.mean(dot_prods) < 0:
        # print("  [Info] 检测到法线朝内，正在翻转...")
        pcd.normals = o3d.utility.Vector3dVector(-normals)

    if visualization:
        o3d.visualization.draw_geometries([pcd], point_show_normal=True, window_name="Normals Check")


def plane_ransac_fit(pcd, threshold, maxIteration, visualization, minPoints):
    """

    :param pcd: 点云数据
    :return: 底面空间标准方程参数（RANSAC法）
    """
    center = pcd.get_center()
    points = np.asarray(pcd.points)
    plane_params = []
    # --------------------RANSAC平面拟合----------------------------
    plano1 = pyrsc.Plane()
    # best_eq：平面方程的系数A、B、C、D，best_inliers：内点，
    # thresh距离阈值， maxIteration：迭代次数
    best_eq, best_inliers = plano1.fit(points, thresh=threshold, minPoints=minPoints, maxIteration=maxIteration)
    if len(best_inliers) >= minPoints:
        # print('内点个数：', len(best_inliers))
        # 侧面法线重定向，使法线指向外侧
        # norm_dot_to_plane = (np.array([0, 0, -best_eq[3]/(best_eq[2] + 1e-10)]) - np.array(center)).tolist()
        points_random = np.array(pcd.select_by_index(best_inliers).points)[0]
        norm_dot_to_plane = (points_random - np.array(center)).tolist()
        if np.dot(norm_dot_to_plane, np.matrix(best_eq[:3]).T) < 0:  # > 0时，使法向量指向棱柱内侧
            best_eq = (-1 * np.asarray(best_eq)).tolist()

        # print('平面模型系数为：', best_eq)
        plane_params.append(best_eq)
        # 获取位于最佳拟合平面上的点
        plane = pcd.select_by_index(best_inliers).paint_uniform_color([1, 0, 0])
        # 获取平面外的点云
        pcd = pcd.select_by_index(best_inliers, invert=True)

        if visualization:
            # o3d.visualization.draw_geometries([plane])
            # o3d.io.write_point_cloud('棱面.pcd', plane)
            # 获取平面点云的包围框
            pcd.paint_uniform_color([0.5, 0.5, 0.5])
            plane.paint_uniform_color([1.0, 0.0, 0.0])  # 红色
            try:
                obb = plane.get_oriented_bounding_box()
                obb.color = [0, 0, 1]
                aabb = plane.get_axis_aligned_bounding_box()
                aabb.color = [0, 1, 0]
                o3d.visualization.draw_geometries([pcd, plane, obb, aabb])
            except:
                aabb = plane.get_axis_aligned_bounding_box()
                aabb.color = [0, 1, 0]
                o3d.visualization.draw_geometries([pcd, plane, aabb])
            # o3d.io.write_point_cloud('not_plane.pcd', not_plane)

    return plane_params, pcd


def normals_define(pcd, k=10, visualization=True):
    # k_num = k  # 邻近点数，用于计算法向量
    # if not pcd.has_normals():
    estimate_normals(pcd, k, visualization=visualization)  # 重定义模型的法向量


def has_base_plane_by_parallel_normals(points, normals, axis_direction, threshold=0.9, min_count_ratio=0.1):
    """
    判断点云是否存在底面或顶面特征
    :param points: 点云数据，形状为 (N, 3)
    :param normals: 法向量数组，形状为 (N, 3)
    :param axis_direction: 圆柱的轴线方向
    :param threshold: 法向量与轴线方向夹角的余弦值阈值（接近 0° 或 180°）
    :param min_count_ratio: 判断底面或顶面的法向量数量比例阈值
    :return: 是否存在底面或顶面
    """
    # 计算法向量与轴线方向的夹角余弦值
    dot_products = np.abs(np.dot(normals, axis_direction))  # 取绝对值，考虑平行方向

    # 判断是否接近平行（夹角接近 0° 或 180°）
    parallel_count = np.sum(dot_products > threshold)

    # 判断平行法向量是否占比达到阈值
    return parallel_count / len(points) > min_count_ratio


def has_base_plane_by_parallel_normals2(points, normals, axis_direction, threshold=5, min_count_ratio=0.1):
    """
    判断点云是否存在底面或顶面特征
    :param points: 点云数据，形状为 (N, 3)
    :param normals: 法向量数组，形状为 (N, 3)
    :param axis_direction: 圆柱的轴线方向
    :param threshold: 法向量与轴线方向夹角的余弦值阈值（接近 0° 或 180°）
    :param min_count_ratio: 判断底面或顶面的法向量数量比例阈值
    :return: 是否存在底面或顶面
    """
    parallel_count = 0
    for normal in normals:
        # 计算法向量与轴线方向的夹角余弦值
        angle = np.degrees(pf_full.calculate_plane_normal_angle(normal, axis_direction))
        # 判断是否接近平行（夹角接近 0° 或 180°）
        if abs(angle - 180) < threshold or abs(angle) < threshold:
            parallel_count += 1

    # 判断平行法向量是否占比达到阈值
    return parallel_count / len(points) > min_count_ratio

def fit_cylinder_via_plane_projection(pcd, threshold=0.5, max_r=None, visualization=False):
    """
    针对扁平/残缺圆柱的优化策略：
    1. 提取主平面确定轴向。
    2. 提取平面边缘点或侧面点。
    3. 利用点+法向约束进行2D圆拟合 (抗残缺)。
    """
    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)
    if len(points) < 50: return None

    # 1. 拟合主平面
    plane_model = pyrsc.Plane()
    # 稍微放宽 minPoints 以适应残缺底面
    best_eq, inliers = plane_model.fit(points, thresh=threshold, minPoints=int(len(points)*0.15))

    if len(inliers) < len(points) * 0.1:
        return None

    # 轴向（单位化）
    normal = np.array(best_eq[:3])
    normal = normal / np.linalg.norm(normal)

    # 2. 构建 UV 坐标系
    if np.abs(normal[2]) < 0.9:
        u_axis = np.cross(normal, np.array([0, 0, 1]))
    else:
        u_axis = np.cross(normal, np.array([0, 1, 0]))
    u_axis = u_axis / np.linalg.norm(u_axis)
    v_axis = np.cross(normal, u_axis)

    # 3. 提取候选侧面点/边缘点
    # 策略：
    # A. 距离平面较远的点（真正的侧面点）
    # B. 如果侧面点太少（极扁），提取平面内点的边缘（Boundary）

    dists = np.abs(np.dot(points, normal) + best_eq[3])
    # 侧面点：距离平面 > 阈值
    side_mask = dists > threshold * 2.0

    # 投影准备
    candidate_points = None
    candidate_normals = None

    if np.sum(side_mask) > 30:
        # 情况A: 有足够的侧面点
        candidate_points = points[side_mask]
        candidate_normals = normals[side_mask]
    else:
        # 情况B: 极扁，几乎无侧面。需要提取平面内点的边缘。
        # 简单方法：将平面点投影到2D，计算凸包或边缘密度？
        # 这里为了鲁棒性，仍然尝试用所有点投影，依靠法向一致性来筛选
        print("  [策略] 侧面点稀缺，尝试全投影拟合...")
        candidate_points = points
        candidate_normals = normals

    # 投影到 2D (u, v)
    # P_uv = P . axis
    u_coords = np.dot(candidate_points, u_axis)
    v_coords = np.dot(candidate_points, v_axis)
    uv_points = np.column_stack((u_coords, v_coords))

    # 投影法向量到 2D (关键！)
    # N_uv = N . axis
    nu_coords = np.dot(candidate_normals, u_axis)
    nv_coords = np.dot(candidate_normals, v_axis)
    uv_normals = np.column_stack((nu_coords, nv_coords))

    # 归一化 2D 法向量 (过滤掉垂直于平面的法向，那些是底面内部点)
    norms = np.linalg.norm(uv_normals, axis=1)
    valid_norm_mask = norms > 0.5 # 投影后法向长度足够，说明原法向主要在径向

    if np.sum(valid_norm_mask) < 20:
        return None # 没有有效的径向法向量（全是平面点）

    final_uv = uv_points[valid_norm_mask]
    final_uv_norm = uv_normals[valid_norm_mask]
    # 再次归一化 2D 法向
    final_uv_norm = final_uv_norm / np.linalg.norm(final_uv_norm, axis=1)[:, np.newaxis]

    # 4. 带法向约束的 2D 圆拟合 (RANSAC)
    def fit_circle_2d_with_normals(pts, nrms, iterations=1000, thresh=threshold):
        best_c = None
        best_r = 0
        best_score = 0
        n_pts = len(pts)

        for _ in range(iterations):
            # 随机采样 1 个点 + 法向 (一点定圆法? 不，至少两点)
            # 或者：利用法向交点投票。
            # 简单 RANSAC：随机选 2 个点
            idx = np.random.choice(n_pts, 2, replace=False)
            p1, p2 = pts[idx]
            n1, n2 = nrms[idx]

            # 求解圆心：圆心必然在 p1+t*n1 和 p2+k*n2 的交点上 (或者垂直平分线)
            # 更准的方法：圆心在 (p1, n1) 定义的直线上。
            # 直线1: p1 + t * n1
            # 直线2: p2 + k * n2
            # 求交点 C

            # 求解线性方程: p1 + t*n1 = p2 + k*n2  =>  t*n1 - k*n2 = p2 - p1
            # A = [n1, -n2]
            A = np.column_stack((n1, -n2))
            b_vec = p2 - p1
            try:
                # 最小二乘解 (因为可能不严格相交)
                x, res, _, _ = np.linalg.lstsq(A, b_vec, rcond=None)
                t_sol = x[0]
                center = p1 + t_sol * n1
            except:
                continue

            radius = np.linalg.norm(center - p1)

            if max_r and radius > max_r: continue
            if radius < 1e-3: continue

            # 验证：计算内点
            # 约束1: 距离 (Distance)
            dists = np.abs(np.linalg.norm(pts - center, axis=1) - radius)
            dist_mask = dists < thresh

            # 约束2: 法向 (Normal Consistency)
            # 点到圆心的向量 v = (P - C) / R
            # v 应该与 n 平行 (dot > 0.9)
            vecs = pts - center
            vecs = vecs / (np.linalg.norm(vecs, axis=1)[:, np.newaxis] + 1e-9)
            dots = np.sum(vecs * nrms, axis=1) # 点积
            # 注意方向：如果是外法向，dot~1；内法向，dot~-1。取绝对值
            norm_mask = np.abs(dots) > 0.8

            inliers = dist_mask & norm_mask
            score = np.sum(inliers)

            if score > best_score:
                best_score = score
                best_c = center
                best_r = radius

        return best_c, best_r, best_score

    center_2d, radius, score = fit_circle_2d_with_normals(final_uv, final_uv_norm, iterations=500)

    # 5. 熔断机制
    if center_2d is None: return None

    # 比例检查：如果是真正的圆柱，大部分有效的径向点都应该在圆上
    ratio = score / len(final_uv)
    if ratio < 0.4: # 阈值可以适当放宽，因为投影点可能包含很多噪声
        # print(f"  [策略] 圆度不足 (Ratio={ratio:.2f})，回退")
        return None

    print(f"  [策略] 扁平圆柱(带法向)提取成功: R={radius:.4f}, Score={ratio:.2f}")

    # 6. 还原 3D 参数
    axis_point_base = center_2d[0] * u_axis + center_2d[1] * v_axis
    h_projs = np.dot(points - axis_point_base, normal)
    h_mid = (np.max(h_projs) + np.min(h_projs)) / 2.0
    final_point = axis_point_base + h_mid * normal

    model = CylinderModel()
    model.point = final_point
    model.direction = normal
    model.radius = radius

    return model

def fit_cylinder_ransac(pcd, sigma=0.05, min_r=0.0, max_r=50.0, sample_num=2, maxIteration=1000, visualization=True, normal_weight=0.1):
    """
    改进版圆柱RANSAC拟合
    :param normal_weight: 法向量垂直度阈值 (0.0~1.0). 0.1 表示允许法向量与垂直面有 acos(0.1) ≈ 84度的偏差，
                          或者理解为法向量在轴线上的投影分量绝对值必须小于0.1。
                          值越小，对法向垂直要求越严格，能更好剔除底面。
    """

    # 确保有法向量
    if not pcd.has_normals():
        pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamHybrid(radius=sigma*2, max_nn=30))

    points = np.asarray(pcd.points)
    normals = np.asarray(pcd.normals)
    nums = points.shape[0]

    best_score = -1
    best_model = CylinderModel()
    best_inliers = []

    # 1. RANSAC 迭代寻找最佳粗略模型
    for i in range(maxIteration):
        # 随机采样
        idx = np.random.choice(nums, sample_num, replace=False)
        p1, p2 = points[idx[0]], points[idx[1]]
        n1, n2 = normals[idx[0]], normals[idx[1]]

        # === 核心算法：两点+法向量求解圆柱轴线 ===
        # 求解逻辑：寻找一条线，使得 p1+k1*n1 和 p2+k2*n2 都落在线上（理想情况）
        # 或者寻找轴线方向 line_dir，使得 n1 垂直 line_dir 且 n2 垂直 line_dir

        # 方法A: 叉乘法 (更适合圆柱，因为法向量都垂直于轴线)
        # 理想情况下，n1 和 n2 应该都垂直于轴线。因此轴线方向大约是 n1 x n2
        # 但如果采样的两点位于同一母线上，n1平行n2，叉积为0，无法确定。
        # 这里保留你原本的数学解法，它处理了更通用的情况
        w = n1 + p1 - p2
        a = np.dot(n1, n1)
        b = np.dot(n1, n2)
        c = np.dot(n2, n2)
        d = np.dot(n1, w)
        e = np.dot(n2, w)
        denominator = a * c - b * b

        if abs(denominator) < 1e-6: continue # 平行或退化

        sc = (b * e - c * d) / denominator
        tc = (a * e - b * d) / denominator

        line_pt = p1 + n1 + sc * n1
        line_dir = p2 + tc * n2 - line_pt

        norm_len = np.linalg.norm(line_dir)
        if norm_len < 1e-6: continue
        line_dir /= norm_len

        # 计算半径: p1 到轴线的距离
        vec = p1 - line_pt
        radius = np.linalg.norm(np.cross(vec, line_dir))

        if radius < min_r or radius > max_r:
            continue

        # === 2. 快速验证与评分 (Vectorized) ===
        # 计算所有点到轴线的距离
        # vec_all = P - line_pt
        # dist = || vec_all x line_dir ||
        vec_all = points - line_pt
        cross_prod = np.cross(vec_all, line_dir)
        dists = np.linalg.norm(cross_prod, axis=1)

        # === 关键改进 1: 法向量约束 ===
        # 圆柱侧面点的法向量应该垂直于轴线 -> dot(normal, axis) ≈ 0
        normal_dots = np.abs(np.dot(normals, line_dir))

        # 内点条件：
        # 1. 距离在半径误差范围内
        # 2. 法向量垂直于轴线 (排除底面/顶面)
        inlier_mask = (np.abs(dists - radius) < sigma) & (normal_dots < normal_weight)

        current_score = np.sum(inlier_mask)

        if current_score > best_score:
            best_score = current_score
            best_model.point = line_pt
            best_model.direction = line_dir
            best_model.radius = radius
            best_inliers = inlier_mask

    print(f'RANSAC 初步内点个数：{best_score}')

    # 如果没有找到合适的模型，返回None或空模型
    if best_score < 3:
        print("未找到合适的圆柱模型")
        return best_model

    # === 关键改进 2: 最小二乘优化 (Least Squares Refinement) ===
    # 使用RANSAC找到的内点，进行非线性优化，得到高精度参数
    print("正在进行最小二乘优化...")

    # 提取内点
    inlier_points = points[best_inliers]

    # 优化目标函数：最小化 (点到轴距离 - 半径)^2
    def cylinder_loss(params, pts):
        # params: [cx, cy, cz, dx, dy, dz, r]
        # 但为了约束方向向量模长为1，通常使用稍微不同的参数化，或者在loss里归一化
        cx, cy, cz, dx, dy, dz, r = params
        axis_pt = np.array([cx, cy, cz])
        axis_dir = np.array([dx, dy, dz])
        axis_dir = axis_dir / (np.linalg.norm(axis_dir) + 1e-9) # 归一化

        vecs = pts - axis_pt
        cross_p = np.cross(vecs, axis_dir)
        dists = np.linalg.norm(cross_p, axis=1)
        return dists - r

    # 初始参数
    x0 = np.concatenate([best_model.point, best_model.direction, [best_model.radius]])

    # 执行优化
    try:
        res = least_squares(cylinder_loss, x0, args=(inlier_points,),
                            loss='soft_l1', f_scale=sigma) # soft_l1 对残余噪声鲁棒

        # 更新模型参数
        opt_params = res.x
        best_model.point = opt_params[0:3]
        best_model.direction = opt_params[3:6] / np.linalg.norm(opt_params[3:6])
        best_model.radius = abs(opt_params[6]) # 半径必须为正

        print(f"优化后半径: {x0[6]:.4f} -> {best_model.radius:.4f}")
    except Exception as e:
        print(f"优化失败，使用RANSAC结果: {e}")

    # 可视化 (可选)
    if visualization:
        # 画出内点
        inlier_pcd = pcd.select_by_index(np.where(best_inliers)[0])
        inlier_pcd.paint_uniform_color([1, 0, 0]) # 红色为侧面内点
        outlier_pcd = pcd.select_by_index(np.where(best_inliers)[0], invert=True)
        outlier_pcd.paint_uniform_color([0.8, 0.8, 0.8]) # 灰色为底面或其他噪声

        # 画轴线
        line_points = [best_model.point - best_model.direction * 50,
                       best_model.point + best_model.direction * 50]
        lines = [[0, 1]]
        line_set = o3d.geometry.LineSet(
            points=o3d.utility.Vector3dVector(line_points),
            lines=o3d.utility.Vector2iVector(lines),
        )
        line_set.paint_uniform_color([0, 0, 1])

        o3d.visualization.draw_geometries([inlier_pcd, outlier_pcd, line_set], window_name="Refined Cylinder Fit")

    return best_model


def visualize_cylinder(pcd, center, direction, radius, coordinate_frame_size=1, model_height=40):
    # 可视化原始点云
    pcd.paint_uniform_color([1, 0, 0])

    # 创建一个坐标系
    coordinate_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=coordinate_frame_size, origin=[0, 0, 0])

    # 创建拟合的圆柱几何体用于可视化
    # height = 2 * np.max(np.linalg.norm(np.asarray(pcd.points) - center, axis=1))
    cylinder = o3d.geometry.TriangleMesh.create_cylinder(radius=radius, height=model_height)
    cylinder.paint_uniform_color([0, 1, 0])

    # 旋转圆柱以匹配拟合的轴线
    direction = np.array(direction)
    direction = direction / np.linalg.norm(direction)
    z_axis = np.array([0, 0, 1])
    v = np.cross(z_axis, direction)
    s = np.linalg.norm(v)
    c = np.dot(z_axis, direction)
    vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
    R = np.eye(3) + vx + vx @ vx * ((1 - c) / (s ** 2))

    cylinder.rotate(R, center=(0, 0, 0))
    cylinder.translate(center)

    # 可视化
    o3d.visualization.draw_geometries([pcd, cylinder, coordinate_frame])


def fit_axis_from_feature_points(feature_points):
    """
    从特征点拟合中心轴向量 (修正版：针对圆柱整体点云取最大主成分)
    """
    points = np.asarray(feature_points, dtype=np.float64)

    # 1. 检查数据有效性
    if points.shape[0] < 3 or not np.all(np.isfinite(points)):
        return np.array([0.0, 0.0, 1.0])

    # 计算轴向不需要几万个点，几千个足够了，且能避免潜在的大矩阵计算风险
    if points.shape[0] > 5000:
        # 随机选择 5000 个点
        idx = np.random.choice(points.shape[0], 5000, replace=False)
        points = points[idx]

    try:
        # 2. 计算协方差矩阵 (3x3)
        # 关键修复：使用 rowvar=False，确保每一列代表一个变量(x,y,z)，每一行代表一个观测(点)
        # 这样生成的 cov_matrix 形状必定是 (3, 3)
        mean = np.mean(points, axis=0)
        centered_points = points - mean

        # 方法 A: 使用 numpy 的 cov 函数 (最安全)
        cov_matrix = np.cov(centered_points, rowvar=False)

        # 方法 B: 手动计算 (如果您之前用的是 dot，请确保 T 在前面)
        # cov_matrix = np.dot(centered_points.T, centered_points) / (points.shape[0] - 1)

        # 3. 特征值分解 (eigh 专门用于对称矩阵)
        eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

        # 4. 提取最大特征值对应的特征向量
        # 对于圆柱整体点云，方差最大的方向(最大特征值)是轴线方向
        # eigh 返回特征值从小到大排列，所以取最后一个 (-1)
        axis_vector = eigenvectors[:, -1] # 也就是最大特征值对应的向量

        # 5. 归一化与校验
        norm = np.linalg.norm(axis_vector)
        if norm < 1e-6:
            return np.array([0.0, 0.0, 1.0])

        return axis_vector / norm

    except Exception as e:
        print(f"  [Warning] PCA轴向拟合失败: {e}")
        return np.array([0.0, 0.0, 1.0])


def project_points_to_axis(points, axis_point, axis_vector):
    """
    投影点云到给定的中心轴上，并返回投影点。
    :param points: (N, 3) 点云数组
    :param axis_point: (3,) 中心轴上的一个点
    :param axis_vector: (3,) 中心轴的单位向量
    :return: (N, 3) 投影点的坐标
    """
    # 确保axis_vector是单位向量
    axis_vector = axis_vector / np.linalg.norm(axis_vector)

    # 计算每个点到中心轴的投影
    # points - axis_point 形状为 (N, 3), axis_vector 形状为 (3,)
    projection_directions = axis_vector * np.dot(points - axis_point, axis_vector)[:, np.newaxis]
    projections = axis_point + projection_directions

    return projections


def dis_points(p1, p2):
    x1, y1, z1 = p1
    x2, y2, z2 = p2
    return np.sqrt((x1 - x2)**2 + (y1 - y2)**2 + (z1 - z2)**2)


def compute_base_and_top_centers(points, axis_point, axis_vector):
    """
    计算模型底面和顶面中心点坐标。
    :param points: (N, 3) 纯侧面模型点云数据
    :param axis_point: (3,) 中心轴上的一个点
    :param axis_vector: (3,) 中心轴的单位向量
    :return: (3,) 底面中心点坐标, (3,) 顶面中心点坐标
    """
    # 投影点云到中心轴
    projections = project_points_to_axis(points, axis_point, axis_vector)

    # 计算所有投影点的平均值
    average_projection = np.mean(projections, axis=0)
    # print("投影点平均值", average_projection)

    # 分离位于平均投影点上方和下方的投影点
    above_projections = projections[np.dot(projections - average_projection, axis_vector) > 0]
    # print("投影点上方", above_projections[:5])
    below_projections = projections[np.dot(projections - average_projection, axis_vector) < 0]
    # print("投影点下方", below_projections[:5])

    # 计算顶面中心点
    if len(above_projections) > 0:
        top_offset_distance = np.max(np.abs(np.dot(above_projections - average_projection, axis_vector)))
        # print("距顶面距离", top_offset_distance)
        top_center = average_projection + top_offset_distance * axis_vector
    else:
        top_center = None

    # 计算底面中心点
    if len(below_projections) > 0:
        base_offset_distance = np.max(np.abs(np.dot(below_projections - average_projection, axis_vector)))
        # print("距底面距离", base_offset_distance)
        base_center = average_projection - base_offset_distance * axis_vector
    else:
        base_center = None

    height = dis_points(base_center, top_center)

    return base_center, top_center, height




    # RANSAC拟合圆柱轴线不准确，有可能是点云法线没有重定向（没有统一指向内部或外部）！！！！！
    # RANSAC拟合圆柱轴线不准确，有可能是点云法线没有重定向（没有统一指向内部或外部）！！！！！
    # RANSAC拟合圆柱轴线不准确，有可能是点云法线没有重定向（没有统一指向内部或外部）！！！！！
    # RANSAC拟合圆柱轴线不准确，有可能是点云法线没有重定向（没有统一指向内部或外部）！！！！！
    # RANSAC拟合圆柱轴线不准确，有可能是点云法线没有重定向（没有统一指向内部或外部）！！！！！
