import numpy as np
from OCC.Core.Interface import Interface_Static
from OCC.Core.STEPControl import STEPControl_Writer
from OCC.Core._STEPControl import STEPControl_AsIs
from pyransac3d import Circle
import open3d as o3d
from sklearn.cluster import DBSCAN, KMeans

import numpy as np
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeTorus
from OCC.Core.gp import gp_Ax2, gp_Pnt, gp_Dir
from OCC.Display.SimpleGui import init_display
import matplotlib.pyplot as plt
from sklearn.preprocessing import StandardScaler
from scipy.spatial.distance import cdist

import cone_extraction.ransac_fit_cone as Cof


class TorusModel:
    def __init__(self):
        self.major_r = None  # 大圆半径
        self.minor_r = None  # 小圆半径
        self.center = None  # 圆环中心
        self.axis = None  # 圆环轴向量
        self.points = None  # 圆锥内点


# 定义一个函数来计算平面方程
def plane_equation_from_point_and_normal(point, normal):
    """
    计算通过给定点且具有给定法向量的平面方程。

    参数:
    point (tuple): 平面上的一点坐标 (x0, y0, z0)
    normal (tuple): 平面的法向量 (a, b, c)

    返回:
    tuple: 平面方程的系数 (a, b, c, d) 对应于 ax + by + cz + d = 0
    """
    x0, y0, z0 = point
    a, b, c = normal
    d = - (a * x0 + b * y0 + c * z0)
    return (a, b, c, d)


# 定义一个函数来计算两个向量的叉积
def cross_product(v1, v2):
    return np.array([
        v1[1] * v2[2] - v1[2] * v2[1],
        v1[2] * v2[0] - v1[0] * v2[2],
        v1[0] * v2[1] - v1[1] * v2[0]
    ])


# 定义一个函数来生成一系列平行于给定方向向量的平面
def generate_parallel_planes(point, direction, num_planes=10):
    """
    生成通过给定点且平行于给定方向向量的平面系。

    参数:
    point (tuple): 平面上的一点坐标 (x0, y0, z0)
    direction (tuple): 方向向量 (a, b, c)
    num_planes (int): 要生成的平面数量

    返回:
    list: 包含每个平面方程系数的列表 [(a1, b1, c1, d1), ...]
    """
    x0, y0, z0 = point
    a, b, c = direction

    # 选择一个与direction向量正交的向量
    if c != 0:
        # 如果c不为0，我们可以选择(1, 0, 0)作为正交向量
        orthogonal_vector = np.array([1, 0, 0])
    elif b != 0:
        # 如果b不为0，我们可以选择(0, 0, 1)作为正交向量
        orthogonal_vector = np.array([0, 0, 1])
    else:
        # 如果a不为0，我们可以选择(0, 1, 0)作为正交向量
        orthogonal_vector = np.array([0, 1, 0])

    # 计算法向量
    normal_vector = cross_product(direction, orthogonal_vector)
    normal_vector = normal_vector / np.linalg.norm(normal_vector)  # 归一化法向量

    planes = []
    for i in range(num_planes):
        # 旋转normal_vector以生成不同的平面
        angle = (i + np.random.uniform(-1, 1)) * np.pi / num_planes
        rotation_matrix = np.array([
            [np.cos(angle), -np.sin(angle), 0],
            [np.sin(angle), np.cos(angle), 0],
            [0, 0, 1]
        ])
        rotated_normal = rotation_matrix @ normal_vector

        # 计算d值
        d = - (rotated_normal[0] * x0 + rotated_normal[1] * y0 + rotated_normal[2] * z0)

        # 添加到平面列表
        planes.append((rotated_normal[0], rotated_normal[1], rotated_normal[2], d))

    return planes


# 计算点到平面的距离
def point_to_plane_distance(point, plane):
    a, b, c, d = plane
    x, y, z = point
    distance = (a * x + b * y + c * z + d) / np.sqrt(a**2 + b**2 + c**2)
    return abs(distance)


def calculate_plane_normal_angle(plane1, plane2):
    """
    计算两个平面的法向量之间的夹角（弧度制）。
    :param plane1: 第一个平面的法向量元组，如 (A1, B1, C1)
    :param plane2: 第二个平面的法向量元组，如 (A2, B2, C2)
    :return: 两个法向量之间的夹角（弧度）
    """
    # 提取法向量
    n1 = np.array(plane1[:3])
    n2 = np.array(plane2[:3])
    # 计算点积
    dot_product = np.dot(n1, n2)
    # 计算各自模长
    magnitude_n1 = np.linalg.norm(n1)
    magnitude_n2 = np.linalg.norm(n2)
    # 计算夹角的余弦值
    cos_theta = dot_product / (magnitude_n1 * magnitude_n2)
    # 保证余弦值在有效范围内[-1, 1]，以防浮点误差
    cos_theta = max(min(cos_theta, 1), -1)
    # 计算并返回夹角（弧度）
    angle_rad = np.arccos(cos_theta)

    return angle_rad


# 提取平面上的点
def extract_points_on_plane(points, plane, threshold=0.1):
    """
    提取位于指定平面附近的点云。

    参数:
    points (np.ndarray): 点云数据，形状为 (N, 3)，其中 N 是点的数量。
    plane (tuple): 平面方程的系数 (a, b, c, d)。
    threshold (float): 距离阈值，用于确定点是否在平面上。

    返回:
    np.ndarray: 位于平面上或其附近的点云。
    """
    distances = np.array([point_to_plane_distance(point, plane) for point in points])
    on_plane_indices = np.where(distances < threshold)[0]
    on_plane_points = points[on_plane_indices]
    return on_plane_points


def fit_circle_ransac(points, thresh=0.1, max_iterations=1000):
    """
    使用RANSAC算法拟合三维圆。

    参数:
        points (numpy.ndarray): 三维点云数据，形状为(N, 3)。
        thresh (float): 距离阈值，用于判断点是否属于拟合的圆。
        max_iterations (int): RANSAC的最大迭代次数。

    返回:
        center (numpy.ndarray): 圆心坐标，形状为(3,)。
        radius (float): 圆的半径。
        normal (numpy.ndarray): 圆平面的法向量，形状为(3,)。
    """
    # 创建Circle对象
    circle = Circle()
    # 使用RANSAC进行拟合
    center, normal, radius, _ = circle.fit(points, thresh, max_iterations)
    return center, normal, radius


def dbscan_cluster(points, eps=0.1):
    """
    使用DBSCAN对点云进行聚类。

    参数:
    points (np.ndarray): 点云数据，形状为 (N, 3)，其中 N 是点的数量。
    eps (float): 邻域半径。
    min_samples (int): 成为核心对象所需的最小邻域样本数。

    返回:
    labels (np.ndarray): 每个点所属的簇标签。
    clusters (list of np.ndarray): 每个簇的点云。
    """
    scaler = StandardScaler()
    points_scaled = scaler.fit_transform(points)

    dbscan = DBSCAN(eps=0.6, min_samples=3).fit(points_scaled)
    labels = dbscan.labels_

    # === 还原原始聚类后的点 ===
    clusters = []

    for label in sorted(set(labels)):
        if label == -1:
            continue  # -1 是噪声点
        mask = labels == label
        clusters.append(points[mask])  # 用原始数据筛选

    # unique_labels = set(labels)
    # # 将点云按簇分组
    # clusters = [points[labels == label] for label in unique_labels if label != -1]

    return clusters


def visualize_circle(center, radius, normal):
    """
    可视化原始点云及拟合的圆。

    参数:
        pcd (o3d.geometry.PointCloud): 原始点云。
        center (numpy.ndarray): 圆心坐标。
        radius (float): 圆的半径。
        normal (numpy.ndarray): 圆平面的法向量。
    """
    # 创建一个表示圆的点云
    num_points = 100
    angles = np.linspace(0, 2 * np.pi, num_points)
    x = radius * np.cos(angles)
    y = radius * np.sin(angles)
    z = np.zeros_like(x)
    circle_points = np.vstack((x, y, z)).T

    # 计算旋转矩阵，将圆旋转到正确的平面
    z_axis = np.array([0, 0, 1])
    v = np.cross(z_axis, normal)
    s = np.linalg.norm(v)
    c = np.dot(z_axis, normal)
    if s < 1e-8:  # 如果法向量和z轴平行，则不需要旋转
        R = np.eye(3)
    else:
        vx = np.array([[0, -v[2], v[1]], [v[2], 0, -v[0]], [-v[1], v[0], 0]])
        R = np.eye(3) + vx + vx @ vx * ((1 - c) / (s ** 2))
    rotated_circle_points = (R @ circle_points.T).T + center

    # 创建圆的点云
    circle_pcd = o3d.geometry.PointCloud()
    circle_pcd.points = o3d.utility.Vector3dVector(rotated_circle_points)
    circle_pcd.paint_uniform_color([1, 0, 0])

    # 可视化
    o3d.visualization.draw_geometries([circle_pcd])


def fit_axis_from_pca(feature_points):
    """
    从特征点拟合中心轴向量。
    :param feature_points: numpy.ndarray 特征点
    :return: numpy.ndarray 中心轴向量
    """
    # 主成分分析
    mean = np.mean(feature_points, axis=0)
    centered_points = feature_points - mean
    cov_matrix = np.cov(centered_points, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)

    # 选取最小特征值对应的特征向量作为中心轴向量
    axis_vector = eigenvectors[:, np.argmin(eigenvalues)]
    return axis_vector


def ransac_fit_torus(pcd, distance_threshold, num_iterations, num_planes, visualization):
    model = TorusModel()

    torus_points = np.array(pcd.points)
    # # 使用RANSAC拟合平面
    # plane_model, inliers = pcd.segment_plane(distance_threshold=distance_threshold, ransac_n=3, num_iterations=num_iterations)
    # # 提取平面上的点
    # inlier_cloud = pcd.select_by_index(inliers)
    # outlier_cloud = pcd.select_by_index(inliers, invert=True)

    # if visualization:
    #     # 可视化
    #     # o3d.visualization.draw_geometries([inlier_cloud])
    #     inlier_cloud.paint_uniform_color([1, 0, 0])  # 红色显示内点
    #     o3d.visualization.draw_geometries([inlier_cloud, outlier_cloud])

    # # 计算包围盒中心作为主轴线参考点
    # aabb = pcd.get_axis_aligned_bounding_box()
    # center = aabb.get_center()
    # axis = plane_model[:3]

    # 计算包围盒中心作为主轴线参考点
    axis = fit_axis_from_pca(torus_points)
    center = np.mean(torus_points, axis=0)

    # 生成10个不同的平面
    planes = generate_parallel_planes(center, axis, num_planes=num_planes)  # 增大num_palnes，可提高精度

    circles_pcd = []
    circles_centers = []
    circles_radius = []
    clusters = []
    for i, plane in enumerate(planes):
        # 提取平面上的点
        on_plane_points = extract_points_on_plane(torus_points, plane, threshold=0.5)
        # if visualization:
        #     circle0_pcd = o3d.geometry.PointCloud()
        #     circle0_pcd.points = o3d.utility.Vector3dVector(on_plane_points)
        #     o3d.visualization.draw_geometries([circle0_pcd])
        if np.shape(on_plane_points)[0] > 3:
            clusters += dbscan_cluster(on_plane_points)
            # kmeans = KMeans(n_clusters=2, random_state=0).fit(on_plane_points)
            # clusters.append(on_plane_points[kmeans.labels_ == 0])
            # clusters.append(on_plane_points[kmeans.labels_ == 1])

    for cluster in clusters:
        circle_pcd = o3d.geometry.PointCloud()
        circle_pcd.points = o3d.utility.Vector3dVector(cluster)
        circle_center, circle_normal, circle_radius = fit_circle_ransac(cluster, thresh=0.01)
        # print("small circle center:", circle_center)
        # if visualization:
        #     o3d.visualization.draw_geometries([circle_pcd])
        circles_pcd.append(circle_pcd)
        circles_centers.append(circle_center)
        circles_radius.append(circle_radius)

        model.points = torus_points

    # 拟合大圆
    n = axis / np.linalg.norm(axis)
    # 构建局部二维坐标系：找到垂直于法向量的两个单位向量 u, v
    u = np.cross(n, np.array([1, 0, 0]))
    if np.linalg.norm(u) < 1e-6:
        u = np.cross(n, np.array([0, 1, 0]))
    u = u / np.linalg.norm(u)
    v = np.cross(n, u)
    # 将三维点投影到二维平面（u、v为基底）
    points_2d = []
    # plane_point = np.mean(circles_centers, axis=0)

    valid_centers = [
        np.asarray(c) for c in circles_centers
        if isinstance(c, (list, np.ndarray)) and np.asarray(c).shape == (3,)
    ]
    plane_point = np.mean(valid_centers, axis=0)

    print("plane_point", plane_point)
    for p in np.array(valid_centers):
        vec = p - plane_point
        x = np.dot(vec, u)
        y = np.dot(vec, v)
        points_2d.append([x, y])
    points_2d = np.array(points_2d)
    #  最小二乘拟合二维圆 (Ax^2 + Ay^2 + Bx + Cy + D = 0 转换成线性系统)
    x = points_2d[:, 0]
    y = points_2d[:, 1]
    A = np.c_[2 * x, 2 * y, np.ones_like(x)]
    b = x ** 2 + y ** 2
    sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
    cx, cy, c = sol
    big_circle_radius = np.sqrt(cx ** 2 + cy ** 2 + c)
    # 将圆心从二维坐标系映射回三维坐标系
    big_circle_center = plane_point + cx * u + cy * v
    small_circle_radius = np.mean(circles_radius)

    model.center = big_circle_center
    model.major_r = big_circle_radius
    model.minor_r = small_circle_radius
    model.axis = n

    if model is not None:
        return model
    else:
        print("未找到合适的圆环模型")
        return None


def pca_fit_torus(pcd, distance_threshold, num_iterations, num_planes, visualization, plane_thresh):
    model = TorusModel()

    if plane_thresh == 0:
        plane_thresh = 0.1
    torus_points = np.array(pcd.points)
    # # 使用RANSAC拟合平面
    # plane_model, inliers = pcd.segment_plane(distance_threshold=distance_threshold, ransac_n=3, num_iterations=num_iterations)
    # # 提取平面上的点
    # inlier_cloud = pcd.select_by_index(inliers)
    # outlier_cloud = pcd.select_by_index(inliers, invert=True)

    # torus_points = np.array(outlier_cloud.points)
    # if visualization:
    #     # 可视化
    #     o3d.visualization.draw_geometries([inlier_cloud])
    #     inlier_cloud.paint_uniform_color([1, 0, 0])  # 红色显示内点
    #     o3d.visualization.draw_geometries([outlier_cloud])

    # 计算包围盒中心作为主轴线参考点
    axis = fit_axis_from_pca(torus_points)
    center = np.mean(torus_points, axis=0)

    # 生成n个不同的平面
    planes = generate_parallel_planes(center, axis, num_planes=num_planes)  # 增大num_palnes，可提高精度

    circles_pcd = []
    circles_centers = []
    circles_radius = []
    clusters = []
    for i, plane in enumerate(planes):
        # 提取平面上的点
        on_plane_points = extract_points_on_plane(torus_points, plane, threshold=plane_thresh)
        # if visualization:
        #     circle0_pcd = o3d.geometry.PointCloud()
        #     circle0_pcd.points = o3d.utility.Vector3dVector(on_plane_points)
        #     o3d.visualization.draw_geometries([circle0_pcd])
        if np.shape(on_plane_points)[0] > 3:
            clusters += dbscan_cluster(on_plane_points)
            # kmeans = KMeans(n_clusters=2, random_state=0).fit(on_plane_points)
            # clusters.append(on_plane_points[kmeans.labels_ == 0])
            # clusters.append(on_plane_points[kmeans.labels_ == 1])

    # min_dis = np.inf
    # best_radius = None
    for i, cluster in enumerate(clusters):
        circle_pcd = o3d.geometry.PointCloud()
        circle_pcd.points = o3d.utility.Vector3dVector(cluster)
        circle_center, circle_normal, circle_radius = fit_circle_ransac(cluster, thresh=0.1)
        # print("small circle center:", circle_center)

        # if visualization:
        #     o3d.visualization.draw_geometries([circle_pcd])

        if len(circle_normal) > 0:
            angle = np.degrees(calculate_plane_normal_angle(axis, circle_normal))
            if abs(angle - 90) < 3.0:
                circles_pcd.append(circle_pcd)
                circles_centers.append(circle_center)
                circles_radius.append(circle_radius)

        # if len(circle_center) > 0:
        #     dis = np.linalg.norm(torus_points - circle_center, axis=1).mean() - circle_radius
        #     if dis < min_dis:
        #         print("min_dis:", min_dis)
        #         print("best_radius:", best_radius)
        #         min_dis = dis
        #         best_radius = circle_radius

    model.points = torus_points

    if len(circles_centers) > 0:
        # 拟合大圆
        n = axis / np.linalg.norm(axis)
        # 构建局部二维坐标系：找到垂直于法向量的两个单位向量 u, v
        u = np.cross(n, np.array([1, 0, 0]))
        if np.linalg.norm(u) < 1e-6:
            u = np.cross(n, np.array([0, 1, 0]))
        u = u / np.linalg.norm(u)
        v = np.cross(n, u)
        # 将三维点投影到二维平面（u、v为基底）
        points_2d = []
        # plane_point = np.mean(circles_centers, axis=0)

        valid_centers = [
            np.asarray(c) for c in circles_centers
            if isinstance(c, (list, np.ndarray)) and np.asarray(c).shape == (3,)
        ]

        # if len(valid_centers) > 1:
        plane_point = np.mean(valid_centers, axis=0)

        print("plane_point", plane_point)
        for p in np.array(valid_centers):
            vec = p - plane_point
            x = np.dot(vec, u)
            y = np.dot(vec, v)
            points_2d.append([x, y])
        points_2d = np.array(points_2d)
        #  最小二乘拟合二维圆 (Ax^2 + Ay^2 + Bx + Cy + D = 0 转换成线性系统)
        x = points_2d[:, 0]
        y = points_2d[:, 1]
        A = np.c_[2 * x, 2 * y, np.ones_like(x)]
        b = x ** 2 + y ** 2
        sol, _, _, _ = np.linalg.lstsq(A, b, rcond=None)
        cx, cy, c = sol
        big_circle_radius = np.sqrt(cx ** 2 + cy ** 2 + c)
        # 将圆心从二维坐标系映射回三维坐标系
        big_circle_center = plane_point + cx * u + cy * v
        small_circle_radius = np.mean(circles_radius)

        model.center = big_circle_center
        model.major_r = big_circle_radius
        model.minor_r = small_circle_radius
        # model.minor_r = best_radius
        model.axis = n

    else:
        return None

    if model is not None:
        return model
    else:
        print("未找到合适的圆环模型")
        return None

def _unit(v, eps=1e-12):
    n = np.linalg.norm(v)
    return v / n if n > eps else v * 0.0

def _make_basis_from_axis(a):
    w = _unit(a)
    # 选一个不平行的参考向量
    t = np.array([1.0, 0.0, 0.0])
    if abs(np.dot(w, t)) > 0.9:
        t = np.array([0.0, 1.0, 0.0])
    u = _unit(np.cross(t, w))
    v = _unit(np.cross(w, u))
    return u, v, w

def _fit_circle_2d(u, v):
    # 代数圆拟合：u^2+v^2 + A u + B v + C = 0
    u = np.asarray(u); v = np.asarray(v)
    A = np.c_[u, v, np.ones_like(u)]
    b = -(u*u + v*v)
    x, *_ = np.linalg.lstsq(A, b, rcond=None)
    Au, Bv, Cc = x
    cu, cv = -Au/2.0, -Bv/2.0
    r2 = cu*cu + cv*cv - Cc
    r = np.sqrt(max(r2, 1e-12))
    return cu, cv, r

def _torus_init_from_axis(P, a):
    # 给定轴a，估一个中心c，并在(ρ,z)拟合圆得到R,r初值，同时返回一个“轴好坏评分”
    P = np.asarray(P, float)
    a = _unit(a)
    u, v, w = _make_basis_from_axis(a)

    # 轴向投影
    s = P @ w
    s0 = np.mean(s)

    # 垂直投影求中心（对称假设）
    P_perp = P - np.outer(s, w)
    c_perp = P_perp.mean(axis=0)
    c = c_perp + s0 * w

    # 局部坐标
    X = P - c
    x = X @ u
    y = X @ v
    z = X @ w
    rho = np.sqrt(x*x + y*y)

    # (rho, z) 拟合圆 -> 圆心( Rc, zc ), 半径 r
    Rc, zc, r = _fit_circle_2d(rho, z)
    R = Rc
    # 把zc吸收到中心（沿w方向平移）
    c = c + zc * w

    # 评估残差：d = sqrt((rho-R)^2 + z^2) - r
    z2 = ( (P - c) @ w )
    X = P - c
    x = X @ u; y = X @ v; z = X @ w
    rho = np.sqrt(x*x + y*y)
    d = np.sqrt((rho - R)**2 + z**2) - r
    score = float(np.percentile(np.abs(d), 80))  # 越小越好（用p80更抗离群）
    return c, a, float(R), float(r), score

def fit_torus_axis(P, N=None, max_n=6000, seed=0,
                    huber_fscale=0.05, normal_w=0.3,
                    gap_ratio=0.1, max_iter=80):
    """
    P: (N,3) mm
    N: (N,3) normals（可选，但强烈建议传，会显著提升残缺情况下的轴稳定性）
    """
    model = TorusModel()
    P = np.asarray(P, float)
    if len(P) < 300:
        raise ValueError("Need >=300 points for robust torus fitting")

    rng = np.random.default_rng(seed)
    if len(P) > max_n:
        idx = rng.choice(len(P), size=max_n, replace=False)
        P_fit = P[idx]
        N_fit = None if N is None else np.asarray(N, float)[idx]
    else:
        P_fit = P
        N_fit = None if N is None else np.asarray(N, float)

    # PCA axis candidates
    c0 = P_fit.mean(0)
    X = P_fit - c0
    C = X.T @ X / len(X)
    w, V = np.linalg.eigh(C)
    a_pca = _unit(V[:, 0])  # min-var

    # 多起点：PCA + 三坐标轴
    axis_seeds = [a_pca, -a_pca,
                  np.array([1.0,0,0]), np.array([0,1.0,0]), np.array([0,0,1.0]),
                  np.array([-1.0,0,0]), np.array([0,-1.0,0]), np.array([0,0,-1.0])]

    # 先用(ρ,z)圆拟合选出“最像torus”的轴
    inits = []
    for a in axis_seeds:
        c, a, R, r, score = _torus_init_from_axis(P_fit, a)
        # 强制 ring torus：R >= r*(1+gap_ratio)
        if R <= r * (1.0 + gap_ratio):
            continue
        inits.append((score, c, a, R, r))

    if not inits:
        # 如果都被gap_ratio筛没了，说明数据真的很像R≈r（或点云不是ring torus）
        # 退一步：放宽gap_ratio
        for a in axis_seeds:
            c, a, R, r, score = _torus_init_from_axis(P_fit, a)
            inits.append((score, c, a, R, r))

    inits.sort(key=lambda t: t[0])
    best0 = inits[0]

    # ---- LM阶段：点到torus距离 + 法向一致性（可选） ----
    try:
        from scipy.optimize import least_squares
    except Exception as e:
        raise ImportError("need scipy: pip/conda install scipy") from e

    def pack(c, a, R, r):
        a = _unit(a)
        return np.array([c[0], c[1], c[2], a[0], a[1], a[2], R, r], float)

    def unpack(x):
        c = x[0:3]
        a = _unit(x[3:6])
        R = max(float(x[6]), 1e-6)
        r = max(float(x[7]), 1e-6)
        # ring约束：避免退化
        r = min(r, R / (1.0 + gap_ratio + 1e-9))
        return c, a, R, r

    def residual(x):
        c, a, R, r = unpack(x)
        u, v, w = _make_basis_from_axis(a)
        X = P_fit - c
        xx = X @ u
        yy = X @ v
        zz = X @ w
        rho = np.sqrt(xx*xx + yy*yy)
        d = np.sqrt((rho - R)**2 + zz**2) - r

        if N_fit is None or normal_w <= 0:
            return d

        # 预测法向（在局部坐标下）
        # implicit: F = (rho-R)^2 + z^2 - r^2
        # grad: [2*(rho-R)*x/rho, 2*(rho-R)*y/rho, 2*z]
        eps = 1e-9
        s = (rho - R)
        inv_rho = 1.0 / np.maximum(rho, eps)
        gx = 2.0 * s * xx * inv_rho
        gy = 2.0 * s * yy * inv_rho
        gz = 2.0 * zz
        g = np.stack([gx, gy, gz], axis=1)
        g = g / np.maximum(np.linalg.norm(g, axis=1, keepdims=True), eps)

        # 把观测法向也转到局部
        nL = np.stack([N_fit @ u, N_fit @ v, N_fit @ w], axis=1)
        nL = nL / np.maximum(np.linalg.norm(nL, axis=1, keepdims=True), eps)

        # 角度残差：1 - |dot|
        ang = 1.0 - np.abs(np.sum(g * nL, axis=1))
        return np.hstack([d, normal_w * ang])

    # 多起点LM，选最优
    best = None
    best_cost = np.inf
    for k in range(min(5, len(inits))):
        _, c_i, a_i, R_i, r_i = inits[k]
        x0 = pack(c_i, a_i, R_i, r_i)
        res = least_squares(residual, x0, loss="huber", f_scale=huber_fscale, max_nfev=max_iter)
        if res.cost < best_cost:
            best_cost = res.cost
            best = res

    c, a, R, r = unpack(best.x)

    # 最终统计（只用距离项统计）
    u, v, w = _make_basis_from_axis(a)
    X = P_fit - c
    xx = X @ u; yy = X @ v; zz = X @ w
    rho = np.sqrt(xx*xx + yy*yy)
    d = np.sqrt((rho - R)**2 + zz**2) - r

    model.axis = a
    model.center = c
    model.major_r = R
    model.minor_r = r

    # stats = {
    #     "rmse_mm": float(np.sqrt(np.mean(d*d))),
    #     "mean_mm": float(np.mean(d)),
    #     "median_mm": float(np.median(d)),
    #     "p95_abs_mm": float(np.percentile(np.abs(d), 95)),
    #     "R_mm": float(R),
    #     "r_mm": float(r),
    #     "success": bool(best.success),
    #     "n_used": int(len(P_fit)),
    # }
    return model

# 主函数
    # bottom_plane, pcd = Cof.plane_ransac_fit2(pcd=pcd, threshold=0.15, minPoints=1000,
    #                                           maxIteration=1000, visualization=visualization)
    # print("圆环底面参数", bottom_plane)

    # # model = ransac_fit_torus(pcd, distance_threshold=0.01, num_iterations=1000, num_planes=50,
    # #                          visualization=visualization)  # 0.001

    # model = pca_fit_torus(pcd, distance_threshold=0.01, num_iterations=1000, num_planes=50,
    #                       visualization=visualization, plane_thresh=voxel_size/2)  # 0.001

    # # 输出结果
    # # print(f"Big Circle Center: {big_circle_center}")
    # # print(f"big_circle_normal: {big_circle_normal}")
    # # print(f"big_circle_radius: {big_circle_radius}")
    # print(f"small_circle_radius: {model.minor_r}")
    # print(f"Big Circle Center2: {model.center}")
    # print(f"big_circle_radius: {model.major_r}")
    # print(f"big_circle_normal2: {model.axis}")

    # # 定义圆环参数
    # major_radius = model.major_r  # 大半径，从中心到管子中心的距离
    # minor_radius = model.minor_r  # 小半径， 管子本身的半径
    # axis = gp_Ax2(gp_Pnt(*model.center), gp_Dir(*model.axis))
    # angle1 = 0  # 沿管子方向的角度，0： 表示完整圆周（默认值：0）
    # angle2 = np.pi * 2  # 围绕大圆的角度，管径：360度（默认值：360度）
    # angle3 = np.pi  # 大圆平面的角度，大圆角度：90度

    # # 创建一个完整的圆环
    # torus_shape = BRepPrimAPI_MakeTorus(axis, major_radius, minor_radius, angle2).Shape()
    # # 初始化图形界面
    # display, start_display, add_menu, add_function_to_menu = init_display()

    # # 显示圆环
    # display.DisplayShape(torus_shape, update=True)

    # print("Torus created:", torus_shape)

    # # 启动显示窗口
    # start_display()

    # # 初始化 STEP 文件写入器
    # step_writer = STEPControl_Writer()

    # # 设置文件头信息，例如单位
    # Interface_Static.SetCVal("write.step.schema", "AP203")  # 选择 STEP 文件的版本 (AP203, AP214, etc.)

    # # 将形状添加到 STEP 文件写入器中
    # step_writer.Transfer(torus_shape, STEPControl_AsIs)

    # # 导出为 .stp 文件
    # output_file = "torus_shape.stp"
    # status = step_writer.Write(output_file)

    # if status == 1:
    #     print(f"Successfully exported to {output_file}")
    # else:
    #     print(f"Failed to export to {output_file}")
