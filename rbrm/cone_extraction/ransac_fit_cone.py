import time
import open3d as o3d
import numpy as np
import random
import pyransac3d as pyrsc
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Transform
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCone
from OCC.Core.Interface import Interface_Static
from OCC.Core.STEPControl import STEPControl_Writer
from OCC.Core.TopLoc import TopLoc_Location
from OCC.Core.TopoDS import TopoDS_Shape
from OCC.Core._STEPControl import STEPControl_AsIs
from OCC.Core.gp import gp_Trsf, gp_Vec, gp_Dir, gp_Pnt, gp_Ax1, gp_Ax2
from OCC.Display.OCCViewer import rgb_color
from OCC.Display.SimpleGui import init_display

from scipy.optimize import least_squares

from reverse_modeling.reverse_modeling import find_normal, rotate_vector, center_translate


class ConeModel:
    def __init__(self):
        self.vertex = None  # 圆锥顶点
        self.axis = None  # 轴线方向向量
        self.angle = None  # 圆锥开口角度
        self.height = None  # 圆锥高度
        self.points = None  # 圆锥内点
        self.radius_top = None  # 圆台顶面半径
        self.radius_bottom = None  # 圆台底面半径
        self.center_top = None  # 圆台顶面中心
        self.center_bottom = None  # 圆台底面中心


def estimate_normals(pcd, k_neighbors, visualization):
    pcd.estimate_normals(search_param=o3d.geometry.KDTreeSearchParamKNN(knn=k_neighbors))
    pcd.orient_normals_consistent_tangent_plane(k_neighbors)
    if visualization:
        o3d.visualization.draw_geometries([pcd], point_show_normal=True)


def plane_ransac_fit(points):
    """

    :param points: 点云数据
    :return: best_eq 底面空间标准方程参数（RANSAC法）
    """
    points = np.asarray(points)
    # --------------------RANSAC平面拟合----------------------------
    plano1 = pyrsc.Plane()
    # best_eq：平面方程的系数A、B、C、D，best_inliers：内点，
    # thresh距离阈值， maxIteration：迭代次数
    best_eq, best_inliers = plano1.fit(points, thresh=0.15, minPoints=500, maxIteration=1000)

    return best_eq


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


def normalize_vector(vector):
    """
    归一化一个向量。

    参数:
    vector (numpy.ndarray): 一个三维向量，形状为 (3,) 或 (1, 3) 或 (3, 1)。

    返回:
    numpy.ndarray: 归一化后的向量，形状与输入相同。
    """
    norm = np.linalg.norm(vector)
    if norm == 0:
        raise ValueError("The vector has a zero norm and cannot be normalized.")
    return vector / norm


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


def find_cone_vertex_svd(p1, n1, p2, n2, p3, n3):
    # 构建系数矩阵A
    A = np.array([n1, n2, n3])

    # 构建常数项向量b
    b = np.array([np.dot(n1, p1), np.dot(n2, p2), np.dot(n3, p3)])

    # 使用SVD求解最小二乘问题
    U, s, Vt = np.linalg.svd(A, full_matrices=False)
    s_inv = np.diag(1.0 / s)
    x = Vt.T @ s_inv @ U.T @ b

    return x


def find_cone_vertex(p1, n1, p2, n2, p3, n3):
    A = np.array([n1, n2, n3])
    b = np.array([np.dot(n1, p1), np.dot(n2, p2), np.dot(n3, p3)])

    # 使用SVD分解来求解线性方程组
    U, s, Vt = np.linalg.svd(A)
    c = np.dot(U.T, b)
    w = np.linalg.solve(np.diag(s), c)
    vertex = np.dot(Vt.T, w)

    return vertex


# 通过多个点及其法向量计算圆锥顶点
def find_cone_vertex2(points, normals):
    A = np.array(normals)
    b = np.array([np.dot(n, p) for n, p in zip(normals, points)])

    try:
        vertex = np.linalg.lstsq(A, b, rcond=None)[0]
    except np.linalg.LinAlgError:
        print("The planes are parallel or coplanar. No unique solution exists.")
        return None

    return vertex


def find_plane_normal(p1, p2, p3):
    """
    计算由三个点构成的平面的法向量。

    参数:
    p1, p2, p3 (numpy.ndarray): 三个点的坐标，每个点的形状为 (3,)。

    返回:
    numpy.ndarray: 平面的法向量，形状为 (3,)。
    """
    # 计算两个向量
    v1 = p2 - p1
    v2 = p3 - p1

    # 计算叉积
    normal = np.cross(v1, v2)

    # 归一化法向量
    normal = normalize_vector(normal)

    return normal


# 计算两个向量之间的夹角（弧度）
def angle_between_vectors(v1, v2):
    cos_theta = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    cos_theta = np.clip(cos_theta, -1.0, 1.0)  # 防止数值误差导致cos_theta超出[-1, 1]范围
    return np.arccos(cos_theta)


def plane_ransac_fit2(pcd, threshold, minPoints, maxIteration, visualization):
    """

    :param pcd: 点云数据
    :return: best_eq 底面空间标准方程参数（RANSAC法）
    """
    points = np.asarray(pcd.points)
    # --------------------RANSAC平面拟合----------------------------
    plano1 = pyrsc.Plane()
    # best_eq：平面方程的系数A、B、C、D，best_inliers：内点，
    # thresh距离阈值， maxIteration：迭代次数
    best_eq, best_inliers = plano1.fit(points, thresh=threshold, minPoints=minPoints, maxIteration=maxIteration)

    # 获取位于最佳拟合平面上的点
    plane = pcd.select_by_index(best_inliers).paint_uniform_color([1, 0, 0])
    print("可能的底面提取", plane)
    # 获取平面外的点云
    pcd = pcd.select_by_index(best_inliers, invert=True)

    if visualization:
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

    return best_eq, pcd


def ransac_filter_cone(pcd, sigma=0.05, iter=200, visualization=True):
    # k = 50  # 邻近点数，用于计算法向量
    # estimate_normals(pcd, k, visualization=visualization)  # 重定义模型的法向量

    best_inliers = []
    best_normals = []
    points = np.asarray(pcd.points)
    nums = points.shape[0]
    range_index = [i for i in range(nums)]  # 获取每个点的索引数值

    for _ in range(iter):
        # 随机采样三个点，确保它们之间的距离大于min_distance
        # while True:
        idx = random.sample(range_index, 3)
        sample_data = np.asarray(pcd.points)[idx, :]

        # 从样本数据中拟合圆柱
        p1 = sample_data[0, :]
        p2 = sample_data[1, :]
        p3 = sample_data[2, :]

        # # 计算每对点之间的距离
        # dist12 = np.linalg.norm(p1 - p2)
        # dist13 = np.linalg.norm(p1 - p3)
        # dist23 = np.linalg.norm(p2 - p3)

        # # 检查所有距离是否大于min_distance
        # if dist12 > min_distance and dist13 > min_distance and dist23 > min_distance:
        #     break

        normal_data = np.asarray(pcd.normals)[idx, :]
        n1 = normal_data[0, :]
        n2 = normal_data[1, :]
        n3 = normal_data[2, :]

        # 计算圆锥顶点
        vertex = find_cone_vertex(p1, n1, p2, n2, p3, n3)
        if vertex is None:
            continue

        # 计算圆锥轴向向量
        u1 = vertex + (p1 - vertex) / np.linalg.norm(p1 - vertex)
        u2 = vertex + (p2 - vertex) / np.linalg.norm(p2 - vertex)
        u3 = vertex + (p3 - vertex) / np.linalg.norm(p3 - vertex)
        axis = find_plane_normal(u1, u2, u3)

        angle = (angle_between_vectors(p1 - vertex, axis) + angle_between_vectors(p2 - vertex, axis) +
                 angle_between_vectors(p3 - vertex, axis)) / 3.0

        if angle > np.pi / 2:
            axis = -axis
            angle = np.pi - angle

        # 计算内点
        inliers = []
        inliers_normal = []
        for point, normal in zip(pcd.points, pcd.normals):
            # 计算从顶点到点的向量
            point_to_vertex = point - vertex
            # 计算从顶点到点的距离
            distance = np.linalg.norm(point_to_vertex)
            # 计算从顶点到点的向量在轴向上的投影长度
            projection_length = np.dot(point_to_vertex, axis)
            # 计算点到轴线的垂直距离
            perpendicular_distance = np.linalg.norm(point_to_vertex - projection_length * axis)
            # 根据圆锥的几何特性，计算理论上的垂直距离
            theoretical_perpendicular_distance = distance * np.tan(angle)
            # 判断实际垂直距离与理论垂直距离是否接近
            if abs(perpendicular_distance - theoretical_perpendicular_distance) < sigma:
                inliers.append(point)
                inliers_normal.append(normal)

        if len(inliers) > len(best_inliers):
            best_inliers = inliers
            best_normals = inliers_normal

    return best_inliers, best_normals


def inliers_fit_cone(pcd, sigma=0.5, iter=200, visualization=True):
    model = ConeModel()
    # TODO 避免圆台底面或顶面的影响
    # base_params, pcd1 = plane_ransac_fit(pcd, threshold=threshold, maxIteration=iter, minPoints=minPoints)
    # top_params, pcd2 = plane_ransac_fit(pcd1, threshold=threshold, maxIteration=iter, minPoints=minPoints)
    # angle = calculate_plane_normal_angle(base_params, top_params)
    # bias_angle = abs(180 - np.degrees(angle))
    # if bias_angle < 5:
    points = np.array(pcd.points)
    normals = np.array(pcd.normals)
    # best_inliers, best_normals = ransac_filter_cone(pcd, sigma=sigma, iter=iter, visualization=visualization)
    # if len(best_inliers) >= 100:
    #     # 计算圆锥顶点
    #     vertex = find_cone_vertex2(best_inliers, best_normals)
    #     # 计算圆锥轴向向量
    #     u = [vertex + (p - vertex) / np.linalg.norm(p - vertex) for p in best_inliers]
    #     axis = np.array(plane_ransac_fit(u)[:3])
    #     angle = np.mean([angle_between_vectors(p - vertex, axis) for p in best_inliers])
    #     model.points = best_inliers
    #
    # else:
    axis = fit_axis_from_pca(points)
    vertex = find_cone_vertex2(points, normals)
    angle = np.mean([angle_between_vectors(p - vertex, axis) for p in points])
    model.points = points

    if angle > np.pi / 2:
        axis = -axis
        angle = np.pi - angle

    model.axis = axis
    model.vertex = vertex
    model.angle = 2*np.degrees(angle)

    if model is not None:
        return model
    else:
        print('未找到合适的圆锥模型')
        return None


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
    # projection_directions = axis_vector * np.dot(points - axis_point, axis_vector)[:, np.newaxis]
    axis_point = axis_point.reshape(3, )  # 保证是一维向量 (3,)
    axis_vector = axis_vector.reshape(3, )  # 同样处理
    v = points - axis_point  # (N, 3)
    t = np.dot(v, axis_vector)  # (N,) — 每个点在轴方向上的投影长度
    projection_directions = t[:, np.newaxis] * axis_vector  # (N, 1) * (3,) → (N, 3)
    projections = axis_point + projection_directions

    return projections


def dis_points(p1, p2):
    x1, y1, z1 = p1
    x2, y2, z2 = p2
    return np.sqrt((x1 - x2)**2 + (y1 - y2)**2 + (z1 - z2)**2)


# 计算点到平面的距离
def distance_to_plane(point, a, b, c, d):
    x, y, z = point
    return abs(a * x + b * y + c * z + d) / np.sqrt(a**2 + b**2 + c**2)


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


def angle_radius(theta, height):
    # 计算斜高
    l = height / np.cos(theta)
    # 计算顶面半径
    r_top = l * np.sin(theta)
    # 计算底面半径
    r_bottom = r_top + height * np.tan(theta)
    return r_top, r_bottom


def is_on_plane(points, point_on_plane, normal, threshold=0.05):
    # 计算平面方程中的d
    a, b, c = normal
    d = -np.dot(normal, point_on_plane)
    # 筛选距离小于阈值的点
    distances = [distance_to_plane(point, a, b, c, d) for point in points]
    filtered_points = [point for point, dist in zip(points, distances) if dist < threshold]
    return filtered_points


# 投影点到平面
def project_points_to_plane(points, normal, point_on_plane):
    # 计算每个点到平面的距离
    distances = np.dot(points - point_on_plane, normal)
    # 投影点
    projected_points = points - distances[:, None] * normal
    return projected_points


# 圆拟合函数
def circle_residuals(params, x, y):
    xc, yc, r = params
    return (x - xc)**2 + (y - yc)**2 - r**2


# 使用最小二乘法进行圆拟合
def fit_circle_2d(x, y):
    # 初始估计值
    x_m = np.mean(x)
    y_m = np.mean(y)
    r_0 = np.sqrt((x[0] - x_m)**2 + (y[0] - y_m)**2)
    initial_guess = [x_m, y_m, r_0]

    # 最小二乘法拟合
    result = least_squares(circle_residuals, initial_guess, args=(x, y))
    xc, yc, r = result.x
    return xc, yc, r


def circle_fit_radius(points, center, axis, threshold=0.001):
    # 筛选位于顶面平面上的点
    plane_points = is_on_plane(points, center, axis, threshold=threshold)
    # 将筛选出的点转换为NumPy数组
    plane_points = np.array(plane_points)
    # 将点云投影到平面上
    projected_points = project_points_to_plane(plane_points, axis, center)
    # 提取投影点的x, y坐标
    x = projected_points[:, 0]
    y = projected_points[:, 1]
    # 进行二维圆拟合
    xc, yc, r = fit_circle_2d(x, y)
    return r


def mean_distance_radius(points, center, axis, threshold=0.05):
    # 筛选位于顶面平面上的点
    plane_points = is_on_plane(points, center, axis, threshold=threshold)
    # 将筛选出的点转换为NumPy数组
    plane_points = np.array(plane_points)
    # 将点云投影到平面上
    projected_points = project_points_to_plane(plane_points, axis, center)
    # 投影点到圆心的平均距离
    r = np.mean([dis_points(p1, center) for p1 in projected_points])
    return r


def create_frustum_mesh(radius1, radius2, height, resolution=40):
    """创建圆台网格"""
    vertices = []
    triangles = []

    # 底面圆心
    base_center = np.array([0, 0, 0])
    # 顶面圆心
    top_center = np.array([0, 0, height])

    # 创建底面圆周上的点
    for i in range(resolution):
        angle = 2 * np.pi * i / resolution
        x = radius1 * np.cos(angle)
        y = radius1 * np.sin(angle)
        vertices.append([x, y, 0])

    # 创建顶面圆周上的点
    for i in range(resolution):
        angle = 2 * np.pi * i / resolution
        x = radius2 * np.cos(angle)
        y = radius2 * np.sin(angle)
        vertices.append([x, y, height])

    # 连接底面和顶面
    for i in range(resolution):
        j = (i + 1) % resolution
        # 底面三角形
        triangles.append([i, j, resolution])
        # 顶面三角形
        triangles.append([resolution + i, resolution + j, resolution * 2])
        # 侧面三角形
        triangles.append([i, j, resolution + j])
        triangles.append([i, resolution + j, resolution + i])

    # 添加底面和顶面中心点
    vertices.append(base_center)
    vertices.append(top_center)

    mesh = o3d.geometry.TriangleMesh()
    mesh.vertices = o3d.utility.Vector3dVector(vertices)
    mesh.triangles = o3d.utility.Vector3iVector(triangles)
    return mesh


def build_frustum_from_top_center(top_center, axis_dir, theta_deg, height, r_top=0):
    # 单位向量
    axis_dir = np.array(axis_dir)
    axis_dir = axis_dir / np.linalg.norm(axis_dir)
    axis = gp_Dir(*axis_dir)

    # 圆台角度（弧度）
    theta_rad = np.radians(theta_deg)

    # 半径计算
    r_base = r_top + height * np.tan(theta_rad)

    # 顶面中心
    top_center = np.array(top_center)
    # 计算底面中心 = 顶面中心 - height * axis_dir
    base_center = top_center - axis_dir * height

    # OpenCascade 类型转换
    base_pnt = gp_Pnt(*base_center)
    ax2 = gp_Ax2(base_pnt, axis)

    return ax2, r_base, r_top


def compute_frustum_radii(vertex, top_center, axis_dir, theta_deg, height):
    # 转单位向量
    axis_dir = np.array(axis_dir)
    axis_dir = axis_dir / np.linalg.norm(axis_dir)

    # 转成 np 数组
    vertex = np.array(vertex)
    top_center = np.array(top_center)

    # θ角度 -> 弧度
    theta_rad = np.radians(theta_deg)

    # 圆锥线方向投影距离（应沿轴向）
    h_top = np.dot(top_center - vertex, axis_dir)

    # 计算半径
    r_top = abs(h_top) * np.tan(theta_rad)

    # 计算底面半径
    r_base = r_top + height * np.tan(theta_deg)

    return r_base, r_top
