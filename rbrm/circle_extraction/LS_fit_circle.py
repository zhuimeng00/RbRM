import open3d as o3d
import numpy as np
from pyransac3d import Circle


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


def visualize_circle(pcd, center, radius, normal):
    """
    可视化原始点云及拟合的圆。

    参数:
        pcd (o3d.geometry.PointCloud): 原始点云。
        center (numpy.ndarray): 圆心坐标。
        radius (float): 圆的半径。
        normal (numpy.ndarray): 圆平面的法向量。
    """
    # 将原始点云染色
    pcd.paint_uniform_color([0.5, 0.5, 0.5])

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
    o3d.visualization.draw_geometries([pcd, circle_pcd])
