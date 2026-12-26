import random
import sys
import time
import open3d as o3d
import numpy as np
from scipy.optimize import least_squares


class SphereModel:
    def __init__(self):
        self.points = None  # 球内点
        self.radius = None  # 半径
        self.center = None  # 圆心


def spherical_function(params, points):
    """球面拟合误差函数"""
    a, b, c, r = params
    return (points[:, 0] - a) ** 2 + (points[:, 1] - b) ** 2 + (points[:, 2] - c) ** 2 - r ** 2


def refine_sphere_fit(points, initial_guess):
    """使用非线性最小二乘法进一步优化球体拟合"""
    result = least_squares(spherical_function, initial_guess, args=(points,))
    center = result.x[:3]
    radius = abs(result.x[3])
    return center, radius


def ransac_fit_sphere_process(cloud, dist_th=0.02, max_iters=500):
    """
    RANSAC拟合空间球
    :param cloud: 输入点云
    :param dist_th: 距离阈值
    :param max_iters: 最大迭代次数
    :return: 球心和半径
    """
    model = SphereModel()

    inner = 300  # 内点个数
    sphere_radius = 0  # 球半径
    sphere_center = [0, 0, 0]  # 球心坐标
    sample_num = 4  # 随机选择的点数

    points = np.asarray(cloud.points)
    nums = points.shape[0]
    if sample_num > nums:
        print("拟合球体至少需要四个点!\n")
        sys.exit()

    point_indices = [i for i in range(nums)]
    pcd_tree = o3d.geometry.KDTreeFlann(cloud)
    A = np.zeros([3, 3])
    b = np.zeros(3)

    iters = 0
    while iters < max_iters:
        idx = random.sample(point_indices, sample_num)
        sample_points = points[idx, :]

        # 拟合球
        x = sample_points[:, 0]
        y = sample_points[:, 1]
        z = sample_points[:, 2]
        A[0, 0] = x[0] - x[1]
        A[0, 1] = y[0] - y[1]
        A[0, 2] = z[0] - z[1]
        A[1, 0] = x[0] - x[2]
        A[1, 1] = y[0] - y[2]
        A[1, 2] = z[0] - z[2]
        A[2, 0] = x[0] - x[3]
        A[2, 1] = y[0] - y[3]
        A[2, 2] = z[0] - z[3]
        b[0] = ((x[0] * x[0] - x[1] * x[1]) +
                (y[0] * y[0] - y[1] * y[1]) +
                (z[0] * z[0] - z[1] * z[1])) / 2
        b[1] = ((x[0] * x[0] - x[2] * x[2]) +
                (y[0] * y[0] - y[2] * y[2]) +
                (z[0] * z[0] - z[2] * z[2])) / 2
        b[2] = ((x[0] * x[0] - x[3] * x[3]) +
                (y[0] * y[0] - y[3] * y[3]) +
                (z[0] * z[0] - z[3] * z[3])) / 2

        d = abs(np.linalg.det(A))
        if d < 1e-5:
            continue

        c = np.linalg.inv(A) @ b
        r = np.linalg.norm(c - sample_points[0, :])

        [_, indice1, _] = pcd_tree.search_radius_vector_3d(c, r - dist_th)
        [_, indice2, _] = pcd_tree.search_radius_vector_3d(c, r + dist_th)
        total = len(indice2) - len(indice1)

        if total > inner:
            inner = total
            sphere_center = c
            sphere_radius = r

        # 如果内点数大于总点数的百分之99则停止迭代，0.99即为置信度。
        if inner > 0.99 * nums:
            break
        iters += 1

    if sphere_radius < 1e-5:
        print("拟合失败!!!\n")
        sys.exit()

    # print("RANSAC center: " + str(sphere_center))
    # print("RANSAC radius: " + str(sphere_radius))

    # 使用非线性最小二乘法进一步优化拟合
    inline_points = points[indice2]
    refined_center, refined_radius = refine_sphere_fit(inline_points,
                                                       [sphere_center[0], sphere_center[1], sphere_center[2],
                                                        sphere_radius])

    model.center = refined_center
    model.radius = refined_radius
    model.points = inner

    if model is not None:
        return model
    else:
        print("未找到合适的球模型")
        return None
