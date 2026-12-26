import math

import numpy as np
import open3d as o3d
import pyransac3d as pyrsc
import prism_extraction.prsim_extraction as Pf_full
from prism_extraction.prsim_extraction import calculate_plane_normal_angle, side_planes_params
import coordinate_transformation.coordinate_transformation as Nx


def plane_ransac_fit(pcd, minPoints=300, threshold=0.15, maxIteration=1000):
    """

    :param pcd: 点云数据
    :return: 底面空间标准方程参数（RANSAC法）
    """
    center = pcd.get_center()
    points = np.asarray(pcd.points)
    plane_params = []
    rest_pcd = pcd
    # --------------------RANSAC平面拟合----------------------------
    plano1 = pyrsc.Plane()
    # best_eq：平面方程的系数A、B、C、D，best_inliers：内点，
    # thresh距离阈值， maxIteration：迭代次数
    best_eq, best_inliers = plano1.fit(points, thresh=threshold, minPoints=minPoints, maxIteration=maxIteration)
    if len(best_inliers) >= minPoints:
        print('内点个数：', len(best_inliers))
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
        # o3d.visualization.draw_geometries([plane])
        # o3d.io.write_point_cloud('棱面.pcd', plane)
        # 获取平面点云的包围框
        try:
            obb = plane.get_oriented_bounding_box()
            obb.color = [0, 0, 1]
            aabb = plane.get_axis_aligned_bounding_box()
            aabb.color = [0, 1, 0]
            o3d.visualization.draw_geometries([pcd, plane, obb, aabb])
        except Exception as e:
            aabb = plane.get_axis_aligned_bounding_box()
            aabb.color = [0, 1, 0]
            o3d.visualization.draw_geometries([pcd, plane, aabb])
        # 获取平面外的点云
        rest_pcd = pcd.select_by_index(best_inliers, invert=True)
    return plane_params, rest_pcd


def distance_to_plane(point, plane):
    """
    计算点到平面的距离。
    """
    A, B, C, D = plane
    return abs(A * point[0] + B * point[1] + C * point[2] + D) / np.sqrt(A ** 2 + B ** 2 + C ** 2)


def find_furthest_points(points, plane_params, num_points):
    """
    找到距离平面最远的num_points个点及其距离。
    """
    distances = [distance_to_plane(point, plane_params[0]) for point in points]
    # 使用zip将点坐标和距离配对，然后根据距离排序
    sorted_pairs = sorted(zip(points, distances), key=lambda x: x[1], reverse=True)

    # 提取前num_points个点及其距离
    furthest_points = sorted_pairs[:num_points]
    return furthest_points


def radius_average_distance(points, planes):
    """
    计算多个点到多个平面的平均距离。

    :param points: 点的列表，每个点为 (x, y, z)。
    :param planes: 平面的参数列表，每个平面为 (A, B, C, D)。
    :return: 所有点到平面的平均距离。
    """
    distances = []
    for point in points:
        for plane in planes:
            distance = distance_to_plane(point, plane)
            distances.append(distance)

    return np.mean(distances)


def preprocess_point_cloud(pcd, voxel_size=0):
    """
    数据预处理：去噪和剔除离群点。
    :param pcd: open3d.geometry.PointCloud 点云对象
    :param voxel_size: float 体素大小
    :return: open3d.geometry.PointCloud 处理后的点云对象
    """
    if voxel_size != 0:
        # 下采样
        pcd_down = pcd.voxel_down_sample(voxel_size)
    else:
        pcd_down = pcd
    # 剔除离群点
    cl, ind = pcd_down.remove_statistical_outlier(nb_neighbors=20,
                                                  std_ratio=2.0)
    pcd_clean = pcd_down.select_by_index(ind)
    return pcd_clean


def find_feature_points(pcd, voxel_size=0):
    """
    寻找特征点。
    :param pcd: open3d.geometry.PointCloud 点云对象
    :param voxel_size: float 体素大小
    :return: numpy.ndarray 特征点
    """
    # 计算法线
    pcd.estimate_normals(o3d.geometry.KDTreeSearchParamHybrid(radius=voxel_size * 2.0, max_nn=30))

    # 计算法线变化度
    normals = np.asarray(pcd.normals)
    normal_changes = np.linalg.norm(normals[:-1] - normals[1:], axis=1)
    normal_changes = np.append(normal_changes, normal_changes[-1])  # 重复最后一个元素

    # 找到法线变化度较大的点作为特征点
    feature_indices = np.argsort(normal_changes)[-500:]  # 取前100个特征点
    feature_points = np.asarray(pcd.points)[feature_indices]

    return feature_points


def fit_axis_from_feature_points(feature_points):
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


def axis_vector_from_side_planes(side_planes):
    """
        通过棱柱侧面法向量计算其轴向量。

        参数：
        side_planes (list of list/np.array): 棱柱侧面法向量的列表，每个法向量为3D向量。

        返回：
        np.array: 棱柱的轴向量。
        """
    # 将输入的法向量转为numpy数组
    normals = np.array(side_planes)

    # 检查输入的向量数量
    if normals.shape[0] < 2:
        raise ValueError("需要至少两个侧面法向量来计算轴向量。")

    # 用于存储所有计算出的垂直向量
    axis_vectors = []

    # 遍历所有可能的法向量对
    for i in range(len(normals)):
        for j in range(i + 1, len(normals)):
            normal1 = normals[i][:3]
            normal2 = normals[j][:3]

            # 计算两个法向量的叉积，得到一个与两法向量都垂直的向量
            cross_product = np.cross(normal1, normal2)

            # 如果叉积的结果不为零向量，添加到列表
            if np.linalg.norm(cross_product) > 1e-6:
                axis_vectors.append(cross_product / np.linalg.norm(cross_product))

    # 如果没有有效的垂直向量，报错
    if not axis_vectors:
        raise ValueError("无法从法向量中计算轴向量，请检查输入")

    # 确定第一个轴向量的方向为主方向
    primary_axis = axis_vectors[0]
    adjusted_vectors = [primary_axis]

    # 校正后续轴向量的方向
    for vec in axis_vectors[1:]:
        if np.dot(primary_axis, vec) < 0:  # 如果方向相反，反向
            adjusted_vectors.append(-vec)
        else:
            adjusted_vectors.append(vec)

    adjusted_vectors = np.array(adjusted_vectors)
    # 选择与大多数向量接近的向量子集进行平均
    # avg_vector = np.mean(adjusted_vectors, axis=0)
    avg_vector = adjusted_vectors[0]
    similarities = np.dot(adjusted_vectors, avg_vector / np.linalg.norm(avg_vector))
    threshold = 0.995  # 设定相似度阈值
    close_vectors = adjusted_vectors[similarities >= threshold]

    if len(close_vectors) > 0:
        average_axis = np.mean(close_vectors, axis=0)
    else:
        average_axis = avg_vector

    # 将结果归一化
    axis_vector = average_axis / np.linalg.norm(average_axis)

    return axis_vector


def estimate_axis_point(pcd):
    """
    估计中心轴上的点。
    :param pcd: open3d.geometry.PointCloud 点云对象
    :return: numpy.ndarray 中心轴上的点
    """
    return np.mean(np.asarray(pcd.points), axis=0)


def find_parallel_planes(planes_pcd, planes_params, threshold=5):
    """
    从平面点云数组中找到接近平行的平面点云，并将其保存为新的点云。
    :param planes_pcd: 平面点云数组
    :param normals: 每个平面点云的法向量数组
    :param threshold: 判断是否平行的角度阈值（弧度）
    :return: 新的点云列表和更新后的平面点云数组
    """
    planes_points = []
    for plane_pcd in planes_pcd:
        plane_points = np.asarray(plane_pcd.points)
        planes_points.append(plane_points)
    new_pcd_list = []
    planes_params_temp = planes_params[:]
    i = 0
    while i < len(planes_points) - 1:
        j = i + 1
        while j < len(planes_points):
            angle = calculate_plane_normal_angle(planes_params_temp[i], planes_params_temp[j])
            bias_angle = abs(180 - np.degrees(angle))
            if bias_angle < threshold:
                # 保存接近平行的平面点云
                new_pcd = np.concatenate((planes_points[i], planes_points[j]))
                new_pcd_list.append(new_pcd)

                # 从原始列表中删除这两个平面点云
                del planes_points[j]
                del planes_points[i]
                del planes_params_temp[j]
                del planes_params_temp[i]

                # 重置索引
                i = 0
                break
            else:
                j += 1
        else:
            i += 1
    return new_pcd_list


def compute_obb_center(planes_pcd, planes_params, threshold=5):
    parallel_pcd_list = find_parallel_planes(planes_pcd=planes_pcd, planes_params=planes_params, threshold=threshold)
    obb_center = []
    if len(parallel_pcd_list) == 0:
        return None
    for parallel_pcd_points in parallel_pcd_list:
        # 创建点云对象
        temp_pcd = o3d.geometry.PointCloud()
        temp_pcd.points = o3d.utility.Vector3dVector(parallel_pcd_points)
        # airplane_pcd.color = o3d.utility.Vector3dVector(color)  # 可继续添加颜色等信息
        obb = temp_pcd.get_oriented_bounding_box()
        obb_center.append(np.array(obb.center))
    # print('obb_center', np.mean(obb_center, axis=0))
    return np.mean(obb_center, axis=0)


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


def compute_base_and_top_centers(points, axis_point, axis_vector):
    """
    计算棱柱底面和顶面中心点坐标。
    :param points: (N, 3) 纯侧面棱柱点云数据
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


def dis_points(p1, p2):
    x1, y1, z1 = p1
    x2, y2, z2 = p2
    return np.sqrt((x1 - x2)**2 + (y1 - y2)**2 + (z1 - z2)**2)
