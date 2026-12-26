import numpy as np
import open3d as o3d
import pyransac3d as pyrsc
from itertools import combinations
from sklearn.neighbors import KDTree


def side_planes_params(pcd, minPoints, threshold, maxIteration, visualization, statistical_filter):
    """

    :param pcd: 棱柱点云数据
    :return: 棱柱底面+侧面所有空间标准方程参数（RANSAC法）
    """
    center = pcd.get_center()  # 质心
    points = np.asarray(pcd.points)
    # print(center)
    # print(np.shape(points))
    plane_params = []
    planes_pcd = []

    # --------------------RANSAC平面拟合----------------------------
    while np.shape(np.asarray(pcd.points))[0] > minPoints:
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
            print('平面模型系数为：', best_eq)

            # 检查新平面法向量与其他已有平面法向量之间的夹角
            add_plane = True
            for existing_eq in plane_params:
                add_plane = True
                angle = np.degrees(calculate_plane_normal_angle(best_eq, existing_eq))
                if angle < 5:
                    print(f"Plane with similar normal found, angle: {angle} degrees")
                    add_plane = False
                    break
            if add_plane is True:
                plane_params.append(best_eq)

            # 获取位于最佳拟合平面上的点
            plane = pcd.select_by_index(best_inliers).paint_uniform_color([1, 0, 0])
            planes_pcd.append(plane)
            # o3d.visualization.draw_geometries([plane])

            # # 获取平面点云的包围框
            # obb = plane.get_oriented_bounding_box()
            aabb = plane.get_axis_aligned_bounding_box()
            # obb.color = [0, 0, 1]
            aabb.color = [0, 1, 0]
            # 获取平面外的点云
            pcd = pcd.select_by_index(best_inliers, invert=True)

            if visualization:
                # o3d.visualization.draw_geometries([pcd, plane, obb, aabb])
                o3d.visualization.draw_geometries([pcd, plane, aabb])

            if statistical_filter:
                # 统计滤波 nb_neighbors变大：噪声点云变多； std_ratio变大：噪声点云减少；
                sor_pcd, ind = pcd.remove_statistical_outlier(nb_neighbors=120, std_ratio=1.2)
                # 提取噪声点云
                sor_noise_pcd = pcd.select_by_index(ind, invert=True)
                if np.shape(np.asarray(sor_noise_pcd.points))[0] > 100:
                    pcd = sor_pcd

            points = np.asarray(pcd.points)
            # print('剩余点云点数：', np.shape(points)[0])
        else:
            break
    print(f'提取了{np.shape(plane_params)[0]}个平面')
    return plane_params, planes_pcd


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


def extract_points_on_plane(points, plane, tolerance=1e-6):
    """
    提取位于给定平面上的点。

    参数:
        points (np.ndarray): 点云数据，形状为 (N, 3)，其中 N 是点的数量。
        plane (float): 平面的标准方程参数。
        tolerance (float): 容忍误差，默认为 1e-6。

    返回:
        np.ndarray: 位于平面上的点，形状为 (M, 3)，其中 M 是位于平面上的点的数量。
    """
    a, b, c, d = plane
    # 计算每个点到平面的距离
    distances = np.abs(a * points[:, 0] + b * points[:, 1] + c * points[:, 2] + d) / np.sqrt(a ** 2 + b ** 2 + c ** 2)

    # 找到距离小于容忍误差的点
    on_plane_indices = np.where(distances < tolerance)[0]

    # 提取这些点
    points_on_plane = points[on_plane_indices]

    return points_on_plane


def remove_parallel_planes(planes_params, bottom_plane, threshold_degrees=5):
    """
    从平面点云参数数组中去除与 bottom_plane 接近平行的平面。

    :param planes_params: 平面点云参数数组，每个元素是 [a, b, c, d] 形式的平面方程系数
    :param bottom_plane: 底面的平面参数 [a, b, c, d]
    :param threshold_degrees: 判断平行的角度阈值，默认为 5 度
    :return: 新的平面点云参数数组，去除了与 bottom_plane 平行的平面
    """
    new_planes_params = []

    for plane_params in planes_params:
        angle = calculate_plane_normal_angle(plane_params, bottom_plane)
        bias_angle = abs(np.pi - angle)  # 角度偏差，用于处理反向平行的情况

        if not (np.degrees(min(angle, bias_angle)) < threshold_degrees):
            new_planes_params.append(plane_params)

    return new_planes_params


def bottom_plane_define(plane_params):
    """
    :param plane_params: 棱柱底面+侧面的所有空间标准方程参数
    :return: 底面空间标准方程参数
    """
    planes = plane_params[:]
    side_planes_num = np.shape(planes)[0] - 1  # 提取棱柱侧面个数
    # 底面法向量垂直于所有侧面法向量
    for i, bottom_plane in enumerate(planes):
        # print('bottom_plane', bottom_plane)
        count = 0
        for plane in planes:
            # print('plane', plane)
            if bottom_plane == plane:
                continue
            angle_rad = calculate_plane_normal_angle(bottom_plane, plane)  # 弧度
            # print('angle', np.degrees(angle_rad))
            bias_angle = abs(90 - np.degrees(angle_rad))
            if bias_angle < 5:
                count += 1

        if count >= side_planes_num - 1:
            # planes.remove(bottom_plane)
            # rest_planes = planes
            rest_planes = remove_parallel_planes(planes, bottom_plane)
            # bottom_pcd = planes_pcd[i]
            return bottom_plane, rest_planes


def four_prism_bottom_plane_define(plane_params):
    """
    :param plane_params: 棱柱底面+侧面的所有空间标准方程参数
    :return: 底面空间标准方程参数
    """
    planes = plane_params[:]
    side_planes_num = np.shape(planes)[0] - 1  # 提取棱柱侧面个数
    # 底面法向量垂直于所有侧面法向量
    for i, bottom_plane in enumerate(planes):
        # print('bottom_plane', bottom_plane)
        count = 0
        for plane in planes:
            # print('plane', plane)
            if bottom_plane == plane:
                continue
            angle_rad = calculate_plane_normal_angle(bottom_plane, plane)  # 弧度
            # print('angle', np.degrees(angle_rad))
            bias_angle = abs(90 - np.degrees(angle_rad))
            if bias_angle < 5:
                count += 1

        if count >= side_planes_num - 1:
            planes.remove(bottom_plane)
            rest_planes = planes
            # bottom_pcd = planes_pcd[i]
            return bottom_plane, rest_planes


def side_plane_define(num_edge, planes):
    """

    :param num_edge: 棱柱底面边长数
    :return: 棱柱侧面各平面的空间标准方程参数
    """
    side_planes_dict = {}
    plane_temp = []
    count = 0
    # 通过法向量夹角找到侧面各自的相邻面
    for side_plane in planes:
        # print('side_plane', side_plane)
        count += 1
        plane_temp.append(side_plane)
        for plane in planes:
            # print('planes', planes)
            if side_plane == plane:
                continue
            angle_rad = calculate_plane_normal_angle(side_plane, plane)  # 弧度
            # print('angle', np.degrees(angle_rad))
            bias_angle = abs((2/num_edge)*180 - np.degrees(angle_rad))
            if bias_angle <= 5:
                plane_temp.append(plane)
        side_planes_dict[f'plane{count}'] = plane_temp
        plane_temp = []
    return side_planes_dict


def side_plane_num(planes):
    """

    :param planes: 除底面外的剩余侧面参数
    :return: 棱柱底面边数
    """
    side_planes_angles = []
    # 通过法向量夹角找到侧面各自的相邻面
    for side_plane in planes:
        for plane in planes:
            # print('planes', planes)
            if side_plane == plane:
                continue
            angle_rad = calculate_plane_normal_angle(side_plane, plane)  # 弧度
            angle_degree = np.degrees(angle_rad)
            # print('angle', np.degrees(angle_rad))
            side_planes_angles.append(angle_degree)
    side_angle = np.min(side_planes_angles)
    print("side_angle", side_angle)
    num_side = np.round(360 / side_angle)
    if num_side is not np.inf:
        num_side = int(num_side)
    return num_side


def find_distance(points, plane, num_points):
    """
    找到距离平面最远的num_points个点及其距离。
    """
    distances = [distance_to_plane(point, plane) for point in points]
    sorted_pairs = sorted(distances, reverse=True)
    dis_mean = np.mean(sorted_pairs[:num_points])
    return dis_mean


def extract_dimensions(points, plane_params, planes_pcd, center_point):
    """
    从点云数据和给定的平面参数列表中提取四棱柱的长宽高。
    """
    planes = plane_params[:]
    # 找到底面平面
    base_plane, _ = bottom_plane_define(planes)
    print('base_plane', base_plane)
    height = find_distance(points, base_plane, 20)
    planes.remove(base_plane)  # bottom_plane_define中已经移除底面
    # 查找平行于底面的顶面
    for plane in planes:
        angle_rad = calculate_plane_normal_angle(base_plane, plane)  # 弧度
        bias_angle = abs(180 - np.degrees(angle_rad))
        if bias_angle <= 5:
            top_plane = plane
            height = abs(base_plane[3] + top_plane[3])
            # 从平面参数列表中去掉顶面平面
            planes.remove(top_plane)
            break

    # 选取另一个平面，计算长度
    # plane_length = planes[0]
    # if abs(90 - np.degrees(calculate_plane_normal_angle(plane_length, base_plane))) < 5:
    side_plane_length = planes[0]
    print("side_plane_length", side_plane_length)
    length = find_distance(points, side_plane_length, 20)
    planes.remove(side_plane_length)
    # 检查是否有平行的侧面
    for plane in planes:
        angle_rad = calculate_plane_normal_angle(side_plane_length, plane)  # 弧度
        bias_angle = abs(180 - np.degrees(angle_rad))
        if bias_angle <= 5:
            parallel_plane_length = plane
            length = abs(side_plane_length[3] + parallel_plane_length[3])
            planes.remove(parallel_plane_length)
            break

    # 选取另一个平面，计算宽度
    if len(planes) != 0:
        plane_width = planes[0]
        if (abs(90 - np.degrees(calculate_plane_normal_angle(plane_width, base_plane))) < 5 and
            abs(90 - np.degrees(calculate_plane_normal_angle(plane_width, side_plane_length))) < 5):
            side_plane_width = plane_width
            print('side_plane_width', side_plane_width)
            width = find_distance(points, side_plane_width, 20)
            planes.remove(side_plane_width)
            # 检查是否有平行的侧面
            for plane in planes:
                angle_rad = calculate_plane_normal_angle(side_plane_width, plane)  # 弧度
                bias_angle = abs(180 - np.degrees(angle_rad))
                if bias_angle <= 5:
                    parallel_plane_width = plane
                    width = abs(side_plane_width[3] + parallel_plane_width[3])
                    planes.remove(parallel_plane_width)
                    break
        else:
            side_plane_width = np.cross(base_plane[:3], side_plane_length[:3])
            print('side_plane_width', side_plane_width)
            _, _, width = compute_base_and_top_centers(points, center_point, side_plane_width)
    else:
        side_plane_width = np.cross(base_plane[:3], side_plane_length[:3])
        print('side_plane_width', side_plane_width)
        _, _, width = compute_base_and_top_centers(points, center_point, side_plane_width)

    return height, length, width, base_plane, side_plane_length, side_plane_width


def find_intersection_point(plane1, plane2, plane3):
    """
    计算三个平面的交点。

    参数:
    plane1, plane2, plane3 -- 每个平面由其法向量和平面方程的常数项组成，如 (a, b, c, d)。

    返回:
    交点坐标 (x, y, z)，如果不存在唯一的交点，则返回 None。
    """
    # 将平面方程转换为矩阵形式 Ax = B
    A = np.array([
        [plane1[0], plane1[1], plane1[2]],
        [plane2[0], plane2[1], plane2[2]],
        [plane3[0], plane3[1], plane3[2]]
    ])
    B = np.array([-plane1[3], -plane2[3], -plane3[3]])

    # 求解线性方程组 Ax = B
    try:
        # 使用np.linalg.solve求解，这会直接给出解，但如果方程组不可解（如秩不足），会抛出异常
        intersection_point = np.linalg.solve(A, B)
        return intersection_point
    except np.linalg.LinAlgError:
        print('没有唯一解（比如平面平行或重合），返回None')
        return None


def corners_compute(side_planes_dict, bottom_plane):
    """
    :return: 棱柱底面顶点的三维坐标
    """
    intersections = []
    corners = []
    # 计算交点 每个面与自己的一个相邻面+底面，三面相交确定底面顶点
    for name in side_planes_dict:
        intersection = find_intersection_point(side_planes_dict[f'{name}'][0],
                                               side_planes_dict[f'{name}'][1],
                                               bottom_plane)
        if intersection is not None:
            intersections.append(intersection.tolist())
            # print(f"交点坐标为: ({intersection[0]}, {intersection[1]}, {intersection[2]})")
        else:
            print("这三个平面没有唯一的交点或解不可计算。")

        if np.shape(side_planes_dict[f'{name}'])[0] == 3:
            intersection = find_intersection_point(side_planes_dict[f'{name}'][0],
                                                   side_planes_dict[f'{name}'][2],
                                                   bottom_plane)
            if intersection is not None:
                intersections.append(intersection.tolist())
                # print(f"交点坐标为: ({intersection[0]}, {intersection[1]}, {intersection[2]})")
            else:
                print("这三个平面没有唯一的交点或解不可计算。")
    # 将重复计算得到的顶点去掉，只保留一个
    for item in intersections:
        if item not in corners:
            corners.append(item)
    # print(corners_list)
    return corners


def distance_3d(point1, point2):
    """
    :param point1: (x, y, z)
    :param point2: (x, y, z)
    :return: 空间中两点的欧氏距离
    """
    # point1 and point2 are tuples or lists with 3 elements each representing (x, y, z)
    x1, y1, z1 = point1
    x2, y2, z2 = point2
    return np.sqrt((x2 - x1)**2 + (y2 - y1)**2 + (z2 - z1)**2)


def radius_compute(corners_list, num_edge, side_planes_num):
    """

    :param corners_list: 棱柱底面各顶点三维坐标
    :return: 棱柱底面边长
    """
    # 各顶点距离计算
    radius = None
    distance_list = []
    corners = combinations(corners_list, 2)
    for corner in corners:
        # print(corner)
        distance_corners = distance_3d(corner[0], corner[1])
        distance_list.append(distance_corners)
    # 半径计算
    # print('distance_list', distance_list)

    # distance = np.min(distance_list)
    # radius = distance / (2*np.sin(180/num_edge))
    # print(radius)
    # if num_edge == 4:
    #     if side_planes_num == 4:
    #         radius = np.sum(distance_list) / ((4 + 2 * np.sqrt(2)) * np.sqrt(2))  # 四棱柱边长对应顶点距离和的倍率
    #     elif side_planes_num == 3:
    #         radius = np.sum(distance_list) / np.sqrt(2)
    #     else:
    #         raise ValueError("暂不能处理该边数的棱柱点云！！！")
    if num_edge == 6:
        if side_planes_num == 6:
            radius = np.sum(distance_list) / (12 + 6 * np.sqrt(3))  # 六棱柱边长对应顶点距离和的倍率
        elif side_planes_num == 5:
            radius = np.sum(distance_list) / (5 + 2 * np.sqrt(3))  # 六棱柱边长对应顶点距离和的倍率
        # elif side_planes_num == 4:
        #     radius = np.sum(distance_list) / (2 + np.sqrt(3))  # 六棱柱边长对应顶点距离和的倍率  # TODO 情况考虑不周全
        else:
            raise ValueError("暂不能处理该边数的棱柱点云！！！")
    else:
        distance = np.min(distance_list)
        radius = distance / (2*np.sin(180/num_edge))
        # print(radius)
    return radius


def find_diagonal_points(corners_list, num_edge):
    # 各顶点距离计算
    distance_list = []
    corners = combinations(corners_list, 2)
    # print('list(corners)', list(corners))
    corners_list_update = []
    for corner in corners:
        # print('corner', list(corner))
        corners_list_update.append(list(corner))
        distance_corners = distance_3d(corner[0], corner[1])
        distance_list.append(distance_corners)
    distance_sort = list(zip(distance_list, corners_list_update))
    # print('distance_sort', list(zip(distance_list, corners_list_update)))
    # 冒泡排序
    for i in range(1, len(distance_sort)):
        for j in range(0, len(distance_sort) - i):
            if distance_sort[j][0] < distance_sort[j + 1][0]:
                distance_sort[j], distance_sort[j + 1] = distance_sort[j + 1], distance_sort[j]
    # print('distance_sorted', distance_sort)
    diagonal_points = distance_sort[:int(num_edge/2)]
    return diagonal_points


def center_point_compute(diagonal_points):
    intersections = []
    diagonal_points_combination = combinations(diagonal_points, 2)
    for diagonal_points_combine in diagonal_points_combination:
        # print('diagonal_points_combine', diagonal_points_combine)
        # print('diagonal_points_combine[0]', diagonal_points_combine[0])
        # print('diagonal_points_combine[0][1]', diagonal_points_combine[0][1])
        # print('diagonal_points_combine[0][1][0]', diagonal_points_combine[0][1][0])
        # 第一条直线上的点和方向向量
        p1 = np.array(diagonal_points_combine[0][1][0])
        d1 = np.array(diagonal_points_combine[0][1][0]) - np.array(diagonal_points_combine[0][1][1])
        # print('p1, d1', p1, d1)
        # 计算模长
        magnitude_d1 = np.linalg.norm(d1)
        # 第二条直线上的点和方向向量
        p3 = np.array(diagonal_points_combine[1][1][0])
        d2 = np.array(diagonal_points_combine[1][1][0]) - np.array(diagonal_points_combine[1][1][1])
        # print('p3, d2', p3, d2)
        # 定义线性方程组 A \cdot t = B
        A = np.array([d1, -d2]).T
        B = p3 - p1
        # 使用最小二乘求解 t
        t = np.linalg.lstsq(A, B, rcond=None)[0]
        # 计算交点
        intersection = p1 + t[0] * d1
        intersections.append(intersection)
        # 输出结果
        # print(f"Intersection Point: {intersection}")
    center_point = np.mean(intersections, axis=0)
    return center_point


def find_center_point(diagonal_points):
    # 找到菱形对角线上的两点和剩下一点：
    A = diagonal_points[0][1][0]
    B = diagonal_points[0][1][1]
    for point in diagonal_points[0][1]:
        corners_list.remove(point)
    C = corners_list
    # print(C)
    # 将点A, B, C 转换为numpy数组
    A = np.array(A)
    B = np.array(B)
    C = np.array(C)
    # 计算第四个点D的坐标
    D = A + B - C
    return D


def find_bottom_center(point_cloud):
    # 获取平面点云的包围框
    obb = point_cloud.get_oriented_bounding_box()
    return obb.center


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
    print("投影点平均值", average_projection)

    # 分离位于平均投影点上方和下方的投影点
    above_projections = projections[np.dot(projections - average_projection, axis_vector) > 0]
    # print("投影点上方", above_projections[:5])
    below_projections = projections[np.dot(projections - average_projection, axis_vector) < 0]
    # print("投影点下方", below_projections[:5])

    # 计算顶面中心点
    if len(above_projections) > 0:  # TODO 最远距离排序，取前20次取（平均+中位） / 2作为最终距离
        top_offset_distance = np.max(np.abs(np.dot(above_projections - average_projection, axis_vector)))
        print("距顶面距离", top_offset_distance)
        top_center = average_projection + top_offset_distance * axis_vector
    else:
        top_center = None

    # 计算底面中心点
    if len(below_projections) > 0:
        base_offset_distance = np.max(np.abs(np.dot(below_projections - average_projection, axis_vector)))
        print("距底面距离", base_offset_distance)
        base_center = average_projection - base_offset_distance * axis_vector
    else:
        base_center = None
    height = dis_points(base_center, top_center)
    return base_center, top_center, height


def remove_subset_from_point_cloud_kdtree(larger_cloud, smaller_cloud, threshold=0.01):
    """
    从较大的点云中去除较小点云中的点，获取剩余点云（使用 KDTree）。

    参数:
    larger_cloud (np.ndarray): 较大的点云。
    smaller_cloud (np.ndarray): 较小的点云。
    threshold (float): 距离阈值，用于判断点是否相同。

    返回:
    np.ndarray: 去除交集部分后的剩余点云。
    """
    # 构建 KDTree
    tree = KDTree(smaller_cloud)

    # 查询较大点云中每个点最近的邻居，并去除距离小于阈值的点
    distances, _ = tree.query(larger_cloud, k=1)

    # 将 distances 压平为一维数组
    distances = distances.flatten()

    # 使用布尔索引去除距离小于阈值的点
    remaining_cloud = larger_cloud[distances > threshold]

    return remaining_cloud


def dis_points(p1, p2):
    x1, y1, z1 = p1
    x2, y2, z2 = p2
    return np.sqrt((x1 - x2)**2 + (y1 - y2)**2 + (z1 - z2)**2)


def point_to_line_distance(points, P0, dir):
    """计算点到直线的距离"""
    # 点的坐标
    P = np.array(points)
    # 直线上的一点
    P0 = np.array(P0)
    # 直线的方向向量
    dir = np.array(dir)

    # 计算点到直线的距离
    numerator = np.linalg.norm(np.cross(P - P0, dir))
    denominator = np.linalg.norm(dir)
    distance = numerator / denominator

    return distance


def distance_to_plane(point, plane):
    """
    计算点到平面的距离。
    """
    A, B, C, D = plane
    return abs(A * point[0] + B * point[1] + C * point[2] + D) / np.sqrt(A ** 2 + B ** 2 + C ** 2)


def radius_compute2(side_points, axis_point, axis_direction, top_n=20):
    # 计算每个点到轴线的距离
    distances = [point_to_line_distance(p, axis_point, axis_direction) for p in side_points]

    # 对距离进行排序
    sorted_indices = np.argsort(distances)
    sorted_distances = np.array(distances)[sorted_indices]

    # 选取距离最远的前20个点的距离
    top_distances = sorted_distances[-top_n:]

    # 计算平均值和中位数
    mean_distance = np.mean(top_distances)
    median_distance = np.median(top_distances)

    # 半径为平均值和中位数之和的一半
    radius = (mean_distance + median_distance) / 2

    return radius
