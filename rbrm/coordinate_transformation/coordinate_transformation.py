import copy
import numpy as np
import open3d as o3d
import prism_extraction.prsim_extraction as Lz
import cylinder_extraction.ransac_fit_cylinder as Yz


def normalize(vector):
    """ 规范化向量 """
    norm = np.linalg.norm(vector)
    if norm == 0:
        return vector
    return vector / norm


def compute_rotation_matrix(v, z):
    """ 计算将向量 v 旋转到 Z 轴的旋转矩阵 """
    # 规范化轴线向量
    u = normalize(v)
    # 计算旋转轴
    k = np.cross(u, z)

    # 如果轴线已经和Z轴重合
    if np.linalg.norm(k) == 0:
        if u[2] > 0:
            return np.eye(3)
        else:
            return -np.eye(3)

    k = normalize(k)

    # 旋转角度
    cos_theta = np.dot(u, z)
    theta = np.arccos(cos_theta)

    # 反对称矩阵
    K = np.array([
        [0, -k[2], k[1]],
        [k[2], 0, -k[0]],
        [-k[1], k[0], 0]
    ])

    # 旋转矩阵
    I = np.eye(3)
    R = I + np.sin(theta) * K + (1 - np.cos(theta)) * np.dot(K, K)

    return R


def rotate_point_cloud(point_cloud, rotation_matrix):
    """ 使用旋转矩阵旋转点云 """
    return np.dot(point_cloud, rotation_matrix.T)


def translate_point_cloud(point_cloud, translation_vector):
    """ 平移点云 """
    T = np.eye(4)  # 单位矩阵
    T[:3, 3] = translation_vector  # 设置平移部分
    translated_pcd = copy.deepcopy(point_cloud)
    return translated_pcd.transform(T)


def plot_point_cloud(ax, point_cloud, title, color='b'):
    ax.scatter(point_cloud[:, 0], point_cloud[:, 1], point_cloud[:, 2], c=color, marker='o')
    ax.set_xlabel('X')
    ax.set_ylabel('Y')
    ax.set_zlabel('Z')
    ax.set_title(title)
    # 绘制坐标轴
    max_val = np.max(np.abs(point_cloud))
    ax.plot([0, max_val], [0, 0], [0, 0], 'r')  # X轴
    ax.plot([0, 0], [0, max_val], [0, 0], 'g')  # Y轴
    ax.plot([0, 0], [0, 0], [0, max_val], 'b')  # Z轴


def convert_to_open3d_point_cloud(point_cloud):
    """ 将自定义点云转换为Open3D点云对象 """
    pcd = o3d.geometry.PointCloud()
    pcd.points = o3d.utility.Vector3dVector(point_cloud)
    return pcd
