import math
import os.path

import numpy as np
import pandas as pd
import open3d as o3d
import ast
import re
# removed unused cadquery/OCP import
from OCC.Core.AIS import AIS_Shape
from OCC.Core.BRepAdaptor import BRepAdaptor_Curve
from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.BRepClass3d import BRepClass3d_SolidClassifier
from OCC.Core.BRepExtrema import BRepExtrema_DistShapeShape
from OCC.Core.BRepFilletAPI import BRepFilletAPI_MakeFillet
from OCC.Extend.TopologyUtils import TopologyExplorer
from OCC.Core.BRepGProp import brepgprop
from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakePrism, BRepPrimAPI_MakeSphere, BRepPrimAPI_MakeCone, \
    BRepPrimAPI_MakeTorus
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakePolygon, BRepBuilderAPI_MakeFace, BRepBuilderAPI_Transform, \
    BRepBuilderAPI_Sewing
from OCC.Core.BRepPrimAPI import BRepPrimAPI_MakeCylinder
from OCC.Core.BRepAlgoAPI import BRepAlgoAPI_Fuse, BRepAlgoAPI_Common, BRepAlgoAPI_Cut
from OCC.Core.BOPAlgo import BOPAlgo_Builder
from OCC.Core.BRep import BRep_Tool, BRep_Builder
from OCC.Core.Message import Message_ProgressRange
from OCC.Core.ShapeFix import ShapeFix_Shape
from OCC.Core.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
from OCC.Core.StepData import StepData_ConfParameters
from OCC.Core.gp import gp_Pnt, gp_Vec, gp_Dir, gp_Ax2, gp_Trsf, gp_Ax1
from OCC.Core.Interface import Interface_Static
from OCC.Core.GeomLProp import GeomLProp_SLProps
from OCC.Core.GProp import GProp_GProps
from OCC.Core.Geom import Geom_Surface
from OCC.Core.GeomAPI import GeomAPI_ProjectPointOnSurf
from OCC.Core.Quantity import Quantity_Color, Quantity_TOC_RGB
from OCC.Core.STEPControl import STEPControl_Writer, STEPControl_AsIs, STEPControl_ManifoldSolidBrep
try:
    from OCC.Display.SimpleGui import init_display
except Exception:
    init_display = None
from OCC.Core.TopoDS import TopoDS_Shape, TopoDS_Face, TopoDS_Compound, TopoDS_Solid, topods
from OCC.Core.TopAbs import TopAbs_SHELL, TopAbs_FACE, TopAbs_COMPOUND, TopAbs_SOLID, TopAbs_EDGE, TopAbs_SHAPE
from OCC.Core.TopExp import TopExp_Explorer
from OCC.Core.TopLoc import TopLoc_Location
# removed unused cadquery/OCP import
from scipy.optimize import leastsq


def is_vector_parallel(v1, v2, tol_angle=10):
    """判断两个向量是否近似平行（单位为度）"""
    cos_angle = np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2))
    angle = np.degrees(np.arccos(np.clip(abs(cos_angle), -1, 1)))
    return angle < tol_angle


def is_point_near_surface(cylinder_center, axis, torus_center, radius, tol_dist=1.0):
    """判断圆环是否贴近柱面表面"""
    vec = np.array(torus_center) - np.array(cylinder_center)
    projection = np.dot(vec, axis)
    closest = np.array(cylinder_center) + projection * np.array(axis)
    radial_dist = np.linalg.norm(np.array(torus_center) - closest)
    return abs(radial_dist - radius) < tol_dist


def is_close(p1, p2, r, tol=1.0):
    dis = np.linalg.norm(np.array([p1.X(), p1.Y(), p1.Z()]) - np.array([p2.X(), p2.Y(), p2.Z()]))
    return np.power(dis, 2) - r * r < tol


def add_fillet_to_matched_edges(cylinder, torus_center, torus_axis, major_r, fillet_radius):
    fillet_maker = BRepFilletAPI_MakeFillet(cylinder)

    # torus_center_gp = gp_Pnt(*torus_center)
    torus_axis_vec = np.array(torus_axis)
    add_edges = []

    no_repeat_flag = False

    edge_explorer = TopExp_Explorer(cylinder, TopAbs_EDGE)

    while edge_explorer.More():
        edge = topods.Edge(edge_explorer.Current())

        # 获取曲线及参数范围
        curve_handle, first, last = BRep_Tool.Curve(edge)
        if curve_handle is None:
            edge_explorer.Next()
            continue

        mid_t = (first + last) / 2.0
        point = curve_handle.Value(mid_t)
        curve_adaptor = BRepAdaptor_Curve(edge)
        tangent = curve_adaptor.DN(mid_t, 1)  # 一阶导数，即切线向量

        tangent_vec = np.array([tangent.X(), tangent.Y(), tangent.Z()])
        tangent_vec /= np.linalg.norm(tangent_vec)

        # 判断是否靠近圆环中心 + 方向一致
        # if is_close(point, torus_center_gp, major_r, tol=1.0):
        angle = np.degrees(np.arccos(np.clip(abs(np.dot(tangent_vec, torus_axis_vec)), -1, 1)))
        if angle < 5:  # 可以调整这个夹角阈值
            # 去重，防止同一边界重复添加
            if edge not in add_edges:
                print("添加圆角边：", point.Coord())
                fillet_maker.Add(fillet_radius, edge)
                no_repeat_flag = True

        edge_explorer.Next()

    if len(add_edges) == 0:
        print("没有找到可用于倒圆角的边，跳过该圆柱！")
        return cylinder, no_repeat_flag

    try:
        return fillet_maker.Shape(), no_repeat_flag
    except RuntimeError as e:
        print("倒圆角失败！错误信息：", e)
        return cylinder, no_repeat_flag


def dis_point2axis(point1, point2, axis):
    vec = point1 - point2
    proj_len = np.dot(vec, axis)
    foot_point = point2 + proj_len * axis
    dist_to_axis = np.linalg.norm(point1 - foot_point)

    return dist_to_axis


def fit_circle_3d(points):
    """对3D空间中一组点进行圆拟合"""
    center = np.mean(points, axis=0)
    pts_centered = points - center
    U, S, Vt = np.linalg.svd(pts_centered)
    normal = Vt[2]
    x_axis = Vt[0]
    y_axis = Vt[1]
    x = pts_centered @ x_axis
    y = pts_centered @ y_axis
    def calc_R(c): return np.sqrt((x - c[0])**2 + (y - c[1])**2)
    def f(c): return calc_R(c) - calc_R(c).mean()
    center_2d, _ = leastsq(f, [0, 0])
    radius = calc_R(center_2d).mean()
    center_3d = center + center_2d[0] * x_axis + center_2d[1] * y_axis
    return center_3d, radius, normal


def cylinder_model_create(radius_list, center_list, center_axis_list, height_list):
    custom_cylinder_list = []

    for i in range(len(radius_list)):
        axis = gp_Ax2(gp_Pnt(*center_list[i]), gp_Dir(*center_axis_list[i]))
        cyl_model = BRepPrimAPI_MakeCylinder(axis, radius_list[i], height_list[i]).Shape()

        custom_cylinder_list.append(cyl_model)

    return custom_cylinder_list


def cylinder_model_create2(radius_list, center_list, center_axis_list, height_list,
                          torus_center_list, torus_center_axis_list, major_r_list, minor_r_list, topology_list):
    custom_cylinder_list = []

    for i in range(len(radius_list)):
        axis = gp_Ax2(gp_Pnt(*center_list[i]), gp_Dir(*center_axis_list[i]))
        cyl_model = BRepPrimAPI_MakeCylinder(axis, radius_list[i], height_list[i]).Shape()

        print(f"\n第{i + 1}个圆柱:")
        fillet_maker = BRepFilletAPI_MakeFillet(cyl_model)

        has_valid_edge = False
        for j in range(len(torus_center_list)):
            if topology_list[j] != 4:
                continue

            if not is_vector_parallel(center_axis_list[i], torus_center_axis_list[j]):
                continue

            if abs(major_r_list[j] - radius_list[i]) >= 1.0:
                continue

            if dis_point2axis(torus_center_list[j], center_list[i], center_axis_list[i]) >= 0.1:
                continue

            # 遍历圆柱所有边，尝试添加倒角
            print(f"  匹配圆环索引: {j} | major_r={major_r_list[j]} | minor_r={minor_r_list[j]}")

            edge_explorer = TopExp_Explorer(cyl_model, TopAbs_EDGE)
            while edge_explorer.More():
                # torus_center = gp_Pnt(*torus_center_list[j])
                torus_axis_vec = np.array(torus_center_axis_list[j])
                fillet_radius = minor_r_list[j]

                edge = topods.Edge(edge_explorer.Current())
                curve_handle, first, last = BRep_Tool.Curve(edge)
                if curve_handle is None:
                    edge_explorer.Next()
                    continue

                torus_shape = BRepPrimAPI_MakeTorus(
                    gp_Ax2(gp_Pnt(*torus_center_list[j]), gp_Dir(*torus_center_axis_list[j])),
                    major_r_list[j], minor_r_list[j]).Shape()
                # 判断 edge 是否与 torus 相交, edge 本身就是一个 TopoDS_Shape
                if not can_perform_boolean_operations(edge, torus_shape, tolerance=1e-6):
                    edge_explorer.Next()
                    continue  # 没有交集，跳过该 edge

                mid_t = (first + last) / 2.0
                # point = curve_handle.Value(mid_t)
                curve_adaptor = BRepAdaptor_Curve(edge)
                tangent = curve_adaptor.DN(mid_t, 1)

                tangent_vec = np.array([tangent.X(), tangent.Y(), tangent.Z()])
                tangent_vec /= np.linalg.norm(tangent_vec)

                angle = np.degrees(np.arccos(np.clip(abs(np.dot(tangent_vec, torus_axis_vec)), -1, 1)))
                # if angle < 5:  # 夹角近似平行
                fillet_maker.Add(fillet_radius, edge)
                has_valid_edge = True
                edge_explorer.Next()

        # 判断是否进行了倒角操作
        if has_valid_edge:
            try:
                shape_with_fillet = fillet_maker.Shape()
                custom_cylinder_list.append(shape_with_fillet)
            except:
                print(f"倒圆角失败，保留原始圆柱")
                custom_cylinder_list.append(cyl_model)
        else:
            print(f"没找到合适边，保留原始圆柱")
            custom_cylinder_list.append(cyl_model)

    return custom_cylinder_list


def cylinder_model_create3(radius_list, center_list, center_axis_list, height_list, fillet_radius_list):
    custom_cylinder_list = []

    for i in range(len(radius_list)):
        axis = gp_Ax2(gp_Pnt(*center_list[i]), gp_Dir(*center_axis_list[i]))
        cyl_model = BRepPrimAPI_MakeCylinder(axis, radius_list[i], height_list[i]).Shape()
        print(f"\n第{i + 1}个圆柱:")

        if fillet_radius_list[i]:
            fillet_maker = BRepFilletAPI_MakeFillet(cyl_model)

            # 遍历圆柱体的边，选择需要倒圆角的边
            edge_explorer = TopExp_Explorer(cyl_model, TopAbs_EDGE)
            while edge_explorer.More():
                edge = edge_explorer.Current()
                fillet_maker.Add(fillet_radius_list[i], edge)
                edge_explorer.Next()

            # 获取倒圆角后的形状
            filleted_shape = fillet_maker.Shape()
            custom_cylinder_list.append(filleted_shape)
        else:
            custom_cylinder_list.append(cyl_model)

    return custom_cylinder_list


def cylinder_model_create4(radius_list, center_list, center_axis_list, height_list,
                          torus_center_list, torus_center_axis_list, major_r_list, minor_r_list, topology_list):
    custom_cylinder_list = []

    for i in range(len(radius_list)):
        axis = gp_Ax2(gp_Pnt(*center_list[i]), gp_Dir(*center_axis_list[i]))
        cyl_model = BRepPrimAPI_MakeCylinder(axis, radius_list[i], height_list[i]).Shape()

        print(f"\n第{i + 1}个圆柱:")
        fillet_maker = BRepFilletAPI_MakeFillet(cyl_model)
        has_valid_edge = False

        for j in range(len(torus_center_list)):
            if topology_list[j] != 4:
                continue

            torus_center = np.array(torus_center_list[j])
            torus_axis = np.array(torus_center_axis_list[j])
            torus_axis = torus_axis / np.linalg.norm(torus_axis)
            fillet_radius = minor_r_list[j]

            print(f"  匹配圆环索引: {j} | major_r={major_r_list[j]} | minor_r={minor_r_list[j]}")

            edge_explorer = TopExp_Explorer(cyl_model, TopAbs_EDGE)
            while edge_explorer.More():
                edge = topods.Edge(edge_explorer.Current())
                curve_handle, first, last = BRep_Tool.Curve(edge)
                if curve_handle is None:
                    edge_explorer.Next()
                    continue

                # ---------- [新增] 多点采样并判断到圆环轴向平面的距离 ----------
                num_samples = 50
                ts = np.linspace(first, last, num_samples)
                distances = []

                for t in ts:
                    p = curve_handle.Value(t)
                    p_xyz = np.array([p.X(), p.Y(), p.Z()])
                    vec = p_xyz - torus_center
                    dist_to_plane = np.abs(np.dot(vec, torus_axis))  # 点到平面距离
                    distances.append(dist_to_plane)

                avg_dist = np.mean(distances)

                if avg_dist < 1.25*minor_r_list[j]:  # 距离小于阈值则认为在平面附近
                    fillet_maker.Add(fillet_radius, edge)
                    has_valid_edge = True

                edge_explorer.Next()

        # 添加最终模型
        if has_valid_edge:
            try:
                shape_with_fillet = fillet_maker.Shape()
                custom_cylinder_list.append(shape_with_fillet)
                print("倒圆角成功")
            except:
                print("倒圆角失败，保留原始圆柱")
                custom_cylinder_list.append(cyl_model)
        else:
            print("未找到合适边，保留原始圆柱")
            custom_cylinder_list.append(cyl_model)

    return custom_cylinder_list


def visualize_cylinder_and_edge(cylinder_shape, edge_index_to_show=0):
    display, start_display, _, _ = init_display()

    # 显示圆柱
    display.DisplayShape(cylinder_shape, update=True)

    # 遍历边，显示指定编号的那一条
    edge_explorer = TopExp_Explorer(cylinder_shape, TopAbs_EDGE)
    current_index = 0
    while edge_explorer.More():
        if current_index == edge_index_to_show:
            edge = topods.Edge(edge_explorer.Current())
            display.DisplayShape(edge, color="RED", update=True)
            break
        edge_explorer.Next()
        current_index += 1

    start_display()


def cone_model_create(center_list, center_axis_list, r_bottom_list, r_top_list, height_list, topology_list):
    custom_cone_list = []
    # 创建自定义轴向的圆台
    for i in range(len(r_bottom_list)):
        if topology_list[i] != 4:
            custom_cone_list.append(BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(*center_list[i]),
                                    -gp_Dir(*center_axis_list[i])), r_bottom_list[i], r_top_list[i], height_list[i]).Shape())
        else:
            custom_cone_list.append(None)
    return custom_cone_list


def torus_model_create(center_list, center_axis_list, major_r_list, minor_r_list, topology_list):
    custom_torus_list = []
    angle = np.pi * 2  # 0:表示完整圆周；np.pi:大圆角度180，半圆；np.pi/2: 90°圆  # 注意：0 可能生成只一个面的平面圆
    # 创建自定义圆环
    for i in range(len(major_r_list)):
        if topology_list[i] != 4:
            custom_torus_list.append(BRepPrimAPI_MakeTorus(gp_Ax2(gp_Pnt(*center_list[i]),
                                     gp_Dir(*center_axis_list[i])), major_r_list[i], minor_r_list[i], angle).Shape())
        else:
            custom_torus_list.append(None)
    return custom_torus_list


def sphere_model_create(center_list, r_list):
    custom_sphere_list = []
    # 创建自定义球
    for i in range(len(r_list)):
        custom_sphere_list.append(BRepPrimAPI_MakeSphere(gp_Pnt(*center_list[i]), r_list[i]).Shape())
    return custom_sphere_list


def create_regular_polygon(n_sides, radius):
    # 确保 n_sides 是整数
    # if n_sides != inf:
    n_sides = int(n_sides)  # 这里假设 n_sides 是正数且不需要保留小数部分
    points = []
    angle_step = 2 * math.pi / n_sides

    for i in range(n_sides):
        angle = i * angle_step
        x = radius * math.cos(angle)
        y = radius * math.sin(angle)
        points.append(gp_Pnt(x, y, 0))

    return points


def create_rectangle(length, width, direction_length, direction_width):
    """
    根据长度、宽度和方向向量创建矩形的四个顶点。
    :param length: 矩形的长度
    :param width: 矩形的宽度
    :param direction_length: 长度方向上的单位向量
    :param direction_width: 宽度方向上的单位向量
    :return: 矩形的四个顶点
    """
    center = gp_Pnt(0, 0, 0)
    half_length = length / 2
    half_width = width / 2

    # 计算四个顶点
    vertex1 = center.Translated(direction_length.Scaled(half_length)).Translated(direction_width.Scaled(half_width))
    vertex2 = center.Translated(direction_length.Scaled(half_length)).Translated(direction_width.Scaled(-half_width))
    vertex3 = center.Translated(direction_length.Scaled(-half_length)).Translated(direction_width.Scaled(-half_width))
    vertex4 = center.Translated(direction_length.Scaled(-half_length)).Translated(direction_width.Scaled(half_width))

    return vertex1, vertex2, vertex3, vertex4


def create_polygon_wire(points):
    polygon_maker = BRepBuilderAPI_MakePolygon()

    for point in points:
        polygon_maker.Add(point)

    polygon_maker.Close()  # 关闭多边形使其成为闭合的轮廓
    return polygon_maker.Wire()


def center_translate(shape, center_point):
    model = TopoDS_Shape(shape)
    T = gp_Trsf()
    T.SetTranslation(gp_Vec(*center_point))
    loc = TopLoc_Location(T)
    model.Location(loc)
    return model


def find_normal(d1, d2):
    d1 = np.array(d1)
    d2 = np.array(d2)

    normal_vector = np.cross(d1, d2)
    return normal_vector


def axis_rotation(item, item_center, item_axis, target_axis, side_normal_array):
    if target_axis[0] == item_axis[0] and target_axis[1] == item_axis[1] and target_axis[2] == item_axis[2]:
        return item, side_normal_array
    elif target_axis[0] == -item_axis[0] and target_axis[1] == -item_axis[1] and target_axis[2] == -item_axis[2]:
        z = -item_axis[0] / item_axis[2]
        normal_vector = np.array([1, 0, z])
        gp_normal_vector = gp_Dir(float(normal_vector[0]), float(normal_vector[1]), float(normal_vector[2]))
        gp_item_center = gp_Pnt(item_center[0], item_center[1], item_center[2])
        mirror_axis = gp_Ax1(gp_item_center, gp_normal_vector)  # 使用 gp_Ax1 定义镜像轴线
        mirror_transform = gp_Trsf()
        mirror_transform.SetMirror(mirror_axis)  # 设置镜像变换
        # 应用镜像变换
        transform_tool = BRepBuilderAPI_Transform(item, mirror_transform, True)
        transform_tool.Build()
        item_rotation = transform_tool.Shape()
        side_normal_array = np.asarray(side_normal_array, dtype=float)
        side_normal_array = -side_normal_array
    else:
        # 将几何体从当前中心轴旋转到以center_axis为中心轴
        normal_vector = find_normal(item_axis, target_axis)
        gp_normal_vector = gp_Dir(float(normal_vector[0]), float(normal_vector[1]), float(normal_vector[2]))
        gp_item_center = gp_Pnt(item_center[0], item_center[1], item_center[2])
        gp_item_axis = gp_Dir(item_axis[0], item_axis[1], item_axis[2])
        gp_target_axis = gp_Dir(target_axis[0], target_axis[1], target_axis[2])

        item_rotation = TopoDS_Shape(item)
        T1 = gp_Trsf()
        T = gp_Ax1(gp_item_center, gp_normal_vector)  # 旋转中心点和旋转向量
        angle = gp_item_axis.Angle(gp_target_axis)
        T1.SetRotation(T, angle)
        itemLoc = TopLoc_Location(T1)
        item_rotation.Move(itemLoc)
        side_normal_array = rotate_vector(side_normal_array, normal_vector, angle)
    return item_rotation, side_normal_array


def calculate_side_normals(polygon_points, height):
    """
    计算棱柱侧面的法向量。
    :param polygon_points: 底面多边形的点
    :param height: 棱柱的高度
    :return: 侧面的法向量列表
    """
    normals = []
    n_sides = len(polygon_points)
    for i in range(n_sides):
        p1 = polygon_points[i]
        p2 = polygon_points[(i + 1) % n_sides]
        edge = np.array((p2.X() - p1.X(), p2.Y() - p1.Y(), 0))
        height_vec = np.array((0, 0, height))
        normal = np.cross(edge, height_vec)
        normals.append(gp_Vec(*normal))
    return normals


def side_axis_rotation(item, item_center, item_axis, target_axis, normal_axis):
    if target_axis[0] == item_axis[0] and target_axis[1] == item_axis[1] and target_axis[2] == item_axis[2]:
        return item
    elif target_axis[0] == -item_axis[0] and target_axis[1] == -item_axis[1] and target_axis[2] == -item_axis[2]:
        return item
    else:
        gp_normal_vector = gp_Dir(normal_axis[0], normal_axis[1], normal_axis[2])
        gp_item_center = gp_Pnt(item_center[0], item_center[1], item_center[2])
        gp_item_axis = gp_Dir(item_axis[0], item_axis[1], item_axis[2])
        gp_target_axis = gp_Dir(target_axis[0], target_axis[1], target_axis[2])

        item_rotation = TopoDS_Shape(item)
        T1 = gp_Trsf()
        T = gp_Ax1(gp_item_center, gp_normal_vector)  # 旋转中心点和旋转向量
        angle = gp_item_axis.Angle(gp_target_axis)
        T1.SetRotation(T, angle)
        itemLoc = TopLoc_Location(T1)
        item_rotation.Move(itemLoc)
    return item_rotation


def rotate_vector(u, v, theta):
    """
    Rotate vector u by angle theta around axis v using Rodrigues' rotation formula.
    :param u: The vector to be rotated (numpy array).
    :param v: The rotation axis (unit vector) (numpy array).
    :param theta: The rotation angle in radians.
    :return: The rotated vector (numpy array).
    """
    # Ensure the rotation axis is a unit vector
    u = np.array(u)
    v = np.array(v)

    v = v / np.linalg.norm(v)

    # Rodrigues' rotation formula
    term1 = u * np.cos(theta)
    term2 = np.cross(v, u) * np.sin(theta)
    term3 = v * np.dot(v, u) * (1 - np.cos(theta))

    # Final rotated vector
    u_rotated = term1 + term2 + term3
    return u_rotated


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


def create_prism_with_axis(n_sides, radius, height, center_point, axis_dir, side_axis_vector):
    # # 创建底面
    # polygon_points = create_regular_polygon(n_sides, radius)
    # polygon_wire = create_polygon_wire(polygon_points)
    # bottom_face = BRepBuilderAPI_MakeFace(polygon_wire).Face()
    #
    # # 创建棱柱
    # prism_vec = gp_Vec(0, 0, height)  # 正棱柱
    # prism_maker = BRepPrimAPI_MakePrism(polygon_wire, prism_vec)
    # prism_shape = prism_maker.Shape()
    #
    # # 创建顶面
    # top_wire = BRepBuilderAPI_MakePolygon()
    # for point in polygon_points:
    #     top_wire.Add(gp_Pnt(point.X(), point.Y(), height))
    # top_wire.Close()
    # top_face = BRepBuilderAPI_MakeFace(top_wire.Wire()).Face()
    #
    # # 将顶面和底面添加到棱柱体上
    # result_shape = BRepAlgoAPI_Fuse(prism_shape, bottom_face).Shape()
    # result_shape = BRepAlgoAPI_Fuse(result_shape, top_face).Shape()

    # 创建底面的轮廓
    polygon_points = create_regular_polygon(n_sides, radius)
    polygon_wire = create_polygon_wire(polygon_points)

    # 创建底面，底面位置在z = 0
    bottom_face = BRepBuilderAPI_MakeFace(polygon_wire).Face()

    # 拉伸底面以生成棱柱
    prism_vec = gp_Vec(0, 0, height)
    prism_maker = BRepPrimAPI_MakePrism(bottom_face, prism_vec)
    result_shape = prism_maker.Shape()

    # 平移
    result_shape = center_translate(result_shape, center_point)

    # 计算原点坐标系下的侧面的法向量
    side_normals = calculate_side_normals(polygon_points, height)
    side_normal_array = [side_normals[0].X(), side_normals[0].Y(), side_normals[0].Z()]

    # 旋转并计算旋转后坐标系下的侧面法向量
    result_shape, side_normal_array = axis_rotation(result_shape, center_point, (0, 0, 1), axis_dir, side_normal_array)

    # 再根据侧面法向量进行旋转
    result_shape = side_axis_rotation(result_shape, center_point, side_normal_array, side_axis_vector, axis_dir)

    return result_shape


def create_prism_with_3_axis(bottom_length, bottom_width, height, direction_length, direction_width, direction_height, center_point):
    """
    创建一个直棱柱。
    :param bottom_length: 矩形底面的长度
    :param bottom_width: 矩形底面的宽度
    :param height: 棱柱的高度
    :param direction_length: 长度方向上的单位向量
    :param direction_width: 宽度方向上的单位向量
    :param direction_height: 高度方向上的单位向量
    :return: 棱柱的形状
    """
    dir_length = gp_Vec(*direction_length).Normalized()
    dir_width = gp_Vec(*direction_width).Normalized()
    dir_height = gp_Vec(*direction_height).Normalized()
    # 创建矩形底面的四个顶点
    vertices = create_rectangle(bottom_length, bottom_width, dir_length, dir_width)

    # 创建矩形边界线
    polygon_wire = create_polygon_wire(vertices)

    # 创建矩形面
    polygon_face = BRepBuilderAPI_MakeFace(polygon_wire).Face()

    # 创建棱柱
    prism_maker = BRepPrimAPI_MakePrism(polygon_face, gp_Vec(dir_height.XYZ()).Scaled(height))
    prism_shape = prism_maker.Shape()

    # 平移
    result_shape = center_translate(prism_shape, center_point)

    return result_shape


def prism_model_create(prism_type_list, n_sides_list, axis_vector_list, side_plane_length_list, side_plane_width_list, bottom_center_list,
                       radius_list, height_list, length_list, width_list):
    prism_list = []
    for i in range(len(bottom_center_list)):
        if n_sides_list[i] == 4 and prism_type_list[i] == 0:
            prism_item = create_prism_with_3_axis(length_list[i], width_list[i], height_list[i],
                                                  side_plane_length_list[i], side_plane_width_list[i],
                                                  axis_vector_list[i], bottom_center_list[i])
        else:
            prism_item = create_prism_with_axis(n_sides_list[i], radius_list[i], height_list[i], bottom_center_list[i],
                                                axis_vector_list[i], side_plane_length_list[i])
        prism_list.append(prism_item)
    return prism_list


# 判断两个形状是否有交集
def has_intersection(shape1, shape2):
    common = BRepAlgoAPI_Common(shape1, shape2)
    if not common.IsDone() or common.Shape().IsNull():
        return False
    return True


# 检查两个形状之间的最小距离
def check_minimum_distance(shape1, shape2, tolerance=1e-6):
    dist_checker = BRepExtrema_DistShapeShape(shape1, shape2)
    if dist_checker.IsDone():
        min_dist = dist_checker.Value()
        return min_dist <= tolerance
    return False


def can_perform_boolean_operations(shape1, shape2, tolerance=1e-6):
    if shape1 and shape2:
        if check_minimum_distance(shape1, shape2, tolerance):
            # print("两个形状接触或相邻，可以进行布尔运算（可能需要调整容差）")
            return True
        else:
            return False
    else:
        # print("两个形状既不相交也不相邻，无法进行布尔运算")
        return False


def can_perform_boolean_operations2(shape1, shape2, tolerance=1e-6):
    if shape1 and shape2:
        try:
            # 执行布尔交集
            common = BRepAlgoAPI_Common(shape1, shape2)
            common.Build()
            # 判断是否构建成功且结果非空
            if common.IsDone():
                return True
        except Exception as e:
            return False
        # if check_minimum_distance(shape1, shape2, tolerance):
            # print("两个形状接触或相邻，可以进行布尔运算（可能需要调整容差）")
    else:
        # print("两个形状既不相交也不相邻，无法进行布尔运算")
        return False


def compute_shape_volume(shape):
    props = GProp_GProps()
    try:
        brepgprop.VolumeProperties(shape, props)
        return props.Mass()
    except:
        return 0.0


def common_fuse_cut(shape1, shape2, shape1_type, shape2_type):
    if can_perform_boolean_operations(shape1, shape2):
        if shape1_type != 3 and shape2_type == 3:
            shape0 = BRepAlgoAPI_Cut(shape1, shape2).Shape()
            # 启动一个简单的显示
            # display, start_display, add_menu, add_function_to_menu = init_display(size=(1024, 768))
            # display.DisplayShape(shape0, update=True)
            # start_display()
            return shape0
        else:
            return None


def common_fuse_cut2(shape1, shape2, shape1_type, shape2_type, volume_threshold=0.1):
    # 安全转换为整数，处理字符串类型的输入
    try:
        t1 = int(float(shape1_type)) if shape1_type is not None else 0
        t2 = int(float(shape2_type)) if shape2_type is not None else 0
    except:
        t1, t2 = 0, 0

    # 简单的布尔检查
    try:
        common = BRepAlgoAPI_Common(shape1, shape2)
        common.Build()
        if not common.IsDone(): return shape1 # 不相交则无法运算
    except: return shape1

    if t2 != 3 or t1 == 3:
        return shape1  # 仅对差集类型处理

    cut = BRepAlgoAPI_Cut(shape1, shape2)
    if not cut.IsDone(): return shape1
    cut_shape = cut.Shape()
    if not BRepCheck_Analyzer(cut_shape).IsValid(): return shape1

    # 体积检查防止误删
    v1 = compute_shape_volume(shape1)
    v_cut = compute_shape_volume(cut_shape)
    if v1 > 0 and (v_cut / v1 < volume_threshold):
        return shape1

    return cut_shape


def create_sphere(center, radius):
    """生成球体"""
    sphere_maker = BRepPrimAPI_MakeSphere(center, radius)
    sphere_shape = sphere_maker.Shape()
    return sphere_shape


# === 修复: 增强鲁棒性的切割列表处理 ===
def cut_shapes(custom_list, topology_list):
    custom_delete_list = []
    # print(f"custom_list 长度: {len(custom_list)}")

    for i in range(len(custom_list)):
        for j in range(len(custom_list)):
            if i == j: continue

            # 使用增强的 common_fuse_cut2
            shape_temp = common_fuse_cut2(custom_list[i], custom_list[j], topology_list[i], topology_list[j])

            if shape_temp is not None and shape_temp != custom_list[i]:
                custom_list[i] = shape_temp
                custom_delete_list.append(j)

    mask = np.ones(len(custom_list), dtype=bool)
    mask[custom_delete_list] = False
    return list(np.array(custom_list)[mask])


def fused_shapes(shape_list):
    if not shape_list:
        return None

    for shape in shape_list:
        if shape:
            result = shape
            break

    for i, shape in enumerate(shape_list[1:], start=1):
        if shape:
            if not BRepCheck_Analyzer(shape).IsValid():
                print(f"[跳过] 第 {i+1} 个 shape 拓扑无效")
                continue
        else:
            continue

        fuse = BRepAlgoAPI_Fuse(result, shape)
        if not fuse.IsDone():
            print(f"[跳过] 第 {i+1} 个 shape 融合失败（IsDone=False）")
            continue

        result = fuse.Shape()

    # display, start_display, add_menu, add_function_to_menu = init_display(size=(1024, 768))
        # display.DisplayShape(result, update=True)
        # start_display()

    return result


def fused_shapes2(shape_list):
    if not shape_list:
        return None

    # 初始化第一个有效 shape 作为结果起点
    for shape in shape_list:
        if shape:
            result = shape
            break
    else:
        return None  # 全部为空

    for i, shape in enumerate(shape_list[1:], start=1):
        if not shape:
            continue
        if not BRepCheck_Analyzer(shape).IsValid():
            print(f"[跳过] 第 {i+1} 个 shape 拓扑无效")
            continue

        builder = BOPAlgo_Builder()
        builder.AddArgument(result)
        builder.AddArgument(shape)
        builder.Perform()

        if not builder.HasErrors():
            print(f"[跳过] 第 {i+1} 个 shape 融合失败（IsDone=False）")
            continue

        result = builder.Shape()

    return result


def sew_shape(shape, tolerance=1e-6):
    if shape and not shape.IsNull():
        explorer = TopologyExplorer(shape)
        if len(list(explorer.solids())) != 1:
            # if not BRepCheck_Analyzer(shape).IsValid():
            #     fixer = ShapeFix_Shape(shape)
            #     fixer.Perform()
            #     shape = fixer.Shape()
            sewer = BRepBuilderAPI_Sewing(tolerance)
            sewer.Add(shape)
            sewer.Perform()
            return sewer.SewedShape()
        else:
            return shape
    else:
        print("传入的 shape 无效，无法进行 sew 操作，返回原模型")
        return shape


def unify_shape_domains(shape, unify_faces=True, unify_edges=True):
    unifier = ShapeUpgrade_UnifySameDomain(shape, True, unify_edges, unify_faces)
    unifier.Build()
    return unifier.Shape()


def fillet_opt(shape, torus_center_list, torus_center_axis_list, major_r_list, minor_r_list, topology_list):
    fillet_maker = BRepFilletAPI_MakeFillet(shape)
    has_valid_edge = False
    edge_list = []
    for j in range(len(torus_center_list)):
        if int(topology_list[j]) != 4:
            continue

        torus_center = np.array(torus_center_list[j])
        torus_axis = np.array(torus_center_axis_list[j])
        torus_axis = torus_axis / np.linalg.norm(torus_axis)
        fillet_radius = minor_r_list[j]

        print(f"匹配圆环索引: {j} | major_r={major_r_list[j]} | minor_r={minor_r_list[j]}")

        edge_explorer = TopExp_Explorer(shape, TopAbs_EDGE)
        while edge_explorer.More():
            edge = topods.Edge(edge_explorer.Current())
            curve_handle, first, last = BRep_Tool.Curve(edge)
            if curve_handle is None:
                edge_explorer.Next()
                continue

            # ---------- [新增] 多点采样并判断到圆环轴向平面的距离 ----------
            num_samples = 50
            ts = np.linspace(first, last, num_samples)
            distances = []

            for t in ts:
                p = curve_handle.Value(t)
                p_xyz = np.array([p.X(), p.Y(), p.Z()])
                vec = p_xyz - torus_center
                dist_to_plane = np.abs(np.dot(vec, torus_axis))  # 点到平面距离
                distances.append(dist_to_plane)

            avg_dist = np.mean(distances)

            if avg_dist < 1.25*minor_r_list[j]:  # 距离小于阈值则认为在平面附近
                fillet_maker.Add(fillet_radius, edge)
                edge_list.append(edge)
                has_valid_edge = True

            edge_explorer.Next()

    # 添加最终模型
    if has_valid_edge:
        try:
            shape_with_fillet = fillet_maker.Shape()
            print("倒圆角成功")
            return shape_with_fillet, edge_list
        except:
            print("倒圆角失败，保留原始模型")
            return shape, edge_list
    else:
        print("未找到合适边，保留原始模型")
        return shape, edge_list


def fillet_opt2(shape, torus_center_list, torus_center_axis_list, major_r_list, minor_r_list, topology_list):
    fillet_maker = BRepFilletAPI_MakeFillet(shape)
    has_valid_edge = False
    edge_list = []
    for j in range(len(torus_center_list)):
        if int(topology_list[j]) != 4:
            continue

        matched_edges = []

        torus_center = np.array(torus_center_list[j])
        torus_axis = np.array(torus_center_axis_list[j])
        torus_axis = torus_axis / np.linalg.norm(torus_axis)
        fillet_radius = minor_r_list[j]

        print(f"  匹配圆环索引: {j} | major_r={major_r_list[j]} | minor_r={minor_r_list[j]}")

        edge_explorer = TopExp_Explorer(shape, TopAbs_EDGE)
        while edge_explorer.More():
            edge = topods.Edge(edge_explorer.Current())
            curve_handle, first, last = BRep_Tool.Curve(edge)
            if curve_handle is None:
                edge_explorer.Next()
                continue

            # ---------- [新增] 多点采样并判断到圆环轴向平面的距离 ----------
            num_samples = 50
            ts = np.linspace(first, last, num_samples)
            distances = []

            for t in ts:
                p = curve_handle.Value(t)
                p_xyz = np.array([p.X(), p.Y(), p.Z()])
                vec = p_xyz - torus_center
                dist_to_plane = np.abs(np.dot(vec, torus_axis))  # 点到平面距离
                distances.append(dist_to_plane)

            avg_dist = np.mean(distances)

            if avg_dist < 1.25*minor_r_list[j]:  # 距离小于阈值则认为在平面附近
                matched_edges.append(edge)
            edge_explorer.Next()

        if matched_edges:
            # 对所有匹配边进行圆拟合并选出最大半径的一个
            best_edge = None
            max_radius = -1
            for edge in matched_edges:
                curve_handle, first, last = BRep_Tool.Curve(edge)
                ts = np.linspace(first, last, 100)
                sampled_pts = [np.array([curve_handle.Value(t).X(),
                                         curve_handle.Value(t).Y(),
                                         curve_handle.Value(t).Z()]) for t in ts]
                center, radius, normal = fit_circle_3d(np.array(sampled_pts))

                # 检查拟合圆是否与圆环轴平行 + 圆心接近
                if np.abs(np.dot(normal, torus_axis)) > 0.95:  # 法向近似一致
                    if np.linalg.norm(center - torus_center) < 1.25 * minor_r_list[j]:
                        if radius > max_radius:
                            max_radius = radius
                            best_edge = edge

            # 添加圆角
            if best_edge is not None:
                fillet_maker.Add(fillet_radius, best_edge)
                edge_list.append(edge)
                has_valid_edge = True

    # 添加最终模型
    if has_valid_edge:
        try:
            shape_with_fillet = fillet_maker.Shape()
            print("倒圆角成功")
            return shape_with_fillet, edge_list
        except:
            print("倒圆角失败，保留原始模型")
            return shape, edge_list
    else:
        print("未找到合适边，保留原始模型")
        return shape, edge_list


# === 修复后的核心倒圆角函数 (增加类型安全检查) ===
def fillet_opt3(shape, torus_center_list, torus_center_axis_list, major_r_list, minor_r_list, topology_list):
    edge_list = []
    fillet_edge_list = []
    shape_init = shape

    # 安全转换辅助函数
    def safe_int(val):
        try: return int(float(val))
        except: return 0

    edge_explorer = TopExp_Explorer(shape_init, TopAbs_EDGE)
    while edge_explorer.More():
        edge = edge_explorer.Current()
        edge_list.append(edge)
        edge_explorer.Next()

    print(f"开始倒圆角，圆环数量: {len(torus_center_list)}")

    for j in range(len(torus_center_list)):
        if safe_int(topology_list[j]) != 4:
            continue

        torus_center = np.array(torus_center_list[j])
        torus_axis = np.array(torus_center_axis_list[j])
        if np.linalg.norm(torus_axis) > 0:
            torus_axis = torus_axis / np.linalg.norm(torus_axis)
        fillet_radius = minor_r_list[j]

        # print(f"  处理圆环 {j}: r={fillet_radius}")

        edge_processed = False
        for edge in edge_list:
            if edge in fillet_edge_list: continue # 已处理过的边跳过

            curve_handle, first, last = BRep_Tool.Curve(edge)
            if curve_handle is None: continue

            num_samples = 20
            ts = np.linspace(first, last, num_samples)
            distances = []
            points = []

            for t in ts:
                p = curve_handle.Value(t)
                p_xyz = np.array([p.X(), p.Y(), p.Z()])
                vec = p_xyz - torus_center
                dist_to_plane = np.abs(np.dot(vec, torus_axis))
                distances.append(dist_to_plane)
                points.append(p_xyz)

            avg_dist = np.mean(distances)

            # 放宽阈值，适应全局优化后的微小位移
            if avg_dist < 2.0 * minor_r_list[j]:
                points_np = np.array(points)
                center, radius, normal = fit_circle_3d(points_np)

                if np.abs(np.dot(normal, torus_axis)) > 0.9:
                    if np.linalg.norm(center - torus_center) < 2.0 * minor_r_list[j]:
                        try:
                            fillet_maker = BRepFilletAPI_MakeFillet(shape)
                            fillet_maker.Add(fillet_radius, edge)
                            shape_temp = fillet_maker.Shape()
                            shape = shape_temp
                            fillet_edge_list.append(edge)
                            edge_processed = True
                            print(f"    -> 成功倒圆角 (边索引匹配)")
                            break # 一个圆环通常只对应一条边，找到后跳出内层循环
                        except:
                            pass

    return shape, fillet_edge_list


def display_center_point(display, center, color):
    """显示圆柱的中心点"""
    # 创建一个小球作为中心点标记
    sphere_shape = create_sphere(center, 1)  # 半径为1的球体
    ais_sphere = AIS_Shape(sphere_shape)
    ais_sphere.SetColor(color)
    display.Context.Display(ais_sphere, True)


# 定义一个函数来安全地将字符串或nan转换为NumPy数组
def str_to_array(s):
    if pd.isna(s): return None
    try:
        tokens = re.split(r'[,\s]+', str(s).strip('[]').strip())
        return np.array([float(t) for t in tokens if t])
    except: return None


def build_from_excel(excel_path, output_dir, file_name, save_stl=True, visualization=False):
    """
    读取生成的Excel文件，执行逆向建模，并保存结果。
    """
    print(f"\n>>> [Reverse Modeling] 正在从Excel读取参数并重建: {file_name}")

    step_file_name = os.path.join(output_dir, file_name + ".stp")
    stl_file_name = os.path.join(output_dir, file_name + ".stl")

    # 1. 读取 Excel
    try:
        df = pd.read_excel(excel_path, sheet_name=0)
    except Exception as e:
        print(f"读取Excel失败: {e}")
        return

    # 2. 解析数据 (完全复用您之前的逻辑)
    # 注意：这里我们优先使用 'type' 列来统计数量，比 'name' 更稳健
    type_list = df['type'].tolist() if 'type' in df.columns else []

    name_list = df['name'].tolist()
    topology_list = [None if pd.isna(item) else item for item in df['topology'].tolist()]

    # 解析数组类型的列
    bottom_center_list = [str_to_array(item) for item in df['bottom_center'].tolist()]
    axis_vector_list = [str_to_array(item) for item in df['axis_vector'].tolist()]
    side_plane_length_list = [str_to_array(item) for item in df['side_plane_length'].tolist()]
    side_plane_width_list = [str_to_array(item) for item in df['side_plane_width'].tolist()]

    # 解析数值类型的列
    radius_list = [None if pd.isna(item) else item for item in df['radius'].tolist()]
    height_list = [None if pd.isna(item) else item for item in df['height'].tolist()]
    length_list = [None if pd.isna(item) else item for item in df['length'].tolist()]
    width_list = [None if pd.isna(item) else item for item in df['width'].tolist()]
    side_n_list = [None if pd.isna(item) else item for item in df['side_n'].tolist()]
    prism_type_list = [None if pd.isna(item) else item for item in df['prism_type'].tolist()]
    cone_r_top_list = [None if pd.isna(item) else item for item in df['cone_r_top'].tolist()]
    torus_minor_r_list = [None if pd.isna(item) else item for item in df['torus_minor_r'].tolist()]

    # 3. 统计数量 (CRITICAL: 使用 type 列统计，防止 name 前缀不匹配的问题)
    # 只要 type 列里包含 'cylinder' (不区分大小写) 就计数
    cylinder_nums = sum(1 for t in type_list if str(t).lower().strip() == 'cylinder')
    prism_nums = sum(1 for t in type_list if str(t).lower().strip() == 'prism')
    cone_nums = sum(1 for t in type_list if str(t).lower().strip() == 'cone')
    torus_nums = sum(1 for t in type_list if str(t).lower().strip() == 'torus')

    # 如果 type 列不存在或为空，回退到使用 name 判断 (兼容旧数据)
    if cylinder_nums == 0 and prism_nums == 0:
        print("警告: 'type' 列统计为0，尝试使用 'name' 列统计...")
        cylinder_nums = sum(1 for s in name_list if str(s).startswith('cylinder'))
        prism_nums = sum(1 for s in name_list if str(s).startswith('prism'))
        cone_nums = sum(1 for s in name_list if str(s).startswith('cone'))
        torus_nums = sum(1 for s in name_list if str(s).startswith('torus'))

    print(f"基元统计: Cyl={cylinder_nums}, Prism={prism_nums}, Cone={cone_nums}, Torus={torus_nums}")

    cp_nums = cylinder_nums + prism_nums
    cpc_nums = cp_nums + cone_nums
    cpct_nums = cpc_nums + torus_nums

    # 4. 创建模型 (完全复用您的创建函数)
    custom_cylinder_list = cylinder_model_create(
        radius_list[:cylinder_nums],
        bottom_center_list[:cylinder_nums],
        axis_vector_list[:cylinder_nums],
        height_list[:cylinder_nums]
    )

    custom_prism_list = prism_model_create(
        prism_type_list[cylinder_nums:cp_nums],
        side_n_list[cylinder_nums:cp_nums],
        axis_vector_list[cylinder_nums:cp_nums],
        side_plane_length_list[cylinder_nums:cp_nums],
        side_plane_width_list[cylinder_nums:cp_nums],
        bottom_center_list[cylinder_nums:cp_nums],
        radius_list[cylinder_nums:cp_nums],
        height_list[cylinder_nums:cp_nums],
        length_list[cylinder_nums:cp_nums],
        width_list[cylinder_nums:cp_nums]
    )

    custom_cone_list = cone_model_create(
        bottom_center_list[cp_nums:cpc_nums],
        axis_vector_list[cp_nums:cpc_nums],
        radius_list[cp_nums:cpc_nums],
        cone_r_top_list[cp_nums:cpc_nums],
        height_list[cp_nums:cpc_nums],
        topology_list[cp_nums:cpc_nums]
    )

    custom_torus_list = torus_model_create(
        bottom_center_list[cpc_nums:cpct_nums],
        axis_vector_list[cpc_nums:cpct_nums],
        radius_list[cpc_nums:cpct_nums],
        torus_minor_r_list[cpc_nums:cpct_nums],
        topology_list[cpc_nums:cpct_nums]
    )

    custom_sphere_list = sphere_model_create(
        bottom_center_list[cpct_nums:],
        radius_list[cpct_nums:]
    )

    # 5. 后处理 (布尔、融合、倒角、缝合)
    custom_list = custom_cylinder_list + custom_prism_list + custom_cone_list + custom_torus_list + custom_sphere_list

    # 切割
    custom_filtered_list = cut_shapes(custom_list, topology_list)

    # 融合
    fused_shape = fused_shapes(custom_filtered_list)

    if fused_shape:
        # 倒圆角
        # 注意: 传入的列表索引必须正确，对应 Torus 的部分
        fillet_shape, _ = fillet_opt3(
            fused_shape,
            bottom_center_list[cpc_nums:cpct_nums],
            axis_vector_list[cpc_nums:cpct_nums],
            radius_list[cpc_nums:cpct_nums],
            torus_minor_r_list[cpc_nums:cpct_nums],
            topology_list[cpc_nums:cpct_nums]
        )

        # 缝合与修复
        sewed = sew_shape(fillet_shape)
        cleaned_fused_shape = unify_shape_domains(sewed)

        # 6. 导出 STEP
        step_writer = STEPControl_Writer()
        Interface_Static.SetCVal("write.step.schema", "AP203")
        progress = Message_ProgressRange()
        step_writer.Transfer(cleaned_fused_shape, STEPControl_ManifoldSolidBrep, StepData_ConfParameters(), True, progress)
        step_writer.Write(step_file_name)
        print(f"STEP文件成功保存到: {step_file_name}")

        # 7. 导出 STL
        if save_stl:
            try:
                from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
                from OCC.Core.StlAPI import StlAPI_Writer
                mesh = BRepMesh_IncrementalMesh(cleaned_fused_shape, 0.01)
                mesh.Perform()
                stl_writer = StlAPI_Writer()
                stl_writer.SetASCIIMode(False)
                stl_writer.Write(cleaned_fused_shape, stl_file_name)
                print(f"STL成功导出")
            except Exception as e:
                print(f"STL导出出错: {e}")

        # 8. 可视化
        if True:
            display, start_display, _, _ = init_display(size=(1024, 768))
            display.DisplayShape(cleaned_fused_shape, update=True)
            start_display()

    else:
        print("错误: 模型融合失败 (Fused shape is None)")



    # # 使用read_excel函数读取文件，指定sheet_name参数选择特定的工作表，默认读取第一个工作表
    # df = pd.read_excel(file_path, sheet_name=0)

    # # 将字符串列表转换为数值列表
    # name_list = df['name'].tolist()
    # topology_list = [None if np.isnan(item) else item for item in df['topology'].tolist()]
    # bottom_center_list = [str_to_array(item) for item in df['bottom_center'].tolist()]
    # axis_vector_list = [str_to_array(item) for item in df['axis_vector'].tolist()]
    # side_plane_length_list = [str_to_array(item) for item in df['side_plane_length'].tolist()]
    # side_plane_width_list = [str_to_array(item) for item in df['side_plane_width'].tolist()]
    # radius_list = [None if np.isnan(item) else item for item in df['radius'].tolist()]
    # height_list = [None if np.isnan(item) else item for item in df['height'].tolist()]
    # length_list = [None if np.isnan(item) else item for item in df['length'].tolist()]
    # width_list = [None if np.isnan(item) else item for item in df['width'].tolist()]
    # side_n_list = [None if np.isnan(item) else item for item in df['side_n'].tolist()]
    # prism_type_list = [None if np.isnan(item) else item for item in df['prism_type'].tolist()]
    # cone_r_top_list = [None if np.isnan(item) else item for item in df['cone_r_top'].tolist()]
    # torus_minor_r_list = [None if np.isnan(item) else item for item in df['torus_minor_r'].tolist()]
    # # fillet_radius_list = [None if np.isnan(item) else item for item in df['fillet_radius'].tolist()]  # TODO 圆角使用

    # cylinder_nums = sum(1 for shape in name_list if shape.startswith('cylinder'))
    # prism_nums = sum(1 for shape in name_list if shape.startswith('prism'))
    # cone_nums = sum(1 for shape in name_list if shape.startswith('cone'))
    # torus_nums = sum(1 for shape in name_list if shape.startswith('torus'))
    # sphere_nums = sum(1 for shape in name_list if shape.startswith('sphere'))

    # cp_nums = cylinder_nums + prism_nums
    # cpc_nums = cp_nums + cone_nums
    # cpct_nums = cpc_nums + torus_nums

    # custom_cylinder_list = cylinder_model_create(radius_list[:cylinder_nums],
    #                                              bottom_center_list[:cylinder_nums],
    #                                              axis_vector_list[:cylinder_nums],
    #                                              height_list[:cylinder_nums])

    # # custom_cylinder_list = cylinder_model_create3(radius_list[:cylinder_nums], bottom_center_list[:cylinder_nums],
    # #                                               axis_vector_list[:cylinder_nums], height_list[:cylinder_nums],
    # #                                               fillet_radius_list[:cylinder_nums])

    # # custom_cylinder_list = cylinder_model_create4(radius_list[:cylinder_nums],
    # #                                               bottom_center_list[:cylinder_nums],
    # #                                               axis_vector_list[:cylinder_nums],
    # #                                               height_list[:cylinder_nums],
    # #                                               bottom_center_list[cpc_nums:cpct_nums],
    # #                                               axis_vector_list[cpc_nums:cpct_nums],
    # #                                               radius_list[cpc_nums:cpct_nums],
    # #                                               torus_minor_r_list[cpc_nums:cpct_nums],
    # #                                               topology_list[cpc_nums:cpct_nums])

    # custom_prism_list = prism_model_create(prism_type_list[cylinder_nums:cp_nums],
    #                                        side_n_list[cylinder_nums:cp_nums],
    #                                        axis_vector_list[cylinder_nums:cp_nums],
    #                                        side_plane_length_list[cylinder_nums:cp_nums],
    #                                        side_plane_width_list[cylinder_nums:cp_nums],
    #                                        bottom_center_list[cylinder_nums:cp_nums],
    #                                        radius_list[cylinder_nums:cp_nums],
    #                                        height_list[cylinder_nums:cp_nums],
    #                                        length_list[cylinder_nums:cp_nums],
    #                                        width_list[cylinder_nums:cp_nums])

    # custom_cone_list = cone_model_create(bottom_center_list[cp_nums:cpct_nums],
    #                                      axis_vector_list[cp_nums:cpc_nums],
    #                                      radius_list[cp_nums:cpc_nums],
    #                                      cone_r_top_list[cp_nums:cpc_nums],
    #                                      height_list[cp_nums:cpc_nums],
    #                                      topology_list[cp_nums:cpc_nums])

    # custom_torus_list = torus_model_create(bottom_center_list[cpc_nums:cpct_nums],
    #                                        axis_vector_list[cpc_nums:cpct_nums],
    #                                        radius_list[cpc_nums:cpct_nums],
    #                                        torus_minor_r_list[cpc_nums:cpct_nums],
    #                                        topology_list[cpc_nums:cpct_nums])

    # custom_sphere_list = sphere_model_create(bottom_center_list[cpct_nums:], radius_list[cpct_nums:])

    # # 启动一个简单的显示窗口# 将上述独立模型添加到一个顶层组合体中，并导出为STEP文件中
    # custom_list = custom_cylinder_list + custom_prism_list + custom_cone_list + custom_torus_list + custom_sphere_list
    # custom_filtered_list = cut_shapes(custom_list, topology_list)

    # # # 创建一个组合体
    # # compound = TopoDS_Compound()
    # # builder = BRep_Builder()
    # # builder.MakeCompound(compound)
    # # display, start_display, add_menu, add_function_to_menu = init_display(size=(1024, 768))
    # # for custom in custom_filtered_list:
    # #     if custom:
    # #         builder.Add(compound, custom)
    # #         display.DisplayShape(custom, update=True)
    # # start_display()

    # fused_shape = fused_shapes(custom_filtered_list)
    # # 倒圆角
    # fillet_shape, edge_list = fillet_opt3(fused_shape, bottom_center_list[cpc_nums:cpct_nums],
    #                                       axis_vector_list[cpc_nums:cpct_nums], radius_list[cpc_nums:cpct_nums],
    #                                       torus_minor_r_list[cpc_nums:cpct_nums], topology_list[cpc_nums:cpct_nums])
    # sewed = sew_shape(fillet_shape)  # 实体修复
    # cleaned_fused_shape = unify_shape_domains(sewed)

    # # 导出组合体为STEP文件
    # step_writer = STEPControl_Writer()
    # Interface_Static.SetCVal("write.step.schema", "AP203")  # 选择 STEP 文件的版本 (AP203, AP214, etc.)

    # # 将组合体加入到STEP writer中
    # # 创建一个空的进度范围对象
    # progress = Message_ProgressRange()
    # conf = StepData_ConfParameters()

    # # 将组合体加入到STEP writer中
    # step_writer.Transfer(cleaned_fused_shape, STEPControl_ManifoldSolidBrep, conf, True, progress)

    # # 写入STEP文件
    # step_writer.Write(step_file_name)
    # print("STEP文件成功保存到", step_file_name)

    # # 显示前检查形状有效性
    # display, start_display, add_menu, add_function_to_menu = init_display(size=(1024, 768))
    # if isinstance(cleaned_fused_shape, TopoDS_Shape) and not cleaned_fused_shape.IsNull():
    #     display.DisplayShape(cleaned_fused_shape, update=True)
    #     start_display()
    # else:
    #     print(f"错误: 无效形状 - {file_path}")

    # shape = cq.importers.importStep(step_file_name)
    # cq.exporters.export(shape, stl_file_name, exportType='STL',
    #                     tolerance=0.01,  # 较小值保留更多细节（单位：mm）
    #                     angularTolerance=0.01)  # 角度容差（单位：弧度）
    # print(f"STL成功导出为 {stl_file_name}")
