import math
import os.path

import numpy as np
import pandas as pd
import open3d as o3d
import ast
import re
import shutil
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
from OCC.Core.TopExp import TopExp_Explorer, topexp_MapShapesAndAncestors, topexp
from OCC.Core.TopLoc import TopLoc_Location
from scipy.optimize import leastsq
from OCC.Core.Bnd import Bnd_Box
from OCC.Core.BRepBndLib import brepbndlib
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_Copy
from OCC.Core.ShapeFix import ShapeFix_Solid
from OCC.Core.BRepBuilderAPI import BRepBuilderAPI_MakeSolid
from OCC.Core.BRepLib import breplib
from OCC.Core.GeomAbs import GeomAbs_Circle
from OCC.Core.BRepTools import breptools
from OCC.Core.Interface import Interface_Static_SetCVal
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.TopTools import TopTools_IndexedDataMapOfShapeListOfShape, TopTools_ListIteratorOfListOfShape
from OCC.Core.BRepAdaptor import BRepAdaptor_Surface
from OCC.Core.GeomAbs import GeomAbs_Line, GeomAbs_Plane


def get_bounding_box(shape):
    bbox = Bnd_Box()
    brepbndlib.Add(shape, bbox)
    return bbox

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


def cylinder_model_create(radius_list, center_list, center_axis_list, height_list, topology_list):
    custom_cylinder_list = []

    for i in range(len(radius_list)):
        if topology_list[i] != 4:
            axis = gp_Ax2(gp_Pnt(*center_list[i]), gp_Dir(*center_axis_list[i]))
            cyl_model = BRepPrimAPI_MakeCylinder(axis, radius_list[i], height_list[i]).Shape()
            custom_cylinder_list.append(cyl_model)
        else:
            custom_cylinder_list.append(None)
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

# def cone_model_create(center_list, center_axis_list, r_bottom_list, r_top_list, height_list, topology_list):
#     custom_cone_list = []
#     # 创建自定义轴向的圆台
#     for i in range(len(r_bottom_list)):
#         if topology_list[i] != 4:
#             custom_cone_list.append(BRepPrimAPI_MakeCone(gp_Ax2(gp_Pnt(*center_list[i]),
#                                     gp_Dir(*center_axis_list[i])), r_bottom_list[i], r_top_list[i], height_list[i]).Shape())
#         else:
#             custom_cone_list.append(None)
#     return custom_cone_list

def cone_model_create(center_list, center_axis_list, r_bottom_list, r_top_list, height_list, topology_list):
    custom_cone_list = []
    EPS_R = 1e-3   # mm，> 1e-7 基本能避开 OCC Confusion
    EPS_H = 1e-3
    CYL_TOL = 1e-3  # |r1 - r2| < 1e-4 mm 视为圆柱
    # 创建自定义轴向的圆台
    for i in range(len(r_bottom_list)):
        if topology_list[i] != 4:
            r1 = float(r_bottom_list[i])   # 你实际变量名替换
            r2 = float(r_top_list[i])
            h  = float(height_list[i])

            # 1) 绝对值防负（拟合数值抖动）
            r1 = abs(r1)
            r2 = abs(r2)

            # 2) 统一 r1 >= r2（避免“上/下”搞反导致 r2 负/异常）
            if r1 < r2:
                r1, r2 = r2, r1

            # 3) 退化处理：近似圆柱
            if abs(r1 - r2) < CYL_TOL:  # mm，可按你们容差调
                # 这里建议改用 MakeCylinder，而不是硬做 cone
                custom_cone_list.append(BRepPrimAPI_MakeCylinder(gp_Ax2(gp_Pnt(*center_list[i]),
                                    gp_Dir(*center_axis_list[i])), r1, h).Shape())
                continue

            # 4) 合法性检查：半径/高度不能太小
            if r1 < EPS_R or h < EPS_H:
                print(f"[WARN] skip cone i={i}: r1={r1:.6g}, r2={r2:.6g}, h={h:.6g}")
                continue

            if r2 <= EPS_R: r2 = 0

            custom_cone_list.append(
                BRepPrimAPI_MakeCone(
                    gp_Ax2(gp_Pnt(*center_list[i]), gp_Dir(*center_axis_list[i])),
                    r1, r2, h
                ).Shape()
            )

            # print('bottom_r:', r1)
            # print('top_r:', r2)
            # print('h:', h)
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


def sphere_model_create(center_list, r_list, topology_list):
    custom_sphere_list = []
    # 创建自定义球
    for i in range(len(r_list)):
        if topology_list[i] != 4:
            custom_sphere_list.append(BRepPrimAPI_MakeSphere(gp_Pnt(*center_list[i]), r_list[i]).Shape())
        else:
            custom_sphere_list.append(None)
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


# def create_prism_with_axis(n_sides, radius, height, center_point, axis_dir, side_axis_vector):
#     # # 创建底面
#     # polygon_points = create_regular_polygon(n_sides, radius)
#     # polygon_wire = create_polygon_wire(polygon_points)
#     # bottom_face = BRepBuilderAPI_MakeFace(polygon_wire).Face()
#     #
#     # # 创建棱柱
#     # prism_vec = gp_Vec(0, 0, height)  # 正棱柱
#     # prism_maker = BRepPrimAPI_MakePrism(polygon_wire, prism_vec)
#     # prism_shape = prism_maker.Shape()
#     #
#     # # 创建顶面
#     # top_wire = BRepBuilderAPI_MakePolygon()
#     # for point in polygon_points:
#     #     top_wire.Add(gp_Pnt(point.X(), point.Y(), height))
#     # top_wire.Close()
#     # top_face = BRepBuilderAPI_MakeFace(top_wire.Wire()).Face()
#     #
#     # # 将顶面和底面添加到棱柱体上
#     # result_shape = BRepAlgoAPI_Fuse(prism_shape, bottom_face).Shape()
#     # result_shape = BRepAlgoAPI_Fuse(result_shape, top_face).Shape()

#     # 创建底面的轮廓
#     polygon_points = create_regular_polygon(n_sides, radius)
#     polygon_wire = create_polygon_wire(polygon_points)

#     # 创建底面，底面位置在z = 0
#     bottom_face = BRepBuilderAPI_MakeFace(polygon_wire).Face()

#     # 拉伸底面以生成棱柱
#     prism_vec = gp_Vec(0, 0, height)
#     prism_maker = BRepPrimAPI_MakePrism(bottom_face, prism_vec)
#     result_shape = prism_maker.Shape()

#     # 平移
#     result_shape = center_translate(result_shape, center_point)

#     # 计算原点坐标系下的侧面的法向量
#     side_normals = calculate_side_normals(polygon_points, height)
#     side_normal_array = [side_normals[0].X(), side_normals[0].Y(), side_normals[0].Z()]

#     # 旋转并计算旋转后坐标系下的侧面法向量
#     result_shape, side_normal_array = axis_rotation(result_shape, center_point, (0, 0, 1), axis_dir, side_normal_array)

#     # 再根据侧面法向量进行旋转
#     result_shape = side_axis_rotation(result_shape, center_point, side_normal_array, side_axis_vector, axis_dir)

#     return result_shape

def create_prism_with_axis(n_sides, radius, height, center_point, axis_dir, side_axis_vector):
    # === [安全检查 1]：参数基本检查 ===
    # 防止半径或高度过小导致几何退化
    if radius < 1e-4:
        print(f" [Error] Prism 半径太小 ({radius})，跳过生成。")
        return None
    if abs(height) < 1e-4:
        print(f" [Error] Prism 高度太小 ({height})，跳过生成。")
        return None

    try:
        # 创建底面的轮廓
        polygon_points = create_regular_polygon(n_sides, radius)
        polygon_wire = create_polygon_wire(polygon_points)

        # 创建底面，底面位置在z = 0
        bottom_face = BRepBuilderAPI_MakeFace(polygon_wire).Face()

        # === [安全检查 2]：检查底面是否合法 ===
        # 噪声可能导致多边形顶点重合或自相交
        analyzer = BRepCheck_Analyzer(bottom_face)
        if not analyzer.IsValid():
            print(f" [Error] Prism 底面几何无效 (BRepCheck Failed)，跳过。")
            return None

        # 拉伸底面以生成棱柱
        prism_vec = gp_Vec(0, 0, height)

        # === [安全检查 3]：安全构建实体 ===
        # 使用 try-except 捕获底层 C++ 异常，防止整个程序闪退
        prism_maker = BRepPrimAPI_MakePrism(bottom_face, prism_vec)

        if not prism_maker.IsDone():
            print(f" [Error] Prism 拉伸操作未能完成 (IsDone=False)。")
            return None

        result_shape = prism_maker.Shape()

        if result_shape.IsNull():
            print(f" [Error] Prism 生成结果为空 (Null Shape)。")
            return None

        # -------------------------------------------------
        # 后续变换逻辑 (保持不变)
        # -------------------------------------------------

        # 平移
        result_shape = center_translate(result_shape, center_point)

        # 计算原点坐标系下的侧面的法向量
        # 注意：这里需要确保 calculate_side_normals 内部也有防错处理
        side_normals = calculate_side_normals(polygon_points, height)
        if not side_normals or len(side_normals) == 0:
             print(f" [Error] 无法计算侧面法向量。")
             return None

        side_normal_array = [side_normals[0].X(), side_normals[0].Y(), side_normals[0].Z()]

        # 旋转并计算旋转后坐标系下的侧面法向量
        result_shape, side_normal_array = axis_rotation(result_shape, center_point, (0, 0, 1), axis_dir, side_normal_array)

        # 再根据侧面法向量进行旋转
        result_shape = side_axis_rotation(result_shape, center_point, side_normal_array, side_axis_vector, axis_dir)

        return result_shape

    except Exception as e:
        print(f" [Critical] create_prism_with_axis 发生异常: {e}")
        # 返回 None，由上层函数决定如何处理（例如跳过该特征）
        return None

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


def is_inside_or_intersecting(inner_shape, outer_shape, containment_threshold=0.8):
    """
    判断 inner_shape 是否主要位于 outer_shape 的包围盒内部。
    用于判断：这个零件是不是在孔里？
    """
    box_inner = get_bounding_box(inner_shape)
    box_outer = get_bounding_box(outer_shape)

    if box_outer.IsOut(box_inner):
        return False # 完全不相交

    # 如果包围盒相交，进一步判断体积和中心
    # 简单策略：如果 inner 的中心点在 outer 的包围盒内，且 inner 体积小于 outer
    # 则认为 inner 可能是内部结构

    # 1. 检查体积比
    vol_inner = get_shape_volume(inner_shape)
    vol_outer = get_shape_volume(outer_shape)
    if vol_inner > vol_outer:
        return False # 比孔还大，不可能是孔内零件（可能是基体的一部分）

    # 2. 检查中心点
    xmin, ymin, zmin, xmax, ymax, zmax = box_inner.Get()
    center = gp_Pnt((xmin+xmax)/2, (ymin+ymax)/2, (zmin+zmax)/2)

    if not box_outer.IsOut(center):
        return True # 中心在包围盒内，且体积较小 -> 判定为内部零件

    return False

# ==============================================================================
# Direct Boolean baseline: volume-ordered sequential CAD-kernel Boolean
# ==============================================================================
def _db_safe_int(val, default=0):
    """Safely convert topology role to int. 0=fuse/new, 3=cut, 4=fillet."""
    try:
        return int(float(val)) if val is not None else default
    except Exception:
        return default


def _db_is_shape_valid_ref(shape):
    """
    Only check whether the OCC shape reference is usable.
    This is not a topology-validity check and is not used for rollback.
    """
    try:
        return (shape is not None) and (not shape.IsNull())
    except Exception:
        return False


def _db_shape_volume(shape):
    """
    Compute shape volume for ordering only.
    This is not volume monitoring after Boolean operations.
    """
    if not _db_is_shape_valid_ref(shape):
        return 0.0
    try:
        return float(get_shape_volume(shape))
    except Exception:
        return 0.0


def _db_boolean_once(current_shape, tool_shape, op_name):
    """
    Execute one standard CAD-kernel Boolean operation.

    Direct Boolean baseline:
    - no fuzzy tolerance;
    - no ShapeFix / Sewing;
    - no volume sanity check;
    - no rollback;
    - failed operation returns None and will be skipped by the caller.
    """
    if not _db_is_shape_valid_ref(current_shape) or not _db_is_shape_valid_ref(tool_shape):
        return None, False, "null_input"

    try:
        if op_name == "fuse":
            op = BRepAlgoAPI_Fuse(current_shape, tool_shape)
        elif op_name == "cut":
            op = BRepAlgoAPI_Cut(current_shape, tool_shape)
        else:
            return None, False, f"unsupported_op:{op_name}"

        # Explicit Build for pythonocc/OCC compatibility.
        try:
            op.Build()
        except Exception:
            # Some OCC wrappers build during construction; keep checking IsDone below.
            pass

        if not op.IsDone():
            return None, False, "not_done"

        out_shape = op.Shape()
        if not _db_is_shape_valid_ref(out_shape):
            return None, False, "null_result"

        return out_shape, True, "success"

    except Exception as e:
        return None, False, f"exception:{str(e)}"


def direct_boolean_sequential(
    custom_list,
    topology_list,
    sort_by_volume=True,
    volume_eps=1e-9,
    verbose=True,
):
    """
    Direct Boolean baseline.

    Rules:
    1. Optionally sort all input instances by descending volume.
    2. Select the first positive-volume, non-cut, non-fillet instance as the initial base.
    3. Apply standard CAD-kernel Boolean operations sequentially.
       - topology 0/1/2/others: Fuse
       - topology 3: Cut
       - topology 4: Fillet feature; skipped here and handled by later direct fillet stage
    4. No semantic pre/post-cut grouping.
    5. No tool aggregation.
    6. No volume monitoring.
    7. No rollback/state transition.
    8. Failed Boolean operations are logged and skipped.

    Args:
        custom_list: list[TopoDS_Shape]
        topology_list: list[int or str], 0=fuse/new, 3=cut, 4=fillet
        sort_by_volume:
            True  -> volume-ordered sequential Direct Boolean
            False -> input-order sequential Direct Boolean
        volume_eps: minimum positive volume threshold for selecting base
        verbose: print logs

    Returns:
        final TopoDS_Shape or None
    """
    if not custom_list:
        if verbose:
            print("[Direct Boolean] 输入 shape 列表为空")
        return None

    # 1. Collect valid shape references.
    items = []
    for idx, shape in enumerate(custom_list):
        if not _db_is_shape_valid_ref(shape):
            continue

        topo = _db_safe_int(topology_list[idx] if idx < len(topology_list) else 0)
        vol = _db_shape_volume(shape)

        items.append({
            "idx": idx,
            "shape": shape,
            "topo": topo,
            "volume": vol,
        })

    if not items:
        if verbose:
            print("[Direct Boolean] 未找到有效 shape")
        return None

    # 2. Determine execution order.
    if sort_by_volume:
        # Volume ordering only changes sequence. It does NOT perform semantic grouping.
        items = sorted(items, key=lambda x: (-x["volume"], x["idx"]))
        order_name = "volume-desc"
    else:
        items = sorted(items, key=lambda x: x["idx"])
        order_name = "input-order"

    if verbose:
        print(f"\n[Direct Boolean] 开始顺序布尔装配 | order={order_name}")
        print("[Direct Boolean] 规则: fuse->并, cut->减, fillet->交给后续倒角阶段; "
              "无语义重排/无刀具聚合/无体积监控/无rollback")

    # 3. Select initial base.
    base_pos = None
    for pos, item in enumerate(items):
        topo = item["topo"]
        vol = item["volume"]

        # topo=3 is cut tool; topo=4 is fillet descriptor.
        # Both should not be used as initial positive base.
        if topo not in (3, 4) and vol > volume_eps:
            base_pos = pos
            break

    if base_pos is None:
        if verbose:
            print("[Direct Boolean] 未找到正体积基体，返回 None")
        return None

    base_item = items[base_pos]
    result = base_item["shape"]

    if verbose:
        print(f"[Direct Boolean] 初始基体: idx={base_item['idx']}, "
              f"topo={base_item['topo']}, vol={base_item['volume']:.6g}")

    # 4. Sequential Boolean execution.
    op_success = 0
    op_failed = 0
    op_skipped_fillet = 0

    for pos, item in enumerate(items):
        if pos == base_pos:
            continue

        idx = item["idx"]
        topo = item["topo"]
        shape = item["shape"]
        vol = item["volume"]

        if topo == 4:
            # In your current pipeline, actual fillet construction requires
            # radius/axis/center lists and is performed after assembly by
            # fillet_cylinder_edges2() and fillet_torus().
            op_skipped_fillet += 1
            if verbose:
                print(f"[Direct Boolean] SKIP FILLET: idx={idx}, vol={vol:.6g} "
                      f"(handled by later fillet stage)")
            continue

        if topo == 3:
            op_name = "cut"
        else:
            op_name = "fuse"

        out_shape, ok, reason = _db_boolean_once(result, shape, op_name)

        if ok:
            result = out_shape
            op_success += 1
            if verbose:
                print(f"[Direct Boolean] {op_name.upper()} OK: idx={idx}, "
                      f"topo={topo}, vol={vol:.6g}")
        else:
            op_failed += 1
            if verbose:
                print(f"[Direct Boolean] {op_name.upper()} FAIL/SKIP: idx={idx}, "
                      f"topo={topo}, vol={vol:.6g}, reason={reason}")

    if verbose:
        print(f"[Direct Boolean] 完成: success={op_success}, "
              f"failed/skipped={op_failed}, fillet_skipped={op_skipped_fillet}")

    return result


def direct_assembly(custom_list, topology_list):
    """
    Replacement of the old direct_assembly() for Direct Boolean baseline.

    This keeps the original input/output signature:
        direct_assembly(custom_list, topology_list) -> TopoDS_Shape or None

    It implements volume-ordered sequential Direct Boolean, not SDA:
    - no base/tool semantic grouping;
    - no cut-tool aggregation;
    - no pre-cut/post-cut reasoning;
    - no volume monitoring;
    - no rollback.
    """
    return direct_boolean_sequential(
        custom_list=custom_list,
        topology_list=topology_list,
        sort_by_volume=False,
        volume_eps=1e-9,
        verbose=True,
    )

def robust_assembly(custom_list, topology_list):
    """
    执行优化的布尔运算流程：先融合所有实体，再统一扣除负体积。
    """
    print("\n[Robust Assembly] 开始执行鲁棒装配流程...")

    base_shapes = []
    cut_shapes = []

    # 1. 分类
    for shape, topo in zip(custom_list, topology_list):
        if shape is None: continue
        try: topo_val = int(float(topo))
        except: topo_val = 0

        if topo_val == 3: # Cut
            cut_shapes.append(shape)
        else: # New(0), Common(1), Fuse(2) -> 默认为实体融合
            base_shapes.append(shape)

    print(f"  -> 基体数量: {len(base_shapes)} | 刀具数量: {len(cut_shapes)}")

    if not base_shapes:
        return None

    # 2. 融合基体 (Sequential Fuse)
    main_body = base_shapes[0]
    for i in range(1, len(base_shapes)):
        # 简单的有效性检查
        if not BRepCheck_Analyzer(base_shapes[i]).IsValid(): continue

        fuse_op = BRepAlgoAPI_Fuse(main_body, base_shapes[i])
        if fuse_op.IsDone():
            main_body = fuse_op.Shape()
        else:
            print(f"  [警告] 基体 {i} 融合失败，已跳过")

    # 3. 执行切割 (Sequential Cut with Expanded Tools)
    # 由于我们在 apply_semantic_expansion 中已经把 cut_shapes 变大了，
    # 这里直接切由于容差问题导致的失败率会大幅降低。

    final_result = main_body
    for i, tool in enumerate(cut_shapes):
        # 可选：这里可以加 AABB 包围盒检测来加速，如果包围盒不相交则跳过

        cut_op = BRepAlgoAPI_Cut(final_result, tool)
        if cut_op.IsDone():
            temp_res = cut_op.Shape()
            if not temp_res.IsNull():
                final_result = temp_res
            else:
                print(f"  [警告] 切割导致模型为空，跳过刀具 {i}")
        else:
            print(f"  [警告] 刀具 {i} 切割操作失败")

    return final_result

# ==============================================================================
#  核心修复：智能分层装配 (Smart Layered Assembly)
# ==============================================================================
def smart_assembly(custom_list, topology_list):
    """
    智能判断布尔运算顺序：
    1. 识别 Cut 特征（刀具）。
    2. 将 Fuse 特征分为两类：
       - Pre-Cut (基体)：应该被切的。
       - Post-Cut (内嵌)：在孔里的，应该最后装配。
    3. 执行顺序：(Pre-Cut Unions) - (Cuts) + (Post-Cut Unions)
    """
    print("\n[Smart Assembly] 正在分析装配依赖关系...")

    cut_shapes = []
    fuse_shapes = []

    # 1. 初步分类
    for shape, topo in zip(custom_list, topology_list):
        if shape is None: continue
        try: topo_val = int(float(topo))
        except: topo_val = 0

        if topo_val == 3: # Cut
            cut_shapes.append(shape)
        else: # New(0), Common(1), Fuse(2) -> 视为加法
            fuse_shapes.append(shape)

    if not cut_shapes:
        print("  -> 无切割特征，直接融合所有实体。")
        return fused_shapes(fuse_shapes)

    if not fuse_shapes:
        return None

    # 2. 智能分组 (Pre-Cut vs Post-Cut)
    pre_cut_group = []
    post_cut_group = []

    # 预计算所有刀具的包围盒，加速检测
    cut_bboxes = [get_bounding_box(c) for c in cut_shapes]
    cut_volumes = [get_shape_volume(c) for c in cut_shapes]

    for fuse_item in fuse_shapes:
        is_inner_feature = False

        # 检查该实体是否位于任意一个“刀具”内部
        f_vol = get_shape_volume(fuse_item)
        f_bbox = get_bounding_box(fuse_item)
        f_center = gp_Pnt(
            (f_bbox.CornerMin().X() + f_bbox.CornerMax().X())/2,
            (f_bbox.CornerMin().Y() + f_bbox.CornerMax().Y())/2,
            (f_bbox.CornerMin().Z() + f_bbox.CornerMax().Z())/2
        )

        for i, cut_item in enumerate(cut_shapes):
            # 判据：体积比刀具小，且中心在刀具包围盒内
            if f_vol < cut_volumes[i]:
                if not cut_bboxes[i].IsOut(f_center):
                    is_inner_feature = True
                    # print("  -> 检测到内嵌特征 (Post-Cut)，将保留至切割后添加。")
                    break

        if is_inner_feature:
            post_cut_group.append(fuse_item)
        else:
            pre_cut_group.append(fuse_item)

    print(f"  -> 分组结果: 基体={len(pre_cut_group)} | 刀具={len(cut_shapes)} | 内嵌件={len(post_cut_group)}")

    # 3. 执行第一阶段：构建基体 (Fuse Pre-Cuts)
    main_body = fused_shapes(pre_cut_group)
    if main_body is None and post_cut_group:
        # 极端情况：没有基体，只有内嵌件（比如悬空的销钉），则以内嵌件为主
        main_body = fused_shapes(post_cut_group)
        post_cut_group = []

    if main_body is None: return None

    # 4. 执行第二阶段：切割 (Cut)
    # 使用之前定义的 robust 切割逻辑（膨胀后的刀具）
    # 注意：这里直接切，因为形状已经预先膨胀过了
    final_shape = main_body
    for tool in cut_shapes:
        try:
            # AABB 预检
            if not get_bounding_box(final_shape).IsOut(get_bounding_box(tool)):
                cut_op = BRepAlgoAPI_Cut(final_shape, tool)
                if cut_op.IsDone():
                    temp = cut_op.Shape()
                    if not temp.IsNull():
                        final_shape = temp
        except:
            pass

    # 5. 执行第三阶段：添加内嵌件 (Fuse Post-Cuts)
    if post_cut_group:
        inner_structure = fused_shapes(post_cut_group)
        if inner_structure:
            fuse_op = BRepAlgoAPI_Fuse(final_shape, inner_structure)
            if fuse_op.IsDone():
                final_shape = fuse_op.Shape()

    return final_shape

def smart_assembly2(custom_list, topology_list):
    """
    智能分层装配策略 (Smart Layered Assembly - Tool Composition)

    策略变更：
    1. 识别并融合所有 [基体] (Pre-Cuts)。
    2. 识别并融合所有 [刀具] (Cuts) -> 组合成一个复合刀具。
    3. 执行 [基体] - [复合刀具]。
    4. 融合 [内嵌件] (Post-Cuts)。
    """
    print("\n[Smart Assembly] 正在执行刀具组合装配策略...")

    cut_shapes = []
    pre_cut_group = []  # 基体
    post_cut_group = [] # 内嵌件

    # 1. 初步分类
    temp_fuse_shapes = []
    temp_cut_shapes = [] # 仅用于检测包含关系

    for i, (shape, topo) in enumerate(zip(custom_list, topology_list)):
        if shape is None: continue
        try: topo_val = int(float(topo))
        except: topo_val = 0

        if topo_val == 3: # Cut
            cut_shapes.append(shape)
            temp_cut_shapes.append(shape)
        else: # Fuse
            temp_fuse_shapes.append(shape)

    if not cut_shapes:
        print("  -> 无切割特征，直接融合所有实体。")
        return fused_shapes(temp_fuse_shapes)

    if not temp_fuse_shapes:
        return None

    # 2. 智能分组 (Pre-Cut vs Post-Cut)
    # 预计算所有刀具的包围盒和体积
    cut_bboxes = [get_bounding_box(c) for c in temp_cut_shapes]
    cut_volumes = [get_shape_volume(c) for c in temp_cut_shapes]

    for fuse_item in temp_fuse_shapes:
        is_inner_feature = False

        f_vol = get_shape_volume(fuse_item)
        f_bbox = get_bounding_box(fuse_item)
        f_center = gp_Pnt(
            (f_bbox.CornerMin().X() + f_bbox.CornerMax().X())/2,
            (f_bbox.CornerMin().Y() + f_bbox.CornerMax().Y())/2,
            (f_bbox.CornerMin().Z() + f_bbox.CornerMax().Z())/2
        )

        for i, cut_vol in enumerate(cut_volumes):
            # 判据：体积比刀具小，且中心在刀具包围盒内
            if f_vol < cut_vol:
                if not cut_bboxes[i].IsOut(f_center):
                    is_inner_feature = True
                    break

        if is_inner_feature:
            post_cut_group.append(fuse_item)
        else:
            pre_cut_group.append(fuse_item)

    print(f"  -> 分组结果: 基体={len(pre_cut_group)} | 刀具={len(cut_shapes)} | 内嵌件={len(post_cut_group)}")

    # 3. 构建基体 (Fuse Base)
    main_body = fused_shapes(pre_cut_group)
    if main_body is None:
        # 如果没有基体（全是内嵌件），则以内嵌件为主
        main_body = fused_shapes(post_cut_group)
        post_cut_group = []

    if main_body is None: return None

    # 4. 构建复合刀具 (Fuse All Cuts) -> 关键步骤！
    # 将所有刀具融合成一个实体，这样重叠部分会自动处理，不会导致切割失效
    print("  -> 正在融合复合刀具...")
    compound_tool = fused_shapes(cut_shapes)

    # 5. 执行切割 (Single Cut Operation)
    final_shape = main_body
    if compound_tool:
        try:
            # AABB 预检
            if not get_bounding_box(final_shape).IsOut(get_bounding_box(compound_tool)):
                cut_op = BRepAlgoAPI_Cut(final_shape, compound_tool)
                if cut_op.IsDone():
                    temp = cut_op.Shape()
                    if not temp.IsNull():
                        final_shape = temp
                    else:
                        print("  [警告] 切割导致模型为空，保留原样")
                else:
                    print("  [警告] 切割操作失败 (API Error)")
            else:
                print("  [提示] 刀具与基体不相交，跳过切割")
        except Exception as e:
            print(f"  [错误] 切割过程异常: {e}")

    # 6. 添加内嵌件 (Fuse Post-Cuts)
    if post_cut_group:
        inner_structure = fused_shapes(post_cut_group)
        if inner_structure:
            fuse_op = BRepAlgoAPI_Fuse(final_shape, inner_structure)
            if fuse_op.IsDone():
                final_shape = fuse_op.Shape()

    return final_shape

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

def get_shape_volume(shape):
    """辅助函数：计算形状体积"""
    if shape is None or shape.IsNull():
        return 0.0
    props = GProp_GProps()
    try:
        brepgprop.VolumeProperties(shape, props)
        return props.Mass()
    except:
        return 0.0

def robust_boolean_cut(body_shape, tool_shape, fuzzy_val=0.1):
    """
    高鲁棒性布尔减运算
    1. 预修复输入 (ShapeFix)
    2. 启用模糊容差 (Fuzzy Tolerance) 解决微小重叠
    3. 检查输出有效性
    """
    if body_shape is None or tool_shape is None:
        print("[Error] 布尔运算输入为空")
        return body_shape

    # --- 1. 预处理：修复输入的拓扑错误 (Fix Orientation/Missing Seams) ---
    def fix_shape_input(shp):
        fixer = ShapeFix_Shape(shp)
        fixer.Perform()
        return fixer.Shape()

    solid_body = fix_shape_input(body_shape)
    solid_tool = fix_shape_input(tool_shape)

    # --- 2. 执行布尔运算 (带 Fuzzy Tolerance) ---
    # FuzzyValue 是解决"无效线"、"面重合"、"Sliver Face"的最强手段
    # 它允许 OCC 在计算交线时忽略小于 fuzzy_val 的微小误差
    algo = BRepAlgoAPI_Cut(solid_body, solid_tool)
    algo.SetFuzzyValue(fuzzy_val)  # 关键！建议 0.01 ~ 0.1mm
    algo.Build()

    if not algo.IsDone():
        print("[Error] 布尔算法执行失败 (Not Done)")
        return solid_body

    result_shape = algo.Shape()

    # --- 3. 结果检查 ---
    # 如果结果为空，或者不是有效实体
    if result_shape.IsNull():
        print("[Error] 布尔运算结果为空 (Null Shape)")
        return solid_body

    # 检查结果是否破损
    analyzer = BRepCheck_Analyzer(result_shape)
    if not analyzer.IsValid():
        print("[Warning] 布尔结果存在拓扑问题 (BRepCheck Failed)，尝试强制修复...")
        # 再次尝试修复结果
        result_shape = fix_shape_input(result_shape)

    # print("[Success] 布尔减运算成功")
    return result_shape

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

def common_fuse_cut2(shape1, shape2, shape1_type, shape2_type, volume_threshold=0.1,
                     sew_tol=1e-3, max_vol_increase_ratio=0.005):
    # 安全转换为整数，处理字符串类型的输入
    try:
        t1 = int(float(shape1_type)) if shape1_type is not None else 0
        t2 = int(float(shape2_type)) if shape2_type is not None else 0
    except:
        t1, t2 = 0, 0

    # 仅对差集类型处理：shape2 是 cut 工具，shape1 不是 cut 工具
    if t2 != 3 or t1 == 3:
        return shape1

    # 简单的布尔检查：不相交直接返回
    try:
        common = BRepAlgoAPI_Common(shape1, shape2)
        common.Build()
        if not common.IsDone():
            return shape1
    except:
        return shape1

    # Cut
    try:
        v1 = get_shape_volume(shape1)

        cut = BRepAlgoAPI_Cut(shape1, shape2)
        cut.Build()  # ✅关键：补上 Build
        if not cut.IsDone():
            return shape1

        cut_shape = cut.Shape()

        # 先修复一下再验（布尔后常见碎边/开壳）
        cut_shape = repair_shape(cut_shape, sew_tol=sew_tol, do_sew=True)

        if not is_valid(cut_shape):
            return shape1

        # 体积检查：防止误删
        v_cut = get_shape_volume(cut_shape)
        if v1 > 0 and (v_cut / v1 < volume_threshold):
            return shape1

        # 额外保险：Cut 后体积不应显著增加（允许极小误差）
        if v1 > 0 and (v_cut > v1 * (1.0 + max_vol_increase_ratio)):
            return shape1

        return cut_shape

    except:
        return shape1

def robust_boolean_fuse(shape1, shape2, fuzzy_val=0.1):
    """
    高鲁棒性布尔并运算 (Fuse)
    用于将两个刀具融合成一个复合刀具
    """
    if shape1 is None or shape2 is None:
        return shape1 if shape1 is not None else shape2

    # 1. 预处理
    def fix_shape_input(shp):
        fixer = ShapeFix_Shape(shp)
        fixer.Perform()
        return fixer.Shape()

    s1 = fix_shape_input(shape1)
    s2 = fix_shape_input(shape2)

    # 2. 执行布尔并 (Fuse)
    # 注意：Fuse 操作通常比 Cut 更稳定，但加 Fuzzy 依然有好处
    algo = BRepAlgoAPI_Fuse(s1, s2)
    algo.SetFuzzyValue(fuzzy_val)
    algo.Build()

    if not algo.IsDone():
        print("[Warning] 刀具融合失败 (Fuse Not Done)")
        return s1  # 融合失败保持原样，至少不崩溃

    result_shape = algo.Shape()

    # 3. 结果检查
    if result_shape.IsNull():
        return s1

    # 可选：检查结果是否破损 (稍微耗时，可根据需求开启)
    # analyzer = BRepCheck_Analyzer(result_shape)
    # if not analyzer.IsValid():
    #     result_shape = fix_shape_input(result_shape)

    return result_shape

def common_fuse_cut_opt_debug(shape1, shape2, shape1_type, shape2_type, volume_threshold=0.1, fuzzy_value=0.05):
    """
    返回 (ResultShape, OperationTypeString)
    OperationTypeString: "NONE", "FUSE", "CUT"
    """
    try:
        t1 = int(float(shape1_type)) if shape1_type is not None else 0
        t2 = int(float(shape2_type)) if shape2_type is not None else 0
    except Exception:
        t1, t2 = 0, 0

    # --- 1. FUSE 逻辑 (Cutter + Cutter) ---
    if t1 == 3 and t2 == 3:
        fused_tool = robust_boolean_fuse(shape1, shape2, fuzzy_val=float(fuzzy_value))
        if is_null(fused_tool):
            return shape1, "NONE"
        return fused_tool, "FUSE"

    # --- 2. CUT 逻辑 (Base - Cutter) ---
    # 如果 shape1 是 Cutter (且 shape2 不是 Cutter)，或者 shape2 不是 Cutter -> 不操作
    if t1 == 3 or t2 != 3:
        return shape1, "NONE"

    # 执行切削
    cut_shape = robust_boolean_cut(shape1, shape2, fuzzy_val=float(fuzzy_value))

    if cut_shape is None or is_null(cut_shape):
        return shape1, "NONE"

    # 这里不做体积判断，体积判断交给外层，只负责返回运算结果
    return cut_shape, "CUT"

def common_fuse_cut_opt(shape1, shape2, shape1_type, shape2_type, volume_threshold=0.1, fuzzy_value=0.05):
    try:
        t1 = int(float(shape1_type)) if shape1_type is not None else 0
        t2 = int(float(shape2_type)) if shape2_type is not None else 0
    except Exception:
        t1, t2 = 0, 0

    # # --- 新增逻辑：如果两个都是 Cutter (3)，尝试融合 ---
    # if t1 == 3 and t2 == 3:
    #     # 尝试将两个刀具融合成一个新刀具
    #     # 逻辑：New_Cutter = Cutter1 U Cutter2
    #     fused_tool = robust_boolean_fuse(shape1, shape2, fuzzy_val=float(fuzzy_value))

    #     # 简单的体积校验：融合后的体积应该 >= 原来的任意一个
    #     # 如果融合失败或者体积异常，就返回原shape1，不做改变
    #     if is_null(fused_tool):
    #         return shape1

    #     return fused_tool

    # --- 原有逻辑：仅处理 Base - Cutter ---
    # 如果 shape1 是 Cutter (且 shape2 不是 Cutter，前面已处理双Cutter)，或者 shape2 不是 Cutter
    # 则不进行切削操作
    if t1 == 3 or t2 != 3:
        return shape1

    # 下面是正常的切削逻辑 (Base - Tool)

    # (可选) 快速包围盒检测或Common检测可以放在这里加速

    # 执行切削
    cut_shape = robust_boolean_cut(shape1, shape2, fuzzy_val=float(fuzzy_value))

    # 检查返回的 Shape 是否有效
    if cut_shape is None or is_null(cut_shape):
        return shape1

    # 体积防呆
    v1 = get_shape_volume(shape1)
    v_cut = get_shape_volume(cut_shape)

    # 如果切割导致体积几乎消失（可能是误操作），回退
    if v1 > 0 and (v_cut / v1 < volume_threshold):
        return shape1

    return cut_shape

def common_fuse_cut_opt2(shape1, shape2, shape1_type, shape2_type, volume_threshold=0.1, fuzzy_value=0.05):
    try:
        t1 = int(float(shape1_type)) if shape1_type is not None else 0
        t2 = int(float(shape2_type)) if shape2_type is not None else 0
    except Exception:
        t1, t2 = 0, 0

    # 仅对差集类型处理：shape2 是 cutter (3) 且 shape1 不是 cutter
    if t2 != 3 or t1 == 3:
        return shape1

    # (可选) 先确认有真实相交，这一步其实可以保留用于快速筛选
    common = BRepAlgoAPI_Common(shape1, shape2)
    try:
        common.SetFuzzyValue(float(fuzzy_value))
    except Exception:
        pass
    common.Build()
    if (not common.IsDone()) or is_null(common.Shape()):
        return shape1

    # --- [修正重点] ---
    # robust_boolean_cut 内部已经执行了 .SetFuzzyValue 和 .Build
    # 并直接返回了结果 Shape。

    cut_shape = robust_boolean_cut(shape1, shape2, fuzzy_val=float(fuzzy_value))

    # 检查返回的 Shape 是否有效
    if cut_shape is None or is_null(cut_shape):
        return shape1

    # 体积防呆（保留你的逻辑）
    v1 = get_shape_volume(shape1)
    v_cut = get_shape_volume(cut_shape)

    # 逻辑检查：如果切割后的体积 v_cut 极其微小（不到原体积的 10%），通常认为是计算错误导致主体丢失
    if v1 > 0 and (v_cut / v1 < volume_threshold):
        return shape1

    return cut_shape

def create_sphere(center, radius):
    """生成球体"""
    sphere_maker = BRepPrimAPI_MakeSphere(center, radius)
    sphere_shape = sphere_maker.Shape()
    return sphere_shape


# === 修复: 增强鲁棒性的切割列表处理 ===
def scale_shape_for_cut(shape, shape_type, scale_factor=1.05, length_extension=2.0):
    """
    创新点实现：对用于切割的负体积进行'膨胀'处理，确保布尔运算的鲁棒性。
    防止因拟合误差导致的Z-fighting（重合面闪烁）或未穿透问题。
    """
    # 仅针对圆柱、圆锥等轴向特征进行轴向拉伸
    # 这里使用简单的缩放作为示例，更精细的做法是重建一个更大的基元
    # 为了演示，我们假设输入的是基元参数，重新生成会更好。
    # 但如果只能操作 shape，由于 OCC 修改 Shape 几何较复杂，
    # 简单的策略是：在生成 Cut 类基元时（create函数里），直接给 Height 加上冗余量！

    # 这里我们只返回原状，建议在 cylinder_model_create 内部判断 topology==3 时，height += 5.0
    return shape

def robust_boolean_operation(base_shapes, cut_shapes_info):
    """
    创新点：分层布尔运算策略
    1. 先将所有实体部分融合 (Union)
    2. 再统一扣除负体积 (Difference)
    """
    # 1. Base Fusion
    if not base_shapes:
        return None

    main_body = base_shapes[0]
    # 进度条或日志
    print(f"执行融合操作，基体数量: {len(base_shapes)}")

    for i in range(1, len(base_shapes)):
        # AABB 预检查 (优化点)
        bbox1 = get_bounding_box(main_body)
        bbox2 = get_bounding_box(base_shapes[i])
        if bbox1.IsOut(bbox2):
            # 如果完全不接触，可能不需要Fuse（但也可能构成多实体组合），视需求而定
            # 在 STEP 中允许非连通实体，但在布尔运算中通常需要接触
            pass

        fuse = BRepAlgoAPI_Fuse(main_body, base_shapes[i])
        if fuse.IsDone():
            main_body = fuse.Shape()
        else:
            print(f"警告: 融合第 {i} 个部件失败，保留原样")

    # 2. Cut Operation (Robust)
    print(f"执行切割操作，刀具数量: {len(cut_shapes_info)}")

    final_shape = main_body
    for cut_item in cut_shapes_info:
        tool_shape = cut_item['shape']
        # 创新点：这里假设 tool_shape 已经在生成时做了“膨胀”处理

        # AABB 检查：只切那些相交的
        bbox_main = get_bounding_box(final_shape)
        bbox_tool = get_bounding_box(tool_shape)

        if bbox_main.IsOut(bbox_tool):
            continue # 没碰到，不需要切

        cut_op = BRepAlgoAPI_Cut(final_shape, tool_shape)
        if cut_op.IsDone():
            temp_shape = cut_op.Shape()
            # 完整性检查：防止切没了
            if not temp_shape.IsNull():
                final_shape = temp_shape
            else:
                print("警告: 切割导致模型为空，跳过")
        else:
            print("警告: 切割操作失败")

    return final_shape

# 替代原来的 cut_shapes 和 fused_shapes
def optimized_assembly(custom_list, topology_list):
    """
    将混乱的列表重组为有序的装配流
    """
    base_parts = []
    cut_parts = []

    for shape, topo in zip(custom_list, topology_list):
        if shape is None: continue

        # 安全转换
        try: topo = int(float(topo))
        except: topo = 0

        if topo == 3: # 差集 (Cut)
            cut_parts.append({'shape': shape, 'topo': topo})
        else: # 0(New), 1(Common), 2(Fuse) -> 统统视为加法
            # 注意：Common（交集）逻辑比较特殊，这里简化为先融合
            base_parts.append(shape)

    # 执行鲁棒布尔
    return robust_boolean_operation(base_parts, cut_parts)

# ==============================================================================
#  1. 创新点核心实现：自适应语义膨胀 (Adaptive Semantic Expansion)
# ==============================================================================
def calculate_global_centroid(data_dict):
    """
    计算所有实体特征(Fuse/New)的大致几何质心，作为'内部'参考点。
    """
    centers = []
    topo_list = data_dict.get('topology', [])
    bottom_list = data_dict.get('bottom_center', [])
    height_list = data_dict.get('height', [])
    axis_list = data_dict.get('axis_vector', [])

    for i, topo in enumerate(topo_list):
        # 只考虑实体 (0: New, 2: Fuse)，不考虑 Cut
        try:
            val = int(float(topo))
            if val in [0, 2] and i < len(bottom_list) and bottom_list[i] is not None:
                # 简单估算：取特征的几何中心
                h = float(height_list[i]) if i < len(height_list) and height_list[i] else 0
                axis = np.array(axis_list[i]) if i < len(axis_list) and axis_list[i] is not None else np.array([0,0,1])
                # 中心 = 底面 + 轴向 * (H/2)
                mid_point = np.array(bottom_list[i]) + axis * (h / 2.0)
                centers.append(mid_point)
        except:
            continue

    if not centers:
        return np.array([0, 0, 0]) # 兜底
    return np.mean(centers, axis=0)

def check_expansion_allowed(is_visible):
    """
    判断膨胀是否允许。
    逻辑简化：
    1. 如果面是可见的 (Visible/Scanned) -> 禁止膨胀 (保持精度)。
    2. 如果面是不可见的 (Invisible/Inferred) -> 允许膨胀 (确保拓扑连接)。
    """
    # 如果可见，则不允许膨胀；不可见，则允许
    return not is_visible

def apply_semantic_expansion(
    data_dict,
    use_expansion=True,
    expansion_ratio=0.05,  # 推荐：5% 的比例
    min_expansion=0.01,    # 推荐：最小 0.01mm
    max_expansion=1.0,     # 推荐：最大 1.0mm (防止破坏结构)
):
    """
    自适应语义膨胀算法 (最终修正版)
    逻辑：基于可见性标志(Visibility)和几何形态(Geometry)对特征进行单向或双向延伸。
    """
    if not use_expansion:
        print("[Info] 自适应膨胀已关闭 (use_expansion=False)")
        return data_dict

    print(f"\n[Smart Expansion] 正在执行自适应膨胀 (Limit: {max_expansion}mm...")

    # --- 1. 获取数据列表 ---
    type_list = data_dict.get('type', [])
    name_list = data_dict.get('name', [])
    topology_list = data_dict.get('topology', [])
    height_list = data_dict.get('height', [])
    radius_list = data_dict.get('radius', [])
    cone_r_top_list = data_dict.get('cone_r_top', [])
    # cone_angle_list = data_dict.get('cone_angle', [])
    bottom_center_list = data_dict.get('bottom_center', [])
    axis_vector_list = data_dict.get('axis_vector', [])
    length_list = data_dict.get('length', [])
    width_list = data_dict.get('width', [])

    # 获取可见性标志 (默认为 False/不可见/允许膨胀)
    bottom_visible_list = data_dict.get('bottom_visible', [False]*len(topology_list))
    top_visible_list = data_dict.get('top_visible', [False]*len(topology_list))

    def parse_bool(val):
        return str(val).lower() in ['true', '1']

    count = 0
    for i, topo in enumerate(topology_list):
        try:
            topo_val = int(float(topo)) if topo is not None else 0
        except: topo_val = 0

        # [修改点 1] 将判断条件从 [3] 改为 [0, 3]，允许 Base 特征进入逻辑
        if topo_val in [0, 3]:
            h_old = float(height_list[i]) if height_list[i] is not None else 0.0
            if h_old <= 1e-6: continue

            # --- [新增逻辑] 根据拓扑类型区分膨胀参数 ---
            if topo_val == 3:
                # Case A: Cut (切削) 特征
                # 策略：通常需要较激进的膨胀，以确保完全切穿基体，避免留薄皮
                cur_ratio = expansion_ratio
                cur_min = min_expansion
                cur_max = max_expansion
            else:
                # Case B: Fuse/Base (融合) 特征
                # 策略：通常只需要微量膨胀以确保接触面重叠(Overlap)，防止共面问题
                # 建议：系数设为 Cut 的 30%~50%，或者设定独立的阈值
                cur_ratio = expansion_ratio * 0.003  # 示例：仅使用一半的比例
                cur_min = min_expansion * 0.003      # 示例：下限减半
                cur_max = max_expansion * 0.003      # 示例：上限减半

            # --- 2. 计算基础膨胀量 delta ---
            radial_dim = 0.0
            if i < len(radius_list) and radius_list[i] is not None:
                radial_dim = float(radius_list[i]) * 2.0
            elif (i < len(length_list) and length_list[i] is not None):
                l = float(length_list[i])
                w = float(width_list[i])
                radial_dim = math.sqrt(l*l + w*w)

            # 对角线尺度 * 比例，并限制在 [Min, Max] 范围内
            # [修改点 2] 这里使用上面根据类型选定的 cur_xxx 参数
            reference_scale = math.sqrt(h_old*h_old + radial_dim * radial_dim)
            delta_base = np.clip(reference_scale * cur_ratio, cur_min, cur_max)

            # --- 3. 获取初始可见性 ---
            is_bot_vis = parse_bool(bottom_visible_list[i]) if i < len(bottom_visible_list) else False
            is_top_vis = parse_bool(top_visible_list[i]) if i < len(top_visible_list) else False

            # --- 4. 判定最终膨胀量 (可见则不膨胀) ---
            # 逻辑说明：
            # 对于 Cut：不可见意味着埋在实体里，需要延伸以切穿。
            # 对于 Fuse：不可见意味着与其他实体接触，需要延伸以确保重叠(Union)。
            # 可见面通常是零件的外表面，保持原样不膨胀是正确的。
            allow_bot = not is_bot_vis
            delta_bot = delta_base if allow_bot else 0.0

            allow_top = not is_top_vis
            delta_top = delta_base if allow_top else 0.0

            # [Debug] 打印决策信息
            if delta_bot > 0 or delta_top > 0:
                feat_name = name_list[i] if i < len(name_list) else str(i)
                # 增加类型显示的区分
                topo_str = "Cut" if topo_val == 3 else "Fuse"
                print(f"  [Debug] ID:{i} [{topo_str}] {feat_name}")
                print(f"      -> Params: Ratio={cur_ratio:.3f}, Range=[{cur_min:.3f}, {cur_max:.3f}]")
                print(f"      -> Bottom: Vis={is_bot_vis}, Exp={delta_bot:.3f}")
                print(f"      -> Top   : Vis={is_top_vis}, Exp={delta_top:.3f}")

            if delta_bot == 0 and delta_top == 0:
                continue

            # --- 6. 执行几何更新 (核心逻辑) ---
            # A. 更新高度
            new_h = h_old + delta_bot + delta_top
            print("new_h", new_h)
            height_list[i] = new_h

            # B. 更新底面中心 (关键坐标系修正)
            axis = np.array(axis_vector_list[i])
            norm = np.linalg.norm(axis)
            if norm > 1e-6:
                axis_unit = axis / norm
                p_bottom = np.array(bottom_center_list[i])

                # 【统一逻辑】：所有特征（圆柱/圆锥/棱柱）建模均沿 +Axis 生长。
                # 底面要"后退"(延伸)，必须逆着轴向移动 -> 减号。
                new_bottom_center = p_bottom - axis_unit * delta_bot
                print("new_bottom_center", new_bottom_center)

                bottom_center_list[i] = new_bottom_center

            # C. 圆台半径修正 (保持侧面斜率)
            feat_type_str = str(type_list[i]).lower().strip()
            is_cone = 'cone' in feat_type_str
            if is_cone:
                r_bot_old = float(radius_list[i])
                # 安全获取 Top Radius
                if i < len(cone_r_top_list) and cone_r_top_list[i] is not None:
                    r_top_old = float(cone_r_top_list[i])
                else:
                    r_top_old = r_bot_old

                # 计算斜率 (单位高度的半径变化)
                slope = (r_top_old - r_bot_old) / h_old

                # 修正底面半径
                # R_new = R(0) - delta * slope
                new_r_bot = r_bot_old - (delta_bot * slope)

                # 修正顶面半径
                # R_new = R(H) + delta * slope
                new_r_top = r_top_old + (delta_top * slope)

                # 安全保护：防止尖顶过度膨胀导致负半径
                if new_r_bot <= 1e-3: new_r_bot = 0
                if new_r_top <= 1e-3: new_r_top = 0

                radius_list[i] = new_r_bot
                if i < len(cone_r_top_list):
                    cone_r_top_list[i] = new_r_top

            count += 1

    print(f"  -> [统计] 已优化 {count} 个特征。")
    return data_dict

# 全局调试开关
DEBUG_DETAILED = True

def make_temp_shape(data_dict, idx):
    """
    辅助函数：内存中构建临时几何体
    """
    try:
        r_bot = float(data_dict['radius'][idx])
        h = float(data_dict['height'][idx])
        center = data_dict['bottom_center'][idx]
        axis = data_dict['axis_vector'][idx]

        gp_center = gp_Pnt(float(center[0]), float(center[1]), float(center[2]))
        gp_axis = gp_Dir(float(axis[0]), float(axis[1]), float(axis[2]))
        ax2 = gp_Ax2(gp_center, gp_axis)

        feat_type = str(data_dict['type'][idx]).lower()

        if 'cylinder' in feat_type:
            return BRepPrimAPI_MakeCylinder(ax2, r_bot, h).Shape()

        elif 'cone' in feat_type:
            r_top = r_bot
            cone_r_tops = data_dict.get('cone_r_top', [])
            if idx < len(cone_r_tops) and cone_r_tops[idx] is not None:
                r_top = float(cone_r_tops[idx])

            if r_top < 1e-3: r_top = 0.0
            return BRepPrimAPI_MakeCone(ax2, r_bot, r_top, h).Shape()
    except Exception as e:
        if DEBUG_DETAILED:
            print(f"    [Error] 构建临时几何体失败 ID:{idx}: {e}")
        return None
    return None

def get_circle_params(edge):
    """
    辅助函数：尝试从 Edge 中提取圆形参数
    返回: (True, Radius, Center_gp_Pnt) 或 (False, None, None)
    """
    try:
        curve_adaptor = BRepAdaptor_Curve(edge)
        # 检查是否为圆
        if curve_adaptor.GetType() == GeomAbs_Circle:
            circ = curve_adaptor.Circle()
            return True, circ.Radius(), circ.Location()
    except:
        pass
    return False, None, None

def detect_strict_edge_coincidence(shape_tool, shape_body, tol=0.1, tool_id=-1, body_id=-1):
    """
    核心检测函数 (带详细 Debug 版)
    """
    if shape_tool is None or shape_body is None:
        return False

    if DEBUG_DETAILED:
        print(f"    [Debug-OCC] 开始比对: 刀具#{tool_id} vs 工件#{body_id}")

    # 遍历刀具的圆边
    tool_exp = TopExp_Explorer(shape_tool, TopAbs_EDGE)
    t_idx = 0
    match_found = False

    while tool_exp.More():
        edge_t = topods.Edge(tool_exp.Current())
        is_circ_t, r_t, c_t = get_circle_params(edge_t)
        t_idx += 1

        if is_circ_t:
            # if DEBUG_DETAILED:
            #     print(f"      -> 刀具边 T{t_idx}: 圆 (R={r_t:.4f}, C={c_t.X():.2f},{c_t.Y():.2f},{c_t.Z():.2f})")

            # 遍历工件的圆边
            body_exp = TopExp_Explorer(shape_body, TopAbs_EDGE)
            b_idx = 0
            while body_exp.More():
                edge_b = topods.Edge(body_exp.Current())
                is_circ_b, r_b, c_b = get_circle_params(edge_b)
                b_idx += 1

                if is_circ_b:
                    # 计算差异
                    diff_r = abs(r_t - r_b)
                    diff_c = c_t.Distance(c_b)

                    # 判定重合
                    is_match = (diff_r < tol) and (diff_c < tol)

                    # [Debug] 如果很接近但没匹配上，打印原因
                    if DEBUG_DETAILED and (not is_match):
                        # 如果差异在 5倍容差内，打印出来看看为什么没匹配
                        if diff_r < tol * 10 and diff_c < tol * 10:
                            print(f"      [CloseMiss] T{t_idx} vs B{b_idx}:")
                            print(f"          半径差 dR={diff_r:.5f} (Tol={tol}) -> {'PASS' if diff_r<tol else 'FAIL'}")
                            print(f"          圆心差 dC={diff_c:.5f} (Tol={tol}) -> {'PASS' if diff_c<tol else 'FAIL'}")
                            print(f"          T_C=({c_t.X():.3f}, {c_t.Y():.3f}, {c_t.Z():.3f})")
                            print(f"          B_C=({c_b.X():.3f}, {c_b.Y():.3f}, {c_b.Z():.3f})")

                    if is_match:
                        if DEBUG_DETAILED:
                            print(f"      [MATCH] 发现重合! T{t_idx} (R={r_t:.4f}) == B{b_idx} (R={r_b:.4f})")
                            print(f"          dR={diff_r:.6f}, dC={diff_c:.6f}")
                        return True

                body_exp.Next()
        else:
            pass
            # if DEBUG_DETAILED: print(f"      -> 刀具边 T{t_idx}: 非圆")

        tool_exp.Next()

    return False

def apply_semantic_expansion_opt(
    data_dict,
    use_expansion=True,
    expansion_ratio=0.02,
    min_expansion=0.01,
    max_expansion=1.0,
    radial_weight=0.0,
    check_coincidence=True,
    coincidence_tol=0.1,
    radial_oversize=0.2
):
    """
    自适应语义膨胀算法 (Debug 增强版)
    """
    if not use_expansion:
        print("[Info] 自适应膨胀已关闭")
        return data_dict

    print(f"\n[Smart Expansion] 正在执行自适应膨胀 (Limit: {max_expansion}mm)...")
    if check_coincidence:
        print(f"  [Config] 几何边缘干涉检测已开启 (Strict Circle Match, Tol={coincidence_tol}mm)")

    # 1. 获取数据引用
    type_list = data_dict.get('type', [])
    topology_list = data_dict.get('topology', [])
    height_list = data_dict.get('height', [])
    radius_list = data_dict.get('radius', [])
    cone_r_top_list = data_dict.get('cone_r_top', [])
    bottom_center_list = data_dict.get('bottom_center', [])
    axis_vector_list = data_dict.get('axis_vector', [])
    length_list = data_dict.get('length', [])
    width_list = data_dict.get('width', [])

    bottom_visible_list = data_dict.get('bottom_visible', [False]*len(topology_list))
    top_visible_list = data_dict.get('top_visible', [False]*len(topology_list))

    def parse_bool(val):
        return str(val).lower() in ['true', '1']

    # --- [Step 0] 建立“工件库” ---
    parent_shapes = []
    if check_coincidence:
        print("  [Init] 正在构建工件几何库...")
        for i, topo in enumerate(topology_list):
            try: t_val = int(float(topo))
            except: t_val = 0
            if t_val in [0]:
                temp_shape = make_temp_shape(data_dict, i)
                if temp_shape:
                    parent_shapes.append({
                        'id': i,
                        'shape': temp_shape,
                        'center': bottom_center_list[i],
                        'axis': axis_vector_list[i]
                    })
                else:
                    print(f"    [Warn] 工件 #{i} Shape 创建失败")

    count = 0
    count_radial_fix = 0

    # 简单空间距离计算
    def dist_pt_line(p, l_p, l_v):
        p, l_p, l_v = np.array(p), np.array(l_p), np.array(l_v)
        if np.linalg.norm(l_v) < 1e-9: return 999.0
        return np.linalg.norm(np.cross(p - l_p, l_v / np.linalg.norm(l_v)))

    for i, topo in enumerate(topology_list):
        try: topo_val = int(float(topo))
        except: topo_val = 0

        # 仅处理 Cut(3)
        if topo_val in [3]:
            h_old = float(height_list[i]) if height_list[i] is not None else 0.0
            if h_old <= 1e-6: continue

            # --- [Step 5] 基于解析几何的严格检测 ---
            extra_radial = 0.0
            is_coincident = False

            if check_coincidence:
                tool_shape = make_temp_shape(data_dict, i)
                if tool_shape:
                    current_c = bottom_center_list[i]

                    for parent in parent_shapes:
                        # A. 空间粗筛
                        dist_geo = dist_pt_line(current_c, parent['center'], parent['axis'])
                        if dist_geo < 5.0:
                            # B. 严格的圆边匹配检测 (传入ID方便Debug)
                            if detect_strict_edge_coincidence(
                                tool_shape, parent['shape'],
                                tol=coincidence_tol,
                                tool_id=i, body_id=parent['id']
                            ):
                                is_coincident = True
                                print(f"  [OCC-Strict] 刀具 #{i} 与工件 #{parent['id']} 边缘重合! -> 启用保护")
                                break
                else:
                    print(f"  [Warn] 刀具 #{i} 临时 Shape 创建失败")

            if is_coincident:
                extra_radial = radial_oversize
                count_radial_fix += 1

            # --- 2. 计算轴向膨胀量 ---
            radial_dim = 0.0
            if i < len(radius_list) and radius_list[i] is not None:
                radial_dim = float(radius_list[i]) * 2.0

            reference_scale = math.sqrt(h_old*h_old + radial_dim * radial_dim)
            delta_base = np.clip(reference_scale * expansion_ratio, min_expansion, max_expansion)

            delta_bot = delta_base
            delta_top = delta_base

            if delta_bot == 0 and delta_top == 0 and extra_radial == 0:
                continue

            # --- 6. 执行几何更新 ---
            # A. 更新高度
            new_h = h_old + delta_bot + delta_top
            height_list[i] = new_h

            # B. 更新底面中心
            axis = np.array(axis_vector_list[i])
            norm = np.linalg.norm(axis)
            if norm > 1e-6:
                axis_unit = axis / norm
                p_bottom = np.array(bottom_center_list[i])
                new_bottom_center = p_bottom - axis_unit * delta_bot
                bottom_center_list[i] = new_bottom_center

            # C. 半径修正 (逻辑重构：先径向膨胀，再轴向延伸)
            feat_type_str = str(type_list[i]).lower().strip()
            is_cone = 'cone' in feat_type_str
            is_cylinder = 'cylinder' in feat_type_str

            if is_cone or is_cylinder:
                r_bot_raw = float(radius_list[i])

                # 获取原始 Top 半径
                if is_cylinder:
                    r_top_raw = r_bot_raw
                else:
                    if i < len(cone_r_top_list) and cone_r_top_list[i] is not None:
                        r_top_raw = float(cone_r_top_list[i])
                    else:
                        r_top_raw = r_bot_raw

                # 计算原始斜率 (Slope)
                # 注意：Slope 必须基于原始尺寸计算，保持锥度不变
                slope = (r_top_raw - r_bot_raw) / h_old

                # --- [Step 1] 径向膨胀 (Radial First) ---
                # 无论是底面还是顶面，都统一加上 extra_radial
                # 这样做的物理意义是：换一把直径大一点的刀，但尖角保持一致
                r_bot_inflated = r_bot_raw + extra_radial
                r_top_inflated = r_top_raw + extra_radial

                # 特殊处理：如果 extra_radial > 0 (触发了保护)
                # 那么即使原来是尖顶 (R=0)，现在也变成了平顶 (R=0.05)
                # 这对布尔运算非常有利，消除了奇点。

                # --- [Step 2] 轴向延伸 (Axial Second) ---
                # 在膨胀后的半径基础上，应用因高度变化产生的几何增量
                # R_new = R_inflated - (delta * slope)

                new_r_bot = r_bot_inflated - (delta_bot * slope)
                new_r_top = r_top_inflated + (delta_top * slope) # 顶面也随轴向变化

                # --- [Step 3] 安全检查 ---
                if new_r_bot < 1e-3: new_r_bot = 0.0
                if new_r_top < 1e-3: new_r_top = 0.0

                # 写入数据
                radius_list[i] = new_r_bot
                if is_cone and i < len(cone_r_top_list):
                    cone_r_top_list[i] = new_r_top
                elif is_cylinder:
                     # 圆柱只需保证 radius 更新
                    pass

            count += 1

    print(f"  -> [统计] 已优化 {count} 个特征 (其中 {count_radial_fix} 个触发了基于OCC的严格边缘干涉保护)。")
    return data_dict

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

def unify_shape_domains_opt(shape,
                        lin_tol=1e-3,
                        ang_tol=1e-2,
                        unify_faces=True,
                        unify_edges=False,
                        concat_bspline=False,
                        verbose=True):
    """
    更稳健的 UnifySameDomain：
    - 失败则返回原 shape，不中断整体流程
    - 默认只 unify_faces，先不 unify_edges（最容易触发 courbes non jointives）
    - 默认不拼接 BSpline（concat_bspline=False）
    """
    try:
        from OCC.Core.ShapeUpgrade import ShapeUpgrade_UnifySameDomain
        from OCC.Core.ShapeFix import ShapeFix_Shape
        from OCC.Core.BRepCheck import BRepCheck_Analyzer
    except Exception as e:
        if verbose:
            print(f"[Unify] OCC import failed: {e}, skip unify.")
        return shape

    # 1) 先做一次 ShapeFix（能修补一些小问题）
    try:
        fixer = ShapeFix_Shape(shape)
        fixer.Perform()
        fixed = fixer.Shape()
    except Exception as e:
        if verbose:
            print(f"[Unify] ShapeFix failed: {e}, use original.")
        fixed = shape

    # 2) 合并同域
    try:
        unifier = ShapeUpgrade_UnifySameDomain(fixed)

        # 注意：这些 Set* 接口在不同 pythonocc 版本里可能不存在，所以要 try
        try:
            unifier.SetLinearTolerance(float(lin_tol))
        except Exception:
            pass
        try:
            unifier.SetAngularTolerance(float(ang_tol))
        except Exception:
            pass
        try:
            unifier.SetUnifyFaces(bool(unify_faces))
        except Exception:
            pass
        try:
            unifier.SetUnifyEdges(bool(unify_edges))
        except Exception:
            pass
        try:
            unifier.SetConcatBSplines(bool(concat_bspline))
        except Exception:
            pass

        unifier.Build()
        out_shape = unifier.Shape()

        # 3) 简单有效性检查（可选）
        try:
            ok = BRepCheck_Analyzer(out_shape).IsValid()
        except Exception:
            ok = True

        if out_shape.IsNull() or not ok:
            if verbose:
                print("[Unify] result invalid/null, fallback to fixed.")
            return fixed

        return out_shape

    except RuntimeError as e:
        if verbose:
            print(f"[Unify] Build failed: {e}. Fallback to fixed.")
        return fixed

    except Exception as e:
        if verbose:
            print(f"[Unify] unexpected error: {e}. Fallback to fixed.")
        return fixed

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


def fused_shapes(shape_list, fuzzy_value=0.1):
    """
    使用 Fuzzy Boolean 执行形状列表的并集运算。
    【优化】：增加了体积排序，确保大物体作为基体先被处理。

    Args:
        shape_list: TopoDS_Shape 列表
        fuzzy_value: 模糊容差 (mm)。
    """
    if not shape_list:
        return None

    # 1. 预处理：筛选出所有有效的形状
    valid_shapes = []
    for i, shape in enumerate(shape_list):
        if shape and not shape.IsNull():
            if BRepCheck_Analyzer(shape).IsValid():
                valid_shapes.append(shape)
            else:
                print(f"[警告] 原始列表第 {i} 个 shape 拓扑无效，已剔除")

    if not valid_shapes:
        print("[错误] 未找到有效的初始形状")
        return None

    # 2. 【核心修改】按体积降序排序 (从大到小)
    # 避免了"小吃大"导致的数值不稳定或模型丢失
    valid_shapes.sort(key=get_shape_volume, reverse=True)

    # 3. 初始化基体 (现在一定是体积最大的那个)
    result = valid_shapes[0]
    # print(f"[Fuse] 初始基体体积: {get_shape_volume(result):.2f}")

    # 4. 遍历剩余形状进行模糊融合
    for i in range(1, len(valid_shapes)):
        shape = valid_shapes[i]

        # === 使用 Fuzzy Boolean ===
        fuse_algo = BRepAlgoAPI_Fuse(result, shape)
        fuse_algo.SetFuzzyValue(fuzzy_value) # 设置模糊容差
        fuse_algo.Build()

        if not fuse_algo.IsDone():
            print(f"[警告] 第 {i} 个形状 (Vol={get_shape_volume(shape):.2f}) 融合失败，已跳过")
            continue

        # 更新结果
        # 注意：每次融合成功后，result 都会变大
        result = fuse_algo.Shape()

    return result

# def fused_shapes(shape_list, fuzzy_value=0.1):
#     """
#     使用 Fuzzy Boolean 执行形状列表的并集运算。

#     R2-C01:
#     在保持 R1 原有 Fuse 流程不变的基础上，
#     增加 Fuse 体积下界保护：
#         V_candidate / V_old >= 0.90

#     同时输出结构化审计日志，用于统计该阈值
#     在 CADParser benchmark 中是否触发，以及是否可能产生误回滚。

#     Args:
#         shape_list: TopoDS_Shape 列表
#         fuzzy_value: 模糊容差
#     """
#     if not shape_list:
#         return None

#     # -----------------------------
#     # R2-C01: Fuse volume guard
#     # -----------------------------
#     volume_guard_ratio = 0.9  # 0.9

#     # 审计统计
#     audit_attempts = 0
#     audit_build_success = 0
#     audit_guard_triggered = 0

#     # 1. 预处理：筛选出所有有效的形状
#     valid_shapes = []
#     for i, shape in enumerate(shape_list):
#         if shape and not shape.IsNull():
#             if BRepCheck_Analyzer(shape).IsValid():
#                 valid_shapes.append(shape)
#             else:
#                 print(f"[警告] 原始列表第 {i} 个 shape 拓扑无效，已剔除")

#     if not valid_shapes:
#         print("[错误] 未找到有效的初始形状")
#         return None

#     # 2. 保持 R1 行为：按体积降序排序
#     valid_shapes.sort(key=get_shape_volume, reverse=True)

#     # 3. 初始化基体
#     result = valid_shapes[0]

#     # 4. 遍历剩余形状执行 Fuse
#     for i in range(1, len(valid_shapes)):
#         shape = valid_shapes[i]

#         # 保存 Fuse 前状态，用于必要时 rollback
#         old_result = result
#         old_v = get_shape_volume(old_result)
#         tool_v = get_shape_volume(shape)

#         audit_attempts += 1

#         # 保持 R1 的 Fuzzy Boolean
#         fuse_algo = BRepAlgoAPI_Fuse(old_result, shape)
#         fuse_algo.SetFuzzyValue(fuzzy_value)
#         fuse_algo.Build()

#         if not fuse_algo.IsDone():
#             print(
#                 f"[FUSE_GUARD_AUDIT] "
#                 f"idx={i} "
#                 f"status=BUILD_FAIL "
#                 f"old_v={old_v:.12g} "
#                 f"tool_v={tool_v:.12g}"
#             )

#             print(
#                 f"[警告] 第 {i} 个形状 "
#                 f"(Vol={tool_v:.2f}) 融合失败，已跳过"
#             )
#             continue

#         audit_build_success += 1

#         # Fuse 候选结果
#         cand = fuse_algo.Shape()
#         v_cand = get_shape_volume(cand)

#         if old_v > 0:
#             volume_ratio = v_cand / old_v
#         else:
#             volume_ratio = float("nan")

#         # 只用于审计，不参与是否回滚的额外判断
#         try:
#             cand_valid = (
#                 cand is not None
#                 and not cand.IsNull()
#                 and BRepCheck_Analyzer(cand).IsValid()
#             )
#         except Exception:
#             cand_valid = False

#         # -----------------------------
#         # R2-C01:
#         # Fuse volume lower-bound guard
#         # -----------------------------
#         guard_triggered = (
#             old_v > 0
#             and v_cand < old_v * volume_guard_ratio
#         )

#         print(
#             f"[FUSE_GUARD_AUDIT] "
#             f"idx={i} "
#             f"status=BUILT "
#             f"old_v={old_v:.12g} "
#             f"tool_v={tool_v:.12g} "
#             f"cand_v={v_cand:.12g} "
#             f"ratio={volume_ratio:.12g} "
#             f"cand_valid={int(cand_valid)} "
#             f"guard_triggered={int(guard_triggered)}"
#         )

#         if guard_triggered:
#             audit_guard_triggered += 1

#             print(
#                 f"[Fuse] BAD volume drop: "
#                 f"{old_v:.12g} -> {v_cand:.12g} "
#                 f"(ratio={volume_ratio:.6f} < "
#                 f"{volume_guard_ratio:.2f}), rollback"
#             )

#             # rollback：保留 Fuse 前的结果
#             result = old_result
#             continue

#         # 未触发 guard，与 R1 相同：接受 Fuse 结果
#         result = cand

#     print(
#         f"[FUSE_GUARD_SUMMARY] "
#         f"attempts={audit_attempts} "
#         f"build_success={audit_build_success} "
#         f"guard_triggered={audit_guard_triggered} "
#         f"guard_ratio={volume_guard_ratio:.2f}"
#     )

#     return result

def solid_count(shape) -> int:
    try:
        return len(list(TopologyExplorer(shape).solids()))
    except Exception:
        return 0

def is_null(shape) -> bool:
    return (shape is None) or shape.IsNull()

def is_usable_solid(shape) -> bool:
    # “可用”比 IsValid 更宽松：至少得有 solid，且不为 null
    if is_null(shape):
        return False
    return solid_count(shape) > 0

def is_valid_strict(shape) -> bool:
    if is_null(shape):
        return False
    try:
        return BRepCheck_Analyzer(shape).IsValid()
    except Exception:
        return True  # 某些版本 analyzer 也会抛异常，别卡死

def fused_shapes_opt(shape_list, fuzzy_value=0.05, sew_tol=1e-3, verbose=True):
    """
    使用 Fuzzy Boolean 执行形状列表的并集运算。
    【优化】：增加了体积排序，确保大物体作为基体先被处理。

    Args:
        shape_list: TopoDS_Shape 列表
        fuzzy_value: 模糊容差 (mm)。
    """
    if not shape_list:
        return None

    # 1. 预处理：筛选出所有有效的形状
    valid_shapes = []
    for i, sh in enumerate(shape_list):
        if is_null(sh):
            continue
        sh2 = repair_shape(sh, sew_tol=sew_tol, do_sew=False)  # 先轻量修
        if not is_usable_solid(sh2):
            if verbose:
                print(f"[Fuse] drop shape[{i}] (no solid after repair)")
            continue
        valid_shapes.append(sh2)

    if not valid_shapes:
        print("[Fuse] no usable shapes")
        return None

    # 2) 按体积降序
    valid_shapes.sort(key=get_shape_volume, reverse=True)

    result = valid_shapes[0]
    v_res = get_shape_volume(result)

    for i in range(1, len(valid_shapes)):
        tool = valid_shapes[i]
        v_tool = get_shape_volume(tool)
        old_result = result
        old_v = v_res

        fuse_algo = BRepAlgoAPI_Fuse(old_result, tool)
        try:
            fuse_algo.SetFuzzyValue(float(fuzzy_value))
        except Exception:
            pass
        fuse_algo.Build()

        if not fuse_algo.IsDone():
            if verbose:
                print(f"[Fuse] FAIL IsDone=False, keep old. tool_vol={v_tool:.3f}")
            continue

        cand = fuse_algo.Shape()
        if is_null(cand):
            if verbose:
                print(f"[Fuse] FAIL cand is null, rollback.")
            continue

        # 关键：先修复再判断
        cand = repair_shape(cand, sew_tol=sew_tol, do_sew=True)

        # 体积 sanity：fuse 后体积不该“明显变小”
        v_cand = get_shape_volume(cand)
        if old_v > 0 and v_cand < old_v * 0.9:   # 允许微小数值波动，别崩就行
            if verbose:
                print(f"[Fuse] BAD volume drop {old_v:.3f}->{v_cand:.3f}, rollback")
            result = old_result
            v_res = old_v
            continue

        # 可用性检查（比 strict valid 更宽松）
        if not is_usable_solid(cand):
            if verbose:
                print("[Fuse] BAD no solid after fuse, rollback")
            result = old_result
            v_res = old_v
            continue

        # strict valid 如果不过，不要立刻回退；可以先留着，最后统一 heal
        # 但你如果一定要保险：先 ShapeFix 再 strict valid
        cand2 = repair_shape(cand, sew_tol=sew_tol, do_sew=True)
        if not is_usable_solid(cand2):
            if verbose:
                print("[Fuse] BAD after 2nd repair, rollback")
            result = old_result
            v_res = old_v
            continue

        result = cand2
        v_res = get_shape_volume(result)

    # for k, sh in enumerate(valid_shapes):
    #     print(k, "vol=", get_shape_volume(sh), "solids=", solid_count(sh), "valid=", is_valid_strict(sh))

    return result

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
def fillet_torus(shape, torus_center_list, torus_center_axis_list, major_r_list, minor_r_list, topology_list):
    edge_list = []
    fillet_edge_list = []
    shape_init = shape

    # 安全转换辅助函数
    def safe_int(val):
        try: return int(float(val))
        except: return 0

    # 遍历获取所有边
    edge_explorer = TopExp_Explorer(shape_init, TopAbs_EDGE)
    while edge_explorer.More():
        # 显式转换为 Edge 类型，防止类型模糊
        edge = topods.Edge(edge_explorer.Current())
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

            # === [修复] 鲁棒的曲线获取逻辑 ===
            try:
                # 获取返回值，不直接解包
                curve_data = BRep_Tool.Curve(edge)

                # 检查返回值长度
                if not isinstance(curve_data, tuple) or len(curve_data) != 3:
                    # 如果返回的不是3个值（例如只返回了 (None, None) 或其他），跳过此边
                    continue

                curve_handle, first, last = curve_data

                # 检查曲线句柄是否有效
                if curve_handle is None:
                    continue

            except Exception:
                continue
            # =================================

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

def fillet_cylinder_edges(shape, cyl_center_list, cyl_axis_list, radius_list, topology_list):
    """
    根据提取的圆柱特征参数，对模型中的对应直线边进行倒圆角。

    Args:
        shape: 输入的 TopoDS_Shape
        cyl_center_list: 圆柱特征中心点列表 (bottom_center)
        cyl_axis_list: 圆柱特征轴线方向列表
        radius_list: 圆柱半径列表
        topology_list: 拓扑类型列表 (用于筛选是否为倒角特征)

    Returns:
        final_shape: 倒角后的形状
        processed_edges: 被处理的边列表
    """
    edge_list = []
    fillet_edge_list = []
    shape_init = shape

    def safe_int(val):
        try: return int(float(val))
        except: return 0

    # 1. 预先收集所有边，并转为 TopoDS_Edge
    edge_explorer = TopExp_Explorer(shape_init, TopAbs_EDGE)
    while edge_explorer.More():
        edge = topods.Edge(edge_explorer.Current())
        edge_list.append(edge)
        edge_explorer.Next()

    print(f"开始圆柱(线性)倒圆角，特征数量: {len(cyl_center_list)}")

    for j in range(len(cyl_center_list)):
        # 假设 topology 为 4 代表倒角特征 (根据你的上下文推断)
        # 如果你的圆柱倒角标记不同，请修改此处判断
        if safe_int(topology_list[j]) != 4:
            continue

        cyl_center = np.array(cyl_center_list[j])
        cyl_axis = np.array(cyl_axis_list[j])
        cyl_radius = float(radius_list[j])

        # 归一化轴向量
        norm = np.linalg.norm(cyl_axis)
        if norm < 1e-6: continue
        cyl_axis = cyl_axis / norm

        print(f"  处理圆柱倒角特征 {j}: R={cyl_radius:.2f}")

        # 遍历所有边寻找匹配
        for edge in edge_list:
            if edge in fillet_edge_list: continue

            # === 1. 获取几何曲线 (带版本兼容性修复) ===
            try:
                curve_res = BRep_Tool.Curve(edge)
                curve_handle = None
                first, last = 0.0, 0.0

                if isinstance(curve_res, tuple):
                    if len(curve_res) == 3:
                        curve_handle, first, last = curve_res
                    elif len(curve_res) == 2:
                        curve_handle = curve_res[0]
                        first, last = BRep_Tool.Range(edge)
                    else: continue
                else:
                    curve_handle = curve_res
                    first, last = BRep_Tool.Range(edge)

                if curve_handle is None or curve_handle.IsNull(): continue
            except: continue

            # === 2. 几何类型检查 ===
            # 使用适配器检查是否为直线
            adaptor = BRepAdaptor_Curve(edge)
            if adaptor.GetType() != GeomAbs_Line:
                continue # 圆柱倒角通常只针对直线边

            # === 3. 方向匹配 (Parallelism) ===
            # 获取直线的方向向量
            # 方法A: 取首尾点
            p_start = curve_handle.Value(first)
            p_end = curve_handle.Value(last)
            vec_edge = np.array([p_end.X() - p_start.X(), p_end.Y() - p_start.Y(), p_end.Z() - p_start.Z()])

            len_edge = np.linalg.norm(vec_edge)
            if len_edge < 1e-4: continue # 极短边忽略
            vec_edge = vec_edge / len_edge

            # 计算点积，判断平行 (接近 1 或 -1)
            dot_val = np.abs(np.dot(vec_edge, cyl_axis))
            if dot_val < 0.95: # 允许约 18 度的偏差，通常设 0.98
                continue

            # === 4. 距离匹配 (Distance) ===
            # 计算边(线段)到圆柱轴线(无限长直线)的距离
            # 几何原理：点到直线的距离 d = || (P - P0) x u || / || u ||
            # 这里 u 是单位向量，分母为 1

            # 取边中点进行验证
            p_mid_occ = curve_handle.Value((first + last) / 2.0)
            p_mid = np.array([p_mid_occ.X(), p_mid_occ.Y(), p_mid_occ.Z()])

            vec_pt_to_axis = p_mid - cyl_center
            cross_prod = np.cross(vec_pt_to_axis, cyl_axis)
            dist = np.linalg.norm(cross_prod)

            # === 判定逻辑 ===
            # 原始的尖角边位于圆柱倒角的"外部"。
            # 对于90度角，dist = R * sqrt(2) ≈ 1.414 * R
            # 对于钝角，dist < 1.414 * R (但肯定 > R)
            # 对于锐角，dist > 1.414 * R
            # 设定一个宽容的范围：大于 R 且 小于 3倍 R

            if dist > 0.9 * cyl_radius and dist < 3.0 * cyl_radius:

                # 双重确认：检查是否真的在圆柱特征的"势力范围"内
                # 计算点在轴线上的投影位置，看是否在圆柱高度范围内(如果提供了高度)
                # 这里简化处理：只要距离和方向对，就尝试倒角

                try:
                    fillet_maker = BRepFilletAPI_MakeFillet(shape)
                    fillet_maker.Add(cyl_radius, edge)

                    # 尝试构建
                    fillet_maker.Build()

                    if fillet_maker.IsDone():
                        shape_temp = fillet_maker.Shape()

                        # 简单的有效性检查，防止生成坏模型
                        if not shape_temp.IsNull():
                            shape = shape_temp
                            fillet_edge_list.append(edge)
                            edge_processed = True
                            print(f"    -> 成功对边进行倒角 (Dist/R = {dist/cyl_radius:.2f})")
                            break # 假设一个圆柱特征只对应一条边
                except Exception as e:
                    print(f"    [警告] 倒角操作失败: {e}")
                    pass

    return shape, fillet_edge_list

def fillet_cylinder_edges2(shape, cyl_center_list, cyl_axis_list, radius_list, topology_list):
    """
    (修复版v3)
    1. 修复 TopTools_ListOfShape.Extent() -> .Size()
    2. 修复 Iterator 调用方式 -> TopTools_ListIteratorOfListOfShape
    """
    fillet_edge_list = []

    # === 0. 构建 Edge -> Faces 的拓扑映射 ===
    edge_face_map = TopTools_IndexedDataMapOfShapeListOfShape()
    topexp.MapShapesAndAncestors(shape, TopAbs_EDGE, TopAbs_FACE, edge_face_map)

    # 辅助函数
    def safe_int(val):
        try: return int(float(val))
        except: return 0

    def dist_point_to_plane(pt_arr, face_shape):
        surf_adaptor = BRepAdaptor_Surface(face_shape)
        if surf_adaptor.GetType() != GeomAbs_Plane:
            return float('inf')
        pln = surf_adaptor.Plane()
        pnt = gp_Pnt(float(pt_arr[0]), float(pt_arr[1]), float(pt_arr[2]))
        return pln.Distance(pnt)

    current_shape = shape
    processed_indices = []

    print(f"开始基于面的圆柱倒角，特征数量: {len(cyl_center_list)}")

    # 获取 Map 的大小 (兼容性处理)
    try:
        count_edges = edge_face_map.Size()
    except AttributeError:
        try:
            count_edges = edge_face_map.Extent()
        except AttributeError:
            count_edges = len(edge_face_map)

    for j in range(len(cyl_center_list)):
        if safe_int(topology_list[j]) != 4:
            continue

        cyl_center = np.array(cyl_center_list[j])
        cyl_axis = np.array(cyl_axis_list[j])
        cyl_radius = float(radius_list[j])

        norm = np.linalg.norm(cyl_axis)
        if norm < 1e-6: continue
        cyl_axis_unit = cyl_axis / norm

        target_edge = None
        min_error = float('inf')

        # 遍历所有边 (OCC Map 索引通常从 1 开始)
        for k in range(1, count_edges + 1):
            edge = topods.Edge(edge_face_map.FindKey(k))
            faces_list = edge_face_map.FindFromIndex(k)

            # [兼容性修复] 获取列表大小
            try:
                f_count = faces_list.Size()
            except AttributeError:
                f_count = faces_list.Extent()

            # A. 必须是公共边 (连接两个面)
            if f_count != 2:
                continue

            # B. 边必须是直线
            try:
                c_adaptor = BRepAdaptor_Curve(edge)
                if c_adaptor.GetType() != GeomAbs_Line:
                    continue
            except: continue

            # C. 平行判定
            line = c_adaptor.Line()
            vec_edge = line.Direction()
            vec_edge_np = np.array([vec_edge.X(), vec_edge.Y(), vec_edge.Z()])

            if abs(np.dot(vec_edge_np, cyl_axis_unit)) < 0.98:
                continue

            # D. 面-参数验证
            faces = []

            # [关键修复点] 使用迭代器类进行遍历
            # 错误写法: it = faces_list.Iterator()
            # 正确写法: 实例化迭代器类，传入列表
            it = TopTools_ListIteratorOfListOfShape(faces_list)

            while it.More():
                faces.append(topods.Face(it.Value()))
                it.Next()

            if len(faces) < 2: continue
            face1, face2 = faces[0], faces[1]

            try:
                d1 = dist_point_to_plane(cyl_center, face1)
                d2 = dist_point_to_plane(cyl_center, face2)
            except: continue

            # 允许 5% 的误差
            tol = max(0.5, cyl_radius * 0.05)

            if abs(d1 - cyl_radius) < tol and abs(d2 - cyl_radius) < tol:
                cur_error = abs(d1 - cyl_radius) + abs(d2 - cyl_radius)
                if cur_error < min_error:
                    min_error = cur_error
                    target_edge = edge

        # 执行倒角
        if target_edge is not None:
            try:
                fillet_maker = BRepFilletAPI_MakeFillet(current_shape)
                fillet_maker.Add(cyl_radius, target_edge)
                fillet_maker.Build()

                if fillet_maker.IsDone():
                    res_shape = fillet_maker.Shape()
                    if not res_shape.IsNull():
                        current_shape = res_shape
                        fillet_edge_list.append(target_edge)
                        processed_indices.append(j)
                        print(f"    -> [成功] 特征 {j} 倒角完成 (Error={min_error:.4f})")
            except Exception as e:
                print(f"    [失败] 特征 {j} 倒角异常: {e}")

    return current_shape, fillet_edge_list

def is_valid(shape) -> bool:
    try:
        return bool(shape) and (not shape.IsNull()) and BRepCheck_Analyzer(shape).IsValid()
    except Exception:
        return bool(shape) and (not shape.IsNull())

def _try_make_solid_from_shell(sewed_shape):
    # 如果 sewing 出来是 shell/compound shell，尝试转 solid
    exp_solid = TopExp_Explorer(sewed_shape, TopAbs_SOLID)
    if exp_solid.More():
        return sewed_shape  # 已经是 solid

    exp_shell = TopExp_Explorer(sewed_shape, TopAbs_SHELL)
    if not exp_shell.More():
        return sewed_shape

    mk = BRepBuilderAPI_MakeSolid()
    while exp_shell.More():
        mk.Add(exp_shell.Current())
        exp_shell.Next()
    if not mk.IsDone():
        return sewed_shape
    solid = mk.Solid()
    try:
        breplib.OrientClosedSolid(solid)
    except Exception:
        pass
    try:
        sf = ShapeFix_Solid(solid)
        sf.Perform()
        solid = sf.Solid()
    except Exception:
        pass
    return solid

def repair_shape(shape, sew_tol=1e-3, do_sew=True, verbose=False):
    """尽量把 shape 修到 valid；修不好就返回原 shape（或修复后的 best effort）。"""
    if not shape or shape.IsNull():
        return shape

    # 1) ShapeFix
    try:
        fixer = ShapeFix_Shape(shape)
        fixer.Perform()
        shape = fixer.Shape()
    except Exception as e:
        if verbose:
            print(f"[Repair] ShapeFix failed: {e}")

    # 2) Sewing（可选，但对布尔后碎边很关键）
    if do_sew:
        try:
            sewer = BRepBuilderAPI_Sewing(float(sew_tol))
            sewer.Add(shape)
            sewer.Perform()
            sewed = sewer.SewedShape()
            if sewed and (not sewed.IsNull()):
                shape = _try_make_solid_from_shell(sewed)
        except Exception as e:
            if verbose:
                print(f"[Repair] Sewing failed: {e}")

    return shape

def robust_cut(base, tool, fuzzy=0.1, sew_tol=1e-3, retries=(0.1, 0.05, 0.02, 0.01, 0.0), verbose=False):
    base0 = repair_shape(base, sew_tol=sew_tol, do_sew=False)
    tool0 = repair_shape(tool, sew_tol=sew_tol, do_sew=False)

    if not base0 or base0.IsNull() or not tool0 or tool0.IsNull():
        return None

    for fv in retries:
        try:
            algo = BRepAlgoAPI_Cut(base0, tool0)
            try:
                algo.SetFuzzyValue(float(fv))
            except Exception:
                pass
            algo.Build()
            if not algo.IsDone():
                continue
            out = algo.Shape()
            out = repair_shape(out, sew_tol=sew_tol, do_sew=True)
            if is_valid(out):
                return out
        except Exception as e:
            if verbose:
                print(f"[Cut] failed fv={fv}: {e}")
            continue
    return None

def robust_fuse(a, b, fuzzy=0.1, sew_tol=1e-3, retries=(0.1, 0.05, 0.02, 0.01, 0.0), verbose=False):
    a0 = repair_shape(a, sew_tol=sew_tol, do_sew=False)
    b0 = repair_shape(b, sew_tol=sew_tol, do_sew=False)
    if not a0 or a0.IsNull() or not b0 or b0.IsNull():
        return None

    for fv in retries:
        try:
            algo = BRepAlgoAPI_Fuse(a0, b0)
            try:
                algo.SetFuzzyValue(float(fv))
            except Exception:
                pass
            algo.Build()
            if not algo.IsDone():
                continue
            out = algo.Shape()
            out = repair_shape(out, sew_tol=sew_tol, do_sew=True)
            if is_valid(out):
                return out
        except Exception as e:
            if verbose:
                print(f"[Fuse] failed fv={fv}: {e}")
            continue
    return None

def cut_shapes_opt(custom_list, topology_list, sew_tol=1e-3, volume_eps=1e-6, volume_ratio_floor=0.1, verbose=True):
    custom_delete = set()

    for i in range(len(custom_list)):
        for j in range(len(custom_list)):
            if i == j:
                continue

            old = custom_list[i]
            if is_null(old):
                continue

            # 尝试切
            shape_temp = common_fuse_cut_opt(old, custom_list[j], topology_list[i], topology_list[j],
                                          volume_threshold=volume_ratio_floor)

            if is_null(shape_temp):
                continue

            # 1) repair 后再判
            shape_temp2 = repair_shape(shape_temp, sew_tol=sew_tol, do_sew=True)

            # 2) 体积变化判定：没变就别当“切成功”，更别删 cutter
            v_old = get_shape_volume(old)
            v_new = get_shape_volume(shape_temp2)
            if v_old > 0:
                if abs(v_new - v_old) <= max(volume_eps, v_old * 1e-5):
                    # 基本没变化：视为没切
                    continue
                if v_new < v_old * volume_ratio_floor:
                    # 切坏：回退
                    if verbose:
                        print(f"[Cut] rollback: volume drop {v_old:.3f}->{v_new:.3f} at i={i}, j={j}")
                    continue

            # 3) 可用性检查：切坏就回退
            if not is_usable_solid(shape_temp2):
                if verbose:
                    print(f"[Cut] rollback: no solid after cut at i={i}, j={j}")
                continue

            # 切成功：更新
            custom_list[i] = shape_temp2

            # 只有当 j 真的是 cut 工具（topology=3）且切确实发生了，才删它
            try:
                t2 = int(float(topology_list[j])) if topology_list[j] is not None else 0
            except Exception:
                t2 = 0
            if t2 == 3:
                custom_delete.add(j)

    mask = np.ones(len(custom_list), dtype=bool)
    for idx in custom_delete:
        mask[idx] = False
    return list(np.array(custom_list)[mask])

# --- 辅助工具类：过程记录器 ---
class ProcessLogger:
    def __init__(self, output_dir="debug_steps"):
        self.step_count = 0
        self.output_dir = output_dir
        self.logs = []
        if not os.path.exists(output_dir):
            os.makedirs(output_dir)
            print(f"[Logger] Created debug directory: {output_dir}")

    def log_operation(self, op_type, idx_a, idx_b, vol_before, vol_after, status="Success"):
        """记录文本日志"""
        msg = f"Step {self.step_count:03d}: [{op_type}] Shape_{idx_a} & Shape_{idx_b} -> Vol: {vol_before:.2f} to {vol_after:.2f} ({status})"
        self.logs.append(msg)
        print(msg)

    def save_step_shape(self, shape, prefix="step", file_format="step"):
        """
        保存中间几何体到文件
        :param file_format: 'step' 或 'brep'
        """
        # 确定后缀名
        if file_format.lower() in ["step", "stp"]:
            ext = ".stp"
            use_step = True
        else:
            ext = ".brep"
            use_step = False

        filename = f"{prefix}_{self.step_count:03d}{ext}"
        filepath = os.path.join(self.output_dir, filename)

        if use_step:
            write_step_file(shape, filepath)
        else:
            breptools.Write(shape, filepath)

        self.step_count += 1
        return filepath

# 全局 logger 实例 (或者你可以传参)
process_logger = ProcessLogger()

def write_step_file(shape, filename, schema="AP214"):
    """
    将 Shape 保存为 STEP 文件 (.stp/.step)
    schema 可选 "AP203" 或 "AP214" (AP214 支持颜色和图层，兼容性更好)
    """
    writer = STEPControl_Writer()

    # 设置 STEP 版本 (推荐 AP214)
    Interface_Static_SetCVal("write.step.schema", schema)

    # 传输形状
    writer.Transfer(shape, STEPControl_AsIs)

    # 写入文件
    status = writer.Write(filename)

    if status != IFSelect_RetDone:
        print(f"[Error] Failed to write STEP file: {filename}")

def cut_shapes_opt_debug(custom_list, topology_list, sew_tol=1e-3,
                         volume_eps=1e-6, volume_ratio_floor=0.1,
                         verbose=True, export_format="step"):
    """
    [Strict Logic Version]
    除了添加日志打印(print/logger)和中间文件保存(breptools.Write)外，
    逻辑流程、判断条件、循环机制与原版完全一致。
    """
    custom_delete = set()

    if verbose:
        print("-" * 30)
        print(f"Starting Boolean Process (Debug Mode) with {len(custom_list)} shapes.")
        print("-" * 30)

    for i in range(len(custom_list)):
        for j in range(len(custom_list)):
            if i == j:
                continue

            # [关键修正] 原代码此处没有检查 j 是否在 delete 中，
            # 因此这里必须允许已标记删除的刀具继续参与运算（一刀切多件）。
            # if j in custom_delete: continue  <-- 已删除此行

            old = custom_list[i]
            if is_null(old):
                continue

            tool = custom_list[j]
            if is_null(tool):
                continue

            # 记录初始体积用于对比
            v_old_start = get_shape_volume(old)

            # --- 核心运算 ---
            # 使用 debug 版的 common 函数，它只多返回一个 op_type 字符串，几何处理逻辑不变
            shape_temp, op_type = common_fuse_cut_opt_debug(old, tool, topology_list[i], topology_list[j],
                                                            volume_threshold=volume_ratio_floor)

            if is_null(shape_temp):
                continue

            # [逻辑保持] 原代码直接进入 Repair 流程，不进行 IsSame 检查

            # 1) Repair
            shape_temp2 = repair_shape(shape_temp, sew_tol=sew_tol, do_sew=True)

            # 2) 体积变化判定
            v_new = get_shape_volume(shape_temp2)

            # 准备日志信息
            status = "Committed"

            if v_old_start > 0:
                # 判定 A: 基本没变化
                if abs(v_new - v_old_start) <= max(volume_eps, v_old_start * 1e-5):
                    # 视为没切，直接 continue
                    # process_logger.log_operation(op_type, i, j, v_old_start, v_new, status="Ignored (No Change)")
                    continue

                # 判定 B: 体积塌缩 (Cut) 或 异常减小 (Fuse)
                if v_new < v_old_start * volume_ratio_floor:
                    status = "Rollback (Volume Collapse)"
                    if verbose:
                        process_logger.log_operation(op_type, i, j, v_old_start, v_new, status=status)
                        print(f"[Cut] rollback: volume drop {v_old_start:.3f}->{v_new:.3f} at i={i}, j={j}")
                    continue

            # 3) 可用性检查
            if not is_usable_solid(shape_temp2):
                status = "Rollback (Invalid Solid)"
                if verbose:
                    process_logger.log_operation(op_type, i, j, v_old_start, v_new, status=status)
                    print(f"[Cut] rollback: no solid after cut at i={i}, j={j}")
                continue

            # --- 走到这里说明操作成功 ---

            # [可视化] 保存这一步成功的形状
            process_logger.log_operation(op_type, i, j, v_old_start, v_new, status="Success")
            process_logger.save_step_shape(shape_temp2, prefix=f"OK_{op_type}_{i}_by_{j}", file_format=export_format)

            # 更新列表
            custom_list[i] = shape_temp2

            # 标记删除逻辑 (保持原版)
            try:
                t2 = int(float(topology_list[j])) if topology_list[j] is not None else 0
            except:
                t2 = 0

            # 只有当 j 真的是 cut 工具（topology=3）且切确实发生了，才删它
            # 或者 op_type 是 FUSE (说明 j 是刀具且被融合了)
            # 原代码逻辑：if t2 == 3: custom_delete.add(j)
            # 这里我们利用 op_type 辅助判断，确保逻辑等价

            if op_type == "FUSE":
                # FUSE 发生的前提就是 t1=3 and t2=3，所以 t2 一定是 3
                custom_delete.add(j)
                if verbose: print(f"    -> Shape {j} (Tool) fused into {i}, marked for delete.")

            elif op_type == "CUT":
                if t2 == 3:
                    custom_delete.add(j)
                    if verbose: print(f"    -> Shape {j} (Tool) cut Base {i}, marked for delete.")

    # 最终输出逻辑保持不变
    mask = np.ones(len(custom_list), dtype=bool)
    final_list = []

    # 重新整理输出，并在最后保存一次最终结果用于 debug
    idx_counter = 0
    for idx in range(len(custom_list)):
        if idx in custom_delete:
            mask[idx] = False
            continue
        # 顺便保存最终结果
        if not is_null(custom_list[idx]):
            process_logger.save_step_shape(custom_list[idx], prefix=f"Final_{idx}", file_format=export_format)
            final_list.append(custom_list[idx]) # 为了保持一致，这里修正一下之前的逻辑，确保返回的是列表对象
            idx_counter += 1

    return list(np.array(custom_list)[mask])


# 定义一个函数来安全地将字符串或nan转换为NumPy数组
def str_to_array(s):
    if pd.isna(s): return None
    try:
        tokens = re.split(r'[,\s\[\]]+', str(s).strip())
        return np.array([float(t) for t in tokens if t])
    except: return None

# ==============================================================================
#  3. 更新后的主接口函数
# ==============================================================================
def reconstruct_and_export(data_dict, output_dir, file_name, fuzzy_value=0.001, save_stl=True, visualization=False,
                           use_expansion=True, extra_step_dir=None):
    # 注意：这里去掉了 scene_scale 和 adaptive_expansion 参数，因为逻辑变了

    print(f"开始逆向建模重建: {file_name}")
    step_file_name = os.path.join(output_dir, file_name + ".stp")
    stl_file_name = os.path.join(output_dir, file_name + ".stl")
    # print("output_dir:", output_dir)
    # print("step_file_name:", step_file_name)
    # print("stl_file_name:", stl_file_name)

    # --- 1. 数据清洗 (保持不变) ---
    def ensure_int(val):
        try: return int(float(val)) if val is not None else 0
        except: return 0

    def ensure_float(val):
        try: return float(val) if val is not None else 0.0
        except: return 0.0

    def ensure_array(item):
        if isinstance(item, str): return str_to_array(item)
        if isinstance(item, (list, tuple, np.ndarray)): return np.array(item)
        return None

    # 清洗关键列表
    data_dict['topology'] = [ensure_int(x) for x in data_dict.get('topology', [])]
    data_dict['prism_type'] = [ensure_int(x) for x in data_dict.get('prism_type', [])]
    data_dict['side_n'] = [ensure_int(x) for x in data_dict.get('side_n', [])]

    data_dict['bottom_center'] = [ensure_array(x) for x in data_dict.get('bottom_center', [])]
    data_dict['axis_vector'] = [ensure_array(x) for x in data_dict.get('axis_vector', [])]
    data_dict['side_plane_length'] = [ensure_array(x) for x in data_dict.get('side_plane_length', [])]
    data_dict['side_plane_width'] = [ensure_array(x) for x in data_dict.get('side_plane_width', [])]

    data_dict['radius'] = [ensure_float(x) for x in data_dict.get('radius', [])]
    data_dict['height'] = [ensure_float(x) for x in data_dict.get('height', [])]
    data_dict['length'] = [ensure_float(x) for x in data_dict.get('length', [])]
    data_dict['width'] = [ensure_float(x) for x in data_dict.get('width', [])]
    data_dict['cone_r_top'] = [ensure_float(x) for x in data_dict.get('cone_r_top', [])]
    data_dict['torus_minor_r'] = [ensure_float(x) for x in data_dict.get('torus_minor_r', [])]

    # --- 2. 应用基于特征的自适应膨胀 (关键修改) ---
    if use_expansion:
        # 这里不再需要 scene_scale
        data_dict = apply_semantic_expansion(
            data_dict,
            use_expansion=True,
            expansion_ratio=0.05,
            min_expansion=0.01,
            max_expansion=1.0,
            # check_coincidence=True, # 是否开启边缘重合检测
            # coincidence_tol=0.1,    # 判定为重合的阈值 (mm)
            # radial_oversize=0.5    # 触发重合时，额外扩大的半径 (mm)
        )

    # --- 3. 提取列表用于后续生成 ---
    type_list = data_dict.get('type', [])
    topology_list = data_dict['topology']
    radius_list = data_dict['radius']
    height_list = data_dict['height']
    length_list = data_dict['length']
    width_list = data_dict['width']
    side_n_list = data_dict['side_n']
    prism_type_list = data_dict['prism_type']
    cone_r_top_list = data_dict['cone_r_top']
    torus_minor_r_list = data_dict['torus_minor_r']

    bottom_center_list = data_dict['bottom_center']
    axis_vector_list = data_dict['axis_vector']
    side_plane_length_list = data_dict['side_plane_length']
    side_plane_width_list = data_dict['side_plane_width']

    # --- 4. 统计基元数量 ---
    cylinder_nums = sum(1 for t in type_list if str(t).lower().strip() == 'cylinder')
    prism_nums = sum(1 for t in type_list if str(t).lower().strip() == 'prism')
    cone_nums = sum(1 for t in type_list if str(t).lower().strip() == 'cone')
    torus_nums = sum(1 for t in type_list if str(t).lower().strip() == 'torus')
    sphere_nums = sum(1 for t in type_list if str(t).lower().strip() == 'sphere')

    print(f"基元统计: Cyl={cylinder_nums}, Prism={prism_nums}, Cone={cone_nums}, Torus={torus_nums}, sphere={sphere_nums}")

    cp_nums = cylinder_nums + prism_nums
    cpc_nums = cp_nums + cone_nums
    cpct_nums = cpc_nums + torus_nums

    # --- 5. 创建基元 (使用膨胀后的参数) ---
    custom_cylinder_list = cylinder_model_create(
        radius_list[:cylinder_nums],
        bottom_center_list[:cylinder_nums],
        axis_vector_list[:cylinder_nums],
        height_list[:cylinder_nums],
        topology_list[:cylinder_nums]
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
        radius_list[cpct_nums:],
        topology_list[cpct_nums:]
    )

    # --- 6. 鲁棒装配 (使用智能分层) ---
    all_shapes = custom_cylinder_list + custom_prism_list + custom_cone_list + custom_torus_list + custom_sphere_list

    export_all_shapes = False
    if export_all_shapes:
        # 定义导出目录
        debug_dir = "debug_shapes"
        if not os.path.exists(debug_dir):
            os.makedirs(debug_dir)

        print(f"开始导出 {len(all_shapes)} 个独立基元到 '{debug_dir}' 目录...")

        # 基于代码中的切片逻辑推断索引范围
        idx_cyl_end = cylinder_nums
        idx_prism_end = cp_nums
        idx_cone_end = cpc_nums
        idx_torus_end = cpct_nums

        for i, shape in enumerate(all_shapes):
            if shape is None or shape.IsNull():
                continue

            # 确定类型名称
            if i < idx_cyl_end:
                type_name = "Cylinder"
            elif i < idx_prism_end:
                type_name = "Prism"
            elif i < idx_cone_end:
                type_name = "Cone"
            elif i < idx_torus_end:
                type_name = "Torus"
            else:
                type_name = "Sphere"

            # 构造文件名: 类型_索引.step
            out_name = os.path.join(debug_dir, f"{type_name}_{i}.step")

            try:
                # 初始化 STEP Writer
                writer = STEPControl_Writer()
                # 设置模式为 AP214 (支持颜色/层，兼容性好)
                Interface_Static_SetCVal("write.step.schema", "AP214")

                # 传输形状 (STEPControl_AsIs 保持原样)
                writer.Transfer(shape, STEPControl_AsIs)

                # 写入文件
                status = writer.Write(out_name)

                if status == IFSelect_RetDone:
                    # print(f"  已导出: {out_name}") # 如果文件太多嫌吵可以注释掉
                    pass
                else:
                    print(f"  [Error] 导出失败: {out_name}")

            except Exception as e:
                print(f"  [Exception] 导出 {out_name} 时发生异常: {e}")

        print("独立基元导出完成。")
        # ================= [新增代码结束] =================

    # if 'smart_assembly' in globals():
    #     fused_shape = smart_assembly2(all_shapes, topology_list)
    # elif 'robust_assembly' in globals():
    #     fused_shape = robust_assembly(all_shapes, topology_list)
    # else:

    # fused_shape = robust_assembly(all_shapes, topology_list)

    # fused_shape = direct_assembly(all_shapes, topology_list)
    # # TODO：动态装配
    filtered = cut_shapes(all_shapes, topology_list)
    fused_shape = fused_shapes(filtered, fuzzy_value=fuzzy_value)  # fuzzy_value

    if fused_shape:
        # --- 7. 倒圆角 ---
        fused_shape, _ = fillet_cylinder_edges2(
            fused_shape,
            bottom_center_list[:cylinder_nums], # 圆柱的中心列表
            axis_vector_list[:cylinder_nums],   # 圆柱的轴向列表
            radius_list[:cylinder_nums],        # 圆柱的半径
            topology_list[:cylinder_nums]       # 拓扑类型
        )

        final_shape, _ = fillet_torus(
            fused_shape,
            bottom_center_list[cpc_nums:cpct_nums],
            axis_vector_list[cpc_nums:cpct_nums],
            radius_list[cpc_nums:cpct_nums],
            torus_minor_r_list[cpc_nums:cpct_nums],
            topology_list[cpc_nums:cpct_nums]
        )

        # --- 8. 缝合与导出 ---
        sewed = sew_shape(final_shape)
        cleaned_shape = unify_shape_domains(sewed)

        if 'cleaned_shape' in locals() and cleaned_shape:
            step_writer = STEPControl_Writer()
            Interface_Static.SetCVal("write.step.schema", "AP203")
            step_writer.Transfer(cleaned_shape, STEPControl_ManifoldSolidBrep, StepData_ConfParameters(), True, Message_ProgressRange())
            # --- [A] 写入本地 Output 文件夹 (保持原有逻辑) ---
            status = step_writer.Write(step_file_name)
            if status == IFSelect_RetDone:
                print(f"STEP文件已保存(Local): {step_file_name}")
            # --- [B] 新增：额外写入统一评价文件夹 (便于 batch_evaluate 使用) ---
            if extra_step_dir and os.path.exists(extra_step_dir):
                # 构造统一文件夹下的路径
                flat_step_path = os.path.join(extra_step_dir, file_name + ".stp")

                # 方法1：再次 Write (耗时稍长但安全)
                # step_writer.Write(flat_step_path)

                # 方法2：直接 Copy (速度快，推荐)
                if os.path.exists(step_file_name):
                    shutil.copy(step_file_name, flat_step_path)
                    print(f"STEP文件已同步(Eval) : {flat_step_path}")
        else:
            print("错误: 最终形状为空，跳过导出")

        if save_stl:
            try:
                from OCC.Core.BRepMesh import BRepMesh_IncrementalMesh
                from OCC.Core.StlAPI import StlAPI_Writer
                mesh = BRepMesh_IncrementalMesh(cleaned_shape, 0.01)
                mesh.Perform()
                stl_writer = StlAPI_Writer()
                stl_writer.SetASCIIMode(False)
                stl_writer.Write(cleaned_shape, stl_file_name)
            except Exception as e:
                print(f"STL导出出错: {e}")

        if visualization:
            try:
                display, start_display, _, _ = init_display(size=(1024, 768))
                display.DisplayShape(cleaned_shape, update=True)
                start_display()
            except Exception as e:
                print(f"可视化加载出错: {e}")

    else:
        print("错误: 模型融合失败")

# ==============================================================================
#  3. build_from_excel 也随之简化 (不再需要估算 scene_scale)
# ==============================================================================
def build_from_excel(excel_path, output_dir, file_name, save_stl=True, visualization=False):
    print(f"[Reverse Modeling] 正在从Excel读取参数并重建: {file_name}")
    try:
        df = pd.read_excel(excel_path, sheet_name=0)
    except Exception as e:
        print(f"读取Excel失败: {e}")
        return

    attributes = ['type', 'name', 'axis_vector', 'bottom_center', 'top_center', 'side_plane_length',
                  'side_plane_width', 'radius', 'height', 'length', 'width', 'side_n', 'point_on_axis',
                  'prism_type', 'topology', 'cone_vertex', 'cone_angle', 'cone_r_top', 'torus_minor_r',
                   'bottom_visible', 'top_visible']
    data_dict = {}
    for attr in attributes:
        if attr in df.columns: data_dict[attr] = df[attr].tolist()
        else: data_dict[attr] = []

    try:
        reconstruct_and_export(
            data_dict=data_dict,
            output_dir=output_dir,
            file_name=file_name,
            fuzzy_value=0.15,
            save_stl=save_stl,
            visualization=visualization,
            use_expansion=True # 默认开启
        )
    except Exception as e:
        print(f"重建过程出错: {e}")
        import traceback
        traceback.print_exc()
