from __future__ import annotations
import math
from typing import Optional, List

from cylinder_extraction.qRANSAC_cylinder.cylinder_primitive_shape import CylinderPrimitiveShape
from cylinder_extraction.qRANSAC_cylinder.cylinder import Cylinder  # 你已有的 cylinder.py

# 复用 cone 的 PrimitiveShapeConstructor 抽象（命名对齐）
from cone_extraction.qRANSAC_cone.primitive_shape_constructor import PrimitiveShapeConstructor


class CylinderPrimitiveShapeConstructor(PrimitiveShapeConstructor):
    """
    严格对齐 C++:
      CylinderPrimitiveShapeConstructor(minR,maxR,maxLen)
      Identifier() = 2
      RequiredSamples() = 4
      Construct(samples): Cylinder.Init(samples) + 半径范围过滤
      Construct(points,normals): 拼接成 samples 再走同一逻辑
    """

    def __init__(self,
                 minCylinderRadius: float = float("-inf"),
                 maxCylinderRadius: float = float("inf"),
                 maxCylinderLength: float = float("inf")):
        self.m_minCylinderRadius = float(minCylinderRadius)
        self.m_maxCylinderRadius = float(maxCylinderRadius)
        self.m_maxCylinderLength = float(maxCylinderLength)

    def Identifier(self) -> int:
        return 2

    def RequiredSamples(self) -> int:
        # C++ 注释：2 点构造器实际没走，所以这里需要 4 points（Detect 会传 4 点+4 法向）
        return 4

    def Construct(self, samples):
        """
        samples: [p0,p1,p2,p3,n0,n1,n2,n3]（长度=8），与 C++ Detect 组装一致
        """
        cy = Cylinder()
        if not cy.Init(samples):
            return None
        r = cy.Radius()
        if (r > self.m_minCylinderRadius) and (r < self.m_maxCylinderRadius):
            return CylinderPrimitiveShape(cy,
                                          minRadius=self.m_minCylinderRadius,
                                          maxRadius=self.m_maxCylinderRadius,
                                          maxLength=self.m_maxCylinderLength)
        return None

    def Construct_points_normals(self, points, normals):
        """
        C++ 同名重载：Construct(points,normals) -> 拼接 samples -> cy.Init(samples)
        """
        samples = list(points) + list(normals)
        return self.Construct(samples)
