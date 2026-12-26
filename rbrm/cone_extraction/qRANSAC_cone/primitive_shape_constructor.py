# primitive_shape_constructor.py
from __future__ import annotations
from typing import List, Optional, IO, Any

# 你已有的基础类型
from cone_extraction.qRANSAC_cone.basic_py import Vec3f
from cone_extraction.qRANSAC_cone.primitive_shape import PrimitiveShape  # 仅作返回类型提示


class PrimitiveShapeConstructor:
    """
    Python 版 PrimitiveShapeConstructor 抽象基类。
    子类（例如 ConePrimitiveShapeConstructor）应至少实现：
      - Identifier(self) -> int
      - RequiredSamples(self) -> int
      - Construct(self, samples: List[Vec3f]) -> Optional[PrimitiveShape]
      - Deserialize(self, i: IO[bytes], binary: bool=True) -> PrimitiveShape
      - SerializedSize(self) -> int

    可选：
      - Construct_points_normals(self, points: List[Vec3f], normals: List[Vec3f])
        默认实现会把两段拼接后转发给 Construct(samples)。
    """

    # 唯一类型标识
    def Identifier(self) -> int:
        raise NotImplementedError

    # 需要的样本个数（例如圆锥=3）
    def RequiredSamples(self) -> int:
        raise NotImplementedError

    # --- 便捷：与 C++ 的 Construct(points, normals) 对齐 ---
    # 默认实现：把两段拼成 samples 再调用单参 Construct
    def Construct_points_normals(
        self, points: List[Vec3f], normals: List[Vec3f]
    ) -> Optional[PrimitiveShape]:
        samples = list(points) + list(normals)
        return self.Construct(samples)

    # --- 与 C++ 的 Construct(samples) 对齐（必须由子类实现） ---
    def Construct(self, samples: List[Vec3f]) -> Optional[PrimitiveShape]:
        raise NotImplementedError

    # 反序列化（必须由子类实现）
    def Deserialize(self, i: IO[bytes], binary: bool = True) -> PrimitiveShape:
        raise NotImplementedError

    # 序列化尺寸（不含“形状ID字节”）
    def SerializedSize(self) -> int:
        raise NotImplementedError


# （可选）一个小工具函数：在无法重载的 Python 里，统一两种调用方式
def construct(ctor: PrimitiveShapeConstructor, *args) -> Optional[PrimitiveShape]:
    """
    便捷分派：
      - construct(ctor, samples)
      - construct(ctor, points, normals)
    """
    if len(args) == 1:
        return ctor.Construct(args[0])  # samples: List[Vec3f]
    elif len(args) == 2:
        return ctor.Construct_points_normals(args[0], args[1])  # points, normals
    else:
        raise TypeError("Construct expects (samples) or (points, normals)")
