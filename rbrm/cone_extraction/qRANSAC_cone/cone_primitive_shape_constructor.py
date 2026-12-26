# cone_primitive_shape_constructor.py
from __future__ import annotations
from typing import List, Optional, IO
import math

from cone_extraction.qRANSAC_cone.basic_py import Vec3f
from cone_extraction.qRANSAC_cone.cone import Cone
from cone_extraction.qRANSAC_cone.cone_primitive_shape import ConePrimitiveShape
from cone_extraction.qRANSAC_cone.primitive_shape_constructor import PrimitiveShapeConstructor


class ConePrimitiveShapeConstructor(PrimitiveShapeConstructor):
    def __init__(
        self,
        maxConeRadius: float = float("inf"),
        maxAngleRadians: float = float("inf"),
        maxConeLength: float = float("inf"),
    ):
        self.m_maxConeLength = float(maxConeLength)
        self.m_maxConeRadius = float(maxConeRadius)
        self.m_maxAngle = float(maxAngleRadians)

    # 与 C++ 完全一致
    def Identifier(self) -> int:
        return 3

    def RequiredSamples(self) -> int:
        return 3

    # 便捷转发：支持 Construct(points, normals)
    def Construct_points_normals(
        self, points: List[Vec3f], normals: List[Vec3f]
    ) -> Optional[ConePrimitiveShape]:
        samples = list(points) + list(normals)
        return self.Construct(samples)

    # ==== 等价于 C++ Construct(const Vector<Vec3f>& samples) ====
    # 注意：samples 的前半段是 3 个点，后半段是对应的 3 个法线！
    def Construct_samples(self, samples: list[Vec3f]) -> Optional[ConePrimitiveShape]:
        # 这里与 C++ 的 Construct(samples) 完全同义；你的 Cone.Init(samples)
        # 已支持“点+法线拼在一个数组里”的约定，因此直接转发即可。
        return self.Construct(samples)

    # ==== 这就是你给的 C++ Construct(samples) 的等价实现 ====
    def Construct(self, samples):
        cone = Cone()
        ok = False

        # 严格按 C++ 期望：若给的是“点+法线拼在一起”的 samples，就拆出来走 6 参数重载
        if isinstance(samples, (list, tuple)) and len(samples) >= 6 and isinstance(samples[0], Vec3f):
            c = len(samples) // 2
            try:
                ok = bool(cone.Init(samples[0], samples[1], samples[2],
                                    samples[c + 0], samples[c + 1], samples[c + 2]))
            except Exception:
                # 如果你的 Cone 还没有这个重载，就退回旧的 Init(samples)
                ok = bool(cone.Init(samples))
        else:
            # 也支持直接传 (points, normals) 两个列表的情况
            try:
                pts, nrms = samples  # 期望是 (List[Vec3f], List[Vec3f])
                ok = bool(cone.Init(pts[0], pts[1], pts[2], nrms[0], nrms[1], nrms[2]))
            except Exception:
                ok = bool(cone.Init(samples))

        if not ok:
            return None

        # 角度限制（与 C++ 一致）
        if cone.Angle() > 1.4835298641951801 or cone.Angle() > self.m_maxAngle:
            return None

        # 半径/长度限制（与 C++ 一致）
        import math
        if math.isfinite(self.m_maxConeRadius) or math.isfinite(self.m_maxConeLength):
            ci = cone.GetInfo(samples)  # 这里仍可把“点+法线拼接”的 samples 传给 GetInfo
            if (ci.height > self.m_maxConeLength or
                ci.maxRadius > self.m_maxConeRadius or
                ci.minRadius > self.m_maxConeRadius):
                return None

        return ConePrimitiveShape(cone, self.m_maxConeRadius, self.m_maxAngle, self.m_maxConeLength)

    # ==== 等价于 C++ Deserialize(std::istream*, bool) ====
    def Deserialize(self, i: IO[bytes], binary: bool = True) -> ConePrimitiveShape:
        cone = Cone()
        # 兼容你的 cone.py：如果有 Init_stream(binary, fp) 就用它；否则退回 Init(binary, fp)
        if hasattr(cone, "Init_stream"):
            cone.Init_stream(binary, i)  # type: ignore
        else:
            cone.Init(binary, i)        # type: ignore
        return ConePrimitiveShape(cone, self.m_maxConeRadius, self.m_maxAngle, self.m_maxConeLength)

    # ==== 等价于 C++ SerializedSize() ====
    def SerializedSize(self) -> int:
        return Cone.SerializedSize()
