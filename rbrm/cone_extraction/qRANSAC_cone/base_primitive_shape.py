# base_primitive_shape.py
from __future__ import annotations
import random
from typing import List, Tuple, Optional, Any

from cone_extraction.qRANSAC_cone.primitive_shape import PrimitiveShape
from cone_extraction.qRANSAC_cone.basic_py import Vec3f

try:
    from cone_extraction.qRANSAC_cone.pointcloud import PointCloud
except Exception:
    PointCloud = Any


class BasePrimitiveShape(PrimitiveShape):
    def ConfidenceTests_T(
        self,
        ShapeT,
        numTests: int,
        epsilon: float,
        normalThresh: float,
        rms: float,
        pc: PointCloud,
        indices: List[int],
    ) -> int:
        numFailures = 0
        numSamples = getattr(ShapeT, "RequiredSamples", None)
        if numSamples is None:
            raise AttributeError("ShapeT must define 'RequiredSamples'")

        if numSamples >= len(indices):
            return numTests

        shapes: List[Any] = []
        for _ in range(numTests):
            sample_idx = random.sample(indices, numSamples)
            samples: List[Vec3f] = [None] * (numSamples * 2)  # type: ignore
            for j, idx in enumerate(sample_idx):
                samples[j] = pc[idx].pos
                samples[j + numSamples] = pc[idx].normal
            shape = ShapeT()
            ok = shape.Init(samples)
            if ok:
                shapes.append(shape)
            else:
                numFailures += 1

        scores = [0] * len(shapes)

        def _distance_and_normal(shp: Any, p: Vec3f) -> Tuple[float, Vec3f]:
            """
            兼容两种接口：
              1) return (d, n)
              2) return d，同时 n 作为第二个输出参数（C++ 风格）
            """
            # 先试“返回二元组”的写法
            try:
                res = shp.DistanceAndNormal(p)
                # 可能返回 (d, n)
                if isinstance(res, tuple) and len(res) == 2:
                    d, nvec = res
                    if not isinstance(nvec, Vec3f):
                        try:
                            nvec = Vec3f.from_array(nvec)
                        except Exception:
                            # 兜底：构一个零向量，至少不崩
                            nvec = Vec3f(0, 0, 0)
                    return float(d), nvec
            except TypeError:
                pass
            # 回退到 C++ 风格（第二个参数为输出法向）
            nout = Vec3f(0.0, 0.0, 0.0)
            d = shp.DistanceAndNormal(p, nout)
            return float(d), nout

        for idx in indices:
            p = pc[idx].pos
            n = pc[idx].normal
            for j, shp in enumerate(shapes):
                d, shp_n = _distance_and_normal(shp, p)
                if d > epsilon:
                    continue
                if abs(shp_n.dot(n)) > normalThresh:
                    scores[j] += 1

        N = float(len(indices))
        for sc in scores:
            if sc < 0.9 * N:
                numFailures += 1

        return numFailures
