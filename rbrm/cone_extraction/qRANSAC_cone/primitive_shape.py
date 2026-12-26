# primitive_shape.py
from __future__ import annotations
from typing import List, Tuple, Deque, Optional, Any

# 与 C++ 对齐的类型名
from cone_extraction.qRANSAC_cone.basic_py import Vec3f
# PointCloud 的 Python 版本模块名按你的工程为准（如果不确定，可先用 Any 占位）
try:
    from cone_extraction.qRANSAC_cone.pointcloud import PointCloud  # 如果你的文件名是 point_cloud.py
except Exception:
    PointCloud = Any  # 占位，避免导入错误

class PrimitiveShape:
    """
    Python 版抽象接口：尽量保持与 C++ PrimitiveShape 一致的命名。
    注意：
      - C++ 里大量使用“指针出参”，Python 更自然的是返回值。为了兼容你已有的派生类，
        这里不强制具体形态：派生类可选择“返回值”或“写入可变对象”的方式实现。
    """

    # ---- 纯虚接口 ----
    def Identifier(self) -> int:
        raise NotImplementedError

    def RequiredSamples(self) -> int:
        raise NotImplementedError

    def Clone(self):
        import copy
        return copy.deepcopy(self)

    def Distance(self, p: Vec3f) -> float:
        raise NotImplementedError

    def SignedDistance(self, p: Vec3f) -> float:
        raise NotImplementedError

    def NormalDeviation(self, p: Vec3f, n: Vec3f) -> float:
        raise NotImplementedError

    def DistanceAndNormalDeviation(
        self, p: Vec3f, n: Vec3f
    ) -> Tuple[float, float]:
        """
        C++: void DistanceAndNormalDeviation(p, n, pair<float,float>* out)
        Python 建议：返回 (distance, normal_dot)
        """
        raise NotImplementedError

    def Project(self, p: Vec3f, pp: Optional[Vec3f] = None) -> Vec3f:
        """
        C++: void Project(const Vec3f& p, Vec3f* pp) const
        Python 建议：返回投影点；若提供 pp，可以选择写入 pp 并返回它。
        """
        raise NotImplementedError

    def Normal(self, p: Vec3f, n: Optional[Vec3f] = None) -> Vec3f:
        """
        C++: void Normal(const Vec3f& p, Vec3f* n) const
        Python 建议：返回法向；若提供 n，可以选择写入 n 并返回它。
        """
        raise NotImplementedError

    def ConnectedComponent(
        self,
        pc: PointCloud,
        epsilon: float,
        indices: List[int],
        doFiltering: bool = True,
        borderRatio: Optional[List[float]] = None,
    ) -> int:
        raise NotImplementedError

    def ConfidenceTests(
        self,
        numTests: int,
        epsilon: float,
        normalThresh: float,
        rms: float,
        pc: PointCloud,
        indices: List[int],
    ) -> int:
        raise NotImplementedError

    def Description(self) -> str:
        """
        C++: void Description(std::string* s) const
        Python：直接返回字符串
        """
        raise NotImplementedError

    def Fit(
        self,
        pc: PointCloud,
        epsilon: float,
        normalThresh: float,
        begin: Any,
        end: Any,
    ) -> bool:
        raise NotImplementedError

    def LSFit(
        self,
        pc: PointCloud,
        epsilon: float,
        normalThresh: float,
        begin: Any,
        end: Any,
        score: Optional[Tuple[int, float]] = None,
    ) -> Optional["PrimitiveShape"]:
        """
        C++: PrimitiveShape* LSFit(..., pair<size_t,float>* score) const
        Python：返回一个新形状或 None；score 可选
        """
        raise NotImplementedError

    def SignedDistanceFunc(self):
        """
        C++: LevMarFunc<float>* SignedDistanceFunc() const
        Python：返回等价的函数对象
        """
        raise NotImplementedError

    # C++ typedef：用于位图裁剪多边形
    BitmapPolygon = List[Tuple[int, int]]
    ComponentPolygons = List[BitmapPolygon]

    def TrimmingPolygons(
        self,
        pc: PointCloud,
        epsilon: float,
        begin: int,
        end: int,
    ) -> Deque[ComponentPolygons]:
        raise NotImplementedError

    def GenerateBitmapPoints(
        self, pc: PointCloud, epsilon: float, begin: int, end: int
    ) -> PointCloud:
        raise NotImplementedError

    def Serialize(self, o, binary: bool = True) -> None:
        raise NotImplementedError

    def SerializedSize(self) -> int:
        raise NotImplementedError

    def SerializeFloatArray(self) -> List[float]:
        """
        C++: void Serialize(float* array) const + size via SerializedFloatSize()
        Python：返回一个 float 列表；派生类可直接复用已有 Cone 的 Serialize(array) 逻辑，
        或在此接口内返回列表，二选一保持项目内一致即可。
        """
        raise NotImplementedError

    def SerializedFloatSize(self) -> int:
        raise NotImplementedError

    def Transform(self, scale: float, translate: Vec3f) -> None:
        raise NotImplementedError

    def Visit(self, visitor) -> None:
        """
        C++: void Visit(PrimitiveShapeVisitor* visitor) const
        Python：直接调用 visitor 对应重载
        """
        raise NotImplementedError

    # ---- 可选/默认实现，与 C++ 缺省行为一致 ----
    def SuggestSimplifications(
        self,
        pc: PointCloud,
        begin: Any,
        end: Any,
        distThresh: float,
    ) -> List["PrimitiveShape"]:
        return []

    def OptimizeParametrization(self, pc: PointCloud, begin: int, end: int, epsilon: float) -> None:
        pass

    def Parameters(self, p: Vec3f) -> Tuple[float, float]:
        raise NotImplementedError

    def InSpace(self, u: float, v: float) -> Tuple[Vec3f, Vec3f]:
        """
        C++: bool InSpace(u, v, Vec3f* p, Vec3f* n) const
        Python：返回 (p, n)，如失败可抛异常或约定返回 None
        """
        raise NotImplementedError

    def CheckGeneratedShapeWithinLimits(
        self,
        pc: PointCloud,
        begin: Any,
        end: Any,
    ) -> bool:
        return True
