# basic_py.py
from __future__ import annotations
import numpy as np
from typing import Iterable, Tuple

Scalar = float
_EPS = 1e-12


class Vec3f:
    """Python 轻量版 Vec3f：接口/运算尽量对齐 C++ basic.h。"""
    __slots__ = ("_v",)

    # ----------- 构造 -----------
    def __init__(self, x: float = 0.0, y: float = 0.0, z: float = 0.0):
        if isinstance(x, (list, tuple, np.ndarray)) and y == 0.0 and z == 0.0:
            arr = np.asarray(x, dtype=np.float32).reshape(3)
            self._v = arr.copy()
        else:
            self._v = np.array([x, y, z], dtype=np.float32)

    @classmethod
    def from_array(cls, a: Iterable[float]) -> "Vec3f":
        arr = np.asarray(a, dtype=np.float32).reshape(3)
        return cls(arr)

    # ----------- 基本访问 -----------
    def setValue(self, *args) -> "Vec3f":
        """setValue(v) or setValue(x,y,z)"""
        if len(args) == 1:
            v = np.asarray(args[0], dtype=np.float32).reshape(3)
            self._v[:] = v
        elif len(args) == 3:
            self._v[:] = [Scalar(args[0]), Scalar(args[1]), Scalar(args[2])]
        else:
            raise TypeError("setValue expects (v) or (x,y,z)")
        return self

    def getValue(self) -> Tuple[float, float, float]:
        return (float(self._v[0]), float(self._v[1]), float(self._v[2]))

    # numpy 互操作
    def to_numpy(self) -> np.ndarray:
        return self._v.copy()

    def view_numpy(self) -> np.ndarray:
        """只读视图（注意：修改返回值不会回写 Vec3f）"""
        return self._v.copy()

    # 索引
    def __getitem__(self, i: int) -> float:
        return float(self._v[i])

    def __setitem__(self, i: int, val: float) -> None:
        self._v[i] = Scalar(val)

    # 供 numpy 使用
    def __array__(self, dtype=None):
        return np.asarray(self._v, dtype=dtype)

    # ----------- 向量运算 -----------
    def dot(self, other: "Vec3f | np.ndarray | Iterable[float]") -> float:
        o = np.asarray(other, dtype=np.float32).reshape(3)
        return float(np.dot(self._v, o))

    def cross(self, v: "Vec3f | np.ndarray | Iterable[float]") -> "Vec3f":
        o = np.asarray(v, dtype=np.float32).reshape(3)
        return Vec3f.from_array(np.cross(self._v, o))

    def sqrLength(self) -> float:
        return float(np.dot(self._v, self._v))

    def length(self) -> float:
        return float(np.linalg.norm(self._v))

    def normalize(self) -> float:
        ln = self.length()
        if ln > _EPS:
            self._v[:] = self._v / ln
        return ln

    # basic_py.py 里 Vec3f 类
    def normalized(self) -> "Vec3f":
        v = Vec3f(self[0], self[1], self[2])
        v.normalize()
        return v

    def equals(self, v: "Vec3f", tolerance: float) -> bool:
        diff = (self._v - np.asarray(v, dtype=np.float32).reshape(3))
        return float(np.dot(diff, diff)) <= tolerance

    def negate(self) -> None:
        self._v[:] = -self._v

    # ----------- 比较（与 C++ 同语义：逐分量比较） -----------
    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Vec3f):
            return False
        return bool(np.all(self._v == other._v))

    def __lt__(self, other: "Vec3f") -> bool:
        return bool(np.all(self._v < other._v))

    def __le__(self, other: "Vec3f") -> bool:
        return bool(np.all(self._v <= other._v))

    def __gt__(self, other: "Vec3f") -> bool:
        return bool(np.all(self._v > other._v))

    def __ge__(self, other: "Vec3f") -> bool:
        return bool(np.all(self._v >= other._v))

    # ----------- 算术运算 -----------
    def __iadd__(self, v: "Vec3f") -> "Vec3f":
        self._v += v._v
        return self

    def __isub__(self, v: "Vec3f") -> "Vec3f":
        self._v -= v._v
        return self

    def __imul__(self, s: float) -> "Vec3f":
        self._v *= Scalar(s)
        return self

    def __itruediv__(self, s: float) -> "Vec3f":
        self._v /= Scalar(s)
        return self

    def __add__(self, v: "Vec3f") -> "Vec3f":
        return Vec3f.from_array(self._v + v._v)

    def __sub__(self, v: "Vec3f") -> "Vec3f":
        return Vec3f.from_array(self._v - v._v)

    def __mul__(self, other: float | "Vec3f") -> "Vec3f":
        """与 C++ 语义一致：标量乘或分量乘（Vec3f * Vec3f）"""
        if isinstance(other, Vec3f):
            return Vec3f.from_array(self._v * other._v)
        return Vec3f.from_array(self._v * Scalar(other))

    def __rmul__(self, other: float) -> "Vec3f":
        return self.__mul__(other)

    def __truediv__(self, s: float) -> "Vec3f":
        return Vec3f.from_array(self._v / Scalar(s))

    def __neg__(self) -> "Vec3f":
        return Vec3f.from_array(-self._v)

    def __repr__(self) -> str:
        x, y, z = self.getValue()
        return f"Vec3f({x:.6g}, {y:.6g}, {z:.6g})"


# ----------- 便捷函数（可选，用于更贴近 C++ 写法） -----------
def dot(a: Vec3f | np.ndarray, b: Vec3f | np.ndarray) -> float:
    return float(np.dot(np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)))


def cross(a: Vec3f | np.ndarray, b: Vec3f | np.ndarray) -> Vec3f:
    return Vec3f.from_array(np.cross(np.asarray(a, dtype=np.float32), np.asarray(b, dtype=np.float32)))


def length(v: Vec3f | np.ndarray) -> float:
    return float(np.linalg.norm(np.asarray(v, dtype=np.float32)))


def normalize(v: Vec3f | np.ndarray) -> Vec3f:
    arr = np.asarray(v, dtype=np.float32).reshape(3)
    n = np.linalg.norm(arr)
    if n < _EPS:
        return Vec3f.from_array(arr)
    return Vec3f.from_array(arr / n)


def sqr_length(v: Vec3f | np.ndarray) -> float:
    a = np.asarray(v, dtype=np.float32)
    return float(np.dot(a, a))
