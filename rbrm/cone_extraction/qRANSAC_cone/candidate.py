# candidate.py
from __future__ import annotations

import math
from array import array
from typing import Any, Iterable, Iterator, List, Optional, Tuple, Union

from cone_extraction.qRANSAC_cone.score_computer import weigh

try:
    from cone_extraction.qRANSAC_cone.pointcloud import PointCloud
except Exception:
    PointCloud = Any


class IndexVec:
    """
    紧凑索引容器：用 array('I') 存 unsigned int
    - 目标：对齐 C++ vector<size_t> 的“可变长 + resize + 原地交换”
    - 兼容：indices[:] = kept 这类切片赋值（cone/cylinder 的 ConnectedComponent 都在用）
    """
    __slots__ = ("_a",)

    def __init__(self, init: Optional[Iterable[int]] = None):
        self._a = array("I")
        if init is not None:
            self.extend(init)

    def clear(self) -> None:
        self._a = array("I")

    def copy(self) -> "IndexVec":
        out = IndexVec()
        out._a = array("I", self._a)
        return out

    def append(self, x: int) -> None:
        self._a.append(int(x))

    def extend(self, xs: Iterable[int]) -> None:
        # array('I') 的 extend 需要同类型 array；这里统一转一次
        self._a.extend(array("I", (int(v) for v in xs)))

    def resize(self, n: int, fill: int = 0) -> None:
        n = int(n)
        if n < 0:
            n = 0
        cur = len(self._a)
        if n < cur:
            del self._a[n:cur]
        elif n > cur:
            self._a.extend(array("I", [int(fill)] * (n - cur)))

    def tolist(self) -> List[int]:
        return list(self._a)

    def __len__(self) -> int:
        return len(self._a)

    def __iter__(self) -> Iterator[int]:
        return iter(self._a)

    def __getitem__(self, key: Union[int, slice]) -> Union[int, List[int]]:
        if isinstance(key, slice):
            return list(self._a[key])
        return int(self._a[key])

    def __setitem__(self, key: Union[int, slice], value) -> None:
        if isinstance(key, slice):
            # 允许 indices[:] = kept（kept 可为 list/IndexVec/iterable）
            if isinstance(value, IndexVec):
                self._a[key] = array("I", value._a)
            else:
                self._a[key] = array("I", (int(v) for v in value))
        else:
            self._a[key] = int(value)


class Candidate:
    def __init__(self, shape=None, level: int = 0):
        self.m_shape = shape
        self.m_subset: int = 0
        self.m_lowerBound: float = 0.0
        self.m_upperBound: float = 0.0
        self.m_indices: IndexVec = IndexVec()   # ✅ 对齐：紧凑索引向量
        self.m_level: int = int(level)
        self.m_hasConnectedComponent: bool = False
        self.m_score: int = 0

    # --- 与 C++ 同名/等义方法 ---
    def Shape(self):
        return self.m_shape

    def LowerBound(self) -> float:
        return self.m_lowerBound

    def UpperBound(self) -> float:
        return self.m_upperBound

    def Size(self) -> int:
        # ✅ 对齐 C++：候选的支持点数量就是 indices.size()
        return len(self.m_indices)

    def Indices(self, ref: Optional[Union[IndexVec, Iterable[int]]] = None):
        if ref is None:
            return self.m_indices
        if isinstance(ref, IndexVec):
            self.m_indices = ref
        else:
            self.m_indices = IndexVec(ref)

    def ComputedSubsets(self) -> int:
        return self.m_subset

    def ExpectedValue(self) -> float:
        return 0.5 * (self.m_lowerBound + self.m_upperBound)

    def SetSubset(self, subset: int) -> None:
        self.m_subset = int(subset)

    def Level(self) -> int:
        return self.m_level

    def Reset(self) -> None:
        self.m_indices.clear()
        self.m_subset = 0
        self.m_lowerBound = 0.0
        self.m_upperBound = 0.0
        self.m_hasConnectedComponent = False
        self.m_score = 0

    def ImproveBounds(self,
                      octrees: List[Any],
                      pc: PointCloud,
                      scoreVisitor: Any,
                      currentSize: int,
                      bitmapEpsilon: float,
                      maxSubset: int,
                      minPoints: int = 500) -> bool:
        # 若未提供分层 octree，退化为“单层=全体点”
        if not octrees:
            class _WholePC:
                def __init__(self, pc_): self._pc = pc_
                def size(self) -> int: return self._pc.size()
                def iter_indices(self): return range(self._pc.size())
                def at(self, i): return self._pc[i]
            octrees = [_WholePC(pc)]

        if self.m_subset >= maxSubset or self.m_subset >= len(octrees):
            return False

        sampledPoints = 0
        for i in range(self.m_subset):
            sampledPoints += octrees[i].size() if hasattr(octrees[i], "size") else len(octrees[i])

        newlySampledPoints = 0

        compat = scoreVisitor.PointCompFunc()
        layer = octrees[self.m_subset]

        if hasattr(layer, "iter_indices"):
            idx_iter = layer.iter_indices()
        else:
            idx_iter = range(layer.size() if hasattr(layer, "size") else len(layer))

        for idx in idx_iter:
            rec = layer.at(idx) if hasattr(layer, "at") else pc[idx]
            d, ndot = self.m_shape.DistanceAndNormalDeviation(rec.pos, rec.normal)
            if compat(d, ndot):
                gidx = idx
                if hasattr(layer, "global_index"):
                    gidx = layer.global_index(idx)
                self.m_indices.append(int(gidx))

        newlySampledPoints += (layer.size() if hasattr(layer, "size") else len(layer))
        sampledPoints += (layer.size() if hasattr(layer, "size") else len(layer))
        self.m_subset += 1

        while self.m_subset < len(octrees) and newlySampledPoints < minPoints and self.m_subset < maxSubset:
            layer = octrees[self.m_subset]
            if hasattr(layer, "iter_indices"):
                idx_iter = layer.iter_indices()
            else:
                idx_iter = range(layer.size() if hasattr(layer, "size") else len(layer))
            for idx in idx_iter:
                rec = layer.at(idx) if hasattr(layer, "at") else pc[idx]
                d, ndot = self.m_shape.DistanceAndNormalDeviation(rec.pos, rec.normal)
                if compat(d, ndot):
                    gidx = idx
                    if hasattr(layer, "global_index"):
                        gidx = layer.global_index(idx)
                    self.m_indices.append(int(gidx))
            newlySampledPoints += (layer.size() if hasattr(layer, "size") else len(layer))
            sampledPoints += (layer.size() if hasattr(layer, "size") else len(layer))
            self.m_subset += 1

        self.m_score = len(self.m_indices)

        if currentSize <= 0:
            currentSize = pc.size()
        self._GetBounds(sampledPoints, currentSize)

        # ✅ 你当前 pipeline 的 C++ 对齐策略：subset==1 直接 return（避免 CC/多层开销）
        if self.m_subset == 1:
            return True

        return True

    # ---- 数学辅助：Induct / Deduct / GetBounds ----
    def _GetBounds(self, sampledPoints: int, totalPoints: int) -> None:
        lower, upper = self._Induct(float(totalPoints),
                                    float(sampledPoints),
                                    float(self.m_score))
        self.m_lowerBound = max(0.0, lower)
        self.m_upperBound = upper

    def _Induct(self, totalSize: float, sampleSize: float, totalCorrectSize: float) -> Tuple[float, float]:
        # ✅ 对齐 C++：Deduct(-2 - sampleSize, -2 - totalSize, -1 - totalCorrectSize)
        lower, upper = self._Deduct(-2.0 - sampleSize, -2.0 - totalSize, -1.0 - totalCorrectSize)
        return (-1.0 - lower, -1.0 - upper)

    def _Deduct(self, totalSize: float, sampleSize: float, totalCorrectSize: float) -> Tuple[float, float]:
        nI = sampleSize * totalCorrectSize
        denom = nI * (totalSize - sampleSize) * (totalSize - totalCorrectSize)
        frac = denom / (totalSize - 1.0)

        # 数值保护（避免 sqrt 负数导致崩溃；C++ 通常不会崩但会产生 nan，这里直接钳制）
        if frac < 0.0:
            frac = 0.0

        dev = math.sqrt(frac)
        lower = (nI - dev) / totalSize
        upper = (nI + dev) / totalSize
        return float(lower), float(upper)

    def RecomputeBounds(self, octrees, pc, scoreVisitor,
                        currentSize: int, epsilon: float,
                        normalThresh: float, bitmapEpsilon: float):
        shapeIndex = getattr(scoreVisitor, "GetShapeIndex", lambda: [])()

        def _is_free(idx: int) -> bool:
            return (idx < 0 or idx >= len(shapeIndex) or shapeIndex[idx] == -1)

        n = len(self.m_indices)
        i = 0
        while i < n:
            if not _is_free(self.m_indices[i]):
                n -= 1
                self.m_indices[i], self.m_indices[n] = self.m_indices[n], self.m_indices[i]
            else:
                i += 1

        # ✅ 对齐 C++：vector.resize(n)
        self.m_indices.resize(n)
        self.m_score = len(self.m_indices)

        if currentSize <= 0:
            currentSize = pc.size()
        s = float(self.m_score)
        self.m_lowerBound = s
        self.m_upperBound = s

    def Reindex(self,
                newIndices: List[int],
                minInvalidIndex: Optional[int] = None,
                mergedSubsets: Optional[int] = None,
                subsetSizes: Optional[List[int]] = None,
                pc: Optional[Any] = None,
                currentSize: Optional[int] = None,
                epsilon: Optional[float] = None,
                normalThresh: Optional[float] = None,
                bitmapEpsilon: Optional[float] = None) -> None:
        full_mode = (minInvalidIndex is not None and
                     mergedSubsets is not None and
                     subsetSizes is not None and
                     pc is not None and
                     currentSize is not None and
                     bitmapEpsilon is not None)

        if full_mode:
            i = 0
            j = 0
            nI = len(newIndices)
            while i < len(self.m_indices):
                old = self.m_indices[i]
                if 0 <= old < nI and newIndices[old] < minInvalidIndex:
                    self.m_indices[j] = newIndices[old]
                    j += 1
                i += 1

            if self.m_subset <= int(mergedSubsets):
                self.m_hasConnectedComponent = False
                self.m_subset = 0
                self.m_indices.clear()
                self.m_lowerBound = 0.0
                self.m_upperBound = 0.0
                self.m_score = 0
                return
            else:
                # ✅ 对齐 C++：resize(j)
                self.m_indices.resize(j)
                self.m_subset -= int(mergedSubsets)

                if self.m_subset >= len(subsetSizes or []):
                    if hasattr(self.m_shape, "ConnectedComponent"):
                        try:
                            ccsize = self.m_shape.ConnectedComponent(pc, float(bitmapEpsilon),
                                                                     self.m_indices, False)
                            self.m_indices.resize(int(ccsize))
                            self.m_hasConnectedComponent = True
                        except Exception:
                            pass

            sampledPoints = 0
            endi = min(self.m_subset, len(subsetSizes or []))
            for k in range(endi):
                sampledPoints += int((subsetSizes or [])[k])
            self._GetBounds(sampledPoints, int(currentSize))

        else:
            reindex = newIndices
            reSz = len(reindex)
            for t in range(len(self.m_indices)):
                idx = self.m_indices[t]
                if 0 <= idx < reSz:
                    self.m_indices[t] = int(reindex[idx])

    def GlobalScore(self, scoreVisitor, octree_like):
        compat = scoreVisitor.PointCompFunc()
        self.m_indices.clear()
        size = octree_like.size() if hasattr(octree_like, "size") else len(octree_like)
        for i in range(size):
            rec = octree_like.at(i) if hasattr(octree_like, "at") else octree_like[i]
            d, ndot = self.m_shape.DistanceAndNormalDeviation(rec.pos, rec.normal)
            if compat(d, ndot):
                gid = i
                if hasattr(octree_like, "global_index"):
                    gid = octree_like.global_index(i)
                self.m_indices.append(int(gid))
        s = float(len(self.m_indices))
        self.m_lowerBound = s
        self.m_upperBound = s

    def WeightedScore(self, pc, epsilon: float, normalThresh: float) -> float:
        s = 0.0
        for idx in self.m_indices:
            s += weigh(self.m_shape.Distance(pc[idx].pos), float(epsilon))
        return float(s)

    def ConnectedComponent(self, pc, bitmapEpsilon: float,
                        doFiltering: bool = True,
                        borderRatio: Optional[List[float]] = None) -> int:
        size = 0
        if hasattr(self.m_shape, "ConnectedComponent"):
            if borderRatio is not None:
                size = self.m_shape.ConnectedComponent(pc, float(bitmapEpsilon), self.m_indices, doFiltering, borderRatio)
            else:
                size = self.m_shape.ConnectedComponent(pc, float(bitmapEpsilon), self.m_indices, doFiltering)
        else:
            size = len(self.m_indices)

        # shape 返回 size 时，必须 resize 对齐 C++（就地过滤后缩容）
        if int(size) < len(self.m_indices):
            self.m_indices.resize(int(size))

        self.m_lowerBound = self.m_upperBound = float(len(self.m_indices))
        self.m_score = len(self.m_indices)
        self.m_hasConnectedComponent = True  # ✅ 用于后续门控
        return int(len(self.m_indices))

    def GlobalWeightedScore(self, scoreVisitor, octree_like, pc,
                            epsilon: float, normalThresh: float, bitmapEpsilon: float) -> float:
        self.GlobalScore(scoreVisitor, octree_like)
        return self.WeightedScore(pc, epsilon, normalThresh)

    def IsEquivalent(self, c: "Candidate", pc, epsilon: float, normalThresh: float) -> bool:
        import random
        if self.m_shape.Identifier() != c.m_shape.Identifier():
            return False

        correct = 0
        tested = 0

        size_a = min(len(self.m_indices), 9)
        for _ in range(size_a):
            idx = self.m_indices[random.randrange(len(self.m_indices))]
            d, nd = c.m_shape.DistanceAndNormalDeviation(pc[idx].pos, pc[idx].normal)
            if d < epsilon and abs(nd) > normalThresh:
                correct += 1
        tested += size_a

        size_b = min(len(c.m_indices), 9)
        for _ in range(size_b):
            idx = c.m_indices[random.randrange(len(c.m_indices))]
            d, nd = self.m_shape.DistanceAndNormalDeviation(pc[idx].pos, pc[idx].normal)
            if d < epsilon and abs(nd) > normalThresh:
                correct += 1
        tested += size_b

        return correct >= (2 * tested) // 3

    def GetVariance(self, pc) -> float:
        n = len(self.m_indices)
        if n == 0:
            return 1.0
        vals = [abs(self.m_shape.NormalDeviation(pc[idx].pos, pc[idx].normal)) for idx in self.m_indices]
        mu = sum(vals) / float(n)
        var = sum((v - mu) * (v - mu) for v in vals) / float(n)
        return float(var)

    def GetPseudoVariance(self, pc) -> float:
        n = len(self.m_indices)
        if n == 0:
            return 0.0
        s = 0.0
        for idx in self.m_indices:
            dev = abs(self.m_shape.NormalDeviation(pc[idx].pos, pc[idx].normal)) - 1.0
            s += dev * dev
        return float(s / n)

    def GetScore(self, pc, bitmapEpsilon: float, doFiltering: bool) -> None:
        self.GetScoreMaxCCSize(pc, bitmapEpsilon, doFiltering)

    def GetScoreMaxCCSize(self, pc, bitmapEpsilon: float, doFiltering: bool) -> None:
        self.ConnectedComponent(pc, float(bitmapEpsilon), doFiltering=doFiltering)
        self.m_score = len(self.m_indices)

    def GetScoreMaxCCMinBorder(self, pc, bitmapEpsilon: float, doFiltering: bool) -> None:
        br = [0.0]
        self.ConnectedComponent(pc, float(bitmapEpsilon), doFiltering=doFiltering, borderRatio=br)
        cc = len(self.m_indices)
        variance = self.GetVariance(pc)
        score = cc * max(0.0, (1.0 - br[0])) * max(0.0, (1.0 - variance))
        self.m_score = int(score)

    def __lt__(self, other: "Candidate") -> bool:
        return self.ExpectedValue() < other.ExpectedValue()

    def __gt__(self, other: "Candidate") -> bool:
        return self.ExpectedValue() > other.ExpectedValue()

    def __le__(self, other: "Candidate") -> bool:
        return self.ExpectedValue() <= other.ExpectedValue()

    def __ge__(self, other: "Candidate") -> bool:
        return self.ExpectedValue() >= other.ExpectedValue()

    def Clone(self, outCand: "Candidate") -> None:
        # 深拷贝 shape 与 indices，其它标量直接复制
        outCand.m_shape = self.m_shape.Clone()
        outCand.m_subset = self.m_subset
        outCand.m_lowerBound = self.m_lowerBound
        outCand.m_upperBound = self.m_upperBound
        outCand.m_indices = self.m_indices.copy()   # ✅ 不再 list() 拷贝
        outCand.m_level = self.m_level
        outCand.m_hasConnectedComponent = self.m_hasConnectedComponent
        outCand.m_score = self.m_score
