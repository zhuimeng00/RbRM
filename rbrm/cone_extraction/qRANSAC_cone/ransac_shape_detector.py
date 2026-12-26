# ransac_shape_detector.py
from __future__ import annotations
import math
import random
from typing import Any, Iterable, Optional, List, Tuple

import numpy as np
from cone_extraction.qRANSAC_cone.candidate import Candidate
from cone_extraction.qRANSAC_cone.basic_py import Vec3f
from cone_extraction.qRANSAC_cone.score_computer import weigh
from cone_extraction.qRANSAC_cone.cone_primitive_shape import ConePrimitiveShape
from cone_extraction.qRANSAC_cone.cone_primitive_shape_constructor import ConePrimitiveShapeConstructor

try:
    from cone_extraction.qRANSAC_cone.pointcloud import PointCloud   # 你的点云类（pc[i].pos / pc[i].normal）
except Exception:
    PointCloud = object                  # 兜底占位


class _SimpleNode:
    def __init__(self, level: int):
        self._level = int(level)
    def Level(self) -> int:
        return self._level


class _SimpleOctreeAdapter:
    """
    近似 IndexedOctree 的关键行为（对齐 C++ DrawSamplesStratified）：

    1) 维护全局 Dereference 顺序：按 Morton(Z-order) 码对点排序
       - Dereference(k) 返回该顺序下第 k 个点的“全局索引”
    2) 任意 depth 的 cell 都对应全局顺序中的一段连续区间 nodeRange=[start,end)
       - NodeContainingPoint(pos, depth, min_size, &nodeRange) 返回 cell，并给出 (start,end)
    3) DrawSamplesStratified 在 nodeRange 内通过 Dereference(start + rand%Size) 抽样
       - 与 C++ 完全一致

    注意：这仍是“均匀网格八叉划分”的近似，但具备 C++ octree 的“前缀连续区间”性质。
    """

    class _Rec:
        __slots__ = ("pos", "normal")
        def __init__(self, pos: Any, normal: Any):
            self.pos = pos
            self.normal = normal

    class _CellNode:
        __slots__ = ("_level", "_start", "_end")
        def __init__(self, level: int, start: int, end: int):
            self._level = int(level)
            self._start = int(start)
            self._end = int(end)

        def Level(self) -> int:
            return self._level

        def Size(self) -> int:
            return self._end - self._start

        def Range(self) -> tuple[int, int]:
            return self._start, self._end

    def __init__(
        self,
        pc: Any,
        begin: int = 0,
        end: Optional[int] = None,
        indices: Optional[List[int]] = None,
        max_level_limit: int = 10,          # <= 10 通常足够（3*10=30bit）
        target_pts_per_cell: int = 256,     # 控制 Levels()，建议 128~512
    ):
        self.pc = pc
        self.begin = int(begin)
        self.end = int(end if end is not None else pc.size())

        if indices is None:
            self._global_indices = np.arange(self.begin, self.end, dtype=np.int32)
        else:
            idx = np.asarray([i for i in indices if self.begin <= i < self.end], dtype=np.int32)
            self._global_indices = idx

        self._N = int(self._global_indices.size)
        self._max_level_limit = int(max_level_limit)
        self._target_pts_per_cell = int(target_pts_per_cell)

        # bbox 归一化
        if self._N > 0 and hasattr(pc, "pos"):
            P = np.asarray(pc.pos, dtype=np.float64)[self._global_indices, :]
            self._bmin = P.min(axis=0)
            self._bmax = P.max(axis=0)
        else:
            self._bmin = np.zeros(3, dtype=np.float64)
            self._bmax = np.ones(3, dtype=np.float64)

        span = self._bmax - self._bmin
        span[span < 1e-12] = 1.0
        self._inv_span = 1.0 / span

        # 选择最大深度（levels = max_depth+1）
        self._max_depth = self._compute_max_depth()
        self._levels = max(1, self._max_depth + 1)

        # 构建 Morton 排序（全局 Dereference）
        self._build_morton_order()

    def _compute_max_depth(self) -> int:
        if self._N <= 0:
            return 0
        # 期望每个 cell 平均点数 ~ N / 8^d <= target
        d = 0
        while d < self._max_level_limit:
            avg = self._N / float(8 ** d)
            if avg <= float(self._target_pts_per_cell):
                break
            d += 1
        return int(max(0, min(d, self._max_level_limit)))

    def Levels(self) -> int:
        return self._levels

    def size(self) -> int:
        return self._N

    def iter_indices(self) -> Iterable[int]:
        # ImproveBounds 遍历用：用 Morton 顺序通常更 cache-friendly
        return iter(self._sorted_global_indices.tolist())

    def global_index(self, idx: int) -> int:
        return int(idx)

    def at(self, idx: int) -> "_SimpleOctreeAdapter._Rec":
        r = self.pc[int(idx)]
        return self._Rec(r.pos, r.normal)

    def Dereference(self, k: int) -> int:
        # k 是 [0, N) 的序号（Morton 顺序）
        return int(self._sorted_global_indices[int(k)])

    @staticmethod
    def _morton3_vec(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, bits: int) -> np.ndarray:
        """向量化 Morton 码（3D，bits<=10 时非常快）"""
        ix = ix.astype(np.uint64)
        iy = iy.astype(np.uint64)
        iz = iz.astype(np.uint64)
        code = np.zeros_like(ix, dtype=np.uint64)
        for b in range(bits):
            code |= ((ix >> b) & 1) << (3 * b)
            code |= ((iy >> b) & 1) << (3 * b + 1)
            code |= ((iz >> b) & 1) << (3 * b + 2)
        return code

    @staticmethod
    def _morton3_scalar(ix: int, iy: int, iz: int, bits: int) -> int:
        code = 0
        for b in range(bits):
            code |= ((ix >> b) & 1) << (3 * b)
            code |= ((iy >> b) & 1) << (3 * b + 1)
            code |= ((iz >> b) & 1) << (3 * b + 2)
        return int(code)

    def _build_morton_order(self) -> None:
        if self._N <= 0:
            self._sorted_global_indices = self._global_indices.copy()
            self._sorted_morton = np.zeros((0,), dtype=np.uint64)
            return

        # 用 max_depth 的网格坐标计算 Morton 码
        bits = max(1, self._max_depth)
        res = 1 << bits

        P = np.asarray(self.pc.pos, dtype=np.float64)[self._global_indices, :]
        T = (P - self._bmin[None, :]) * self._inv_span[None, :]
        T = np.clip(T, 0.0, np.nextafter(1.0, 0.0))
        ijk = np.floor(T * res).astype(np.int64)
        ijk = np.clip(ijk, 0, res - 1)

        morton = self._morton3_vec(ijk[:, 0], ijk[:, 1], ijk[:, 2], bits)
        order = np.argsort(morton, kind="mergesort")  # 稳定排序，便于复现
        self._sorted_morton = morton[order]
        self._sorted_global_indices = self._global_indices[order]

    def _code_of_pos_at_max_depth(self, pos: Any) -> int:
        bits = max(1, self._max_depth)
        res = 1 << bits
        p = np.asarray(pos, dtype=np.float64)
        t = (p - self._bmin) * self._inv_span
        t = np.clip(t, 0.0, np.nextafter(1.0, 0.0))
        ijk = np.floor(t * res).astype(np.int64)
        ijk = np.clip(ijk, 0, res - 1)
        return self._morton3_scalar(int(ijk[0]), int(ijk[1]), int(ijk[2]), bits)

    def NodeContainingPoint(
        self,
        rec_or_pos: Any,
        depth: int,
        min_size: int,
        nodeRange_out: Optional[List[Tuple[int, int]]] = None,
    ) -> "_SimpleOctreeAdapter._CellNode":
        """
        对齐 C++ NodeContainingPoint 的核心行为：
        - 以 max_depth Morton 为全局顺序
        - depth 层 cell = 取 Morton 前缀（右移 3*(max_depth-depth) 位）
        - 该前缀在全局 Morton 排序里对应一段连续区间 [lo,hi)
        - 若 size < min_size，则 depth-- 上溯
        """
        if self._N <= 0:
            if nodeRange_out is not None:
                nodeRange_out.clear()
                nodeRange_out.append((0, 0))
            return self._CellNode(0, 0, 0)

        pos = rec_or_pos.pos if hasattr(rec_or_pos, "pos") else rec_or_pos
        depth = int(max(0, min(int(depth), self._levels - 1)))
        min_size = int(min_size)

        code = self._code_of_pos_at_max_depth(pos)
        codes = self._sorted_morton

        for lvl in range(depth, -1, -1):
            shift = 3 * max(0, self._max_depth - lvl)
            prefix = (code >> shift)

            lo_key = np.uint64(prefix << shift)
            hi_key = np.uint64((prefix + 1) << shift)

            lo = int(np.searchsorted(codes, lo_key, side="left"))
            hi = int(np.searchsorted(codes, hi_key, side="left"))

            if (hi - lo) >= min_size:
                if nodeRange_out is not None:
                    nodeRange_out.clear()
                    nodeRange_out.append((lo, hi))
                return self._CellNode(lvl, lo, hi)

        # root
        if nodeRange_out is not None:
            nodeRange_out.clear()
            nodeRange_out.append((0, self._N))
        return self._CellNode(0, 0, self._N)


class _FlatNormalThreshPointCompatibility:
    def __init__(self, epsilon: float, normalThresh: float):
        self.eps = float(epsilon)
        self.nt = float(normalThresh)
    def __call__(self, d: float, ndot: float) -> bool:
        return (d < self.eps) and (abs(ndot) > self.nt)


class _ScoreVisitor:
    def __init__(self, epsilon: float, normalThresh: float):
        self._pcf = _FlatNormalThreshPointCompatibility(epsilon, normalThresh)
    def GetShapeIndex(self):
        # C++ 里返回一个“剔除已占用”索引的结构；此处无需，用空即可
        return []
    def PointCompFunc(self):
        return self._pcf


def _pick_level_from_cdf(cdf: list[float]) -> int:
    """cdf[i] 为累计概率，最后一个应为 1；返回第一次 >= u 的索引"""
    import random
    u = random.random()
    for i, v in enumerate(cdf):
        if u <= v:
            return i
    return len(cdf) - 1


class RansacShapeDetector:
    class Options:
        def __init__(self):
            self.m_epsilon: float = 0.01
            self.m_normalThresh: float = 0.95
            self.m_minSupport: int = 100
            self.m_bitmapEpsilon: float = 0.01
            # 仅占位（此简化实现不分 NO_FITTING/LS_FITTING）
            self.m_fitting = "LS_FITTING"
            self.m_probability: float = 0.001
            self.m_allowSimplification: bool = True

    def __init__(self, options: Optional["RansacShapeDetector.Options"] = None):
        self.m_constructors: List[ConePrimitiveShapeConstructor] = []
        self.m_options = options if options is not None else RansacShapeDetector.Options()
        self.m_autoAcceptSize: int = self.m_options.m_minSupport
        # 估计 RANSAC 迭代次数（简化：固定最多迭代）
        self._max_iters: int = 2000
        # === Sampling safety knobs（用于避免均匀网格近似导致的过细退化）===
        self.m_minNodeSize: int = 64       # node 内至少这么多点（32/64 都行，建议先 64）
        self.m_maxSampleLevel: int = 2     # 最深采样层（0=root），先设 2 保守
        self.m_enableUniformFallback: bool = True
        # 仅用于保持接口（不做复杂候选树/八叉树）
        self.m_maxCandTries = 200
        self.m_reqSamples = 3

    def Add(self, constructor: ConePrimitiveShapeConstructor):
        self.m_constructors.append(constructor)
        try:
            self.m_reqSamples = max(self.m_reqSamples, int(constructor.RequiredSamples()))
        except Exception:
            # 兜底：Cone = 3
            self.m_reqSamples = max(self.m_reqSamples, 3)

    def AutoAcceptSize(self, s: int):
        self.m_autoAcceptSize = int(s)

    def AutoAcceptSize_value(self) -> int:
        return self.m_autoAcceptSize

    def GetOptions(self) -> "RansacShapeDetector.Options":
        return self.m_options

    def StatBucket(self, score: float) -> int:
        # size_t( max(0, floor( (log(score)-log(minSupport))/log(1.21) ) + 1 ) )
        ms = float(self.m_options.m_minSupport)
        if score <= 0.0 or ms <= 0.0:
            return 0
        val = (math.log(score) - math.log(ms)) / math.log(1.21)
        return int(max(0.0, math.floor(val) + 1.0))

    def UpdateLevelWeights(
            self,
            factor: float,
            levelScores: List[Tuple[float, int]],
            sampleLevelProbability: List[float],
    ) -> None:
        """
        levelScores[i] = (score_i, count_i)，这里只使用 .first（得分）
        sampleLevelProbability[i] 当前层采样概率
        结果：就地更新 sampleLevelProbability
        """
        L = len(sampleLevelProbability)
        if L == 0:
            return

        # newSampleLevelProbability[i] = levelScores[i].first / sampleLevelProbability[i]（若后者>0）
        newProb = [0.0] * L
        newSumRaw = 0.0
        for i in range(L):
            if sampleLevelProbability[i] > 0.0:
                newProb[i] = float(levelScores[i][0]) / float(sampleLevelProbability[i])
            else:
                newProb[i] = 0.0
            newSumRaw += newProb[i]

        # 平滑：0.9 * new + 0.1 * (newSumRaw / L)
        if L > 0:
            avg = newSumRaw / float(L)
        else:
            avg = 0.0
        newSum = 0.0
        for i in range(L):
            newProb[i] = 0.9 * newProb[i] + 0.1 * avg
            newSum += newProb[i]

        if newSum <= 0.0:
            # 退化：回到均匀分布
            for i in range(L):
                sampleLevelProbability[i] = (1.0 - factor) * sampleLevelProbability[i] + factor * (1.0 / float(L))
            return

        # 融合旧概率并归一化
        for i in range(L):
            blended = (1.0 - factor) * sampleLevelProbability[i] + factor * (newProb[i] / newSum)
            sampleLevelProbability[i] = blended

    # --- 只检一个最佳基元（如果支持数够大则接受） ---
    def Detect(self, pc: PointCloud, begin: int, end: int, shapes_out):
        """
        C++ 风格（对齐）Detect：GenerateCandidates -> 选 best -> 多轮 ImproveBounds -> CC过滤 -> 输出
        先保持：0 或 1 个形状（便于对齐与调试）
        """
        if end <= begin:
            return 0

        indices = list(range(begin, end))
        if len(indices) < self.m_options.m_minSupport:
            return 0

        # 若没有构造器：保持原 cone 兼容
        if not self.m_constructors:
            from cone_extraction.qRANSAC_cone.cone_primitive_shape_constructor import ConePrimitiveShapeConstructor
            self.Add(ConePrimitiveShapeConstructor())

        # reqSamples 必须由 ctor 决定（你已做泛化）
        self.m_reqSamples = int(self.m_constructors[0].RequiredSamples())
        if len(indices) < self.m_reqSamples:
            return 0

        # ====== 1) 构建“全局 octree 适配器” ======
        # 你工程里已有 _SimpleOctreeAdapter；这里按你 GenerateCandidates 的入参一致
        globalOctree = _SimpleOctreeAdapter(
            pc, begin, end,
            max_level_limit=6,
            target_pts_per_cell=1024,   # ✅ 让层数更浅，node 更大，更不退化
        )

        # octrees：C++ 里是若干 subset octree；你当前实现里允许占位
        # 先至少保证 ImproveBounds 可用：传 [globalOctree]
        octrees = [globalOctree]

        # ====== 2) scoreVisitor ======
        scoreVisitor = _ScoreVisitor(self.m_options.m_epsilon, self.m_options.m_normalThresh)

        # ====== 3) sampleLevel 的 CDF（严格对齐的下一步会做“自适应更新”，先给一个可用版本）=====
        # 这里用 globalOctree 的层数（若你的 adapter 没有 Levels()，就先当作 1 层）
        if hasattr(globalOctree, "Levels"):
            L = int(globalOctree.Levels())
        else:
            L = 1

        # 初始化：均匀 CDF
        sampleLevelProbability = [1.0 / L] * L
        sampleLevelProbSum = []
        acc = 0.0
        for p in sampleLevelProbability:
            acc += p
            sampleLevelProbSum.append(acc)

        sampleLevelScores = [(0.0, 0) for _ in range(L)]   # (sumExp, count)
        drawnCandidates = [0]
        bestExpectedValue = [-float("inf")]

        # ====== 4) 外层：不断生成候选池，直到满足“失败概率/候选足够好/尝试足够多” ======
        # C++ 会维护 numInvalid，影响概率更新；你 GenerateCandidates 已带这个参数
        numInvalid = 0

        # 候选池
        candidates = []

        # 控制：每轮生成多少候选（你 GenerateCandidates 内部固定 200 次）
        # 我们做一个“最多生成若干轮”的上限，防止死循环
        # max_rounds = 30
        max_rounds = max(30, int(math.ceil(self._max_iters / 200)))

        for _round in range(max_rounds):
            candidates.clear()

            self.GenerateCandidates(
                globalOctree=globalOctree,
                octrees=octrees,
                pc=pc,
                scoreVisitor=scoreVisitor,
                currentSize=len(indices),
                numInvalid=numInvalid,
                sampleLevelProbSum=sampleLevelProbSum,
                drawnCandidates=drawnCandidates,
                sampleLevelScores=sampleLevelScores,
                bestExpectedValue=bestExpectedValue,
                candidates=candidates
            )

            # ✅ Step: 更新每个 level 的采样概率（对齐 C++ 的策略）
            # 你需要在 Detect 里维护 sampleLevelProbability（非 CDF）：
            # 初始化一次：sampleLevelProbability = [1.0/L]*L
            # sampleLevelProbSum 是 CDF，每轮都重建
            self.UpdateLevelWeights(
                factor=0.05,
                levelScores=sampleLevelScores,
                sampleLevelProbability=sampleLevelProbability,
            )

            # 重建 CDF
            acc = 0.0
            sampleLevelProbSum.clear()
            for p in sampleLevelProbability:
                acc += float(p)
                sampleLevelProbSum.append(acc)
            # 归一化到 1
            if sampleLevelProbSum[-1] > 0:
                s = sampleLevelProbSum[-1]
                for i in range(len(sampleLevelProbSum)):
                    sampleLevelProbSum[i] /= s

            # 清空本轮统计（否则会累计污染）
            for i in range(len(sampleLevelScores)):
                sampleLevelScores[i] = (0.0, 0)

            if not candidates:
                numInvalid += 1
                continue

            # ====== 5) 选 best candidate（C++ 用 ExpectedValue / UpperBound 等综合，这里先用 ExpectedValue）=====
            candidates.sort(key=lambda c: c.ExpectedValue(), reverse=True)
            best = candidates[0]

            # 如果 best 的上界都达不到 minSupport，说明这一轮完全不行
            if best.UpperBound() < self.m_options.m_minSupport:
                numInvalid += 1
                continue

            # ====== 6) 多轮 ImproveBounds（maxSubset 递增，贴近 C++ refine loop）=====
            # 你的 ImproveBounds 支持 maxSubset 参数，我们做 1,2,4,... 递增
            maxSubset = 1
            while True:
                best.ImproveBounds(
                    octrees=octrees,
                    pc=pc,
                    scoreVisitor=scoreVisitor,
                    currentSize=pc.size(),
                    bitmapEpsilon=self.m_options.m_bitmapEpsilon,
                    maxSubset=maxSubset
                )

                # 达到最小支持度才继续 refine
                if best.UpperBound() < self.m_options.m_minSupport:
                    break

                # 若上下界已经收敛（或非常接近），停止 refine
                if abs(best.UpperBound() - best.LowerBound()) <= 1e-6:
                    break

                # maxSubset 递增，直到不再增长
                if maxSubset >= len(octrees):
                    break
                maxSubset = min(len(octrees), maxSubset * 2)

            # refine 后如果仍不足
            if best.UpperBound() < self.m_options.m_minSupport:
                numInvalid += 1
                continue

            # ====== 7) ConnectedComponent 过滤（C++ 核心：用 bitmapEpsilon 过滤碎片/端盖干扰）=====
            # 注意：C++ 会用 cand 的 indices；你的 Candidate.Indices([]) 是占位
            # 这里先走最稳妥方案：让 Candidate 在 ImproveBounds 后能提供“支持点索引”
            # 若你的 Candidate 目前还没存索引，那就需要你在 ImproveBounds 里补齐 cand.m_indices。
            support_idx = best.Indices() if hasattr(best, "Indices") else None
            if not support_idx:
                # 如果 Candidate 没有返回索引，就只能认为暂时无法做 CC 过滤：先当 invalid
                print("[DEBUG] candidate has no indices, skip. EV=", best.ExpectedValue(),
                    "UB=", best.UpperBound(), "LB=", best.LowerBound())
                numInvalid += 1
                continue

            # doFiltering=True 会把 support_idx 原地变成最大连通域点集
            borderRatio = [1.0]
            cc_size = best.Shape().ConnectedComponent(
                pc,
                self.m_options.m_bitmapEpsilon,
                support_idx,
                doFiltering=True,
                borderRatio=borderRatio
            )

            if cc_size < self.m_options.m_minSupport:
                numInvalid += 1
                continue

            # ====== 8) 输出形状 ======
            # shapes_out.append((best.Shape(), cc_size))

            shape = best.Shape()
            # 新增：把支持集索引挂到 shape 上，供外部回扫加速用
            setattr(shape, "_support_idx", list(support_idx))
            shapes_out.append((shape, cc_size))

            return 1

        return 0

    def DrawSamplesUniform(self, globalOctree, numSamples: int, shapeIndex):
        N = globalOctree.size()
        if numSamples <= 0 or N < numSamples:
            return False, [], _SimpleNode(0)

        def _is_free(gidx: int) -> bool:
            if shapeIndex is None or len(shapeIndex) == 0:
                return True
            if gidx < 0 or gidx >= len(shapeIndex):
                return True
            return shapeIndex[gidx] == -1

        for _tries in range(int(self.m_maxCandTries)):
            samples = []
            guard = 0
            while len(samples) < numSamples and guard < 2000:
                g = globalOctree.Dereference(random.randrange(N))
                guard += 1
                if not _is_free(g):
                    continue
                if g in samples:
                    continue
                samples.append(int(g))
            if len(samples) == numSamples:
                return True, samples, _SimpleNode(0)

        return False, [], _SimpleNode(0)

    def DrawSamplesStratified(
        self,
        globalOctree: _SimpleOctreeAdapter,
        numSamples: int,
        sampleLevel: int,
        shapeIndex,
    ) -> tuple[bool, List[int], _SimpleNode]:
        """
        严格对齐 C++ RansacShapeDetector::DrawSamplesStratified：

        first = Dereference(rand % oct.size())
        node = NodeContainingPoint(first, depth, numSamples, &nodeRange)
        i = Dereference(rand % node->Size() + nodeRange.first)
        """
        N = globalOctree.size()
        if numSamples <= 0 or N < numSamples:
            return False, [], _SimpleNode(0)

        def _is_free(gidx: int) -> bool:
            if shapeIndex is None or len(shapeIndex) == 0:
                return True
            if gidx < 0 or gidx >= len(shapeIndex):
                return True
            return shapeIndex[gidx] == -1

        depth = int(sampleLevel)
        # ✅ 防止落到过深层（均匀网格近似会让深层 cell 过小→退化）
        depth = max(0, min(depth, int(self.m_maxSampleLevel), int(globalOctree.Levels()) - 1))

        tries = max(1, int(getattr(self, "m_maxCandTries", 200)))
        for _tries in range(tries):
            samples: List[int] = []

            # 1) pick first free point
            first = 0
            guard = 0
            while True:
                first = globalOctree.Dereference(random.randrange(N))
                if _is_free(first):
                    break
                guard += 1
                if guard > 200:
                    break
            if not _is_free(first):
                continue
            samples.append(int(first))

            # 2) determine node + nodeRange in Dereference space
            nodeRange: List[Tuple[int, int]] = []
            min_size = max(int(numSamples), int(self.m_minNodeSize))
            node = globalOctree.NodeContainingPoint(globalOctree.at(first), depth, min_size, nodeRange)
            if node.Size() < numSamples:
                continue
            start, end = nodeRange[0]
            node_size = end - start
            if node_size < numSamples:
                continue

            # 3) sample remaining points uniformly from this node range
            while len(samples) < numSamples:
                iter_guard = 0
                picked = None
                while iter_guard < 40:
                    k = start + random.randrange(node_size)  # rand % node->Size + nodeRange.first
                    picked = globalOctree.Dereference(k)
                    if _is_free(picked) and (picked not in samples):
                        break
                    iter_guard += 1
                if iter_guard >= 40:
                    break
                samples.append(int(picked))

            if len(samples) == numSamples:
                return True, samples, _SimpleNode(node.Level())

        return False, [], _SimpleNode(max(0, min(depth, globalOctree.Levels() - 1)))

    def GenerateCandidates(self,
                           globalOctree: _SimpleOctreeAdapter,
                           octrees: list,  # 占位，不使用
                           pc,  # PointCloud
                           scoreVisitor,  # _ScoreVisitor
                           currentSize: int,
                           numInvalid: int,
                           sampleLevelProbSum: list[float],  # CDF
                           drawnCandidates: list[int],  # 传入 [0] 可原地累加
                           sampleLevelScores: list[tuple[float, int]],  # [(sumExp, count), ...]
                           bestExpectedValue: list[float],  # 传入 [-inf] 可原地更新
                           candidates: list  # 输出 _Candidate 列表
                           ) -> None:
        """
        Python 版对齐 C++ RansacShapeDetector::GenerateCandidates（简化实现）
        - 200 次循环中，每次按 sampleLevelCDF 选一个层，采样 m_reqSamples 个点，尝试所有 constructor
        - 逐一验证最小一致性（d<epsilon && |n·n_p|>normalThresh）
        - 通过的构造成候选，调用 ImproveBounds 得到 upper/expected 值
        - 统计 sampleLevelScores 与 bestExpectedValue，累加 drawnCandidates
        """
        genCands = 0
        # 复制一份 visitor（C++ 为线程副本；这里同一引用即可）
        scoreVisitorCopy = scoreVisitor

        # 预备：让 sampleLevelScores 可原地写（转成 list[list]）
        sls = [[float(s), int(c)] for (s, c) in sampleLevelScores]

        for _ in range(200):
            # 1) 选层
            level = _pick_level_from_cdf(sampleLevelProbSum)
            # print("[DEBUG] m_maxCandTries =", self.m_maxCandTries)
            # 2) 在该层采样
            ok, samples, node = self.DrawSamplesStratified(
                globalOctree,
                self.m_reqSamples,
                level,
                scoreVisitorCopy.GetShapeIndex(),
            )
            if (not ok) and self.m_enableUniformFallback:
                ok, samples, node = self.DrawSamplesUniform(
                    globalOctree,
                    self.m_reqSamples,
                    scoreVisitorCopy.GetShapeIndex(),
                )
            if not ok:
                continue
            genCands += 1

            # 3) 组样本点/法线（对齐圆柱稳定性：把“最佳法向对”放到前两位）
            c = len(samples)
            if c <= 0:
                continue

            recs = [globalOctree.at(idx) for idx in samples]

            # --- 关键：选择 abs(dot) 最小的法向对（既避免平行也避免反平行） ---
            best_i, best_j = 0, 1
            best_val = abs(float(recs[0].normal.dot(recs[1].normal)))

            for i in range(c):
                ni = recs[i].normal
                for j in range(i + 1, c):
                    v = abs(float(ni.dot(recs[j].normal)))
                    if v < best_val:
                        best_val = v
                        best_i, best_j = i, j

            # 如果所有法向都几乎平行/反平行，圆柱 Init 大概率失败：直接跳过这个候选（更快更稳）
            # 0.95~0.98 都可以，你先用 0.98，避免过度过滤
            if best_val > 0.98:
                continue

            order = [best_i, best_j] + [k for k in range(c) if k not in (best_i, best_j)]
            recs = [recs[k] for k in order]

            samplePoints = [None] * (2 * c)
            for i in range(c):
                samplePoints[i] = recs[i].pos
                samplePoints[i + c] = recs[i].normal

            # 4) 尝试所有构造器
            for ctor in self.m_constructors:
                if ctor.RequiredSamples() > c:
                    continue
                if hasattr(ctor, "Construct_samples"):
                    shape = ctor.Construct_samples(samplePoints)
                else:
                    shape = ctor.Construct(samplePoints)  # 退而求其次，走单参 Construct

                if shape is None:
                    continue

                # 5) 最小一致性验证（仅对采样点）
                compat = scoreVisitorCopy.PointCompFunc()
                verified = True
                for j in range(c):
                    d, ndot = shape.DistanceAndNormalDeviation(samplePoints[j], samplePoints[j + c])
                    if not compat(d, ndot):
                        verified = False
                        break
                if not verified:
                    continue

                # 6) 构造候选并改进上下界
                cand = Candidate(shape, node.Level())
                cand.Indices([])  # C++ 里是 new RefCounted<Vec<size_t>> 并 Release；这里占位即可
                cand.ImproveBounds(octrees or [globalOctree], pc, scoreVisitorCopy,
                                   currentSize=pc.size(), bitmapEpsilon=self.m_options.m_bitmapEpsilon,
                                   maxSubset=1)

                # 7) 统计，过滤不够支持度的
                sls[node.Level()][0] += cand.ExpectedValue()
                sls[node.Level()][1] += 1
                if cand.UpperBound() < self.m_options.m_minSupport:
                    continue

                candidates.append(cand)
                if cand.ExpectedValue() > bestExpectedValue[0]:
                    bestExpectedValue[0] = cand.ExpectedValue()

        drawnCandidates[0] += genCands
        # 写回 sampleLevelScores
        for i in range(len(sampleLevelScores)):
            sampleLevelScores[i] = (float(sls[i][0]), int(sls[i][1]))


def CandidateHeapPred(a: Candidate, b: Candidate) -> bool:
    # C++ 里是 return *a < *b; 这里给个常用排序准则：按期望值降序
    return a.ExpectedValue() > b.ExpectedValue()
