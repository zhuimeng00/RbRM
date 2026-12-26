# score_computer.py
from __future__ import annotations
import math
from typing import Iterable, List, Optional, Sequence, Tuple, Union

# 依赖：你的 Vec3f / Point / PointCloud 定义
from cone_extraction.qRANSAC_cone.basic_py import Vec3f   # 若你的 Vec3f 定义在其它文件，请按实际路径修改
# from cone_extraction.qRANSAC_cone.pointcloud import PointCloud  # 如果有单独文件的话；否则按你的工程结构导入

def weigh(d: float, eps: float) -> float:
    """
    C++: inline float weigh(const float d, const float eps)
         return exp(-d*d / (2.f/9.f * eps*eps));
    说明：高斯权重，sigma = eps / 3
    """
    return math.exp(-(d * d) / ((2.0 / 9.0) * eps * eps))


class LocalScoreComputer:
    """
    C++ 模板类 LocalScoreComputer<BaseT> 的 Python 等价。
    这里只实现静态方法 Score，与 C++ 语义一致：
      - shape 需要提供：DistanceAndNormal(p: Vec3f, n_out: Vec3f) -> float
      - pc      为点云，元素需提供 .pos (Vec3f) 与 .normal (Vec3f)
      - begin/end 指向“索引列表”的迭代范围；在 Python 中支持多种常见传法（见下）
      - score   若传入可变容器（list/dict），会把 (count, weighted_sum) 写回；否则直接 return
    """

    @staticmethod
    def _iter_indices(begin, end, indices: Optional[Sequence[int]]) -> Iterable[int]:
        """
        适配多种调用方式：
          1) indices 是索引列表，begin/end 为整数下标 => indices[begin:end]
          2) indices 为空，begin 是 Iterable[int]，end 忽略   => 直接遍历 begin
          3) indices 为空，begin/end 均为整数，表示区间 [begin, end)（假设点云本身按顺序）
        """
        if indices is not None:
            # 常见用法：indices 是 MiscLib::Vector<size_t> 的 Python 列表，begin/end 是整数
            if isinstance(begin, int) and isinstance(end, int):
                return indices[begin:end]
            # 或者 begin/end 就是 Python 切片（很少见），也尽量兜住
            try:
                b = 0 if begin is None else int(begin)
                e = len(indices) if end is None else int(end)
                return indices[b:e]
            except Exception:
                return list(indices)

        # 无 indices：直接把 begin 当成可迭代的索引列表
        if hasattr(begin, '__iter__') and not isinstance(begin, (int, float)):
            return begin  # e.g. list/tuple/range
        # 退化：把 [begin, end) 当作“按顺序的索引区间”
        if isinstance(begin, int) and isinstance(end, int):
            return range(begin, end)
        # 最后兜底：空
        return []

    @staticmethod
    def Score(shape,
              pc,                      # PointCloud-like: pc[idx].pos, pc[idx].normal
              epsilon: float,
              normalThresh: float,
              begin,
              end,
              score: Optional[Union[List, dict]] = None,
              indices: Optional[Sequence[int]] = None
              ) -> Tuple[int, float]:
        """
        返回 (inlier_count, weighted_sum)；若传入 score（list/dict），也会把结果写进去：
          - list: score[:] = [count, weighted_sum]
          - dict: score['count']=..., score['sum']=...
        """
        cnt = 0
        acc = 0.0

        # 生成要评估的“点索引”序列
        idx_iter = LocalScoreComputer._iter_indices(begin, end, indices)

        n = Vec3f(0, 0, 0)
        for idx in idx_iter:
            p = pc[idx].pos
            # C++: float d = shape.DistanceAndNormal(pc[begin[iter]].pos, &n);
            d = float(shape.DistanceAndNormal(p, n))
            nd = float(n.dot(pc[idx].normal))  # C++: n.dot(pc[...].normal)
            if (d < epsilon) and (abs(nd) > normalThresh):
                cnt += 1
                acc += weigh(d, epsilon)

        # 回写/返回
        if isinstance(score, list):
            score[:] = [cnt, acc]
        elif isinstance(score, dict):
            score['count'] = cnt
            score['sum'] = acc
        return cnt, acc
