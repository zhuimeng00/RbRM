# levmar_func.py
from __future__ import annotations
import numpy as np
from typing import Protocol, runtime_checkable


@runtime_checkable
class LevMarFuncDataset(Protocol):
    """
    对应 C++ 模板 FuncT（用于第一个 LevMar 重载：LevMar(begin,end, func, param) ）。
    需要实现：
      - NumParams: int  参数维度
      - Normalize(param): 就地规约/规范化参数
      - Chi(param, begin, end, d, temp) -> float: 计算 [begin,end) 段的残差 d，并返回 sum(d^2)
      - Derivatives(param, begin, end, d, temp, F0): 计算 F0 (size×NumParams)，行 k 为第 k 个残差对参数的梯度
    """
    NumParams: int

    def Normalize(self, param: np.ndarray) -> None: ...

    def Chi(self, param: np.ndarray, begin: int, end: int,
            d: np.ndarray, temp: np.ndarray) -> float: ...

    def Derivatives(self, param: np.ndarray, begin: int, end: int,
                    d: np.ndarray, temp: np.ndarray, F0: np.ndarray) -> None: ...


@runtime_checkable
class LevMarFuncElement(Protocol):
    """
    对应 C++: struct LevMarFunc { virtual ScalarT operator()(param) const; virtual void operator()(param, gradient) const; }。
    这里用更直白的命名替代双重 operator()：
      - residual(param)  <=> operator()(param)       —— 返回一个标量残差
      - gradient(param)  <=> operator()(param, out) —— 返回一行雅可比（shape=(NumParams,)）
    """

    def residual(self, param: np.ndarray) -> float: ...

    def gradient(self, param: np.ndarray) -> np.ndarray: ...
