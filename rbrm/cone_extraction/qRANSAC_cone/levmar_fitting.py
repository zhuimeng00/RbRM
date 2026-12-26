# levmar_fitting.py
from __future__ import annotations
import math
import numpy as np
from typing import List, Sequence, Tuple, Union
from cone_extraction.qRANSAC_cone.levmar_func import LevMarFuncDataset, LevMarFuncElement


# ------------------------------------------------------------
# Cholesky 分解与求解（复刻 C++ 语义）
# ------------------------------------------------------------
def Cholesky(a: np.ndarray) -> Tuple[bool, np.ndarray, np.ndarray]:
    """
    等价于 C++: bool Cholesky(ScalarT* a, size_t n, ScalarT p[])
    输入: a (n×n)，只用上三角，返回:
      ok: 是否成功（正定）
      L:  下三角矩阵（等价于把 C++ 的 L 写回到 a 的下三角）
      p:  对角（L 的对角）
    注：Python 不原地改 a，返回 L、p 更安全。
    """
    a = np.asarray(a, dtype=float)
    n = a.shape[0]
    # 仅使用上三角，保持与 C++ 假设一致
    A = np.triu(a).copy()
    L = np.zeros_like(A)
    p = np.zeros(n, dtype=float)

    for i in range(n):
        for j in range(i, n):
            # sum = a[i,j] - sum_{k=0..i-1} L[i,k]*L[j,k]
            s = A[i, j]
            if i > 0:
                s -= np.dot(L[i, :i], L[j, :i])
            if i == j:
                if s <= 0.0:
                    return False, L, p
                p[i] = math.sqrt(s)
                L[i, i] = p[i]
            else:
                L[j, i] = s / p[i]
    return True, L, p


def CholeskySolve(L: np.ndarray, p: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    等价于 C++: void CholeskySolve(ScalarT* a, size_t n, ScalarT p[], ScalarT b[], ScalarT x[])
    其中 a 的下三角是 L，p 是对角（=diag(L)）。
    解 (L L^T) x = b
    """
    L = np.asarray(L, dtype=float)
    p = np.asarray(p, dtype=float)
    b = np.asarray(b, dtype=float)
    n = L.shape[0]
    # 前代解 Ly = b （注意 L 的对角是 p）
    x = np.zeros(n, dtype=float)
    for i in range(n):
        s = b[i]
        if i > 0:
            s -= np.dot(L[i, :i], x[:i])
        x[i] = s / p[i]
    # 回代解 L^T x = y
    for i in range(n - 1, -1, -1):
        s = x[i]
        if i + 1 < n:
            s -= np.dot(L[i + 1:n, i], x[i + 1:n])
        x[i] = s / p[i]
    return x


# ------------------------------------------------------------
# LevMar 第一个重载：数据批量（对应模板 FuncT）
# ------------------------------------------------------------
def _subset_sizes(total_size: int, precision: bool) -> List[int]:
    subsets = max(int(math.floor(math.log(max(total_size, 1)) / math.log(2.0))) - 8, 1)
    if precision:
        subsets = 1
    sizes: List[int] = [0] * subsets
    remaining = total_size
    # 与 C++ 完全一致的构造方式
    for idx in range(subsets - 1, -1, -1):
        sizes[idx] = int(remaining)
        if idx > 0:
            sizes[idx] >>= 1
        remaining -= sizes[idx]
    return sizes


def _levmar_dataset_impl(func: LevMarFuncDataset, param: np.ndarray,
                         total_size: int, precision: bool) -> bool:
    ScalarType = float
    paramDim = int(func.NumParams)
    if total_size <= 0:
        return False

    # 分批大小
    subset_sizes = _subset_sizes(total_size, precision)
    cur_subset = 0
    size = 0

    # 预分配缓冲
    # 最大 size 就是 sum(subset_sizes) 的累加过程里最高值 = 原 total_size
    d = np.zeros(total_size, dtype=ScalarType)
    temp = np.zeros(total_size, dtype=ScalarType)

    # LM 变量
    lambda_ = ScalarType(0.0001)
    nu = 2
    func.Normalize(param)
    usefulIter = 0

    # 终止阈值
    if not precision:
        maxOuterIter = 200 // len(subset_sizes)
        vmag_eps = 1.0e-6
        xnorm_eps = 1.0e-6
        chi_small_eps = 1.0e-5
        chi_diff_rel = 1.0e-4
    else:
        maxOuterIter = 500
        vmag_eps = 1.0e-8
        xnorm_eps = 1.0e-8
        chi_small_eps = None  # 精度模式不使用 sqrt(chi/size) 早停
        chi_diff_rel = None  # 精度模式不使用该早停

    totalIter = 0
    rho = 1.0
    # 主循环：逐步扩大子集
    while cur_subset < len(subset_sizes):
        size += subset_sizes[cur_subset]

        # 当前误差
        newChi = func.Chi(param, 0, size, d, temp)
        paramNew = param.copy()
        outerIter = 0
        if rho < 0:
            rho = 1.0

        while outerIter < maxOuterIter:
            outerIter += 1
            totalIter += 1
            if rho > 0:
                nu = 2
                chi = newChi
                param[:] = paramNew  # 接受上一次
                # sqrt(chi/size) 太小，提前停止（非 precision 模式）
                if (chi_small_eps is not None) and (math.sqrt(chi / max(size, 1)) < chi_small_eps):
                    break

                # 参数范数
                paramNorm = math.sqrt(float(np.dot(param, param)))

                # F0：size×paramDim；U=F0^T F0；v=-F0^T d
                F0 = np.empty((size, paramDim), dtype=ScalarType)
                func.Derivatives(param, 0, size, d, temp, F0)

                # U
                U = F0.T @ F0  # (paramDim×paramDim)
                # v
                v = -(F0.T @ d[:size])  # (paramDim,)

                # v 的最大绝对值
                vmag = float(np.max(np.abs(v)))

                # 收敛：小梯度
                if vmag < vmag_eps:
                    break

                # 初始化/更新 lambda
                if outerIter == 1:
                    fmag = float(np.max(np.abs(F0)))
                    lambda_ = 1e-3 * fmag
                else:
                    lambda_ *= max(0.3, 1.0 - float((2 * rho - 1) ** 3))

            # H = U + lambda * I
            H = U.copy()
            H[np.diag_indices(paramDim)] += lambda_

            # Cholesky & 求解
            ok, L, p = Cholesky(H)
            if not ok:
                # increment 分支
                rho = -1.0
                lambda_ *= nu
                nu2 = nu << 1
                if nu2 < nu:  # 溢出保护（对 Python 无意义，保持一致）
                    nu2 = 2
                nu = nu2
                continue

            x = CholeskySolve(L, p, v)

            # 步长范数
            xNorm = math.sqrt(float(np.dot(x, x)))
            if xNorm <= xnorm_eps * (paramNorm + xnorm_eps):
                break

            # 试探新参数
            paramNew = param + x
            func.Normalize(paramNew)

            # 新误差
            newChi = func.Chi(paramNew, 0, size, d, temp)

            # 计算 rho
            Lval = 0.0
            # L = 0.5 * sum_i x_i * (lambda * x_i + v_i)
            Lval = 0.5 * float(np.dot(x, lambda_ * x + v))
            rho = (chi - newChi) / max(Lval, 1e-30)

            if rho > 0:
                usefulIter += 1
                # 小相对改善（非 precision 模式）则直接接受并结束该子集
                if (chi_diff_rel is not None) and ((chi - newChi) < chi_diff_rel * chi):
                    chi = newChi
                    param[:] = paramNew
                    break
                # 否则继续外层
                continue

            # increment 分支
            rho = -1.0
            lambda_ *= nu
            nu2 = nu << 1
            if nu2 < nu:
                nu2 = 2
            nu = nu2

        cur_subset += 1

    return usefulIter > 0


# ------------------------------------------------------------
# LevMar 第二个重载：函数数组（对应 C++: LevMar(paramDim, imgDim, funcs, param)）
# ------------------------------------------------------------
def _levmar_funcs_impl(paramDim: int, imgDim: int,
                       funcs: Sequence[LevMarFuncElement],
                       param: np.ndarray) -> float:
    ScalarT = float
    size = imgDim
    if size <= 0:
        return -1.0

    lambda_ = ScalarT(0.0001)
    maxOuterIter = 10
    maxIter = 10

    # 初始残差与 chi
    d = np.array([funcs[i].residual(param) for i in range(size)], dtype=ScalarT)
    chi = float(d @ d)

    # 预分配
    dNew = np.empty_like(d)

    for _ in range(maxOuterIter):
        lambda_ *= 0.04

        # F0: size×paramDim
        F0 = np.empty((size, paramDim), dtype=ScalarT)
        for i in range(size):
            F0[i, :] = funcs[i].gradient(param)

        # U = F0^T F0, v = -F0^T d
        U = F0.T @ F0
        v = -(F0.T @ d)

        iter_ = 0
        newChi = chi
        while iter_ < maxIter:
            iter_ += 1
            lambda_ = 10 * lambda_

            H = U.copy()
            # 注意：该重载在 C++ 里是  lambda * (1 + H_ii)
            diag = np.diag_indices(paramDim)
            H[diag] += lambda_ * (1.0 + H[diag])

            ok, L, p = Cholesky(H)
            if not ok:
                return -1.0

            x = CholeskySolve(L, p, v)

            paramNew = param + x

            # 新误差
            for i in range(size):
                dNew[i] = funcs[i].residual(paramNew)
            newChi = float(dNew @ dNew)

            # 相对改善小于 1e-4：接受并返回
            if abs(chi - newChi) / max(chi, 1e-30) < 1e-4:
                param[:] = paramNew
                return newChi

            # 若没改善，继续加大 lambda
            if newChi > chi and iter_ < maxIter:
                continue
            break

        if newChi < chi:
            chi = newChi
            param[:] = paramNew
            d, dNew = dNew, d

    return -1.0


# ------------------------------------------------------------
# 对外统一入口：保持名称 LevMar（根据参数自动分派）
# ------------------------------------------------------------
def LevMar(*args) -> Union[bool, float]:
    """
    两种用法（自动分派）：
    1) 数据批量（对应 C++ 模板版本）
       LevMar(begin, end, func, param)  ——> Python 版收敛标志 (bool)
       在 Python 里我们不需要 begin/end 指针，直接根据 func 使用的总 size：
       用法：LevMar(0, N, func, param, precision=False)
       可选关键字：precision=True/False

    2) 函数数组（对应 C++: ScalarT LevMar(paramDim, imgDim, funcs, param)）
       LevMar(paramDim, imgDim, funcs, param) ——> 返回 newChi 或 -1
    """
    if len(args) < 4:
        raise TypeError("LevMar: 参数不足。")

    a0, a1, a2, a3 = args[:4]

    # —— 重载 2：函数数组版本（C++: LevMar(paramDim, imgDim, funcs, param)）
    # 只有当前两个是 int 且第三个是 Sequence 时才进入这个分支
    if isinstance(a0, int) and isinstance(a1, int) and isinstance(a2, Sequence):
        return _levmar_funcs_impl(a0, a1, a2, a3)

    # —— 重载 1：数据批量版本（C++ 模板：LevMar(begin, end, func, param)）
    begin, end, func, param = a0, a1, a2, a3
    precision = bool(args[4]) if len(args) >= 5 else False
    total_size = int(end - begin)
    return _levmar_dataset_impl(func, param, total_size, precision)
