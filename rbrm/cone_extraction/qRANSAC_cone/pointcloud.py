# pointcloud.py
from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Optional, Tuple
from scipy.spatial import cKDTree

_EPS = 1e-12


@dataclass
class Point:
    """对应 C++ struct Point：pos 与 normal 均为形状 (3,) 的 float 数组。"""
    pos: np.ndarray  # shape (3,)
    normal: np.ndarray  # shape (3,)

    def __getitem__(self, i: int) -> float:
        return float(self.pos[i])

    def __setitem__(self, i: int, v: float) -> None:
        self.pos[i] = float(v)


class PointCloud:
    """
    Python 版 PointCloud：
    - 内部用两个 (N,3) 数组存点与法向，避免大量 Python 对象带来的性能损耗；
    - 仅在需要“Point 视图”时临时封装（get_point_view）。
    """

    def __init__(self, points: Optional[np.ndarray] = None, normals: Optional[np.ndarray] = None):
        """
        points: (N,3) float 数组
        normals:(N,3) float 数组；如果为 None，则初始化为 0
        """
        if points is None:
            self.pos = np.zeros((0, 3), dtype=np.float32)
            self.normal = np.zeros((0, 3), dtype=np.float32)
        else:
            pts = np.asarray(points, dtype=np.float32)
            assert pts.ndim == 2 and pts.shape[1] == 3
            self.pos = pts
            if normals is None:
                self.normal = np.zeros_like(self.pos)
            else:
                nrm = np.asarray(normals, dtype=np.float32)
                assert nrm.shape == self.pos.shape
                self.normal = nrm

        # 计算初始 bbox
        self._update_bbox()

    # --------- 与 C++ 相近的容器接口 ----------
    def __len__(self) -> int:
        return self.pos.shape[0]

    def size(self) -> int:
        return len(self)

    def at(self, i: int) -> Point:
        return self.get_point_view(i)

    def __getitem__(self, i: int) -> Point:
        return self.get_point_view(i)

    def begin(self) -> int:
        return 0

    def end(self) -> int:
        return len(self)

    def get_point_view(self, i: int) -> Point:
        return Point(self.pos[i], self.normal[i])

    # --------- 与头文件一致/相似的方法 ----------
    def swapPoints(self, i: int, j: int) -> None:
        self.pos[[i, j], :] = self.pos[[j, i], :]
        self.normal[[i, j], :] = self.normal[[j, i], :]

    def reset(self, s: int = 0) -> None:
        """重置为 s 个点（数据清零）。"""
        self.pos = np.zeros((s, 3), dtype=np.float32)
        self.normal = np.zeros((s, 3), dtype=np.float32)
        self._update_bbox()

    def setBBox(self, bbl: np.ndarray, size: float) -> None:
        bbl = np.asarray(bbl, dtype=np.float32).reshape(3)
        self.m_min = bbl.copy()
        self.m_max = self.m_min + np.array([size, size, size], dtype=np.float32)

    def setBBoxMinMax(self, minv: np.ndarray, maxv: np.ndarray) -> None:
        self.m_min = np.asarray(minv, dtype=np.float32).reshape(3).copy()
        self.m_max = np.asarray(maxv, dtype=np.float32).reshape(3).copy()

    # 为了名字兼容，提供与 C++ 头文件相同签名
    def setBBox_(self, minv: np.ndarray, maxv: np.ndarray) -> None:
        self.setBBoxMinMax(minv, maxv)

    def widenBBox(self, delta: float) -> None:
        d = np.array([delta, delta, delta], dtype=np.float32)
        self.m_min -= d
        self.m_max += d

    def getScale(self) -> float:
        diff = self.m_max - self.m_min
        return float(max(diff[0], diff[1], diff[2]))

    def getOffset(self) -> np.ndarray:
        return self.m_min

    def getBbox(self) -> np.ndarray:
        """返回 [minx,miny,minz,maxx,maxy,maxz]（与头文件接口语义匹配）。"""
        return np.hstack([self.m_min, self.m_max]).astype(np.float32)

    def GetCurrentBBox(self) -> Tuple[np.ndarray, np.ndarray]:
        """Python 版不区分“transformed”，直接返回当前 bbox。"""
        return self.m_min.copy(), self.m_max.copy()

    def GetBBoxMin(self) -> np.ndarray:
        return self.m_min

    def GetBBoxMax(self) -> np.ndarray:
        return self.m_max

    def Translate(self, trans: np.ndarray) -> None:
        t = np.asarray(trans, dtype=np.float32).reshape(3)
        self.pos += t[None, :]
        self.m_min += t
        self.m_max += t

    # --------- 法线估计（kNN + PCA） ----------
    def calcNormals(self, radius: float, kNN: int = 20, maxTries: int = 100) -> None:
        """
        简洁可用的替代实现：
          1) 构建 KDTree
          2) 对每个点取 kNN（或在找不到足够邻居时扩大 k，最多 maxTries 次）
          3) 用 PCA（协方差最小特征向量）做法线
        """
        N = len(self)
        if N == 0:
            return
        tree = cKDTree(self.pos)
        normals = np.zeros_like(self.pos)
        target_k = kNN

        for i in range(N):
            ok = False
            tries = 0
            k = target_k
            while tries < maxTries and not ok:
                tries += 1
                k = min(k, N)
                dists, idx = tree.query(self.pos[i], k=k)
                if isinstance(idx, (int, np.integer)):
                    idx = np.array([idx])
                if idx.size < 3:
                    k = min(2 * k, N)
                    continue
                pts = self.pos[idx]
                # 去均值
                mu = pts.mean(axis=0)
                X = pts - mu
                C = (X.T @ X) / max(len(idx), 1)
                # 最小特征值对应的特征向量为法线
                evals, evecs = np.linalg.eigh(C)
                n = evecs[:, 0]
                n_norm = np.linalg.norm(n)
                if n_norm > _EPS:
                    normals[i] = n / n_norm
                    ok = True
                else:
                    k = min(2 * k, N)

        self.normal = normals.astype(np.float32)
        self._update_bbox()

    # --------- 内部辅助 ----------
    def _update_bbox(self) -> None:
        if len(self) == 0:
            self.m_min = np.zeros(3, dtype=np.float32)
            self.m_max = np.zeros(3, dtype=np.float32)
        else:
            self.m_min = self.pos.min(axis=0).astype(np.float32)
            self.m_max = self.pos.max(axis=0).astype(np.float32)
