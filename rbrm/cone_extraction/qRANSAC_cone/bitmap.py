# bitmap.py
from __future__ import annotations
from typing import List, Tuple, Optional, Iterable, Deque
from collections import deque
import math

# ---------------------------------------
# 工具：一维索引 <-> (u,v) 坐标
# ---------------------------------------
def _idx(u: int, v: int, uextent: int) -> int:
    return v * uextent + u

def _uv(i: int, uextent: int) -> Tuple[int, int]:
    v, u = divmod(i, uextent)
    return u, v

def _get(bitmap: List[int], u: int, v: int, uextent: int, vextent: int,
         uwrap: bool, vwrap: bool, pad_zero: bool = True) -> int:
    """读取像素（0/1）。越界时：若 wrap 开，则取模；否则返回 0（或当 pad_zero=False 时视为 1 用于腐蚀）"""
    if uwrap:
        u = (u + uextent) % uextent
    if vwrap:
        v = (v + vextent) % vextent
    if 0 <= u < uextent and 0 <= v < vextent:
        return 1 if bitmap[_idx(u, v, uextent)] else 0
    return 0 if pad_zero else 1

# 8 邻域（square）/ 4 邻域（cross）
_SQUARE_OFFS = [(-1,-1),(0,-1),(1,-1),(-1,0),(0,0),(1,0),(-1,1),(0,1),(1,1)]
_CROSS_OFFS  = [(0,0),(-1,0),(1,0),(0,-1),(0,1)]

# ---------------------------------------
# 形态学操作：膨胀/腐蚀（方形/十字）
# ---------------------------------------
def DilateSquare(bitmap: list, uextent: int, vextent: int,
                 uwrap: bool, vwrap: bool, dilated: list) -> None:
    """逐行移植自 C++ Bitmap.c::DilateSquare。bitmap/dilated 是 0/1 列表。"""
    total = uextent * vextent
    if len(dilated) != total:
        dilated[:] = [0] * total
    # ---------------- first pixel (0,0) ----------------
    dilated[0] = (bitmap[0] or bitmap[1] or bitmap[uextent] or bitmap[uextent + 1])
    if vwrap:
        dilated[0] = dilated[0] or bitmap[(vextent - 1) * uextent] or bitmap[(vextent - 1) * uextent + 1]
    if uwrap:
        dilated[0] = dilated[0] or bitmap[uextent - 1] or bitmap[2 * uextent - 1]
    if vwrap and uwrap:
        dilated[0] = dilated[0] or bitmap[(vextent - 1) * uextent + (uextent - 1)]
    # ---------------- first row (v=0, 1..uextent-2) ----------------
    if not vwrap:
        for i in range(1, uextent - 1):
            dilated[i] = (bitmap[i - 1] or bitmap[i] or bitmap[i + 1] or
                          bitmap[uextent + i - 1] or bitmap[uextent + i] or bitmap[uextent + i + 1])
    else:
        for i in range(1, uextent - 1):
            dilated[i] = (bitmap[i - 1] or bitmap[i] or bitmap[i + 1] or
                          bitmap[uextent + i - 1] or bitmap[uextent + i] or bitmap[uextent + i + 1] or
                          bitmap[(vextent - 1) * uextent + i - 1] or
                          bitmap[(vextent - 1) * uextent + i] or
                          bitmap[(vextent - 1) * uextent + i + 1])
    # ---------------- last pixel of first row (u=uextent-1, v=0) ----------------
    last_first_row = uextent - 1
    dilated[last_first_row] = (bitmap[last_first_row] or bitmap[last_first_row - 1] or
                               bitmap[2 * uextent - 1] or bitmap[2 * uextent - 2])
    if vwrap:
        dilated[last_first_row] = (dilated[last_first_row] or
                                   bitmap[vextent * uextent - 1] or bitmap[vextent * uextent - 2])
    if uwrap:
        dilated[last_first_row] = (dilated[last_first_row] or bitmap[uextent] or bitmap[0])
    if uwrap and vwrap:
        dilated[last_first_row] = (dilated[last_first_row] or bitmap[(vextent - 1) * uextent])
    # ---------------- middle rows ----------------
    row = 0
    nextRow = uextent
    for j in range(1, vextent - 1):
        prevRow = row
        row = nextRow
        nextRow = row + uextent
        # first pixel in row (u=0)
        dilated[row] = (bitmap[prevRow] or bitmap[prevRow + 1] or
                        bitmap[row] or bitmap[row + 1] or
                        bitmap[nextRow] or bitmap[nextRow + 1])
        if uwrap:
            dilated[row] = (dilated[row] or bitmap[row - 1] or bitmap[nextRow - 1] or bitmap[nextRow + uextent - 1])
        # interior pixels
        for i in range(1, uextent - 1):
            dilated[row + i] = (bitmap[prevRow + i - 1] or bitmap[prevRow + i] or bitmap[prevRow + i + 1] or
                                bitmap[row + i - 1] or bitmap[row + i] or bitmap[row + i + 1] or
                                bitmap[nextRow + i - 1] or bitmap[nextRow + i] or bitmap[nextRow + i + 1])
        # last pixel in row (u=uextent-1)
        dilated[row + uextent - 1] = (bitmap[prevRow + uextent - 2] or bitmap[prevRow + uextent - 1] or
                                      bitmap[row + uextent - 2] or bitmap[row + uextent - 1] or
                                      bitmap[nextRow + uextent - 2] or bitmap[nextRow + uextent - 1])
        if uwrap:
            dilated[row + uextent - 1] = (dilated[row + uextent - 1] or
                                          bitmap[prevRow] or bitmap[row] or bitmap[nextRow])
    # ---------------- first pixel of last row (u=0, v=vextent-1) ----------------
    first_last_row = (vextent - 1) * uextent
    dilated[first_last_row] = (bitmap[first_last_row] or bitmap[first_last_row + 1] or
                               bitmap[(vextent - 2) * uextent] or bitmap[(vextent - 2) * uextent + 1])
    if vwrap:
        dilated[first_last_row] = (dilated[first_last_row] or bitmap[0] or bitmap[1])
    if uwrap:
        dilated[first_last_row] = (dilated[first_last_row] or
                                   bitmap[vextent * uextent - 1] or bitmap[(vextent - 1) * uextent - 1])
    if vwrap and uwrap:
        dilated[first_last_row] = (dilated[first_last_row] or bitmap[uextent - 1])
    # ---------------- last row (v=vextent-1, 1..uextent-2) ----------------
    if not vwrap:
        for i in range(1, uextent - 1):
            base = (vextent - 1) * uextent
            dilated[base + i] = (bitmap[base + i] or bitmap[base + i - 1] or bitmap[base + i + 1] or
                                 bitmap[(vextent - 2) * uextent + i] or
                                 bitmap[(vextent - 2) * uextent + i - 1] or
                                 bitmap[(vextent - 2) * uextent + i + 1])
    else:
        for i in range(1, uextent - 1):
            base = (vextent - 1) * uextent
            dilated[base + i] = (bitmap[base + i] or bitmap[base + i - 1] or bitmap[base + i + 1] or
                                 bitmap[(vextent - 2) * uextent + i] or
                                 bitmap[(vextent - 2) * uextent + i - 1] or
                                 bitmap[(vextent - 2) * uextent + i + 1] or
                                 bitmap[i - 1] or bitmap[i] or bitmap[i + 1])
    # ---------------- last pixel (u=uextent-1, v=vextent-1) ----------------
    last_idx = total - 1
    dilated[last_idx] = (bitmap[last_idx] or bitmap[last_idx - 1] or
                         bitmap[last_idx - uextent] or bitmap[last_idx - uextent - 1])
    if vwrap:
        dilated[last_idx] = (dilated[last_idx] or bitmap[uextent - 1] or bitmap[uextent - 2])
    if uwrap:
        # ✅ 修复处：C++ 是 bitmap.size() - uextent 与 bitmap.size() - 2*uextent，
        # 不能写成 last_idx - uextent / last_idx - 2*uextent（会少 1）
        dilated[last_idx] = (dilated[last_idx] or
                             bitmap[total - uextent] or  # 同行 wrap 到首列
                             bitmap[total - 2 * uextent])  # 上一行 wrap 到首列
    if uwrap and vwrap:
        dilated[last_idx] = (dilated[last_idx] or bitmap[0])


def DilateCross(bitmap: list, uextent: int, vextent: int,
                uwrap: bool, vwrap: bool, dilated: list) -> None:
    """逐行移植自 C++ Bitmap.c::DilateCross。bitmap/dilated 是 0/1 列表。"""
    total = uextent * vextent
    if len(dilated) != total:
        dilated[:] = [0] * total

    # ---------------- first pixel (0,0) ----------------
    dilated[0] = (bitmap[0] or bitmap[1] or bitmap[uextent])
    if vwrap:
        dilated[0] = (dilated[0] or bitmap[(vextent - 1) * uextent])
    if uwrap:
        dilated[0] = (dilated[0] or bitmap[uextent - 1])

    # ---------------- first row (v=0, 1..uextent-2) ----------------
    if not vwrap:
        for i in range(1, uextent - 1):
            dilated[i] = (bitmap[i - 1] or bitmap[i] or bitmap[i + 1] or
                          bitmap[uextent + i])
    else:
        for i in range(1, uextent - 1):
            dilated[i] = (bitmap[i - 1] or bitmap[i] or bitmap[i + 1] or
                          bitmap[uextent + i] or
                          bitmap[(vextent - 1) * uextent + i])

    # ---------------- last pixel of first row (u=uextent-1, v=0) ----------------
    last_first_row = uextent - 1
    dilated[last_first_row] = (bitmap[last_first_row] or bitmap[last_first_row - 1] or
                               bitmap[2 * uextent - 1])
    if vwrap:
        dilated[last_first_row] = (dilated[last_first_row] or
                                   bitmap[vextent * uextent - 1])
    if uwrap:
        dilated[last_first_row] = (dilated[last_first_row] or bitmap[0])

    # ---------------- middle rows ----------------
    row = 0
    nextRow = uextent
    for _j in range(1, vextent - 1):
        prevRow = row
        row = nextRow
        nextRow = row + uextent
        # first pixel in row (u=0)
        dilated[row] = (bitmap[prevRow] or
                        bitmap[row] or bitmap[row + 1] or bitmap[nextRow])
        if uwrap:
            dilated[row] = (dilated[row] or bitmap[nextRow - 1])  # 同行左邻 wrap

        # interior pixels
        for i in range(1, uextent - 1):
            dilated[row + i] = (bitmap[prevRow + i] or
                                bitmap[row + i - 1] or bitmap[row + i] or bitmap[row + i + 1] or
                                bitmap[nextRow + i])

        # last pixel in row (u=uextent-1)
        dilated[row + uextent - 1] = (bitmap[prevRow + uextent - 1] or
                                      bitmap[row + uextent - 2] or bitmap[row + uextent - 1] or
                                      bitmap[nextRow + uextent - 1])
        if uwrap:
            dilated[row + uextent - 1] = (dilated[row + uextent - 1] or bitmap[row])  # 同行右邻 wrap

    # ---------------- first pixel of last row (u=0, v=vextent-1) ----------------
    first_last_row = (vextent - 1) * uextent
    dilated[first_last_row] = (bitmap[first_last_row] or
                               bitmap[first_last_row + 1] or
                               bitmap[(vextent - 2) * uextent])
    if vwrap:
        dilated[first_last_row] = (dilated[first_last_row] or bitmap[0])
    if uwrap:
        dilated[first_last_row] = (dilated[first_last_row] or
                                   bitmap[vextent * uextent - 1])

    # ---------------- last row (v=vextent-1, 1..uextent-2) ----------------
    if not vwrap:
        for i in range(1, uextent - 1):
            base = (vextent - 1) * uextent
            dilated[base + i] = (bitmap[base + i] or
                                 bitmap[base + i - 1] or bitmap[base + i + 1] or
                                 bitmap[(vextent - 2) * uextent + i])
    else:
        for i in range(1, uextent - 1):
            base = (vextent - 1) * uextent
            dilated[base + i] = (bitmap[base + i] or
                                 bitmap[base + i - 1] or bitmap[base + i + 1] or
                                 bitmap[(vextent - 2) * uextent + i] or
                                 bitmap[i])

    # ---------------- last pixel (u=uextent-1, v=vextent-1) ----------------
    last_idx = total - 1
    dilated[last_idx] = (bitmap[last_idx] or bitmap[last_idx - 1] or
                         bitmap[last_idx - uextent])
    if vwrap:
        dilated[last_idx] = (dilated[last_idx] or bitmap[uextent - 1])
    if uwrap:
        dilated[last_idx] = (dilated[last_idx] or bitmap[total - uextent])  # 同行右邻 wrap


def ErodeSquare(bitmap: list, uextent: int, vextent: int,
                uwrap: bool, vwrap: bool, eroded: list) -> None:
    """逐行移植自 C++ Bitmap.c::ErodeSquare。bitmap/eroded 是 0/1 列表。"""
    total = uextent * vextent
    if len(eroded) != total:
        eroded[:] = [0] * total

    # ---------------- first pixel (0,0) ----------------
    eroded[0] = 0  # 默认 false
    if vwrap and uwrap:
        eroded[0] = (bitmap[0] and bitmap[1] and
                     bitmap[uextent] and bitmap[uextent + 1] and
                     bitmap[(vextent - 1) * uextent] and
                     bitmap[(vextent - 1) * uextent + 1] and
                     bitmap[uextent - 1] and
                     bitmap[2 * uextent - 1] and
                     bitmap[(vextent - 1) * uextent + uextent - 1])

    # ---------------- first row (v=0, 1..uextent-2) ----------------
    if not vwrap:
        for i in range(1, uextent - 1):
            eroded[i] = 0
    else:
        for i in range(1, uextent - 1):
            eroded[i] = (bitmap[i - 1] and bitmap[i] and bitmap[i + 1] and
                         bitmap[uextent + i - 1] and bitmap[uextent + i] and bitmap[uextent + i + 1] and
                         bitmap[(vextent - 1) * uextent + i - 1] and bitmap[(vextent - 1) * uextent + i] and
                         bitmap[(vextent - 1) * uextent + i + 1])

    # ---------------- last pixel of first row (u=uextent-1, v=0) ----------------
    last_first_row = uextent - 1
    eroded[last_first_row] = 0
    if uwrap and vwrap:
        eroded[last_first_row] = (bitmap[uextent - 1] and bitmap[uextent - 2] and
                                  bitmap[2 * uextent - 1] and bitmap[2 * uextent - 2] and
                                  bitmap[vextent * uextent - 1] and bitmap[vextent * uextent - 2] and
                                  bitmap[uextent] and bitmap[0] and
                                  bitmap[(vextent - 1) * uextent])

    # ---------------- middle rows ----------------
    row = 0
    nextRow = uextent
    for _j in range(1, vextent - 1):
        prevRow = row
        row = nextRow
        nextRow = row + uextent

        # first pixel in row (u=0)
        eroded[row] = 0
        if uwrap:
            eroded[row] = (bitmap[prevRow] and bitmap[prevRow + 1] and
                           bitmap[row] and bitmap[row + 1] and
                           bitmap[nextRow] and bitmap[nextRow + 1] and
                           bitmap[row - 1] and
                           bitmap[nextRow - 1] and
                           bitmap[nextRow + uextent - 1])

        # interior pixels
        for i in range(1, uextent - 1):
            eroded[row + i] = (bitmap[prevRow + i - 1] and
                               bitmap[prevRow + i] and bitmap[prevRow + i + 1] and
                               bitmap[row + i - 1] and bitmap[row + i] and bitmap[row + i + 1] and
                               bitmap[nextRow + i - 1] and bitmap[nextRow + i] and bitmap[nextRow + i + 1])

        # last pixel in row (u=uextent-1)
        eroded[row + uextent - 1] = 0
        if uwrap:
            eroded[row + uextent - 1] = (bitmap[prevRow + uextent - 2] and
                                         bitmap[prevRow + uextent - 1] and
                                         bitmap[row + uextent - 2] and bitmap[row + uextent - 1] and
                                         bitmap[nextRow + uextent - 2] and bitmap[nextRow + uextent - 1] and
                                         bitmap[prevRow] and bitmap[row] and bitmap[nextRow])

    # ---------------- first pixel of last row (u=0, v=vextent-1) ----------------
    first_last_row = (vextent - 1) * uextent
    eroded[first_last_row] = 0
    if vwrap and uwrap:
        eroded[first_last_row] = (bitmap[first_last_row] and
                                  bitmap[first_last_row + 1] and
                                  bitmap[(vextent - 2) * uextent] and bitmap[(vextent - 2) * uextent + 1] and
                                  bitmap[0] and bitmap[1] and
                                  bitmap[vextent * uextent - 1] and
                                  bitmap[(vextent - 1) * uextent - 1] and
                                  bitmap[uextent - 1])

    # ---------------- last row (v=vextent-1, 1..uextent-2) ----------------
    if not vwrap:
        for i in range(1, uextent - 1):
            eroded[(vextent - 1) * uextent + i] = 0
    else:
        for i in range(1, uextent - 1):
            base = (vextent - 1) * uextent
            eroded[base + i] = (bitmap[base + i] and
                                bitmap[base + i - 1] and bitmap[base + i + 1] and
                                bitmap[(vextent - 2) * uextent + i] and
                                bitmap[(vextent - 2) * uextent + i - 1] and
                                bitmap[(vextent - 2) * uextent + i + 1] and
                                bitmap[i - 1] and bitmap[i] and bitmap[i + 1])

    # ---------------- last pixel (u=uextent-1, v=vextent-1) ----------------
    last_idx = total - 1
    eroded[last_idx] = 0
    if uwrap and vwrap:
        eroded[last_idx] = (bitmap[last_idx] and
                            bitmap[last_idx - 1] and
                            bitmap[last_idx - uextent - 1] and
                            bitmap[last_idx - uextent - 2] and
                            bitmap[uextent - 1] and
                            bitmap[uextent - 2] and
                            bitmap[last_idx - uextent] and
                            bitmap[last_idx - 2 * uextent] and
                            bitmap[0])


def ErodeCross(bitmap: list, uextent: int, vextent: int,
               uwrap: bool, vwrap: bool, eroded: list) -> None:
    """
    逐行复刻 C++ Bitmap.c::ErodeCross。
    bitmap / eroded 为 0/1 列表（也可用 bool）。
    """
    total = uextent * vextent
    if len(eroded) != total:
        eroded[:] = [0] * total

    # -------- first pixel (0,0) --------
    eroded[0] = (bitmap[0] and bitmap[1] and bitmap[uextent])
    if vwrap:
        eroded[0] = eroded[0] and bitmap[(vextent - 1) * uextent]
    if uwrap:
        eroded[0] = eroded[0] and bitmap[uextent - 1]

    # -------- first row (v=0, 1..uextent-2) --------
    if not vwrap:
        for i in range(1, uextent - 1):
            eroded[i] = (bitmap[i - 1] and bitmap[i] and bitmap[i + 1] and
                         bitmap[uextent + i])
    else:
        for i in range(1, uextent - 1):
            eroded[i] = (bitmap[i - 1] and bitmap[i] and bitmap[i + 1] and
                         bitmap[uextent + i] and
                         bitmap[(vextent - 1) * uextent + i])

    # -------- last pixel of first row (u=uextent-1, v=0) --------
    last_first_row = uextent - 1
    eroded[last_first_row] = (bitmap[uextent - 1] and bitmap[uextent - 2] and
                              bitmap[2 * uextent - 1])
    if vwrap:
        eroded[last_first_row] = eroded[last_first_row] and bitmap[vextent * uextent - 1]
    if uwrap:
        eroded[last_first_row] = eroded[last_first_row] and bitmap[0]

    # -------- middle rows --------
    row = 0
    nextRow = uextent
    for _j in range(1, vextent - 1):
        prevRow = row
        row = nextRow
        nextRow = row + uextent

        # first pixel in row (u=0)
        eroded[row] = (bitmap[prevRow] and bitmap[row] and
                       bitmap[row + 1] and bitmap[nextRow])
        if uwrap:
            eroded[row] = eroded[row] and bitmap[nextRow - 1]

        # interior pixels
        for i in range(1, uextent - 1):
            eroded[row + i] = (bitmap[prevRow + i] and
                               bitmap[row + i - 1] and bitmap[row + i] and bitmap[row + i + 1] and
                               bitmap[nextRow + i])

        # last pixel in row (u=uextent-1)
        eroded[row + uextent - 1] = (bitmap[prevRow + uextent - 1] and
                                     bitmap[row + uextent - 2] and
                                     bitmap[row + uextent - 1] and
                                     bitmap[nextRow + uextent - 1])
        if uwrap:
            eroded[row + uextent - 1] = eroded[row + uextent - 1] and bitmap[row]

    # -------- first pixel of last row (u=0, v=vextent-1) --------
    first_last_row = (vextent - 1) * uextent
    eroded[first_last_row] = (bitmap[first_last_row] and
                              bitmap[first_last_row + 1] and
                              bitmap[(vextent - 2) * uextent])
    if vwrap:
        eroded[first_last_row] = eroded[first_last_row] and bitmap[0]
    if uwrap:
        eroded[first_last_row] = eroded[first_last_row] and bitmap[vextent * uextent - 1]

    # -------- last row (v=vextent-1, 1..uextent-2) --------
    if not vwrap:
        for i in range(1, uextent - 1):
            base = (vextent - 1) * uextent
            eroded[base + i] = (bitmap[base + i] and
                                bitmap[base + i - 1] and bitmap[base + i + 1] and
                                bitmap[(vextent - 2) * uextent + i])
    else:
        for i in range(1, uextent - 1):
            base = (vextent - 1) * uextent
            eroded[base + i] = (bitmap[base + i] and
                                bitmap[base + i - 1] and bitmap[base + i + 1] and
                                bitmap[(vextent - 2) * uextent + i] and
                                bitmap[i])

    # -------- last pixel (u=uextent-1, v=vextent-1) --------
    last_idx = total - 1
    eroded[last_idx] = (bitmap[last_idx] and
                        bitmap[last_idx - 1] and
                        bitmap[last_idx - uextent - 1])
    if vwrap:
        eroded[last_idx] = eroded[last_idx] and bitmap[uextent - 1]
    if uwrap:
        eroded[last_idx] = eroded[last_idx] and bitmap[last_idx - uextent]


# ---------------------------------------
# 连通域（8 邻域），支持 wrap
# 输出：
#   componentsImg: 每像素的标签（0 表示背景）
#   labels: [(parent,count)]，parent 为代表元（根），count 为像素数
# ---------------------------------------
def Components(bitmap: list, uextent: int, vextent: int,
               uwrap: bool, vwrap: bool,
               componentsImg: list,
               labels_out: list) -> None:
    """
    逐行迁移 C++ Components（八邻域 + 可选环绕）。
    - bitmap / componentsImg: 长度 = uextent * vextent
    - labels_out: 输出 (new_id, count) 列表（含背景0号）
    """
    total = uextent * vextent
    if len(componentsImg) != total:
        componentsImg[:] = [0] * total
    else:
        for k in range(total):
            componentsImg[k] = 0

    # tempLabels: [(parent, count)], 0 号先放背景
    tempLabels = [[0, 0]]
    curLabel = [0]  # 当前最大标签 id

    # ---------- 第一行（仅考虑左邻居） ----------
    # 左上角
    if bitmap[0]:
        curLabel[0] += 1
        componentsImg[0] = curLabel[0]
        tempLabels.append([curLabel[0], 1])
    else:
        componentsImg[0] = 0
        tempLabels[0][1] += 1

    # 第一行其余像素
    for i in range(1, uextent):
        if bitmap[i]:
            left = componentsImg[i - 1]
            if left:
                componentsImg[i] = left
                tempLabels[left][1] += 1
            else:
                curLabel[0] += 1
                componentsImg[i] = curLabel[0]
                tempLabels.append([curLabel[0], 1])
        else:
            componentsImg[i] = 0
            tempLabels[0][1] += 1

    # ---------- 中间行 ----------
    jend = vextent - 1 if vwrap else vextent
    row = 0
    for j in range(1, jend):
        prevRow = row
        row = prevRow + uextent

        # 行首
        if bitmap[row]:
            above = componentsImg[prevRow]
            if above:
                componentsImg[row] = above
                tempLabels[above][1] += 1
            else:
                n = [componentsImg[prevRow + 1]]
                if uwrap:
                    n.append(componentsImg[prevRow + uextent - 1])
                lab = Label(n, 2 if uwrap else 1, curLabel, tempLabels)
                componentsImg[row] = lab
        else:
            componentsImg[row] = 0
            tempLabels[0][1] += 1

        # 行内
        for i in range(1, uextent - 1):
            idx = row + i
            if not bitmap[idx]:
                componentsImg[idx] = 0
                tempLabels[0][1] += 1
                continue
            n = [
                componentsImg[idx - 1],        # 左
                componentsImg[prevRow + i - 1],# 左上
                componentsImg[prevRow + i],    # 上
                componentsImg[prevRow + i + 1] # 右上
            ]
            lab = Label(n, 4, curLabel, tempLabels)
            componentsImg[idx] = lab

        # 行尾
        idx = row + uextent - 1
        if not bitmap[idx]:
            componentsImg[idx] = 0
            tempLabels[0][1] += 1
        else:
            n = [
                componentsImg[idx - 1],           # 左
                componentsImg[prevRow + uextent - 2], # 左上
                componentsImg[prevRow + uextent - 1], # 上
            ]
            if uwrap:
                n += [
                    componentsImg[prevRow],  # 上一行行首
                    componentsImg[row],      # 本行行首
                ]
            lab = Label(n, 5 if uwrap else 3, curLabel, tempLabels)
            componentsImg[idx] = lab

    # ---------- 最后一行（若 vwrap=True，考虑与第一行的环绕） ----------
    if vwrap:
        prevRow = (vextent - 2) * uextent
        row = (vextent - 1) * uextent

        # 行首
        if bitmap[row]:
            n = [
                componentsImg[prevRow],
                componentsImg[prevRow + 1],
                componentsImg[0],
                componentsImg[1],
            ]
            if uwrap:
                n += [
                    componentsImg[prevRow + uextent - 1],
                    componentsImg[uextent - 1],
                ]
            lab = Label(n, 6 if uwrap else 4, curLabel, tempLabels)
            componentsImg[row] = lab
        else:
            componentsImg[row] = 0
            tempLabels[0][1] += 1

        # 行内
        for i in range(1, uextent - 1):
            idx = row + i
            if not bitmap[idx]:
                componentsImg[idx] = 0
                tempLabels[0][1] += 1
                continue
            n = [
                componentsImg[idx - 1],           # 左
                componentsImg[prevRow + i - 1],   # 左上
                componentsImg[prevRow + i],       # 上
                componentsImg[prevRow + i + 1],   # 右上
                componentsImg[i - 1],             # 第一行左
                componentsImg[i],                 # 第一行中
                componentsImg[i + 1],             # 第一行右
            ]
            lab = Label(n, 7, curLabel, tempLabels)
            componentsImg[idx] = lab

        # 行尾
        idx = row + uextent - 1
        if not bitmap[idx]:
            componentsImg[idx] = 0
            tempLabels[0][1] += 1
        else:
            n = [
                componentsImg[idx - 1],                # 左
                componentsImg[prevRow + uextent - 2],  # 左上
                componentsImg[prevRow + uextent - 1],  # 上
                componentsImg[uextent - 2],            # 第一行倒数第二
                componentsImg[uextent - 1],            # 第一行最后
            ]
            if uwrap:
                n += [
                    componentsImg[prevRow],            # 上一行行首
                    componentsImg[row],                # 当前行行首
                    componentsImg[0],                  # 第一行行首
                ]
            lab = Label(n, 8 if uwrap else 5, curLabel, tempLabels)
            componentsImg[idx] = lab

    # ---------- 代表元归并 + 压缩标签到 [0..K-1]，并聚合计数 ----------
    for i in range(len(tempLabels) - 1, 0, -1):
        tempLabels[i][0] = ReduceLabel(i, tempLabels)

    condensed = [0] * len(tempLabels)
    labels_out[:] = []
    count = 0
    for i in range(len(tempLabels)):
        if i == tempLabels[i][0]:
            labels_out.append([count, tempLabels[i][1]])
            condensed[i] = count
            count += 1
        else:
            labels_out[condensed[tempLabels[i][0]]][1] += tempLabels[i][1]

    # 重映射图像
    for k in range(len(componentsImg)):
        componentsImg[k] = condensed[tempLabels[componentsImg[k]][0]]

# ---------------------------------------
# 预包裹连通域：这里做一个可用版本：
#  - 直接按 wrap=True 运行 Components；
#  - relabelComponentsImg 返回与 componentsImg 相同；
#  - labels 返回新计算的 labels
# 若你后续贴出 Bitmap.cpp 的实现，我们再 1:1 迁回细节。
# ---------------------------------------
# ================== PreWrappedComponents（逐行复刻 C++）==================

def PreWrappedComponents(bitmap: list, uextent: int, vextent: int,
                         preWrappedComponentsImg: list,
                         relabelComponentsImg: list,
                         inLabels: list,
                         labels_out: list) -> None:
    """
    逐行迁移自 C++:
    void PreWrappedComponents(const Vector<char>& bitmap, size_t uextent, size_t vextent,
                              Vector<int>* preWrappedComponentsImg,
                              Vector<int>* relabelComponentsImg,
                              const Vector<pair<int,size_t>>& inLabels,
                              Vector<pair<int,size_t>>* labels)
    - bitmap: 0/1 列表，长度 = uextent * vextent
    - preWrappedComponentsImg: int 列表，外部需先分配为长度 uextent*vextent（内部会写）
    - relabelComponentsImg: int 列表，长度同上（内部会重映射）
    - inLabels: 输入的 (parent, count) 列表（C++ 的 tempLabels），允许为空
    - labels_out: 输出 (new_id, count) 列表 —— 本函数会覆写填充
    """
    total = uextent * vextent
    if len(preWrappedComponentsImg) != total:
        preWrappedComponentsImg[:] = [0] * total
    if len(relabelComponentsImg) != total:
        relabelComponentsImg[:] = [0] * total

    # tempLabels 等价，形如 [(parent, count), ...]，索引即当前标签id
    tempLabels = [list(p) for p in inLabels]
    if len(tempLabels) == 0:
        tempLabels.append([0, 0])  # 背景：id==0

    # 计算 curLabel：当前已有的最大标签 id
    curLabel = [len(tempLabels) - 1]

    # 只处理内部区域（1..vextent-2, 1..uextent-2）
    for j in range(1, vextent - 1):
        prevRow = (j - 1) * uextent
        row = j * uextent
        nextRow = (j + 1) * uextent
        for i in range(1, uextent - 1):
            idx = row + i
            if not bitmap[idx]:
                preWrappedComponentsImg[idx] = 0
                tempLabels[0][1] += 1  # 背景计数++
                continue
            # 八邻域（不含自己），严格按 C++ 的顺序
            n = [
                preWrappedComponentsImg[prevRow + i - 1],
                preWrappedComponentsImg[prevRow + i    ],
                preWrappedComponentsImg[prevRow + i + 1],
                preWrappedComponentsImg[row     + i - 1],
                preWrappedComponentsImg[row     + i + 1],
                preWrappedComponentsImg[nextRow + i - 1],
                preWrappedComponentsImg[nextRow + i    ],
                preWrappedComponentsImg[nextRow + i + 1],
            ]
            lab = Label(n, 8, curLabel, tempLabels)
            preWrappedComponentsImg[idx] = lab

    # 归并代表元
    for i in range(len(tempLabels) - 1, 0, -1):
        tempLabels[i][0] = ReduceLabel(i, tempLabels)

    # 压缩成致密新标签 [0..K-1] 并聚合计数（含背景）
    condensed = [0] * len(tempLabels)
    labels_out[:] = []
    count = 0
    for i in range(len(tempLabels)):
        if i == tempLabels[i][0]:  # 代表元
            labels_out.append([count, tempLabels[i][1]])
            condensed[i] = count
            count += 1
        else:
            labels_out[condensed[tempLabels[i][0]]][1] += tempLabels[i][1]

    # 重映射 preWrappedComponentsImg 和 relabelComponentsImg
    for k in range(len(preWrappedComponentsImg)):
        preWrappedComponentsImg[k] = condensed[tempLabels[preWrappedComponentsImg[k]][0]]
    for k in range(len(relabelComponentsImg)):
        relabelComponentsImg[k] = condensed[tempLabels[relabelComponentsImg[k]][0]]

# ---------------------------------------
# Label / AssociateLabel / ReduceLabel —— 并查集辅助
# labels: List[(parent,count)]，下标为标签 id
# ---------------------------------------
def Label(neigh: list, size: int, curLabel_box: list, labels: list) -> int:
    """
    C++:
    int Label(int n[], int size, int *curLabel, vector<pair<int,size_t>> *labels)
    - neigh: 长度>=size 的邻居标签数组
    - curLabel_box: 单元素 list，模拟 C++ 的 int*
    - labels: 形如 [[parent, count], ...]，0 号是背景
    """
    # 统计非零邻居个数，并记录“最后一个非零”的值（与 C++ 一致）
    count = 0
    found = 0
    for i in range(size):
        if neigh[i]:
            count += 1
            found = neigh[i]

    if count == 0:
        curLabel_box[0] += 1
        labels.append([curLabel_box[0], 1])  # 新标签：parent=自己，count=1
        return curLabel_box[0]
    elif count == 1:
        labels[found][1] += 1
        return found
    else:
        labels[found][1] += 1
        # 把其它非零都“关联”到 found（合并），具体父子关系由 AssociateLabel 决定
        for i in range(size):
            if neigh[i] and neigh[i] != found:
                AssociateLabel(neigh[i], found, labels)
        return found

def _find_root(labels_parent, a):
    """等价 ReduceLabel 里寻找代表元（带路径压缩）"""
    # labels_parent[i] 存 parent 索引；0 是背景
    while labels_parent[a] != a:
        labels_parent[a] = labels_parent[labels_parent[a]]
        a = labels_parent[a]
    return a

def _find_root_cpp(labels):
    # labels: list of [parent, count]
    # 返回根并做路径压缩
    def root(a):
        while labels[a][0] != a:
            labels[a][0] = labels[labels[a][0]][0]
            a = labels[a][0]
        return a
    return root

def AssociateLabel(a: int, b: int, labels: list) -> None:
    """
    C++:
    void AssociateLabel(int a, int b, vector<pair<int,size_t>>* labels)
    """
    if a > b:
        AssociateLabel(b, a, labels)
        return
    if a == b or labels[b][0] == a:
        return
    if labels[b][0] == b:
        labels[b][0] = a
    else:
        AssociateLabel(labels[b][0], a, labels)
        if labels[b][0] > a:
            labels[b][0] = a

def ReduceLabel(a: int, labels: list) -> int:
    """
    C++:
    int ReduceLabel(int a, const vector<pair<int,size_t>>& labels)
    """
    if labels[a][0] == a:
        return labels[a][0]
    return ReduceLabel(labels[a][0], labels)


def IsEdge(componentImg: list, uextent: int, vextent: int, label: int,
           uwrap: bool, vwrap: bool,
           startx: int, starty: int, dirx: int, diry: int):
    """
    C++:
    bool IsEdge(componentImg, uextent, vextent, label, uwrap, vwrap,
                startx, starty, dirx, diry, *targetx, *targety)

    Python 版返回三元组: (is_edge: bool, targetx: int|None, targety: int|None)
    """
    def idx(x, y):
        return y * uextent + x

    tx = ty = None

    if dirx > 0:
        if startx == uextent or starty == vextent:
            return False, None, None
        tx = 0 if (uwrap and startx == uextent - 1) else startx + 1
        ty = starty
        cond = (componentImg[idx(startx, starty)] == label) and (
            (starty > 0 and componentImg[idx(startx, starty - 1)] != label)
            or ((not vwrap) and starty == 0)
            or (vwrap and starty == 0 and componentImg[idx(startx, vextent - 1)] != label)
        )
        return cond, tx, ty

    if dirx < 0:
        if (not uwrap and startx == 0):
            return False, None, None
        tx = (uextent - 1) if (startx == 0) else (startx - 1)
        ty = starty
        cond = (
            ((not vwrap) and starty == vextent and componentImg[idx(tx, starty - 1)] == label)
            or (
                starty != vextent and (
                    componentImg[idx(tx, starty)] != label and (
                        (starty > 0 and componentImg[idx(tx, starty - 1)] == label)
                        or (vwrap and starty == 0 and componentImg[idx(tx, vextent - 1)] == label)
                    )
                )
            )
        )
        return cond, tx, ty

    if diry > 0:
        if starty == vextent:
            return False, None, None
        tx = startx
        ty = 0 if (vwrap and starty == vextent - 1) else (starty + 1)
        cond = (
            ((not uwrap) and startx == uextent and componentImg[idx(startx - 1, starty)] == label)
            or (
                startx != uextent and (
                    componentImg[idx(startx, starty)] != label and (
                        ((startx > 0) and componentImg[idx(startx - 1, starty)] == label)
                        or (uwrap and startx == 0 and componentImg[idx(uextent - 1, starty)] == label)
                    )
                )
            )
        )
        return cond, tx, ty

    if diry < 0:
        if (not vwrap and starty == 0) or (startx == uextent):
            return False, None, None
        tx = startx
        ty = (vextent - 1) if (starty == 0) else (starty - 1)
        cond = (componentImg[idx(startx, ty)] == label) and (
            (startx > 0 and componentImg[idx(startx - 1, ty)] != label)
            or ((not uwrap) and startx == 0)
            or (uwrap and startx == 0 and componentImg[idx(uextent - 1, ty)] != label)
        )
        return cond, tx, ty

    return False, None, None

# ---------------------------------------
# ComponentLoops：生成某个标签的边界环（多多边形），支持 wrap
# 简化实现：Moore-Neighbor 边界追踪（8邻）+ 访问过的边去重
# 输出 polys: List[List[(u,v)]]，与 C++ 的“列表的列表”一致（此处用 (u,v) 替代 VectorXD<2,size_t>）
# ---------------------------------------
def ComponentLoops(componentImg, uextent, vextent, label, uwrap, vwrap):
    """
    Python 版等价于 C++:
    void ComponentLoops(const Vector<int>& componentImg, size_t uextent,
        size_t vextent, int label, bool uwrap, bool vwrap,
        Vector<Vector<Vec2<size_t>>>* polys)

    返回值:
        polys: List[List[Tuple[int,int]]]，
               每个内层列表是一条环的栅格“点”（像素角点坐标），与 C++ 中
               GfxTL::VectorXD<2,size_t> 一致（这里用 (x, y) 元组表示）。
    依赖:
        - 需要本模块中已定义的 IsEdge(...)（我们之前已移植）。
    约定:
        - componentImg 为长度 uextent*vextent 的一维数组（行主序）。
        - 坐标采用整数网格角点，0..uextent 与 0..vextent 上的格点。
    """
    def idx(x, y):
        return y * uextent + x

    size = uextent * vextent
    assert len(componentImg) == size

    polys = []
    # 用集合代替 C++ 的 HashGrid<bool,4>，键为 (x, y, prevx, prevy)
    # 其中 prevx/prevy ∈ {-1, 0, 1} 表示“以 (x,y) 为起点、方向为 (prevx,prevy) 的有向边”
    visited_edges = set()

    firsti = 0
    prevPixelWasWhite = True

    while True:
        # --- 找起点像素（黑像素且左侧是白，按 C++ 的扫描逻辑） ---
        found = False
        while firsti < size:
            if prevPixelWasWhite and componentImg[firsti] == label:
                found = True
                x = firsti % uextent
                y = firsti // uextent
                prevPixelWasWhite = False
                break
            prevPixelWasWhite = (componentImg[firsti] != label)
            firsti += 1

        if not found:
            # C++ 特殊分支：在 uwrap 时，可能最后一行整行是黑，导致漏掉外环
            if not uwrap:
                break
            if componentImg[(vextent - 1) * uextent] == label:
                x = 0
                y = vextent - 1
            else:
                break

        # --- 选择起始的“有向边”方向，完全按 C++ 的条件分支 ---
        # 情形 1：像素左边
        if ((x > 0 and y < vextent - 1) or (not uwrap and not vwrap) or (vwrap and not uwrap and y == 0)):
            # 对应 C++: edgeIndex { x, y, 1, 2 } -> (prevx,prevy) = (0, +1)
            if (x, y, 0, 1) in visited_edges:
                continue  # 换下一个候选起点
            prevx, prevy = 0, 1

        # 情形 2：uwrap && !vwrap && x==0 且 y!=last
        elif uwrap and not vwrap and x == 0 and y != vextent - 1:
            ok, _, _ = IsEdge(componentImg, uextent, vextent, label, uwrap, vwrap, x, y, 1, 0)
            if not ok:
                continue
            # C++ 检查的是 { x+1, y, 0, 1 } -> (prevx,prevy)=(-1,0) 的那条边是否已访问
            if (x + 1, y, -1, 0) in visited_edges:
                continue
            prevx, prevy = -1, 0
            x += 1

        # 情形 3：uwrap && !vwrap && x==0 且 y==last
        elif uwrap and not vwrap and x == 0 and y == vextent - 1:
            ok, _, _ = IsEdge(componentImg, uextent, vextent, label, uwrap, vwrap, x + 1, y + 1, -1, 0)
            if not ok:
                continue
            # C++ 检查的是 { x+1, y+1, 0, 1 } -> (prevx,prevy)=(-1,0) 那条边
            if (x + 1, y + 1, -1, 0) in visited_edges:
                continue
            prevx, prevy = -1, 0
            y += 1

        # 情形 4：!uwrap && vwrap && x==last（像素右边）
        elif (not uwrap) and vwrap and x == uextent - 1:
            ok, _, _ = IsEdge(componentImg, uextent, vextent, label, uwrap, vwrap, x + 1, y + 1, 0, -1)
            if not ok:
                continue
            # C++ 检查的是 { x+1, y+1, 1, 0 } -> 对应 (prevx,prevy)=(0,-1)
            if (x + 1, y + 1, 0, -1) in visited_edges:
                continue
            prevx, prevy = 0, 1
            y += 1

        else:
            # 该位置无法作为环起点，继续扫描下一个像素
            continue

        # 初始化多边形：第一点是“有向边”的起点（x+prevx, y+prevy）
        poly = []
        poly.append((x + prevx, y + prevy))
        visited_edges.add((x, y, prevx, prevy))

        # 追踪边界（与 C++ 同序：左转优先，最多检查 3 个方向）
        while True:
            # 记录当前结点
            poly.append((x, y))

            found_next = False
            # 依次尝试 3 次：swap(prevx,prevy); prevx *= -1;
            # 这是典型的“左转—直行—右转”次序
            _px, _py = prevx, prevy
            for _ in range(3):
                _px, _py = _py, _px
                _px = -_px
                ok, nx, ny = IsEdge(componentImg, uextent, vextent, label, uwrap, vwrap, x, y, _px, _py)
                if ok:
                    prevx, prevy = -_px, -_py  # C++: 出边取反方向存储
                    x, y = int(nx), int(ny)
                    visited_edges.add((x, y, prevx, prevy))
                    found_next = True
                    break

            # 理论上始终能找到下一条边；若没有，直接结束（与 C++ 的“保护性 return”一致）
            if not found_next:
                return polys

            # 闭合判断：回到起始顶点（第一点）
            if poly[0] == (x, y):
                break

        polys.append(poly)

        # 继续外层 while，按照 C++ 逻辑从 firsti 继续向后扫描下一个“起点”

    return polys
    # 完成
