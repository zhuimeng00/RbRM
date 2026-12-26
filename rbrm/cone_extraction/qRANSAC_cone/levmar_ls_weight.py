# levmar_ls_weight.py
from __future__ import annotations
import numpy as np
from typing import Optional


class LevMarLSWeight:
    def Weigh(self, d: float) -> float:
        return float(d)

    def DerivWeigh(self, d: float, gradient=None) -> None:
        # 必须是“空实现”：不要修改 gradient
        return
