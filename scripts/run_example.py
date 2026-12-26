#!/usr/bin/env python3
"""
Minimal end-to-end RbRM example on a single CADParser model (00779_index_3).

Runs:
1. RbRM backend reconstruction (HFI -> GGO -> VEE -> SDA) -> STEP, STL, XLSX
2. OpenCascade BRepCheck_Analyzer solid-validity check on the exported STEP solid.
"""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

from OCC.Core.BRepCheck import BRepCheck_Analyzer
from OCC.Core.IFSelect import IFSelect_RetDone
from OCC.Core.STEPControl import STEPControl_Reader
from OCC.Core.TopAbs import TopAbs_SOLID
from OCC.Core.TopExp import TopExp_Explorer

REPO_ROOT = Path(__file__).resolve().parent.parent


def verify_step_solid(step_path: Path) -> tuple[int, bool]:
    reader = STEPControl_Reader()
    status = reader.ReadFile(str(step_path))
    if status != IFSelect_RetDone:
        return 0, False
    reader.TransferRoots()
    shape = reader.OneShape()
    exp = TopExp_Explorer(shape, TopAbs_SOLID)
    n_solids = 0
    all_valid = True
    while exp.More():
        solid = exp.Current()
        n_solids += 1
        if not BRepCheck_Analyzer(solid).IsValid():
            all_valid = False
        exp.Next()
    return n_solids, (n_solids > 0 and all_valid)


def main() -> int:
    sample = "00779_index_3"
    out_dir = REPO_ROOT / "runs" / f"example_{sample}"
    cmd = [
        sys.executable,
        "-u",
        str(REPO_ROOT / "run_rbrm.py"),
        "--dataset", "cadparser",
        "--sample", sample,
        "--output_dir", str(out_dir),
    ]
    print("[Example] Running:", " ".join(cmd), flush=True)
    subprocess.run(cmd, check=True)

    step_candidates = list((out_dir / "stp").glob(f"{sample}.*"))
    if not step_candidates:
        raise RuntimeError(f"Expected STEP output not found under {out_dir / 'stp'}")

    step_path = step_candidates[0]
    n_solids, is_valid = verify_step_solid(step_path)
    print(f"[Example] Verified STEP file: {step_path}", flush=True)
    print(f"[Example] Detected solids   : {n_solids}, BRepCheck_Analyzer valid: {is_valid}", flush=True)
    if not is_valid:
        raise RuntimeError("Exported STEP solid failed OpenCascade BRepCheck_Analyzer validity check.")
    print("[Example] End-to-end verification PASSED.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
