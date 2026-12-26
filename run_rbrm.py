#!/usr/bin/env python3
"""
CLI entrypoint for Robust B-Rep Reverse Modeling (RbRM).

Reconstructs STEP-compatible B-Rep solids, STL previews, and structured XLSX
feature records from pre-segmented feature-level point-cloud instances.

Examples:
    # Run a single CADParser example (~15s)
    python run_rbrm.py --dataset cadparser --sample 00779_index_3 --output_dir runs/example

    # Reproduce full CADParser (55 models) benchmark
    python run_rbrm.py --dataset cadparser --output_dir runs/cadparser --workers 8

    # Reproduce full DeepCAD (50 models) benchmark
    python run_rbrm.py --dataset deepcad --output_dir runs/deepcad --workers 8

    # Reproduce full Real-Scan (6 models) benchmark
    python run_rbrm.py --dataset scan --output_dir runs/scan
"""

from __future__ import annotations

import argparse
import os
import random
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent
RBRM_DIR = REPO_ROOT / "rbrm"
if str(RBRM_DIR) not in sys.path:
    sys.path.insert(0, str(RBRM_DIR))

# Default presets matching Table E1 in the paper
DATASET_PRESETS = {
    "cadparser": {
        "input_dir": "data/CADParser/gt_seg",
        "voxel_size": 0.0,
        "min_points": 50,
        "min_r": 0.0,
        "max_r": 200.0,
        "max_iter": 1000,
        "threshold": 0.001,
    },
    "deepcad": {
        "input_dir": "data/DeepCAD/gt_seg",
        "voxel_size": 0.0,
        "min_points": 50,
        "min_r": 0.0,
        "max_r": 2.0,
        "max_iter": 1000,
        "threshold": 0.0005,
    },
    "scan": {
        "input_dir": "data/Scan/gt_seg",
        "voxel_size": 0.01,
        "min_points": 300,
        "min_r": 0.0,
        "max_r": 50.0,
        "max_iter": 1000,
        "threshold": 0.15,
    },
}


def _run_one_sample(job: dict) -> tuple[str, float, bool, str]:
    """Worker function for processing a single model subfolder."""
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    os.environ.setdefault("MKL_NUM_THREADS", "1")

    if str(RBRM_DIR) not in sys.path:
        sys.path.insert(0, str(RBRM_DIR))

    import numpy as np
    from main import ARM_main_opt as rbrm_main

    seed = job.get("seed")
    if seed is not None:
        random.seed(seed)
        np.random.seed(seed)

    subfolder = job["subfolder"]
    t0 = time.time()
    try:
        folder = Path(job["sub_out"])
        folder.mkdir(parents=True, exist_ok=True)
        # The research pipeline can log a failure and return without raising.
        def outputs():
            return {p.suffix.lower(): p.stat().st_mtime_ns for p in folder.glob(f"{subfolder}.*")
                    if p.is_file() and p.stat().st_size}
        before = outputs()
        rbrm_main.process_point_cloud_data(
            job["sub_in"],
            job["sub_out"],
            subfolder,
            voxel_size=job["voxel_size"],
            minPoints=job["min_points"],
            min_r=job["min_r"],
            max_r=job["max_r"],
            maxIteration=job["max_iter"],
            threshold=job["threshold"],
            visualization=job["visualize"],
            statistical_filter=False,
            noise_sigma=job["noise_sigma"],
            outlier_ratio=job["outlier_ratio"],
            extra_step_dir=job["eval_flat_dir"],
        )
        after = outputs()
        missing = [ext for ext in (".stp", ".stl", ".xlsx") if after.get(ext) == before.get(ext)]
        if missing:
            raise RuntimeError(f"Missing or unchanged outputs: {missing}")
        return subfolder, time.time() - t0, True, ""
    except Exception as exc:
        return subfolder, time.time() - t0, False, repr(exc)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run RbRM backend reconstruction (HFI -> GGO -> VEE -> SDA)."
    )
    parser.add_argument(
        "--dataset",
        choices=["cadparser", "deepcad", "scan", "custom"],
        default="cadparser",
        help="Dataset preset matching Table E1 of the paper (default: cadparser).",
    )
    parser.add_argument(
        "--input_dir",
        type=str,
        default=None,
        help="Input directory containing per-model feature-instance subfolders. "
             "Defaults to the dataset preset path.",
    )
    parser.add_argument(
        "--output_dir",
        type=str,
        default=None,
        help="Output directory for reconstructed STEP, STL, and XLSX files.",
    )
    parser.add_argument(
        "--sample",
        type=str,
        default=None,
        help="Optional single sample subfolder name to run (e.g., 00779_index_3).",
    )
    parser.add_argument("--voxel_size", type=float, default=None, help="Downsampling voxel size (0 disables).")
    parser.add_argument("--min_points", type=int, default=None, help="Minimum support points per feature.")
    parser.add_argument("--min_r", type=float, default=None, help="Minimum primitive radius.")
    parser.add_argument("--max_r", type=float, default=None, help="Maximum primitive radius.")
    parser.add_argument("--max_iter", type=int, default=None, help="Maximum RANSAC iterations.")
    parser.add_argument("--threshold", type=float, default=None, help="Fitting & fuzzy Boolean tolerance.")
    parser.add_argument("--noise_sigma", type=float, default=0.0, help="Optional Gaussian coordinate noise std.")
    parser.add_argument("--outlier_ratio", type=float, default=0.0, help="Optional added outlier ratio.")
    parser.add_argument("--seed", type=int, default=None, help="Optional random seed for numpy and Python random.")
    parser.add_argument("--workers", type=int, default=1, help="Number of parallel model worker processes (default: 1).")
    parser.add_argument("--visualize", action="store_true", help="Enable interactive OCC viewer.")
    return parser.parse_args()


def collect_flat_outputs(out_root: Path) -> tuple[Path, Path, Path]:
    """Collect per-model outputs into flat stp/, stl/, xlsx/ directories for evaluation."""
    stp_dir = out_root / "stp"
    stl_dir = out_root / "stl"
    xlsx_dir = out_root / "xlsx"
    for d in (stp_dir, stl_dir, xlsx_dir):
        d.mkdir(parents=True, exist_ok=True)

    for child in sorted(out_root.iterdir()):
        if not child.is_dir() or child.name in ("stp", "stl", "xlsx", "predictions_for_eval"):
            continue
        for f in child.iterdir():
            if not f.is_file():
                continue
            suf = f.suffix.lower()
            if suf in (".stp", ".step"):
                shutil.copy2(f, stp_dir / f.name)
            elif suf == ".stl":
                shutil.copy2(f, stl_dir / f.name)
            elif suf == ".xlsx":
                shutil.copy2(f, xlsx_dir / f.name)

    return stp_dir, stl_dir, xlsx_dir


def main() -> int:
    args = parse_args()

    if args.dataset == "custom":
        if not args.input_dir:
            raise ValueError("--input_dir is required when --dataset custom is used.")
        cfg = {
            "input_dir": args.input_dir,
            "voxel_size": 0.0,
            "min_points": 50,
            "min_r": 0.0,
            "max_r": 200.0,
            "max_iter": 1000,
            "threshold": 0.001,
        }
    else:
        cfg = dict(DATASET_PRESETS[args.dataset])

    input_dir = Path(args.input_dir) if args.input_dir else (REPO_ROOT / cfg["input_dir"])
    output_dir = Path(args.output_dir) if args.output_dir else (REPO_ROOT / "runs" / args.dataset)
    voxel_size = cfg["voxel_size"] if args.voxel_size is None else args.voxel_size
    min_points = cfg["min_points"] if args.min_points is None else args.min_points
    min_r = cfg["min_r"] if args.min_r is None else args.min_r
    max_r = cfg["max_r"] if args.max_r is None else args.max_r
    max_iter = cfg["max_iter"] if args.max_iter is None else args.max_iter
    threshold = cfg["threshold"] if args.threshold is None else args.threshold

    if not input_dir.exists():
        raise FileNotFoundError(f"Input directory does not exist: {input_dir}")

    output_dir.mkdir(parents=True, exist_ok=True)
    eval_flat_dir = output_dir / "predictions_for_eval"
    eval_flat_dir.mkdir(parents=True, exist_ok=True)

    if args.sample:
        subfolders = [args.sample]
        if not (input_dir / args.sample).is_dir():
            raise FileNotFoundError(f"Sample subfolder not found: {input_dir / args.sample}")
    else:
        subfolders = sorted(f for f in os.listdir(input_dir) if (input_dir / f).is_dir())

    workers = max(1, int(args.workers))
    if args.visualize:
        workers = 1

    print(f"[RbRM] Dataset preset : {args.dataset}", flush=True)
    print(f"[RbRM] Input dir      : {input_dir} ({len(subfolders)} model(s))", flush=True)
    print(f"[RbRM] Output dir     : {output_dir}", flush=True)
    print(
        f"[RbRM] Parameters     : voxel_size={voxel_size}, min_points={min_points}, "
        f"min_r={min_r}, max_r={max_r}, max_iter={max_iter}, threshold={threshold}, workers={workers}",
        flush=True,
    )

    jobs = [
        {
            "subfolder": sf,
            "sub_in": str(input_dir / sf),
            "sub_out": str(output_dir / sf),
            "eval_flat_dir": str(eval_flat_dir),
            "voxel_size": voxel_size,
            "min_points": min_points,
            "min_r": min_r,
            "max_r": max_r,
            "max_iter": max_iter,
            "threshold": threshold,
            "visualize": args.visualize,
            "noise_sigma": args.noise_sigma,
            "outlier_ratio": args.outlier_ratio,
            "seed": args.seed,
        }
        for sf in subfolders
    ]

    t0 = time.time()
    if not jobs:
        raise ValueError("No model folders found")
    failed = 0
    completed = 0
    if workers == 1 or len(jobs) == 1:
        for job in jobs:
            sf, dt, ok, err = _run_one_sample(job)
            completed += 1
            failed += int(not ok)
            status = "OK" if ok else f"FAIL ({err})"
            print(f"[RbRM] ({completed}/{len(jobs)}) {sf}: {status} [{dt:.1f}s]", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            fut_map = {ex.submit(_run_one_sample, job): job["subfolder"] for job in jobs}
            for fut in as_completed(fut_map):
                sf, dt, ok, err = fut.result()
                completed += 1
                failed += int(not ok)
                status = "OK" if ok else f"FAIL ({err})"
                print(f"[RbRM] ({completed}/{len(jobs)}) {sf}: {status} [{dt:.1f}s]", flush=True)

    stp_dir, stl_dir, xlsx_dir = collect_flat_outputs(output_dir)
    elapsed = time.time() - t0
    n_stp = len(list(stp_dir.glob("*.stp"))) + len(list(stp_dir.glob("*.step")))
    n_stl = len(list(stl_dir.glob("*.stl")))
    n_xlsx = len(list(xlsx_dir.glob("*.xlsx")))
    print(
        f"\n[RbRM] Finished {len(subfolders)} model(s) in {elapsed:.2f}s "
        f"(wall avg {elapsed / max(1, len(subfolders)):.2f}s/model).",
        flush=True,
    )
    print(f"[RbRM] STEP outputs : {n_stp} -> {stp_dir}", flush=True)
    print(f"[RbRM] STL outputs  : {n_stl} -> {stl_dir}", flush=True)
    print(f"[RbRM] XLSX records : {n_xlsx} -> {xlsx_dir}", flush=True)
    return int(failed > 0)


if __name__ == "__main__":
    raise SystemExit(main())
