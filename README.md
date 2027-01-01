# RbRM: Robust B-Rep Reverse Modeling from Feature-Level Point-Cloud Instances to STEP-Compatible CAD Solids

![Overview](images/图形摘要.png)

Official implementation of [Robust B-Rep reverse modeling from feature-level point-cloud instances to STEP-compatible CAD solids](https://doi.org/10.1016/j.aei.2026.105505), *Advanced Engineering Informatics*, **78** (2027), 105505.

Mengji Chen, Jinsong Du, Min Xu, Kerong Yan, Xu Yang, Honghao Sun, Shuai Chen

## 🚀 Key Highlights

RbRM reconstructs STEP-compatible B-Rep solids from **pre-segmented engineering feature instances**. It requires no training. The backend starts after segmentation. For an example of the expected directory structure and feature labels, see [CADParser sample 00779_index_3](data/CADParser/gt_seg/00779_index_3).

- **Hybrid Feature Inference (HFI)** estimates feature parameters and end-face visibility from incomplete observations.
- **Global Geometric Optimization (GGO)** recovers coaxial and orthogonal relationships between features.
- **Semantic-driven Dynamic Assembly (SDA)** uses visibility-constrained end-face expansion (VEE), Boolean operations and volume checks to build the solid.

## 🎥 Demo

[Download the full-screen workflow video (2 min, Chinese step captions)](https://github.com/zhuimeng00/RbRM/releases/download/cloudcompare-v0.4.0/RbRM-workflow.mp4) · [Earlier prototype on Bilibili](https://www.bilibili.com/video/BV1VjY4zAEBw/)

The full-screen video shows the complete CloudCompare plugin workflow—importing pre-segmented feature instances, parameter and role setup, HFI/GGO fitting, VEE/SDA assembly, and deviation map inspection—for CADParser `00008_index_2` (recorded in CloudCompare 2.13.1; the downloadable plugin below is built and tested for 2.13.2).

## ⚡ Quick Start

Run these commands from the repository root in a Conda-enabled shell. The Python backend runs independently of CloudCompare.

```sh
conda env create -f environment.yml
conda activate rbrm
python scripts/run_example.py
```

The example reconstructs CADParser model `00779_index_3`, reads the STEP file back and checks its solids with OpenCascade. Look for `End-to-end verification PASSED`.

Outputs are written to `runs/example_00779_index_3/`:
- `stp/00779_index_3.stp` — STEP-compatible B-Rep solid
- `stl/00779_index_3.stl` — tessellated STL preview
- `xlsx/00779_index_3.xlsx` — structured engineering feature parameter record

## 📈 Reproduce the CADParser benchmark

Reconstruct all 55 models using the CADParser preset. Start with a fresh output directory to avoid mixing results from different runs. For parallel reconstruction, append `--workers 8` to the first command.

```sh
python run_rbrm.py --dataset cadparser --output_dir runs/cadparser
python deviation_analysis/batch_evaluate_sm4.py --gt_dir data/CADParser/gt_step --pred_dir runs/cadparser/stp --mode cad2cad --unit mm
```

See `runs/cadparser/stp/evaluation_summary.csv` and `evaluation_summary.json` for the output-level metrics (Table 1). Report timeouts and failed cases alongside the averages. Random sampling can affect results. To change the per-model evaluation limit from 300 to 600 seconds, append `--timeout 600` to the evaluation command.

For feature metrics (Table 2), append the following options to the same evaluation command.

```text
--enable_ev2 --ev2_dataset CADParser --ev2_gt_manifest evaluation_v2/gt_feature_manifest.csv --ev2_xlsx_root runs/cadparser/xlsx --ev2_out_dir runs/cadparser/ev2_eval
```

See the [evaluation guide](deviation_analysis/readme_eval.md) for other datasets. The [reference outputs](output/) are separate from newly generated files in `runs/`.

## 🧩 CloudCompare Plugin

[Download the Windows x64 plugin ZIP](https://github.com/zhuimeng00/RbRM/releases/download/cloudcompare-v0.4.0/RbRM-CloudCompare-0.4.0-win64-CC2.13.2.zip) · [Release notes and checksums](https://github.com/zhuimeng00/RbRM/releases/tag/cloudcompare-v0.4.0)

The **0.4.0 preview** uses the same `rbrm` environment as the paper CLI. Install the official CloudCompare 2.13.2 x64 build separately. Extract the entire plugin ZIP, open a Conda-enabled PowerShell in the extracted folder and adjust the executable path below.

```powershell
conda activate rbrm
$cc = 'C:\Program Files\CloudCompare\CloudCompare.exe'
.\Start-RbRM.ps1 -CloudCompareExe $cc -CheckOnly
.\Start-RbRM.ps1 -CloudCompareExe $cc
```

Select pre-segmented feature clouds and open the blue **R** action. The plugin ZIP includes its own source, sample inputs and a backend test. For paper metrics, use the benchmark commands above.

## 📊 Qualitative Results

Below are qualitative results on public CAD-derived benchmarks and real-world scan examples.

The results illustrate the capability of RbRM to reconstruct structured CAD solids while preserving engineering feature consistency and CAD-kernel compatibility.

![DeepCAD and CADParser Results](images/deepcad+cadparser.png)

![Real-Scan Results](images/scan.png)

## 📝 Citation

If you find this work or codebase helpful in your research, please consider citing our paper:

```bibtex
@article{chen2027rbrm,
  title   = {Robust {B-Rep} reverse modeling from feature-level point-cloud instances to {STEP}-compatible {CAD} solids},
  author  = {Chen, Mengji and Du, Jinsong and Xu, Min and Yan, Kerong and Yang, Xu and Sun, Honghao and Chen, Shuai},
  journal = {Advanced Engineering Informatics},
  year    = {2027},
  volume  = {78},
  pages   = {105505},
  doi     = {10.1016/j.aei.2026.105505}
}
```

---

For academic inquiries or commercial licensing requests, please feel free to contact the corresponding authors (`chenshuai@sia.cn`, `yangxu@sia.cn`).

## 📄 License

This project is released under the **MIT Non-Commercial License (MIT-NC)** — see [LICENSE](LICENSE) for details. Use is permitted for academic research, education, and personal non-commercial evaluation only; commercial use requires separate written authorization. Third-party datasets and dependencies retain their original upstream licenses, and the separate CloudCompare C++ plugin wrapper linking against CloudCompare (GPLv2+) remains GPL-compatible.

### Acknowledgements

We would like to thank and acknowledge referenced codes and datasets from:

1. ParseNet: https://github.com/Hippogriff/parsenet-codebase
2. ComplexGen: https://github.com/guohaoxiang/ComplexGen
3. Point2CAD: https://github.com/prs-eth/point2cad
4. DeepCAD: https://github.com/rundiwu/DeepCAD
5. CAD-Recode: https://github.com/filaPro/cad-recode
6. CADParser: https://drive.google.com/file/d/1CEgL22-dXunbmzAn5g2NetCwc1AFYiWk/view?usp=share_link
