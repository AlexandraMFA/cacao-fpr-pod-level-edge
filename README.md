# Pod-Level Evaluation and Edge Quantization of Lightweight YOLO Detectors for Early Frosty Pod Rot in Cacao

Code, data splits, predictions and results for the article

> A. M. Flores, K. Ortega-Chávez, V. J. Huilca, and S. E. Cárdenas Sánchez, "Pod-Level Evaluation and Edge Quantization of Lightweight YOLO Detectors for Early Frosty Pod Rot in Cacao," *IEEE Access*, under review.

The study compares YOLOv8n, YOLO11n and YOLO26n (three seeds each) for stage-wise detection of frosty pod rot (moniliasis, *Moniliophthora roreri*) on the public **CocoaMoniliaDataSet**. It asks two questions:

1. **How much does a random image-level split inflate accuracy?** The photographs are first grouped by pod. The models are then trained and tested under a pod-level split and under a conventional random split.
2. **Can the detectors be quantized to INT8 for a Raspberry Pi 4B without losing the early stage?** This uses NCNN FP32, FP16 and INT8 with calibration controls, and both accuracy and latency are measured on the device.

Main results (pycocotools, 95% hierarchical bootstrap over seeds and images; details in the article):

| | YOLOv8n | YOLO11n | YOLO26n |
|---|---|---|---|
| mAP50-95 (h0–m3), pod-level split | 0.826 | 0.804 | 0.790 |
| mAP50-95 (h0–m3), random split | 0.915 | 0.922 | 0.917 |
| Standard INT8 on Raspberry Pi 4B, loss vs. FP32 | −0.493 | −0.441 | −0.067 |
| INT8 with the DFL layer kept in floating point, loss vs. FP32 | −0.002 | −0.018 | — |
| Median latency on Raspberry Pi 4B, FP32 → INT8 with DFL (v8n) or head (11n, 26n) kept in float (ms) | 421 → 344 | 416 → 347 | 398 → 332 |

Stages: `h0` healthy · `m1` humps (earliest visible stage) · `m2` brown/oily spot · `m3` sporulation (`m4` is present in the dataset but not scored).

---

## Repository structure

The layout mirrors the working folder, so every script runs without changes.

```
.
├── README.md, LICENSE, CITATION.cff, requirements.txt, environment.yml
├── scripts/                         dataset preparation, pod grouping, pod-level split, training
│   ├── common.py                    shared utilities (paths, YOLO labels, EXIF, perceptual hash)
│   ├── 00_check_env.py              checks Python, PyTorch, CUDA and Ultralytics
│   ├── 01_prepare_dataset.py        converts CocoaMoniliaDataSet to YOLO format and removes duplicates
│   ├── 02_audit_groups.py           groups photographs into pods (perceptual hash + EXIF time)
│   ├── 03_make_grouped_split.py     70/15/15 pod-level split
│   └── 04_train.py                  training (3 models × 3 seeds)
├── E1_parte1_yolov8n.bat ...        Windows launchers for pod-level training (one per model)
├── data/
│   ├── official/groups.csv          image → pod group (913 groups)
│   ├── official/inventory.csv       image inventory (boxes, classes, EXIF time, device, size)
│   └── grouped_s0/manifest.csv      image → group → subset of the pod-level split (+ split_stats.json)
├── results/runs.jsonl               training records of the pod-level runs
├── runs/train/*grouped*/            results.csv and args.yaml of the 9 pod-level runs
└── PAPER/
    ├── scripts/                     experiments of the article (see below)
    ├── *.bat, run_quant_pi.sh       launchers (Windows laptop / Raspberry Pi)
    ├── results/                     all tables (CSV), summaries (Markdown), on-device predictions
    └── runs/
        ├── train/*random*/          results.csv and args.yaml of the 9 random-split runs
        └── eval_coco/<split>/<run>/predictions.json   test-set predictions of all 18 runs (COCO format)
```

| Script | Purpose |
|---|---|
| `PAPER/scripts/a1_make_random_split.py` | Random image-level 70/15/15 split; flags test images whose group also appears in training |
| `PAPER/scripts/a_train.py` | Trains the three models on the random split with the same settings as the pod-level runs |
| `PAPER/scripts/a2_eval_subsets.py`, `a3_summarize.py` | Leaked vs. clean test subsets, two-way ANOVA, validation vs. test |
| `PAPER/scripts/b1_eval_coco.py`, `coco_boot.py` | Reference evaluation with pycocotools and exact image bootstrap |
| `PAPER/scripts/b2_hier_boot.py` | Hierarchical bootstrap (seeds + images): CIs, model differences, split gap |
| `PAPER/scripts/c1_build_quant_kit.py` | NCNN FP32/FP16 export and INT8 calibration (incl. DFL-kept and head-kept controls) |
| `PAPER/scripts/c2_quant_bench.py` | On-device accuracy and latency (NCNN only, no PyTorch) |
| `PAPER/scripts/c3_eval_quant.py` | pycocotools evaluation of all quantized variants; loss vs. FP32 |
| `PAPER/scripts/d1_background_probe.py` | Background probe (pod-only / background-only / geometry-only classifiers; masked images) |
| `PAPER/scripts/f2_fig_leak.py` | Figure with photographs of the same pod split across training and test |

Comments, launchers and the result summaries (`resumen_*.md`) are in Spanish. The CSV tables are language-neutral.

---

## Requirements

- **Training and evaluation:** Windows 10/11 laptop with an NVIDIA GeForce RTX 3060 Laptop GPU, AMD Ryzen 7 5800H and 16 GB RAM. Software: Python 3.11.18, PyTorch 2.14.1 + CUDA 12.6 (cuDNN 9.10.2), Ultralytics 8.4.208. Other operating systems work if you run the Python commands directly instead of the `.bat` launchers.
- **Edge device:** Raspberry Pi 4 Model B (8 GB) with 64-bit Raspberry Pi OS (Linux 6.1, aarch64), Python `ncnn` 1.0.20261020 and OpenCV 4.6.
- **INT8 tools:** `ncnn2table` and `ncnn2int8` from the NCNN release 20261020 (`ncnn-20261020-windows-vs2022.zip`, https://github.com/Tencent/ncnn/releases), extracted into `PAPER/tools/ncnn/`.

```bat
conda env create -f environment.yml
conda activate moniliasis
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu126
pip install -r requirements.txt
python scripts\00_check_env.py
```

## Dataset

The images are **not** included. Download CocoaMoniliaDataSet from Zenodo (doi:[10.5281/zenodo.17716661](https://doi.org/10.5281/zenodo.17716661)) and extract it to `data/raw/CocoaMoniliaDataSet/`.

Dataset article: J. Alvarado *et al.*, "CocoaMoniliaDataSet: A cocoa pod dataset to detect and classify *Moniliophthora roreri*," *Data in Brief*, vol. 64, 112447, 2026, doi:[10.1016/j.dib.2025.112447](https://doi.org/10.1016/j.dib.2025.112447).

---

## Reproducing the experiments

Each step resumes where it stopped if it is interrupted. Approximate times are for the hardware listed above.

1. **Prepare the data, group by pod and build the pod-level split.**
   ```bat
   python scripts\01_prepare_dataset.py
   python scripts\02_audit_groups.py --thr 10 --time-window 30
   python scripts\03_make_grouped_split.py --seed 0
   ```
   The included `data/official/groups.csv` and `data/grouped_s0/manifest.csv` let you check that you get the same groups and split: 1,913 images, 913 groups, and 1,336 / 289 / 288 images.

2. **Train on the pod-level split** (9 runs): `E1_parte1_yolov8n.bat`, `E1_parte2_yolo11n.bat`, `E1_parte3_yolo26n.bat`. Each one runs `python scripts\04_train.py --suite E1 --models <model>.pt --seeds 0 1 2`.

3. **Random split and leakage analysis** (9 runs, about 9 h): `PAPER\EXP_A_fuga.bat`

4. **pycocotools evaluation and hierarchical bootstrap** (15–30 min): `PAPER\EVAL_COCO.bat`

5. **Background probe** (30–40 min): `PAPER\BG_PROBE.bat`

6. **NCNN quantization.**
   1. On the laptop, run `PAPER\EDGE_Q_laptop.bat`. It exports the models, builds `PAPER\edge_quant_kit` and measures accuracy on x86.
   2. Copy `PAPER\edge_quant_kit` to the Raspberry Pi and run `bash run_quant_pi.sh`, which takes 2–3 h. Use the official 5.1 V / 3 A power supply and check that `vcgencmd get_throttled` reports `0x0`.
   3. Copy `results/RPi4B` from the Pi to `PAPER\results\edge_quant\RPi4B` and run `PAPER\EDGE_Q_eval.bat`.

7. **Leakage example figure:** `PAPER\FIG_FUGA.bat --groups g00665 g00539`

All outputs from these steps are already included under `PAPER/results/`, so the tables of the article can be checked without re-running anything.

## Pre-trained models

The trained weights are attached to the GitHub **Release** of this repository, not committed to git:
- `yolov8n_podlevel_s0_best.pt`: YOLOv8n trained on the pod-level split, seed 0 (PyTorch).
- `yolov8n_podlevel_s0_ncnn_fp32.zip`: the same model exported to NCNN FP32.
- `yolov8n_podlevel_s0_ncnn_int8_dfl-float.zip`: NCNN INT8 with the DFL layer kept in floating point. This is the variant recommended for the Raspberry Pi 4B.

## A note on the pod groups

Pods were grouped by linking two photographs when their 64-bit difference hashes (also compared mirrored) differed by at most 10 bits, or when they were taken with the same camera model, carried the same set of labels and had EXIF times at most 30 s apart (`scripts/02_audit_groups.py`). A visual check showed that most groups contain a single pod. Some groups also contain neighboring pods photographed in quick succession. This makes the pod-level split slightly stricter than a one-pod-per-group split, and it means that the leaked fraction of the random test set (64.9%) is an upper bound on leakage from the very same pod. See the Limitations section of the article.

## License

- **Code:** GNU AGPL-3.0, the same license as [Ultralytics](https://github.com/ultralytics/ultralytics), on which training depends. The trained weights derive from Ultralytics pretrained models and are subject to the same license.
- **Splits, tables and predictions** (`data/`, `results/`, `PAPER/results/`, `PAPER/runs/`): CC BY 4.0.
- **CocoaMoniliaDataSet:** CC BY 4.0, owned by its authors; not redistributed here.

## Citation

If you use this repository, please cite the article (see `CITATION.cff`) and the dataset.

```bibtex
@article{podlevel_fpr_2026,
  author  = {Flores, Alexandra Macarena and Ortega-Ch{\'a}vez, Kevin and Huilca, V{\'i}ctor Jos{\'e} and C{\'a}rdenas S{\'a}nchez, Silvia Elizabeth},
  title   = {Pod-Level Evaluation and Edge Quantization of Lightweight YOLO Detectors for Early Frosty Pod Rot in Cacao},
  journal = {IEEE Access},
  year    = {2026},
  note    = {Under review}
}
```
