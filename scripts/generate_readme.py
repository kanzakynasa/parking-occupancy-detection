"""Generate English README.md for the public repository using verified metrics."""

from __future__ import annotations

import json
from pathlib import Path

REPO_DIR = Path(__file__).resolve().parents[1]


def main() -> None:
    metrics = json.loads((REPO_DIR / "outputs" / "metrics_summary.json").read_text(encoding="utf-8"))
    history = json.loads((REPO_DIR / "outputs" / "training_history.json").read_text(encoding="utf-8"))

    mc = metrics["custom_cnn"]
    mm = metrics["mobilenetv2"]
    hc = history["custom_cnn"]
    hm = history["mobilenetv2"]
    ts = metrics["test_set"]
    cfg = history["config"]

    bench_cnn = metrics["full_frame_sample_benchmark"]["custom_cnn"]
    bench_mob = metrics["full_frame_sample_benchmark"]["mobilenetv2"]
    avg_acc_cnn = sum(x["gt_accuracy"] for x in bench_cnn) / len(bench_cnn)
    avg_ms_cnn = sum(x["inference_ms"] for x in bench_cnn) / len(bench_cnn)
    avg_acc_mob = sum(x["gt_accuracy"] for x in bench_mob) / len(bench_mob)
    avg_ms_mob = sum(x["inference_ms"] for x in bench_mob) / len(bench_mob)

    readme = f"""# Parking Occupancy Detection: Hybrid OpenCV ROI & CNN

A lightweight computer vision and deep learning system for real-time parking slot occupancy detection from CCTV frames, comparing a **Custom 3-Block CNN** baseline against **Transfer Learning (MobileNetV2)** on the **PKLot Dataset**.

**Author:** Zaky Naufal Saleh (`2024071008`), Informatics Program, Universitas Pembangunan Jaya

---

## Overview

Instead of running heavy full-frame object detectors continuously on fixed surveillance cameras, this project uses a **Hybrid ROI + CNN** pipeline:

1. **Region of Interest (ROI) Extraction (OpenCV / PIL):** Crops each parking stall using bounding box coordinates `[x, y, w, h]`.
2. **Binary Slot Classification (PyTorch):** Classifies every 64x64 ROI patch as **`empty` (Available, green)** or **`occupied` (Occupied, red)** using two locally trained models:
   - **Custom CNN (Baseline):** 3 convolutional blocks (`32 -> 64 -> 128`) with BatchNorm, ReLU, MaxPool, Linear(`128`), and Dropout(`0.4`) (`{hc['num_parameters']:,}` parameters).
   - **MobileNetV2 (Transfer Learning):** ImageNet-pretrained backbone with a 2-class classification head (`{hm['num_parameters']:,}` parameters).
3. **Interactive Web Dashboard Prototype (FastAPI + HTML5 Canvas):** Runs batch ROI inference on real PKLot CCTV samples or user-uploaded parking lot images with interactive mouse-drawn ROI boxes, live side-by-side model comparison, and Dark/Light themes.

![Interactive Prototype Dashboard](outputs/visualizations/prototype_dashboard_ui.png)

---

## Dataset

- **Source:** [PKLot Dataset on Kaggle](https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset) (`ammarnassanalhajali/pklot-dataset`)
- **Format:** Full-frame 640x640 parking lot CCTV images with COCO JSON annotations (`_annotations.coco.json`) mapping `space-empty` (`category_id=1 -> 0`) and `space-occupied` (`category_id=2 -> 1`).
- **Zero-Leakage Split Statistics:**
  - `train/`: 8,691 full-frame images (497,856 ROI annotations) -> **{cfg['train_patches']:,} stratified 64x64 ROI patches**
  - `valid/`: 2,483 full-frame images (143,316 ROI annotations) -> **{cfg['valid_patches']:,} stratified 64x64 ROI patches**
  - `test/`: 1,242 full-frame images (70,684 ROI annotations) -> **{ts['evaluated_roi_patches']:,} independent 64x64 ROI patches** (`{ts['empty_patches']:,}` empty, `{ts['occupied_patches']:,}` occupied)
- **Training Augmentation:** `{cfg['train_augmentation']}` (designed to improve robustness against bright sunlight overexposure and hard shadows).

Download the raw dataset automatically:

```bash
python scripts/download_dataset.py --output-dir data/pklot_raw
```

---

## Evaluation Results (Independent Test Set)

| Metric (4,000 ROI Test Patches) | Custom CNN (Baseline) | MobileNetV2 (Transfer Learning) |
|---|---:|---:|
| **Accuracy** | **{mc['accuracy']*100:.2f}%** (`{mc['accuracy']:.4f}`) | **{mm['accuracy']*100:.2f}%** (`{mm['accuracy']:.4f}`) |
| **Precision** | `{mc['precision']:.4f}` | `{mm['precision']:.4f}` |
| **Recall** | **`{mc['recall']:.4f}`** | `{mm['recall']:.4f}` |
| **F1-Score** | `{mc['f1_score']:.4f}` | **`{mm['f1_score']:.4f}`** |
| **ROC-AUC** | `{mc['roc_auc']:.4f}` | **`{mm['roc_auc']:.4f}`** |
| **Confusion Matrix (TN / FP / FN / TP)** | `{mc['confusion_matrix']['tn']}` / `{mc['confusion_matrix']['fp']}` / `{mc['confusion_matrix']['fn']}` / `{mc['confusion_matrix']['tp']}` | `{mm['confusion_matrix']['tn']}` / `{mm['confusion_matrix']['fp']}` / `{mm['confusion_matrix']['fn']}` / `{mm['confusion_matrix']['tp']}` |
| **Best Validation Accuracy (15 Epochs)** | `{hc['best_val_acc']*100:.2f}%` (Epoch {hc['best_epoch']}) | `{hm['best_val_acc']*100:.2f}%` (Epoch {hm['best_epoch']}) |
| **Full-Frame Benchmark (6 CCTV Samples)** | **{avg_acc_cnn:.2f}%** (~`{avg_ms_cnn:.1f} ms`/frame) | **{avg_acc_mob:.2f}%** (~`{avg_ms_mob:.1f} ms`/frame) |

All generated visualizations are stored in `outputs/visualizations/`:

- `kurva_pelatihan.png`: Training & validation loss/accuracy curves across 15 epochs
- `roc_curve_comparison.png`: ROC-AUC comparison curve
- `confusion_matrix_custom_cnn.png` & `confusion_matrix_mobilenetv2.png`
- `error_analysis_custom_cnn.png` & `error_analysis_mobilenetv2.png`: Misclassified 64x64 ROI patches
- `roi_dashboard_demo.png`: Full-frame CCTV ROI detection showcase
- `prototype_dashboard_ui.png`: Live interactive web dashboard screenshot

---

## Repository Structure

```text
parking-occupancy-detection/
├── app.py                                 # FastAPI web prototype backend
├── run_demo.bat                           # One-click Windows launcher
├── requirements.txt                       # Python dependencies
├── DESIGN.md                              # UI/UX design direction and decision log
├── DEMO_VIDEO_GUIDE.md                    # Step-by-step walkthrough for recording a demo video
├── src/
│   ├── models.py                          # CustomCNN & MobileNetV2 definitions
│   ├── dataset.py                         # PKLot COCO ROI-crop dataset loader
│   ├── train.py                           # Local training & checkpointing script
│   ├── evaluate.py                        # Independent test evaluation & visualization generator
│   └── roi_detector.py                    # OpenCV ROI cropping & PyTorch batch inference
├── scripts/
│   ├── download_dataset.py                # Automated Kaggle PKLot downloader
│   └── generate_readme.py                 # Syncs verified metrics into README.md
├── web/
│   └── index.html                         # Interactive dashboard UI (Dark/Light, ROI Canvas Editor)
├── data/samples/                          # 6 curated PKLot CCTV samples + ROI manifest
├── models/
│   ├── best_custom_cnn.pth                # Locally trained Custom CNN weights
│   └── best_mobilenet_parking.pth         # Locally trained MobileNetV2 weights
├── outputs/                               # Metrics JSON, evaluation logs, and visualizations
└── notebooks/
    └── parking_occupancy_detection.ipynb  # Reproducible end-to-end Jupyter notebook
```

---

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Launch the Interactive Web Prototype

Double-click **`run_demo.bat`** on Windows, or run:

```bash
python app.py
```

Open **`http://127.0.0.1:8000`** in your browser. Features include:

- **CCTV Sample Mode:** Pick from 6 real PKLot CCTV frames with preloaded ROI annotations and ground truth comparison.
- **Upload & Interactive ROI Editor:** Upload any parking lot photo, draw slot bounding boxes directly on the canvas with your mouse, and run live classification.
- **Side-by-Side Comparison:** Compare Custom CNN and MobileNetV2 predictions and inference latency on the exact same frame (`R` to detect, `C` to compare, `Z` to undo ROI, `Esc` to close modals).
- **Model Evaluation Tab:** Inspect verified metrics, training curves, confusion matrices, ROC curves, and error analysis charts.

### 3. Train & Evaluate Locally from Scratch

```bash
python scripts/download_dataset.py --output-dir data/pklot_raw
python -m src.train --data-dir data/pklot_raw/extracted --models-dir models --outputs-dir outputs --epochs 15
python -m src.evaluate --data-dir data/pklot_raw/extracted --models-dir models --outputs-dir outputs --samples-dir data/samples
```

---

## Links

- **Dataset (Kaggle):** https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset
- **Presentation Video (YouTube):** https://youtu.be/LI5Yxj6auio
"""
    (REPO_DIR / "README.md").write_text(readme, encoding="utf-8")
    print("English README.md generated successfully.")


if __name__ == "__main__":
    main()
