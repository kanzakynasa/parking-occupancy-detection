# Parking Occupancy Detection: Hybrid OpenCV ROI & CNN

A lightweight computer vision and deep learning system for real-time parking slot occupancy detection from CCTV frames, comparing a **Custom 3-Block CNN** baseline against **Transfer Learning (MobileNetV2)** on the **PKLot Dataset**.

**Author:** Zaky Naufal Saleh (`2024071008`), Informatics Program, Universitas Pembangunan Jaya

---

## Overview

Instead of running heavy full-frame object detectors continuously on fixed surveillance cameras, this project uses a **Hybrid ROI + CNN** pipeline:

1. **Region of Interest (ROI) Extraction (OpenCV / PIL):** Crops each parking stall using bounding box coordinates `[x, y, w, h]`.
2. **Binary Slot Classification (PyTorch):** Classifies every 64x64 ROI patch as **`empty` (Available, green)** or **`occupied` (Occupied, red)** using two locally trained models:
   - **Custom CNN (Baseline):** 3 convolutional blocks (`32 -> 64 -> 128`) with BatchNorm, ReLU, MaxPool, Linear(`128`), and Dropout(`0.4`) (`1,142,658` parameters).
   - **MobileNetV2 (Transfer Learning):** ImageNet-pretrained backbone with a 2-class classification head (`2,226,434` parameters).
3. **Interactive Web Dashboard Prototype (FastAPI + HTML5 Canvas):** Runs batch ROI inference on real PKLot CCTV samples or user-uploaded parking lot images with interactive mouse-drawn ROI boxes, live side-by-side model comparison, and Dark/Light themes.

![Interactive Prototype Dashboard](outputs/visualizations/prototype_dashboard_ui.png)

---

## Dataset

- **Source:** [PKLot Dataset on Kaggle](https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset) (`ammarnassanalhajali/pklot-dataset`)
- **Format:** Full-frame 640x640 parking lot CCTV images with COCO JSON annotations (`_annotations.coco.json`) mapping `space-empty` (`category_id=1 -> 0`) and `space-occupied` (`category_id=2 -> 1`).
- **Zero-Leakage Split Statistics:**
  - `train/`: 8,691 full-frame images (497,856 ROI annotations) -> **16,000 stratified 64x64 ROI patches**
  - `valid/`: 2,483 full-frame images (143,316 ROI annotations) -> **4,000 stratified 64x64 ROI patches**
  - `test/`: 1,242 full-frame images (70,684 ROI annotations) -> **4,000 independent 64x64 ROI patches** (`2,000` empty, `2,000` occupied)
- **Training Augmentation:** `RandomHorizontalFlip(0.5) + ColorJitter(brightness=0.3, contrast=0.3, saturation=0.15)` (designed to improve robustness against bright sunlight overexposure and hard shadows).

Download the raw dataset automatically:

```bash
python scripts/download_dataset.py --output-dir data/pklot_raw
```

---

## Evaluation Results (Independent Test Set)

| Metric (4,000 ROI Test Patches) | Custom CNN (Baseline) | MobileNetV2 (Transfer Learning) |
|---|---:|---:|
| **Accuracy** | **97.28%** (`0.9728`) | **97.38%** (`0.9738`) |
| **Precision** | `0.9513` | `0.9553` |
| **Recall** | **`0.9965`** | `0.9940` |
| **F1-Score** | `0.9734` | **`0.9743`** |
| **ROC-AUC** | `0.9898` | **`0.9911`** |
| **Confusion Matrix (TN / FP / FN / TP)** | `1898` / `102` / `7` / `1993` | `1907` / `93` / `12` / `1988` |
| **Best Validation Accuracy (15 Epochs)** | `97.40%` (Epoch 15) | `97.58%` (Epoch 4) |
| **Full-Frame Benchmark (6 CCTV Samples)** | **99.41%** (~`512.5 ms`/frame) | **99.41%** (~`533.6 ms`/frame) |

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
