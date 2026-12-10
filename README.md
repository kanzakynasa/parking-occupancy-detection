# Sistem Deteksi Okupansi Slot Parkir — Hybrid ROI (OpenCV) & CNN

Proyek Akhir Deep Learning (INF315) — Program Studi Informatika, Universitas Pembangunan Jaya.  
**Disusun oleh:** Zaky Naufal Saleh (`2024071008`)

---

## Ringkasan Proyek

Sistem ini memantau ketersediaan slot parkir secara otomatis dari citra kamera pengawas (CCTV) menggunakan pendekatan **Hybrid Computer Vision & Deep Learning**:
1. **Region of Interest (ROI) Extraction (OpenCV / PIL)** memotong area setiap slot parkir berdasarkan koordinat `[x, y, w, h]`.
2. **Klasifikasi Biner Deep Learning (PyTorch)** menentukan status setiap slot menjadi **`empty` (Kosong — Hijau)** atau **`occupied` (Terisi — Merah)** menggunakan dua arsitektur yang dibandingkan:
   - **Custom CNN (Baseline)**: 3 blok konvolusi (`32 -> 64 -> 128`) + BatchNorm + ReLU + MaxPool + Linear(`128`) + Dropout(`0.4`) (1,142,658 parameter).
   - **MobileNetV2 (Transfer Learning)**: Bobot awal pretrained ImageNet dengan lapisan klasifikasi akhir 2 kelas (2,226,434 parameter).

---

## Dataset

- **Sumber Dataset**: [PKLot Dataset — Kaggle](https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset) (`ammarnassanalhajali/pklot-dataset`)
- **Format**: Citra full-frame area parkir (`640x640`) beserta anotasi COCO JSON (`_annotations.coco.json`) dengan kategori `space-empty` (`1 -> 0`) dan `space-occupied` (`2 -> 1`).
- **Statistik Split**:
  - `train/`: 8.691 citra full-frame (497.856 anotasi ROI) — sampel latih terstratifikasi: **16,000 patch ROI (64×64)**
  - `valid/`: 2.483 citra full-frame (143.316 anotasi ROI) — sampel validasi: **4,000 patch ROI (64×64)**
  - `test/`: 1.242 citra full-frame (70.684 anotasi ROI) — sampel uji independen: **4,000 patch ROI (64×64)** (`2,000` Empty, `2,000` Occupied)
- **Augmentasi Data Latih**: `RandomHorizontalFlip(0.5) + ColorJitter(brightness=0.3, contrast=0.3, saturation=0.15)`

Untuk mengunduh dataset secara otomatis:
```bash
python scripts/download_dataset.py --output-dir data/pklot_raw
```

---

## Hasil Evaluasi Akhir (Test Set Independen)

| Metrik Evaluasi | Custom CNN (Baseline) | MobileNetV2 (Transfer Learning) |
|---|---|---|
| **Accuracy** | **97.28%** (0.9728) | **97.38%** (0.9738) |
| **Precision** | 0.9513 | 0.9553 |
| **Recall** | 0.9965 | 0.9940 |
| **F1-Score** | 0.9734 | 0.9743 |
| **ROC-AUC** | 0.9898 | 0.9911 |
| **Confusion Matrix (TN / FP / FN / TP)** | 1898 / 102 / 7 / 1993 | 1907 / 93 / 12 / 1988 |
| **Best Validation Accuracy** | 97.40% (Epoch 15) | 97.58% (Epoch 4) |

Visualisasi hasil lengkap tersedia di `outputs/visualizations/`:
- `kurva_pelatihan.png` — Kurva Training & Validation Loss/Accuracy (15 Epoch)
- `confusion_matrix_custom_cnn.png` & `confusion_matrix_mobilenetv2.png`
- `roc_curve_comparison.png` — Perbandingan Kurva ROC-AUC
- `error_analysis_custom_cnn.png` & `error_analysis_mobilenetv2.png` — Sampel ROI salah prediksi
- `roi_dashboard_demo.png` — Hasil deteksi okupansi ROI pada citra CCTV full-frame

---

## Struktur Repository

```text
parking-occupancy-detection/
├── app.py                              # Prototype Web Dashboard Interaktif (FastAPI + OpenCV)
├── run_demo.bat                        # Launcher 1-klik di Windows
├── requirements.txt                    # Dependensi Python
├── PANDUAN_VIDEO_DEMONSTRASI.md        # Skrip panduan rekaman video demo
├── src/
│   ├── models.py                       # Arsitektur CustomCNN & MobileNetV2
│   ├── dataset.py                      # Loader & ekstraktor ROI dari COCO JSON PKLot
│   ├── train.py                        # Pipeline pelatihan lokal + checkpointing
│   ├── evaluate.py                     # Evaluasi metrik & generator visualisasi
│   └── roi_detector.py                 # Modul OpenCV ROI + batch inference PyTorch
├── scripts/
│   ├── download_dataset.py             # Unduh otomatis PKLot Dataset dari Kaggle
│   ├── upgrade_report_uas.py           # Generator Laporan Akhir UAS (.docx & .pdf)
│   └── generate_readme.py              # Sinkronisasi metrik README
├── web/
│   └── index.html                      # Antarmuka Prototype Dashboard + Editor ROI Canvas
├── data/samples/                       # 6 sampel nyata CCTV PKLot + koordinat ROI
├── models/
│   ├── best_custom_cnn.pth             # Bobot terbaik Custom CNN hasil training lokal
│   └── best_mobilenet_parking.pth      # Bobot terbaik MobileNetV2 hasil training lokal
├── outputs/                            # Log evaluasi, metrik JSON, dan visualisasi PNG
└── notebooks/
    └── Proyek_Deep_Learning_UAS.ipynb  # Notebook reproducible
```

---

## Cara Menjalankan

### 1. Instalasi Dependensi
```bash
pip install -r requirements.txt
```

### 2. Menjalankan Prototype Web Dashboard Interaktif
Klik dua kali **`run_demo.bat`** di Windows, atau jalankan melalui terminal:
```bash
python app.py
```
Buka **`http://127.0.0.1:8000`** di browser. Fitur prototype meliputi:
- **Mode Sampel CCTV PKLot**: Pilih 6 citra kamera parkir nyata lengkap dengan koordinat ROI & ground truth.
- **Mode Upload & Editor ROI Interaktif**: Unggah foto area parkir sendiri dan gambar kotak ROI langsung memakai mouse pada kanvas.
- **Pemilihan Model & Perbandingan Live**: Bandingkan hasil dan kecepatan inferensi Custom CNN vs MobileNetV2 berdampingan.
- **Tab Evaluasi & Visualisasi**: Menampilkan tabel metrik akhir, kurva pelatihan, confusion matrix, ROC-AUC, dan error analysis.

### 3. Melatih Ulang & Mengevaluasi Model Secara Lokal
```bash
python scripts/download_dataset.py --output-dir data/pklot_raw
python -m src.train --data-dir data/pklot_raw/extracted --models-dir models --outputs-dir outputs --epochs 15
python -m src.evaluate --data-dir data/pklot_raw/extracted --models-dir models --outputs-dir outputs --samples-dir data/samples
```

---

## Tautan Terkait
- **Video Presentasi UTS (YouTube)**: https://youtu.be/LI5Yxj6auio
- **Dataset Kaggle**: https://www.kaggle.com/datasets/ammarnassanalhajali/pklot-dataset
