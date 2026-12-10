# Panduan Rekaman Video Demonstrasi Prototype (2–3 Menit)

Karena video presentasi materi sudah ada di UTS (`https://youtu.be/LI5Yxj6auio`), video demonstrasi akhir cukup fokus menunjukkan **aplikasi prototype berjalan nyata secara langsung** menggunakan model hasil training lokal (`best_custom_cnn.pth` dan `best_mobilenet_parking.pth`).

---

## Persiapan Sebelum Rekam (OBS / Screen Recorder Windows `Win + Alt + R`)

1. Buka folder `Proyek Akhir/parking-occupancy-detection/`.
2. Klik dua kali **`run_demo.bat`** (atau jalankan `python app.py` di terminal).
3. Browser akan otomatis terbuka ke **`http://127.0.0.1:8000`**.
4. Pastikan jendela browser penuh (*maximized*) agar tampilan dashboard jelas.

---

## Alur & Narasi Singkat (Total ~2,5 Menit)

### 1. Pembukaan & Pengenalan Sistem (0:00 – 0:25)
- **Tampilan**: Halaman utama Dashboard (`Tab Prototype Demo ROI`).
- **Narasi**:
  > "Halo, saya Zaky Naufal Saleh (NIM 2024071008). Berikut adalah video demonstrasi prototipe akhir proyek Deep Learning *Sistem Deteksi Okupansi Slot Parkir* berbasis pendekatan Hybrid OpenCV ROI dan CNN menggunakan dataset PKLot Kaggle."

### 2. Demo 1 — Deteksi Otomatis pada Sampel CCTV PKLot (0:25 – 1:05)
- **Aksi**:
  1. Pilih sampel dengan okupansi sedang/padat pada dropdown **Pilih Sampel Kamera Parkir** (kotak ROI biru akan muncul otomatis).
  2. Pilih model **Custom CNN**, lalu klik **"Jalankan Deteksi Okupansi"**.
  3. Tunjukkan hasil kotak **Hijau (Empty / Kosong)** dan **Merah (Occupied / Terisi)**, kartu KPI (**Total Slot**, **Tersedia**, **Terisi**, **Okupansi %**, **Akurasi vs Ground Truth**, dan **Waktu Inferensi ms**).
  4. Scroll sebentar ke bawah untuk memperlihatkan **Detail Prediksi Per Slot (Potongan ROI 64×64)** beserta skor confidence masing-masing slot.

### 3. Demo 2 — Perbandingan Langsung Custom CNN vs MobileNetV2 (1:05 – 1:35)
- **Aksi**:
  1. Ganti ke sampel kamera parkir lain (misalnya kondisi padat/pencahayaan berbeda).
  2. Klik tombol **"Bandingkan Custom CNN vs MobileNetV2"**.
  3. Tunjukkan hasil kedua model secara berdampingan (perbandingan jumlah slot kosong/terisi, akurasi vs Ground Truth, dan kecepatan inferensi dalam milidetik).

### 4. Demo 3 — Mode Upload Foto & Gambar ROI Interaktif (1:35 – 2:10)
- **Aksi**:
  1. Klik mode **"Upload & Gambar ROI"**.
  2. Upload salah satu foto lahan parkir (bisa pakai salah satu file di `data/samples/` atau foto parkir lainnya).
  3. Klik & tarik mouse di atas gambar untuk menggambar 3–5 kotak ROI slot parkir (campuran slot kosong dan terisi mobil).
  4. Klik **"Jalankan Deteksi Okupansi"** dan tunjukkan sistem langsung mengklasifikasikan kotak yang baru digambar menjadi hijau/merah.

### 5. Penutup — Tab Evaluasi & Visualisasi Model (2:10 – 2:35)
- **Aksi**:
  1. Klik tab **"Evaluasi & Visualisasi Model"** di kanan atas.
  2. Tunjukkan tabel metrik evaluasi akhir, **Kurva Pelatihan**, **Confusion Matrix**, **Kurva ROC-AUC**, **Error Analysis**, dan **Visualisasi ROI Full-Frame**.
- **Narasi**:
  > "Seluruh kode sumber, model hasil training lokal, visualisasi evaluasi, dan prototipe web ini telah terintegrasi di repository proyek. Terima kasih."
