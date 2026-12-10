# DESIGN.md — Sistem Deteksi Okupansi Slot Parkir (Hybrid ROI + CNN)

## Unslop Direction
- **Product**: Dashboard pemantauan okupansi slot parkir berbasis kamera CCTV, pemotongan Region of Interest (OpenCV), dan klasifikasi CNN (Custom CNN & MobileNetV2) untuk demonstrasi dan evaluasi proyek akhir Deep Learning.
- **Character**: Tenang, presisi, teknis (instrumen ruang kontrol parkir).
- **World**: Ruang kontrol CCTV lalu lintas dan marka aspal parkir. Permukaan netral grafit tenang (dengan mode terang kertas teknis), garis tipis terukur, tanpa kilau atau gradien dekoratif.
- **Moments**:
  1. Kanvas citra CCTV full-frame yang membawa anotasi kotak hijau (kosong) dan merah (terisi) secara langsung.
  2. Galeri potongan patch ROI 64x64 per slot serta visualisasi kurva evaluasi di tab Evaluasi.
- **Signature**: Penomoran slot monospasi (`#01`..`#100`), titik status inferensi, dan keycap pintasan papan ketik (`R`, `C`, `Z`).

## Antislop Design Read & Dials
- Reading this as: Technical CCTV Parking Monitoring & Model Evaluation Dashboard for academic reviewers and parking operators, in a calm instrumentation language.
- Dial: `ENERGY 1 / RHYTHM 2 / MOTION 1`

## Decision Log (R-31)
- **Palette**: Ramp netral Graphite (Dark default untuk kenyamanan membaca foto CCTV terang; Light toggle penuh untuk lingkungan terang) agar warna hijau/merah hanya muncul pada status okupansi nyata.
- **Accent**: Tombol utama menggunakan kontras tinggi netral (off-white `#ededed` pada Dark, ink `#171717` pada Light) dan satu aksen biru kontrol (`#3b82f6` Dark / `#1d4ed8` Light) khusus untuk fokus keyboard, seleksi aktif, dan kotak editor ROI.
- **Typography**: `IBM Plex Sans` untuk keterbacaan antarmuka teknis yang netral, dipasangkan dengan `IBM Plex Mono` untuk angka tabular (`tabular-nums`), metrik evaluasi, dan latensi milidetik. Bobot 400 dan 500 (maks 600), seluruh label menggunakan sentence case.
- **Layout & Rhythm**: Shell aplikasi penuh (sidebar konfigurasi 276px + area kerja utama cair maks 1480px), strip metrik ringkas di atas satu kanvas CCTV dominan (rasio jelas antara metrik dan visual utama), diikuti galeri patch ROI dan tab evaluasi terpisah.
- **Spacing & Radius**: Grid ketat kelipatan 4px (4, 8, 12, 16, 20, 24, 32). Radius bersarang konsisten: panel/kartu `12px`, kontrol/input/tombol `8px`, tag/keycap `6px`.
- **Icons**: Ikon garis SVG seragam (16px, stroke 1.5, warna peran teks sekunder/muted) hanya pada kontrol yang memperjelas tindakan.
- **Motion**: Transisi cepat `150ms` dengan kurva tunggal `cubic-bezier(0.22, 1, 0.36, 1)` hanya pada properti `color`, `background-color`, `border-color`, `opacity`, dan `transform`. Tanpa animasi melingkar atau pantulan.
