# Hipotesis Eksperimen — Tugas CPMK 4 (Computational Photography)

- **Nama:** Kayla Riza Putri Irjayanto
- **NRP:** `5054241028` (`D3 = 0`, `D2 = 2`, `D1 = 8`)
- **Track:** **Track I — Image Inpainting** (`D1 = 8`, genap)
- **Metode Wajib:**
  1. **Telea** (`cv2.INPAINT_TELEA`) — baseline klasik berbasis *Fast Marching Method* (FMM)
  2. **LaMa** (*Large Mask Inpainting*, pretrained `big-lama`) — baseline *deep learning* berbasis *Fast Fourier Convolution* (FFC)
  3. **Patch-Based SSD** (implementasi sendiri, pencarian patch *Sum of Squared Differences* + pengisian prioritas dari tepi ke dalam ala Criminisi) — metode ketiga (`D2 = 2 → 2 mod 3 = 2`)
- **Variasi Eksperimen:** Mask persegi dengan rasio luas **10%**, **25%**, dan **40%** (`D3 = 0 → 0 mod 3 = 0`)
- **Tanggal Penulisan (Pra-Eksperimen):** 15 Desember 2026

> Dokumen ini ditulis dan di-commit **sebelum** pengambilan data eksperimen dijalankan, sesuai ketentuan bukti proses CPMK 4.

---

## 1. Hipotesis Perbandingan Antar Metode

| ID | Pernyataan Hipotesis | Metode yang Diprediksi Unggul | Kondisi / Skenario | Landasan Teori |
|---|---|---|---|---|
| **H1** | Pada mask persegi ukuran **sedang hingga besar (25% dan 40%)**, **LaMa** akan memperoleh kualitas rekonstruksi terbaik pada metrik **LPIPS** (paling rendah) maupun **SSIM/PSNR** rata-rata dibandingkan Telea dan Patch-Based SSD. | **LaMa** | Rasio mask 25% dan 40%, terutama pada foto yang memotong struktur global (garis tepi bangunan, jendela, tangga). | Arsitektur *Fast Fourier Convolution* (FFC) pada LaMa memberikan *receptive field* seluas seluruh citra sejak lapisan awal, sementara *High Receptive Field Perceptual Loss* + *adversarial loss* (PatchGAN) mendorong rekonstruksi struktur global yang tajam, menghindari *blur* akibat *loss* L2 murni. |
| **H2** | **Telea (`cv2.INPAINT_TELEA`)** akan mengalami penurunan tajam (degradasi PSNR/SSIM dan lonjakan LPIPS) saat rasio mask meningkat dari 10% → 25% → 40%, menghasilkan area tengah yang **kabur (*blur*)** dan **color bleeding**. | Terlemah di 25%–40%; masih cukup kompetitif di **10% pada latar halus/polos** | Semua rasio mask, paling parah di 25% dan 40% pada wilayah bertekstur & berstruktur. | Telea bekerja secara lokal menggunakan *Fast Marching Method* dengan rata-rata berbobot dari tetangga piksel tervalidasi (pendekatan orde pertama berbasis gradien). Tanpa mekanisme sintesis tekstur atau pemahaman semantik, informasi frekuensi tinggi hilang (*low-pass diffusion blur*) semakin jauh dari batas mask. |
| **H3** | **Patch-Based SSD** akan mengungguli Telea secara signifikan pada **wilayah bertekstur repetitif** (rumput, bata, kain bermotif) — bahkan berpotensi menyaingi atau melampaui LaMa secara lokal pada tekstur periodik ukuran 10% — namun akan gagal (*patch mismatch*, pengulangan tidak wajar, atau patah struktur) pada **mask 40% yang memotong struktur unik/perspektif**. | **Patch-Based SSD** (vs Telea di tekstur); kalah dari **LaMa** di struktur besar 40% | Mask 10%–25% di wilayah tekstur stasioner vs. mask 40% memotong struktur. | Pencarian exemplar dengan SSD menyalin tekstur asli secara *verbatim* dari area valid, sehingga mempertahankan ketajaman frekuensi tinggi. Pengisian prioritas $P(p) = C(p) \cdot D(p)$ memperpanjang *isophote* (garis struktur) terlebih dahulu. Namun, jika patch cocok tidak tersedia (misal objek unik hilang 40% atau perspektif berubah), SSD terpaksa menyalin patch terdekat yang salah secara semantik (*ghosting* / *seam*). |
| **H4** | **Evaluasi metrik di wilayah mask** akan menunjukkan selisih performa yang jauh lebih kontras antar metode dibanding evaluasi **seluruh citra**; selain itu, **LPIPS** akan lebih konsisten dengan penilaian subyektif manusia (≥ 5 responden) dibanding **PSNR**. | Metrik wilayah mask + **LPIPS** paling diskriminatif | Semua rasio mask (terutama 10% di mana 90% piksel identik dengan GT). | Pada seluruh citra, 60%–90% piksel di luar mask identik dengan *ground truth*, sehingga PSNR keseluruhan terangkat secara artifisial. Secara teoretis, PSNR berbasis MSE (L2) cenderung menyukai rata-rata halus (*blurry*), sedangkan LPIPS berbasis fitur jaringan dalam lebih sensitif terhadap artefak kabur, *seam*, dan diskontinuitas tekstur. |
| **H5** | Dari sisi **waktu komputasi**, urutan kecepatan dari tercepat ke terlambat adalah: **Telea** (< 0,1 dtk/citra di CPU) < **LaMa** (~0,05–0,25 dtk/citra di GPU RTX 3050 setelah *warmup*) ≪ **Patch-Based SSD** (beberapa detik hingga puluhan detik per citra, meningkat drastis seiring ukuran mask 10% → 40%). | **Telea** (CPU) & **LaMa** (GPU) jauh lebih cepat dari **Patch-Based SSD** | Seluruh citra & semua rasio mask. | Telea memiliki kompleksitas $O(N_{\text{mask}} \log N_{\text{mask}})$ dengan operasi lokal ringan. LaMa satu kali *forward pass* terparalelisasi penuh di GPU. Sebaliknya, Patch-Based SSD harus melakukan pencarian patch global di area valid secara iteratif untuk setiap langkah pengisian batas hingga seluruh mask tertutup. |

---

## 2. Hipotesis Studi Ablasi (Parameter)

Akan dilakukan ablasi pada parameter utama metode implementasi sendiri (**Patch-Based SSD**) dan pembanding klasik (**Telea**), masing-masing dengan ≥ 4 nilai:

1. **Ablasi 1 (Utama) — Ukuran Patch (`patch_size`) pada Patch-Based SSD:** `{5, 9, 13, 17}` (atau `{5, 9, 15, 21}`)
   - **Prediksi:**
     - `patch_size = 5`: terlalu kecil → kurang menangkap konteks struktur makro, muncul *noise*/fragmen tekstur, dan waktu proses paling lama (jumlah iterasi pengisian paling banyak).
     - `patch_size = 9` atau `13`: titik optimal (*sweet spot*) antara koherensi tekstur/struktur dan kecocokan batas lokal → PSNR/SSIM tertinggi dan LPIPS terendah.
     - `patch_size = 17` (atau lebih besar): terlalu besar → sulit menemukan patch sumber yang cocok di seluruh tepi, menimbulkan *blocky seams* dan *ghosting*, walaupun waktu komputasi lebih cepat.
2. **Ablasi 2 (Pendukung) — Radius Inpainting (`inpaintRadius`) pada Telea:** `{3, 7, 15, 31}`
   - **Prediksi:** Semakin besar `inpaintRadius`, semakin lebar jendela rata-rata berbobot FMM → *color bleeding* meningkat dan tepi makin kabur (*blur*), sehingga SSIM menurun dan LPIPS memburuk, sedangkan waktu proses sedikit meningkat.

---

## 3. Ringkasan Validasi Hipotesis (Diisi Setelah Eksperimen)

| ID | Ringkasan Prediksi | Hasil Aktual Eksperimen | Status (Terbukti / Sebagian / Tidak Terbukti) | Penjelasan Singkat |
|---|---|---|---|---|
| **H1** | LaMa unggul di mask 25% & 40% (LPIPS, SSIM, PSNR) | *(Belum dijalankan)* | *(Menunggu eksperimen)* | — |
| **H2** | Telea memburuk tajam di 25%–40% (*blur* & *bleeding*) | *(Belum dijalankan)* | *(Menunggu eksperimen)* | — |
| **H3** | Patch-SSD unggul atas Telea di tekstur, gagal di struktur 40% | *(Belum dijalankan)* | *(Menunggu eksperimen)* | — |
| **H4** | Metrik area mask lebih kontras; LPIPS lebih selaras dengan responden | *(Belum dijalankan)* | *(Menunggu eksperimen)* | — |
| **H5** | Waktu proses: Telea ≈ LaMa (GPU) ≪ Patch-SSD | *(Belum dijalankan)* | *(Menunggu eksperimen)* | — |
| **Ablasi** | `patch_size` menengah (9–13) optimal; `telea_radius` besar makin blur | *(Belum dijalankan)* | *(Menunggu eksperimen)* | — |
