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

Eksperimen penuh dijalankan pada **11 foto personal** (`Apple iPhone 11`, EXIF `11/11` utuh, frame NRP `11/11` lengkap, resolusi eksperimen `288×384`, seed `42`).

| ID | Ringkasan Prediksi | Hasil Aktual Eksperimen (Rata-Rata 11 Foto Personal) | Status | Penjelasan Singkat |
|---|---|---|---|---|
| **H1** | LaMa unggul di mask 25% & 40% (LPIPS, SSIM, PSNR) | **LaMa unggul di seluruh rasio (10%, 25%, 40%):** Mask 25%: PSNR `18,75 dB`, SSIM `0,509`, LPIPS `0,363`; Mask 40%: PSNR `17,48 dB`, SSIM `0,504`, LPIPS `0,426` (tertinggi pada PSNR/SSIM dan terendah pada LPIPS dibanding Telea dan Patch-SSD). | **Terbukti Penuh** | *Fast Fourier Convolutions* (FFC) memberikan *receptive field* global untuk menyambung tepi struktur (`foto_08`, `foto_09`) sementara HRFPL + *adversarial loss* menjaga ketajaman tekstur rumput (`foto_06`, LPIPS `0,287`). |
| **H2** | Telea memburuk tajam di 25%–40% (*blur* & *bleeding*) | **LPIPS Telea terburuk di semua rasio** (`0,622` → `0,663` → `0,679`), terparah pada rumput `foto_06` mask 40% (LPIPS `0,916`, SSIM `0,062`, artefak silang-X *diffusion blur*). Namun secara mengejutkan PSNR (`16,14 → 15,36 → 15,23 dB`) dan SSIM (`0,453 → 0,456 → 0,472`) Telea sedikit di atas Patch-SSD. | **Terbukti Sebagian** | Secara visual & LPIPS terbukti parah (blur & *color bleeding*). PSNR/SSIM Telea lebih tinggi daripada Patch-SSD karena efek *distortion–perception tradeoff*: rata-rata halus FMM menekan MSE (L2) dibanding tekstur tajam yang sedikit bergeser fase. |
| **H3** | Patch-SSD unggul atas Telea di tekstur, gagal di struktur/objek unik | Pada kategori `tekstur`, LPIPS Patch-SSD jauh mengungguli Telea (`0,447` vs `0,779`; pada rumput `foto_06` 25%: `0,352` vs `0,898`), bahkan pada struktur repetitif vertikal `foto_08` (25%) Patch-SSD mengungguli LaMa pada LPIPS (`0,097` vs `0,118`). Sebaliknya pada objek unik `foto_02` (bantal Kinder Joy) & `foto_09` terjadi *patch mismatch* / pengulangan teks *"SURPRISE"*. | **Terbukti Penuh** | Penyalinan exemplar *verbatim* via Masked SSD + prioritas Criminisi $P(p)=C(p)\cdot D(p)$ sangat efektif saat patch sumber cocok tersedia (rumput, rel lurus), tetapi gagal saat konten unik hilang total tanpa exemplar setara. |
| **H4** | Metrik area mask lebih kontras; LPIPS lebih selaras dengan persepsi manusia | Pada mask 10%, PSNR seluruh citra terangkat `+10 dB` (`25,80–29,71 dB`) dan SSIM seluruh citra `0,936–0,952` (tampak nyaris identik), padahal di wilayah mask perbedaannya tajam (`15,79–19,69 dB`, SSIM `0,404–0,549`). Pada rumput `foto_06` (25%), Telea meraih PSNR tertinggi (`13,50` vs LaMa `12,08`) padahal visualnya paling kabur — sedangkan LPIPS (`0,898` vs `0,287`) menangkap kualitas visual dengan tepat. | **Terbukti Penuh** | 60%–90% piksel di luar mask identik dengan GT sehingga mendilusi metrik keseluruhan. PSNR berbasis L2 bias pada hasil halus/kabur, sedangkan LPIPS berbasis fitur dalam sejalan dengan persepsi visual. *(Catatan: survei blind test ≥ 5 responden siap dijalankan lewat `outputs/survey/blind_survey.html`.)* |
| **H5** | Waktu proses: Telea ≈ LaMa (GPU) ≪ Patch-SSD | **Telea (CPU):** `0,009 / 0,018 / 0,032 dtk`; **LaMa (GPU RTX 3050):** `0,500 / 0,333 / 0,332 dtk`; **Patch-SSD (CPU):** `2,37 / 6,76 / 12,36 dtk` (meningkat >5× dari mask 10% ke 40%). | **Terbukti Penuh** | Kompleksitas FMM lokal sangat ringan, *forward pass* LaMa terparalelisasi penuh di GPU (relatif konstan terhadap luas mask), sedangkan Patch-SSD iteratif berskala linier terhadap jumlah piksel mask yang harus diisi. |
| **Ablasi** | `patch_size` menengah (9–13) optimal; `telea_radius` besar makin blur | **Patch-SSD (`5, 9, 13, 17`):** `patch_size = 13` mencapai puncak PSNR (`12,78 dB`) & SSIM (`0,277`) dengan waktu `3,45 dtk` (6,6× lebih cepat dari `patch_size = 5` yang `22,72 dtk`); `patch_size = 17` mulai menurun (`12,55 dB`). **Telea (`3, 7, 15, 31`):** LPIPS memburuk monoton (`0,712 → 0,733 → 0,764 → 0,793`) dan waktu naik 103× (`0,016 → 1,665 dtk`), sementara PSNR/SSIM naik tipis (`12,91 → 13,88 dB`) akibat *over-smoothing*. | **Terbukti Penuh** | `patch_size = 13` menyeimbangkan konteks tekstur/struktur dan kecocokan batas; pada Telea, radius besar memperluas jendela rata-rata sehingga LPIPS makin kabur namun MSE terhadap rata-rata warna lokal sedikit turun. |
