# Tugas CPMK 4 — Computational Photography (Track I: Image Inpainting)

- **Nama:** Kayla Riza Putri Irjayanto
- **NRP:** `5054241028`
- **Mata Kuliah:** EA234503 Visi Komputer · Departemen Teknik Informatika ITS
- **Dosen Pengampu:** Anny Yuniarti

---

## 1. Penugasan Berbasis NRP (`5054241028`)

Menggunakan 3 digit terakhir NRP (`D3 = 0`, `D2 = 2`, `D1 = 8`):

| Langkah | Aturan | Nilai NRP | Penugasan Wajib |
|---|---|---|---|
| **Track (D1)** | `D1` genap → Track I | `D1 = 8` | **Track I: Image Inpainting** (`cv2.inpaint` Telea + **LaMa** pretrained) |
| **Metode Ketiga (D2 mod 3)** | `D2 mod 3 = 2` | `D2 = 2` | **Patch-Based Inpainting buatan sendiri** (pencarian patch **SSD** + isi dari tepi ke dalam) |
| **Variasi Eksperimen (D3)** | `D3 mod 3 = 0` | `D3 = 0` | **Mask persegi** dengan rasio luas **10%**, **25%**, dan **40%** |

---

## 2. Struktur Repositori

```text
.
├── data/
│   ├── raw/                  # 10+ foto asli + frame NRP pendamping (*_nrp.jpg) ber-EXIF utuh
│   ├── photo_manifest.csv    # Kategori kondisi sulit (tekstur/struktur/umum) & posisi mask
│   └── subjective_votes.csv  # (Opsional, diisi setelah survei >= 5 responden)
├── models/                   # Bobot big-lama.pt diunduh via download_models.py (tidak di-commit)
├── outputs/
│   ├── tables/               # CSV hasil metrik, audit EXIF, ablasi, kasus gagal, penilaian subyektif
│   ├── figures/              # Kolase, grafik metrik, ablasi, 3 kasus gagal, grid + zoom
│   ├── predictions/          # Citra hasil setiap metode
│   └── survey/               # blind_survey.html & survey_key.json untuk penilaian >= 5 responden
├── presentasi/               # Output .pptx dan .pdf (14 slide wajib)
├── src/
│   ├── telea.py              # Metode 1: cv2.INPAINT_TELEA
│   ├── lama.py               # Metode 2: Big-LaMa pretrained (TorchScript)
│   ├── patch_ssd.py          # Metode 3: Patch-Based SSD buatan sendiri (CIE Lab + Criminisi)
│   ├── masks.py              # Generator mask persegi 10%, 25%, 40%
│   ├── metrics.py            # PSNR, SSIM, LPIPS (wilayah mask & seluruh citra)
│   ├── exif_prep.py          # Validasi EXIF utuh & pasangan frame NRP
│   ├── visualize.py          # Grid + zoom, ablasi, kasus gagal, kolase, blind survey
│   └── utils.py              # Seed tetap, I/O citra (termasuk HEIC + orientasi EXIF)
├── download_models.py        # Skrip unduh bobot big-lama.pt (~200 MB)
├── run_all.py                # SATU PERINTAH reproduksi seluruh tabel dan gambar
├── infer_single.py           # CLI Live Demo untuk input & mask baru dari dosen
├── build_pptx.py             # Generator presentasi 14 slide (mendukung IF_PPT_Template_1.pptx)
├── HIPOTESIS.md              # Hipotesis pra-eksperimen (di-commit sebelum eksperimen)
├── LOGBOOK.md                # Catatan progres pengerjaan
├── AI_DECLARATION.md         # Deklarasi penggunaan AI + contoh kesalahan & perbaikan
├── PANDUAN_FOTO_DAN_DEMO.md  # Checklist pemotretan, template PPT, dan persiapan live demo
└── requirements.txt
```

---

## 3. Cara Menjalankan (Reproducibility)

### Instalasi Dependensi
```bash
pip install -r requirements.txt
```
*(Jika menggunakan GPU NVIDIA CUDA, pastikan `torch` dan `torchvision` terpasang sesuai versi CUDA lokal.)*

### Unduh Bobot Pretrained LaMa
```bash
python download_models.py
```

### Reproduksi Penuh Seluruh Eksperimen (Satu Perintah)
```bash
python run_all.py
```
Perintah ini menjalankan audit EXIF, seluruh eksperimen 3 metode × 3 rasio mask (`10%`, `25%`, `40%`), studi ablasi (`patch_size` ∈ `{5, 9, 13, 17}` dan `telea_radius` ∈ `{3, 7, 15, 31}`), visualisasi 3 kasus gagal, dan membuat `outputs/survey/blind_survey.html` dengan seed tetap (`--seed 42`).

### Live Demo Unseen Input (Asesmen Langsung K1)
```bash
# Dengan citra baru dan mask biner baru dari dosen
python infer_single.py --image path/to/citra.jpg --mask path/to/mask.png

# Mengubah parameter secara langsung sesuai permintaan dosen (termasuk perbandingan CIE Lab vs RGB)
python infer_single.py --image path/to/citra.jpg --mask path/to/mask.png --patch-size 13 --color-space lab --telea-radius 15
python infer_single.py --image path/to/citra.jpg --mask-ratio 0.25 --color-space rgb

# Tanpa file mask (otomatis membuat mask persegi 25%) atau mematikan data term isophote
python infer_single.py --image path/to/citra.jpg --mask-ratio 0.25 --no-data-term
```

### Bangun Presentasi 14 Slide (`.pptx` dan `.pdf`)
```bash
python build_pptx.py --template templates/IF_PPT_Template_1.pptx --export-pdf
```

---

## 4. Pernyataan Izin Foto & Etika Data Personal

- Seluruh **11 foto utama** beserta **11 frame NRP pendamping** (`foto_01.heic` + `foto_01_nrp.heic` s.d. `foto_11.heic` + `foto_11_nrp.heic`, total 22 file asli) di `data/raw/` dipotret secara mandiri oleh mahasiswa (**Kayla Riza Putri Irjayanto, NRP 5054241028**) menggunakan **Apple iPhone 11** pada **15 Desember 2026 (20:08–20:16 WIB)** di lingkungan kampus ITS dengan metadata EXIF dipertahankan 100% utuh (`11/11 EXIF OK`, `11/11 Frame NRP`).
- **Izin Orang Lain:** Seluruh 11 foto utama yang diolah dalam eksperimen hanya memuat objek, permukaan bertekstur, dan struktur ruangan kampus tanpa menampilkan individu/wajah orang lain yang dapat diidentifikasi (sehingga tidak melanggar privasi pihak ketiga).
- Foto eksternal (jika ditambahkan sebagai pembanding) diberi awalan `ext_` dan dipisahkan dari agregasi metrik data personal.
