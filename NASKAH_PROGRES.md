# Naskah Progres — CPMK 4 Computational Photography (Track I: Image Inpainting)

Kayla Riza Putri Irjayanto · NRP `5054241028` · Tenggat 23 Des 2026, 23.59 WIB

---

## 1. Penugasan (dari NRP `...028`)

- **Track (D1 = 8, genap):** Track I — Image Inpainting
- **Metode:** Telea (`cv2.INPAINT_TELEA`) · LaMa pretrained (`big-lama`) · Patch-Based SSD buatan sendiri (D2 = 2)
- **Variasi (D3 = 0):** mask persegi 10%, 25%, 40%

## 2. Checklist Requirement

| Requirement | Status | Bukti |
|---|---|---|
| ≥ 10 foto personal + frame NRP, EXIF utuh | ✅ 11 + 11, EXIF 11/11 | `data/raw/`, `outputs/tables/exif_report.csv` |
| 3 metode × 3 rasio mask | ✅ 99 prediksi | `outputs/predictions/`, `hasil_per_citra.csv` |
| Metrik PSNR, SSIM, LPIPS (mask & full) + runtime | ✅ | `ringkasan_per_metode_rasio.csv` |
| Hipotesis ditulis sebelum eksperimen | ✅ commit `0e06788` | `HIPOTESIS.md` |
| Ablasi ≥ 4 nilai | ✅ patch_size, telea_radius, + ruang warna | `ablasi_*.csv` |
| 3 kasus gagal + diagnosis | ✅ | `kasus_gagal.csv`, `outputs/figures/` |
| Reproduksi satu perintah, seed tetap | ✅ `python run_all.py` (seed 42) | `run_all.py` |
| CLI live demo input baru | ✅ diuji `foto_10` (Lab & RGB) | `infer_single.py`, `outputs/live_demo/` |
| Presentasi 14 slide (.pptx + .pdf) | ✅ | `presentasi/` |
| Laporan PDF | ✅ 10 halaman | `report/laporan_cpmk4.pdf` |
| Logbook, deklarasi AI, commit bertahap | ✅ 6 commit | `LOGBOOK.md`, `AI_DECLARATION.md` |
| Penilaian subyektif ≥ 5 responden | ⏳ **belum** | survei siap: `outputs/survey/blind_survey.html` |
| Video demo ≤ 8 menit | ⏳ **belum** | struktur di `PANDUAN_FOTO_DAN_DEMO.md` §4 |

## 3. Hasil Utama (rata-rata 11 foto, 288×384, wilayah mask)

| Mask | Metode | PSNR ↑ | SSIM ↑ | LPIPS ↓ | Waktu (dtk) |
|---|---|---|---|---|---|
| 10% | **LaMa** | **19,69** | **0,549** | **0,269** | 0,86 (GPU) |
| 10% | Patch-SSD | 16,30 | 0,425 | 0,414 | 5,32 |
| 10% | Telea | 16,14 | 0,453 | 0,622 | 0,02 |
| 25% | **LaMa** | **18,75** | **0,509** | **0,363** | 0,36 (GPU) |
| 25% | Patch-SSD | 15,74 | 0,404 | 0,456 | 17,06 |
| 25% | Telea | 15,36 | 0,456 | 0,662 | 0,04 |
| 40% | **LaMa** | **17,48** | **0,504** | **0,426** | 0,33 (GPU) |
| 40% | Patch-SSD | 14,17 | 0,379 | 0,535 | 30,25 |
| 40% | Telea | 15,23 | 0,472 | 0,679 | 0,05 |

- LaMa terbaik di semua rasio dan semua metrik.
- Patch-SSD: LPIPS ke-2 di semua rasio; PSNR > Telea di 10% & 25%.
- Telea: LPIPS terburuk di semua rasio; SSIM masih > Patch-SSD (hasil halus disukai SSIM).

## 4. Ablasi

- **Ruang warna Patch-SSD (11 foto, mask 25%):** CIE Lab > RGB di semua metrik
  - PSNR 15,74 vs 15,09 (+0,65 dB) · SSIM 0,404 vs 0,373 · LPIPS 0,456 vs 0,508 (−10,3%)
  - Live demo `foto_10`: PSNR 20,05 vs 15,92 · LPIPS 0,333 vs 0,536 (kasus paling ekstrem, bukan rata-rata)
- **`patch_size` {5, 9, 13, 17} (5 foto):** PSNR puncak di 13 (12,58 dB); waktu 61,9 → 7,8 dtk; LPIPS terbaik justru di 5 (0,575) → trade-off kualitas persepsi vs kecepatan
- **`telea_radius` {3, 7, 15, 31} (5 foto):** PSNR naik (12,91 → 13,88) tapi LPIPS memburuk (0,712 → 0,793) → radius besar = lebih kabur, PSNR menipu

## 5. Validasi Hipotesis

- **H1** LaMa unggul di 25–40% → ✅ terbukti (bahkan di 10% juga)
- **H2** Telea memburuk tajam → ◐ sebagian: LPIPS terburuk, tapi PSNR/SSIM 40% masih > Patch-SSD
- **H3** Patch-SSD > Telea di tekstur, gagal di objek unik → ✅ (`foto_06` LPIPS 0,316 vs 0,898; gagal di `foto_02`)
- **H4** Metrik mask lebih diskriminatif; LPIPS selaras persepsi → ✅ bagian metrik; bagian survei manusia **menunggu data responden**
- **H5** Telea ≈ LaMa(GPU) ≪ Patch-SSD → ✅ (Patch-SSD 5,7× lebih lambat dari 10% ke 40%)

## 6. Kasus Gagal

1. **Telea · `foto_06` rumput · 40%** — LPIPS 0,916, SSIM 0,062. Difusi FMM menghapus frekuensi tinggi → blur + color bleeding.
2. **Patch-SSD · `foto_02` bantal · 25%** — LPIPS 0,682. Objek unik tanpa exemplar setara → teks "SURPRISE" berulang (patch mismatch).
3. **LaMa · `foto_04` struktur · 40%** — PSNR 8,89. Struktur unik hilang terlalu luas → halusinasi struktur.

## 7. Kendala & Solusi

- **`_ArrayMemoryError` di Patch-SSD (resolusi 512):** buffer float penuh tiap iterasi + cache output di RAM → ROI lokal, update grayscale inkremental, prediksi dibaca dari disk, `max_side = 384`. Pipeline selesai 8 mnt 36 dtk.
- **Memori LaMa menumpuk saat ablasi:** `del lama` sebelum tahap ablasi + PSNR float32.
- **SSD bernilai negatif (pembulatan ekspansi kuadrat):** `np.maximum(ssd_map, 0)` + tie-breaker kedekatan spasial.
- **Warna patch salah pilih di RGB:** pindah ke CIE Lab (jarak ≈ ΔE76²) → +0,65 dB rata-rata.
- **Runtime Patch-SSD tinggi (≤ 30 dtk/citra):** belum diselesaikan; mitigasi `--search-radius` dan `patch_size` 13.
- **File PDF terkunci viewer saat rebuild:** tutup viewer lalu kompilasi ulang.

## 8. Analisis Singkat

- **Global > lokal untuk lubang besar:** receptive field FFC LaMa menyambung struktur; Telea & Patch-SSD hanya melihat tepi.
- **Exemplar > difusi untuk tekstur:** Patch-SSD menyalin detail asli, Telea hanya merata-rata.
- **PSNR/SSIM bias ke hasil kabur:** Telea radius besar & Telea di 40% menang PSNR/SSIM tapi kalah LPIPS dan visual → LPIPS metrik utama.
- **Metrik full-image menyesatkan:** di mask 10% PSNR full +10 dB karena 90% piksel identik GT.
- **Ruang warna perseptual penting untuk SSD:** Lab menyamakan jarak numerik dengan beda warna yang terlihat.
- **Biaya:** kualitas LaMa butuh GPU; Patch-SSD tanpa training tapi lambat, skala linier terhadap luas mask.

## 9. Sisa Pekerjaan (sebelum 23 Des)

1. Kumpulkan ≥ 5 responden → `data/subjective_votes.csv` → `python run_all.py` ulang
2. Isi bagian survei H4 di `HIPOTESIS.md`, slide, dan laporan
3. Rekam video demo ≤ 8 menit (wajah + suara + layar)
4. Commit akhir + push
