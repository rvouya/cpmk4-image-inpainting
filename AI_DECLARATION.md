# AI Usage Declaration — Tugas CPMK 4 (Computational Photography)

- **Nama:** Kayla Riza Putri Irjayanto
- **NRP:** `5054241028`
- **Track:** Track I — Image Inpainting (`Telea` vs `LaMa` vs `Patch-Based SSD`, mask persegi `10%`, `25%`, `40%`)

---

## Tabel Penggunaan AI

| Alat | Tujuan | Prompt Utama | Bagian dari AI | Yang Anda Ubah |
|---|---|---|---|---|
| **Antigravity (Gemini)** | Membantu menyusun kerangka repositori, implementasi awal modul inpainting (`Telea`, `LaMa`, `Patch-SSD`), pipeline metrik (`PSNR/SSIM/LPIPS`), dan generator visualisasi/presentasi. | `"D:\sementara\Tugas_CPMK4_Visi_Komputer_16.pdf buat ini"` + konfirmasi status data personal, template PPT, dan alur commit Git pra-eksperimen. | `src/telea.py`, `src/lama.py`, `src/patch_ssd.py`, `src/masks.py`, `src/metrics.py`, `src/exif_prep.py`, `src/visualize.py`, `run_all.py`, `infer_single.py`, `download_models.py`, `build_pptx.py` | Memverifikasi penugasan NRP `5054241028`, memisahkan commit `HIPOTESIS.md` sebelum eksperimen, menguji langsung tiap fungsi pada smoke test & foto personal, serta menyesuaikan manifest posisi mask (`data/photo_manifest.csv`) dan interpretasi hasil aktual. |

---

## Contoh Kasus Saran AI Salah / Kurang Tepat, Deteksi, dan Perbaikan

### Kasus 1 — Kesalahan Penanganan Path PowerShell dengan Kurung Siku `[5]` saat Inisialisasi Git
- **Apa yang salah / kurang tepat:** Saat menjalankan perintah inisialisasi Git di Windows PowerShell 5.1, skrip AI memakai `Set-Location "D:\Kuliah\Sem5\Visi-Komputer\[5] - Computational Photography"` tanpa `-LiteralPath`. Di PowerShell, tanda `[5]` dianggap *wildcard character class*, sehingga `Set-Location` gagal dan `git init` justru sempat membuat folder `.git` di direktori induk (`D:\Kuliah\Sem5\.git`).
- **Cara mendeteksi:** Terdeteksi langsung dari output stderr PowerShell (`Cannot find path ... because it does not exist`) dan pesan `Initialized empty Git repository in D:/Kuliah/Sem5/.git/`.
- **Cara memperbaiki:** Menghapus direktori `D:\Kuliah\Sem5\.git` yang tidak sengaja terbuat, lalu menjalankan ulang menggunakan `Set-Location -LiteralPath "D:\Kuliah\Sem5\Visi-Komputer\[5] - Computational Photography"` dan memverifikasi `git log` berada di repositori proyek yang benar.

### Kasus 2 — Potensi Bias Gradien Semu (*Artificial Boundary Edge*), Tie-Breaking Float32 pada Patch-SSD, & Warmup GPU LaMa
- **Apa yang kurang tepat pada rancangan awal:**
  1. Memanggil `cv2.Sobel` langsung pada citra yang lubang mask-nya diisi nilai `0` menghasilkan gradien semu sangat besar di tepi lubang, membiaskan prioritas *data term* Criminisi $D(p)$.
  2. Pada pengujian smoke test awal, ekspansi aljabar Masked SSD `term_i2 - 2*term_it + term_t2` dalam `float32` dapat menghasilkan nilai negatif kecil (`~-1e-7`) saat SSD eksak = `0` (area polos), sehingga `argmin` bisa memilih patch berjauhan secara acak.
  3. Pada `src/lama.py` awal, `warmup()` hanya dilakukan pada resolusi `64×64`, sehingga inferensi pertama pada resolusi sesungguhnya (`320×244`) masih menanggung overhead kompilasi kernel cuFFT/cuDNN (~2,3 detik).
- **Cara mendeteksi:** Terdeteksi melalui pemeriksaan visual output `comparison_grid.png` dan tabel `runtime_sec` hasil smoke test `infer_single.py` serta `run_all.py`.
- **Cara memperbaiki:**
  1. Pada `src/patch_ssd.py` (`_compute_masked_isophote`), gradien Sobel di-mask menggunakan erosi `interior = cv2.erode(filled, 3x3)` agar hanya gradien piksel interior valid yang dipakai.
  2. Pada `_find_best_patch_ssd`, menambahkan `np.maximum(ssd_map, 0.0)` + tie-breaker kedekatan spasial mikro (`1e-4 * dist_sq_norm`) serta pra-komputasi `source_sq_01 = source_01 * source_01` di luar loop.
  3. Pada `src/lama.py`, mengubah `warmup()` menjadi per resolusi padded `(H_pad, W_pad)` sebelum timer dimulai agar pengukuran waktu inferensi GPU konsisten.

*(Tambahkan temuan tambahan jika ada hal yang dikoreksi saat menjalankan eksperimen pada 10 foto personal Anda.)*
