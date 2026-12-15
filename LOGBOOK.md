# Logbook Pengerjaan — Tugas CPMK 4 (Computational Photography)

- **Nama:** Kayla Riza Putri Irjayanto
- **NRP:** `5054241028` (`D3 = 0`, `D2 = 2`, `D1 = 8`)
- **Track:** Track I — Image Inpainting (`Telea` vs `LaMa` vs `Patch-Based SSD`, mask persegi `10%`, `25%`, `40%`)
- **Tenggat:** 23 Desember 2026, 23.59 WIB

---

## Entri Logbook

| Tanggal | Minggu | Apa yang Dicoba | Hasil Singkat | Keputusan Berikutnya |
|---|---|---|---|---|
| 2026-12-15 | Minggu 16 | Mempelajari spesifikasi tugas CPMK 4 (`Tugas_CPMK4_Visi_Komputer_16.pdf`), menghitung penugasan berbasis 3 digit terakhir NRP (`028` → Track I Inpainting, Telea + LaMa + Patch-Based SSD buatan sendiri, mask persegi 10%/25%/40%), dan mengecek lingkungan lokal (Python 3.13.2, PyTorch 2.8.0+cu129, RTX 3050 6GB). | Penugasan terkonfirmasi tanpa ambiguitas; GPU CUDA lokal aktif sehingga inferensi LaMa dan komputasi LPIPS dapat dijalankan langsung secara lokal. | Menulis dan melakukan commit `HIPOTESIS.md` serta `LOGBOOK.md` terlebih dahulu sebelum implementasi eksperimen agar bukti proses (K3) valid secara kronologis. |
| 2026-12-15 | Minggu 16 | Menyusun `HIPOTESIS.md` (5 hipotesis utama H1–H5 + 2 hipotesis ablasi parameter) dan inisialisasi repositori Git lokal. | `HIPOTESIS.md` dan `LOGBOOK.md` berhasil di-commit pada tahap awal pra-eksperimen (`0e06788`). | Membangun implementasi tiga metode inpainting (`Telea`, `LaMa`, `Patch-Based SSD`), pipeline evaluasi (`run_all.py`), CLI live demo (`infer_single.py`), serta menyiapkan panduan pemotretan 10 foto personal + frame NRP ber-EXIF utuh. |
| 2026-12-15 | Minggu 16 | Mengimplementasikan `src/telea.py`, `src/lama.py` + `download_models.py`, `src/patch_ssd.py`, `src/masks.py`, `src/metrics.py`, `src/exif_prep.py`, `src/visualize.py`, `infer_single.py`, `run_all.py`, dan `build_pptx.py`; mengunduh `big-lama.pt` (205,8 MB) dan menjalankan smoke test end-to-end (data sintetis sementara, dihapus setelah uji). | Seluruh pipeline berjalan tanpa error di GPU RTX 3050 (`big-lama` & `LPIPS`) dan CPU (`Telea` & `Patch-SSD`). Uji visual memverifikasi perbedaan tajam antara blur Telea, ketajaman tekstur Patch-SSD (optimal di `patch_size=13` pada uji tekstur), dan struktur LaMa; ditambahkan `np.maximum(ssd_map, 0.0)` + tie-breaker kedekatan spasial pada `Patch-SSD` serta warmup per resolusi pada `LaMa`. | Memotret minimal 10 foto asli + 10 frame NRP pendamping (EXIF utuh, termasuk ≥2 tekstur dan ≥1 struktur besar) di kampus ITS/lingkungan pribadi, mengunduh `IF_PPT_Template_1.pptx`, lalu menjalankan `python run_all.py` pada data personal. |
