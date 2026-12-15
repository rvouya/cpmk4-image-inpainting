# Panduan Praktis: Pemotretan 10 Foto, Template PPT, Survei, & Live Demo

Dokumen ini memandu langkah-langkah praktis di luar kode yang wajib Anda kerjakan sendiri untuk memenuhi seluruh rubrik CPMK 4 (tenggat **23 Desember 2026, 23.59 WIB**).

---

## 1. Foto Apa Saja yang Harus Dipotret? (Wajib: Minimal 10 Foto + 10 Frame NRP)

Karena NRP Anda `5054241028` masuk **Track I (Inpainting)** dengan **mask persegi 10%, 25%, 40%**, Anda cukup memotret adegan utuh (tanpa merusak objek fisik) — kode `run_all.py` yang akan menaruh mask persegi 10%, 25%, dan 40% secara otomatis dan menjadikan foto asli sebagai *ground truth*!

### Aturan Wajib Pengambilan & Transfer Foto
1. **Potret sendiri** menggunakan kamera HP (iPhone/Android) di **kampus ITS** dan/atau **lingkungan pribadi (kos/rumah)**.
2. **Frame NRP Pendamping (WAJIB untuk SETIAP foto!):**
   - Tulis di kertas kecil dengan jelas: **`5054241028`** + **tanggal hari pemotretan** (misal `16 Des 2026`).
   - Di setiap lokasi foto, potret **2 kali**:
     - **Foto utama** (`foto_01.heic` atau `foto_01.jpg`): adegan bersih **tanpa** kertas NRP.
     - **Frame NRP** (`foto_01_nrp.heic` atau `foto_01_nrp.jpg`): **lokasi yang sama**, tangan memegang kertas NRP + tanggal di depan kamera.
3. **EXIF HARUS UTUH — JANGAN KIRIM LEWAT WHATSAPP!**
   - WhatsApp / Line / Instagram menghapus metadata EXIF (model HP, tanggal potret, ISO, *shutter speed*).
   - Transfer foto dari HP ke laptop lewat **kabel USB**, **AirDrop → Mac/Drive**, **Google Drive (upload file asli)**, atau **Telegram "Send as File"**.
   - Simpan file asli (`.JPG` atau `.HEIC` — kode kita sudah mendukung `.HEIC` iPhone langsung!) ke folder:
     `D:\Kuliah\Sem5\Visi-Komputer\[5] - Computational Photography\data\raw\`

### Rekomendasi 10 Jenis Foto agar Semua Syarat Sulit Track I Terpenuhi

| Nama File | Frame NRP | Kategori (`photo_manifest.csv`) | Ide Objek / Lokasi di ITS atau Kos |
|---|---|---|---|
| `foto_01.jpg` | `foto_01_nrp.jpg` | **`tekstur`** *(wajib #1)* | Hamparan **rumput taman ITS** atau dedaunan rapat |
| `foto_02.jpg` | `foto_02_nrp.jpg` | **`tekstur`** *(wajib #2)* | **Dinding bata**, keramik bermotif, atau **paving block** jalan ITS |
| `foto_03.jpg` | `foto_03_nrp.jpg` | **`tekstur`** *(bonus)* | **Kain bermotif** (batik, sprei bergaris/kotak, atau taplak) |
| `foto_04.jpg` | `foto_04_nrp.jpg` | **`struktur`** *(wajib #1)* | Fasad **Gedung Teknik Informatika ITS** (garis tegas, tepi jendela/bangunan tepat di tengah) |
| `foto_05.jpg` | `foto_05_nrp.jpg` | **`struktur`** *(bonus)* | **Pagar besi / anak tangga** kampus ITS (garis paralel & perspektif) |
| `foto_06.jpg` | `foto_06_nrp.jpg` | **`struktur`** | **Koridor gedung / tiang lurus** dengan garis lantai yang menyatu |
| `foto_07.jpg` | `foto_07_nrp.jpg` | `umum` | Jalan kampus / **Bundaran ITS** atau papan nama gedung |
| `foto_08.jpg` | `foto_08_nrp.jpg` | `umum` | Meja belajar / **Lab KCV** / sudut kamar kos |
| `foto_09.jpg` | `foto_09_nrp.jpg` | `umum` | Area parkir sepeda/motor atau bangku taman kampus |
| `foto_10.jpg` | `foto_10_nrp.jpg` | `umum` | Halaman dengan campuran bangunan + pohon/langit |

> **Tips penting saat memotret `foto_04`–`foto_06` (struktur):** Posisikan tepi bangunan / garis pagar / sudut tangga melintasi **tengah foto**, supaya mask persegi 25% & 40% benar-benar memotong struktur penting tersebut! Anda juga bisa menggeser pusat mask di `data/photo_manifest.csv` (kolom `center_x`, `center_y` antara `0.0`–`1.0`).
> **Tips izin:** Sebaiknya hindari wajah orang lain yang tidak dikenal agar tidak perlu surat izin; jika ada teman masuk frame, minta izin dan cantumkan pernyataannya di `README.md`.

---

## 2. Di Mana Mencari Template `IF_PPT_Template_1.pptx`?

Template resmi Departemen Teknik Informatika ITS (`IF_PPT_Template_1.pptx`) biasanya tersedia di salah satu tempat berikut:
1. **myITS Classroom** mata kuliah **Visi Komputer (EA234503)** pada bagian *Tugas CPMK 4* atau *Materi/Template*.
2. **Website / Google Drive Brand Kit IF ITS** (link template PPT resmi Departemen Teknik Informatika ITS yang biasa dipakai untuk seminar/tugas IF).
3. Grup kelas Visi Komputer (tanyakan ke teman sekelas atau asisten dosen jika link di myITS belum muncul).

Begitu file `IF_PPT_Template_1.pptx` sudah Anda unduh:
1. Letakkan di: `templates/IF_PPT_Template_1.pptx`
2. Jalankan:
   ```bash
   python build_pptx.py --template templates/IF_PPT_Template_1.pptx --export-pdf
   ```
   Skrip otomatis mengisi 14 slide wajib ke dalam template resmi IF sekaligus mengekspor `.pdf`!

---

## 3. Langkah Setelah Foto Masuk ke `data/raw/`

1. **Jalankan eksperimen penuh:**
   ```bash
   python run_all.py
   ```
   Cek output audit di terminal: pastikan `Total foto personal >= 10`, `EXIF utuh 10/10`, dan `Frame NRP 10/10`.
2. **Kumpulkan Penilaian Subyektif (≥ 5 Responden):**
   - Buka `outputs/survey/blind_survey.html` di browser (file mandiri, bisa langsung dibuka di laptop/HP tanpa server!).
   - Minta **minimal 5 teman** mengisi nama/inisial dan memilih Opsi A/B/C yang paling realistis untuk setiap soal, lalu klik **Unduh Jawaban (CSV)**.
   - Gabungkan file-file `vote_*.csv` tersebut (cukup 1 baris header `respondent,question_id,choice` diikuti semua baris jawaban) ke `data/subjective_votes.csv`.
   - Jalankan `python run_all.py` lagi agar grafik & tabel `outputs/tables/penilaian_subyektif.csv` terisi otomatis!
3. **Perbarui `HIPOTESIS.md` (tabel validasi Bagian 3), `LOGBOOK.md`, & `presentasi`:**
   - Isi hasil aktual di Bagian 3 `HIPOTESIS.md` (JANGAN hapus prediksi awal di Bagian 1–2!).
   - Tambahkan entri logbook tanggal eksperimen & hasil singkat.
   - Jalankan `python build_pptx.py --template templates/IF_PPT_Template_1.pptx --export-pdf`.
   - Commit bertahap ke Git (jangan 1 commit tunggal!).

---

## 4. Persiapan Video Demo (Maks. 8 Menit) & Live Demo Unseen Input (Bobot 50%!)

### Struktur Video Demo (Maks. 8 Menit, Wajah + Suara + Screen Recording)
1. **0:00–1:00** — Perkenalan (Nama, NRP `5054241028`, perhitungan `D3=0, D2=2, D1=8` → Track I Inpainting, Telea + LaMa + Patch-SSD, mask persegi 10/25/40%).
2. **1:00–3:00** — Demo menjalankan `python infer_single.py --image ... --mask ...` secara live (input → proses → output grid + zoom + tabel metrik).
3. **3:00–6:00** — **Penjelasan 1 fungsi inti baris per baris:** Buka `src/patch_ssd.py`, jelaskan `inpaint_patch_ssd()` dan `_find_best_patch_ssd()`:
   - Deteksi batas lubang `missing_u8 - cv2.erode(missing_u8, 3x3)`
   - Confidence term `C(p)` via `cv2.boxFilter` dan Data term `D(p)` (isophote `(-gy, gx)` dot normal `(nx, ny)`)
   - Mengapa gradien di-mask pada interior valid (`_compute_masked_isophote`)
   - Pencarian patch terbaik dengan ekspansi eksak Masked SSD $\sum W(I-T)^2 = \sum W I^2 - 2\sum(WT)I + \sum W T^2$
   - Pengisian piksel kosong saja & update confidence `C(u) = C(p*)`.
4. **6:00–8:00** — Sorotan hasil kuantitatif, studi ablasi `patch_size`, 1–2 kasus gagal, dan kesimpulan.

### Contekan Prediksi Parameter untuk Live Demo (Saat Dosen Minta Ubah 1 Parameter)
- **`--patch-size` diperbesar (misal `9 → 17`):**
  - *Dampak waktu:* **Lebih cepat** (setiap iterasi mengisi lebih banyak piksel, sehingga jumlah iterasi turun).
  - *Dampak visual:* Area tekstur besar bisa lebih seragam, **tetapi** lebih rentan terjadi **blocky seam / ghosting / mismatch** di tepi struktur karena lebih sulit menemukan patch 17×17 yang cocok di seluruh batas sekaligus.
- **`--patch-size` diperkecil (misal `9 → 5`):**
  - *Dampak waktu:* **Jauh lebih lambat** (jumlah iterasi pengisian meningkat kuadratis).
  - *Dampak visual:* Lebih fleksibel mengikuti tepi lengkung, tetapi kehilangan konteks struktur makro sehingga muncul tekstur terpecah (*noisy / fragmented*).
- **`--no-data-term` (mematikan isophote $D(p)$, hanya pakai confidence $C(p)$):**
  - *Dampak visual:* Lubang diisi seragam melingkar (*onion-peel*) dari tepi ke dalam tanpa memprioritaskan garis tepi objek; akibatnya **garis lurus/tepi bangunan cenderung patah atau terpotong** dibanding saat $D(p)$ aktif.
- **`--telea-radius` diperbesar (misal `3 → 25`):**
  - *Dampak visual:* Jendela rata-rata berbobot FMM melebar → hasil makin **kabur (*blur*)** dan warna dari objek di sekitar mudah merembes (*color bleeding*) ke area lain.
- **`--search-radius` dibatasi (misal `0 → 40`):**
  - *Dampak waktu:* **Lebih cepat** karena area pencarian SSD dipersempit ke sekitar lubang.
  - *Dampak visual:* Jika tekstur mirip dekat dengan lubang hasilnya bagus & konsisten lokal, namun jika latar dekat lubang berbeda/kurang luas, hasil bisa memburuk karena exemplar terbaik di luar radius terabaikan.
