"""Generator Presentasi 14 Slide Wajib (Template IF_PPT_Template_1 atau Fallback ITS/IF).

Memenuhi struktur wajib 14 slide pada Tugas_CPMK4_Visi_Komputer_16.pdf (Slide 20):
1. Judul Presentasi
2. Penugasan NRP (D1, D2, D3 & metode wajib)
3. Data personal (kolase 10 foto + frame NRP + audit EXIF)
4. Hipotesis (dari HIPOTESIS.md + tanggal & hash commit Git)
5-6. Metode (teori, persamaan, pipeline)
7-8. Hasil kuantitatif (tabel + grafik) dan kualitatif (grid + zoom + survei subyektif)
9. Ablasi (grafik >= 4 nilai + interpretasi)
10. Hipotesis vs. Hasil (benar/salah, mengapa)
11-12. Kasus gagal (>= 3: gambar, penyebab teori, perbaikan)
13-14. Deklarasi AI, kesimpulan, etika, referensi

Pemakaian:
    python build_pptx.py
    python build_pptx.py --template templates/IF_PPT_Template_1.pptx --export-pdf
"""

from __future__ import annotations

import argparse
import subprocess
from pathlib import Path
from typing import List, Optional

import pandas as pd
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN
from pptx.util import Inches, Pt


ITS_BLUE = RGBColor(0x00, 0x5B, 0xAC)
ITS_NAVY = RGBColor(0x0F, 0x27, 0x47)
ITS_YELLOW = RGBColor(0xFD, 0xB9, 0x13)
TEXT_DARK = RGBColor(0x1E, 0x29, 0x3B)
TEXT_MUTED = RGBColor(0x47, 0x55, 0x69)
CARD_BG = RGBColor(0xF1, 0xF5, 0xF9)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)


def get_hypothesis_commit_info(repo_dir: Path) -> str:
    """Ambil tanggal dan hash commit pertama untuk HIPOTESIS.md langsung dari Git."""
    try:
        out = subprocess.check_output(
            ["git", "log", "--diff-filter=A", "--format=%h | %ai | %s", "--", "HIPOTESIS.md"],
            cwd=str(repo_dir),
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()
        return out.splitlines()[-1] if out else "(belum tercatat di git)"
    except Exception:
        return "(git tidak tersedia)"


def _pick_layout(prs: Presentation, preferred_keywords: List[str], fallback_idx: int):
    for kw in preferred_keywords:
        for layout in prs.slide_layouts:
            if kw.lower() in (layout.name or "").lower():
                return layout
    return prs.slide_layouts[min(fallback_idx, len(prs.slide_layouts) - 1)]


def _clear_extra_placeholders(slide, keep_indices: set[int]) -> None:
    for shape in list(slide.placeholders):
        if shape.placeholder_format.idx not in keep_indices:
            sp = shape._element
            sp.getparent().remove(sp)


def _add_header_bar(slide, title: str, slide_num: int, using_template: bool) -> None:
    if using_template and slide.shapes.title is not None:
        slide.shapes.title.text = title
        return
    # Header bergaya ITS/IF untuk mode fallback
    band = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(0.14))
    band.fill.solid()
    band.fill.fore_color.rgb = ITS_BLUE
    band.line.fill.background()

    tb = slide.shapes.add_textbox(Inches(0.6), Inches(0.32), Inches(11.4), Inches(0.65))
    tf = tb.text_frame
    tf.word_wrap = True
    p = tf.paragraphs[0]
    p.text = title
    p.font.size = Pt(24)
    p.font.bold = True
    p.font.color.rgb = ITS_NAVY

    # Footer
    ft = slide.shapes.add_textbox(Inches(0.6), Inches(7.05), Inches(12.1), Inches(0.3))
    fp = ft.text_frame.paragraphs[0]
    fp.text = f"EA234503 Visi Komputer · Tugas CPMK 4 · Kayla Riza Putri Irjayanto (5054241028) · Slide {slide_num}/14"
    fp.font.size = Pt(9.5)
    fp.font.color.rgb = TEXT_MUTED


def _add_bullets(slide, left: float, top: float, width: float, height: float, bullets: List[str], font_size: int = 14) -> None:
    tb = slide.shapes.add_textbox(Inches(left), Inches(top), Inches(width), Inches(height))
    tf = tb.text_frame
    tf.word_wrap = True
    for i, line in enumerate(bullets):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.text = f"• {line}"
        p.font.size = Pt(font_size)
        p.font.color.rgb = TEXT_DARK
        p.space_after = Pt(6)


def _add_picture_fit(slide, img_path: Path, left: float, top: float, max_w: float, max_h: float) -> bool:
    if not img_path.exists():
        box = slide.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(left), Inches(top), Inches(max_w), Inches(max_h))
        box.fill.solid()
        box.fill.fore_color.rgb = CARD_BG
        box.line.color.rgb = ITS_BLUE
        p = box.text_frame.paragraphs[0]
        p.text = f"[Gambar belum tersedia: {img_path.name}\nJalankan `python run_all.py` setelah mengisi data/raw/]"
        p.alignment = PP_ALIGN.CENTER
        p.font.size = Pt(12)
        p.font.color.rgb = TEXT_MUTED
        return False

    from PIL import Image

    with Image.open(img_path) as im:
        iw, ih = im.size
    aspect = iw / float(ih)
    w, h = max_w, max_w / aspect
    if h > max_h:
        h = max_h
        w = max_h * aspect
    x = left + (max_w - w) / 2.0
    y = top + (max_h - h) / 2.0
    slide.shapes.add_picture(str(img_path), Inches(x), Inches(y), width=Inches(w), height=Inches(h))
    return True


def _add_table(slide, df: pd.DataFrame, left: float, top: float, width: float, height: float, font_size: int = 10) -> None:
    rows, cols = df.shape[0] + 1, df.shape[1]
    shape = slide.shapes.add_table(rows, cols, Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table
    compact = rows >= 8
    v_margin = Inches(0.025) if compact else Inches(0.05)
    for c_idx, col_name in enumerate(df.columns):
        cell = table.cell(0, c_idx)
        cell.margin_top = v_margin
        cell.margin_bottom = v_margin
        cell.fill.solid()
        cell.fill.fore_color.rgb = ITS_NAVY
        p = cell.text_frame.paragraphs[0]
        p.text = str(col_name)
        p.font.size = Pt(font_size)
        p.font.bold = True
        p.font.color.rgb = WHITE
    for r_idx, (_, row) in enumerate(df.iterrows(), start=1):
        for c_idx, val in enumerate(row):
            cell = table.cell(r_idx, c_idx)
            cell.margin_top = v_margin
            cell.margin_bottom = v_margin
            if r_idx % 2 == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = CARD_BG
            p = cell.text_frame.paragraphs[0]
            p.text = str(val)
            p.font.size = Pt(font_size)
            p.font.color.rgb = TEXT_DARK


def export_pptx_to_pdf(pptx_path: Path, pdf_path: Path) -> bool:
    """Konversi PPTX ke PDF menggunakan PowerPoint COM (Windows) jika tersedia."""
    ps_script = (
        f"$ppt = New-Object -ComObject PowerPoint.Application; "
        f"$pres = $ppt.Presentations.Open('{pptx_path.resolve()}', $true, $false, $false); "
        f"$pres.SaveAs('{pdf_path.resolve()}', 32); "
        f"$pres.Close(); $ppt.Quit()"
    )
    try:
        res = subprocess.run(["powershell", "-NoProfile", "-Command", ps_script], capture_output=True, text=True, timeout=60)
        return res.returncode == 0 and pdf_path.exists()
    except Exception:
        return False


def build_presentation(
    repo_dir: Path,
    outputs_dir: Path,
    template_path: Optional[Path],
    out_pptx: Path,
    do_export_pdf: bool = False,
) -> Path:
    using_template = template_path is not None and template_path.exists()
    if using_template:
        prs = Presentation(str(template_path))
        # Hapus slide contoh bawaan template jika ada
        while len(prs.slides) > 0:
            r_id = prs.slides._sldIdLst[0].rId
            prs.part.drop_rel(r_id)
            del prs.slides._sldIdLst[0]
    else:
        prs = Presentation()
        prs.slide_width = Inches(13.333)
        prs.slide_height = Inches(7.5)

    blank_layout = _pick_layout(prs, ["Blank", "Kosong"], 6)
    title_layout = _pick_layout(prs, ["Judul Presentasi", "Title Slide"], 0)
    content_layout = _pick_layout(prs, ["Judul dan Konten", "Title and Content"], 1) if using_template else blank_layout

    tables_dir = outputs_dir / "tables"
    figs_dir = outputs_dir / "figures"
    commit_info = get_hypothesis_commit_info(repo_dir)

    def new_content_slide(title_text: str, slide_no: int):
        s = prs.slides.add_slide(content_layout if using_template else blank_layout)
        if using_template:
            _clear_extra_placeholders(s, {0})
        _add_header_bar(s, title_text, slide_no, using_template)
        return s

    # === SLIDE 1: Judul Presentasi ===
    s1 = prs.slides.add_slide(title_layout if using_template else blank_layout)
    if using_template:
        if s1.shapes.title:
            s1.shapes.title.text = "Evaluasi Komparatif Metode Image Inpainting pada Mask Persegi"
        if len(s1.placeholders) > 1:
            s1.placeholders[1].text = (
                "Track I: Inpainting (Telea vs. Patch-Based SSD vs. LaMa)\n"
                "Kayla Riza Putri Irjayanto · NRP 5054241028\n"
                "EA234503 Visi Komputer · Departemen Teknik Informatika ITS"
            )
    else:
        bg = s1.shapes.add_shape(MSO_SHAPE.RECTANGLE, Inches(0), Inches(0), Inches(13.333), Inches(7.5))
        bg.fill.solid()
        bg.fill.fore_color.rgb = ITS_BLUE
        bg.line.fill.background()

        tb = s1.shapes.add_textbox(Inches(0.9), Inches(1.8), Inches(11.5), Inches(2.2))
        tf = tb.text_frame
        tf.word_wrap = True
        p = tf.paragraphs[0]
        p.text = "Evaluasi Komparatif Metode Image Inpainting\npada Mask Persegi 10%, 25%, dan 40%"
        p.font.size = Pt(36)
        p.font.bold = True
        p.font.color.rgb = WHITE

        pill = s1.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(0.9), Inches(4.1), Inches(7.6), Inches(0.65))
        pill.fill.solid()
        pill.fill.fore_color.rgb = ITS_YELLOW
        pill.line.fill.background()
        pp = pill.text_frame.paragraphs[0]
        pp.text = "Track I: Image Inpainting · Tugas CPMK 4 Computational Photography"
        pp.font.size = Pt(16)
        pp.font.bold = True
        pp.font.color.rgb = ITS_NAVY

        meta = s1.shapes.add_textbox(Inches(0.9), Inches(5.4), Inches(11.0), Inches(1.2))
        mp = meta.text_frame.paragraphs[0]
        mp.text = "Kayla Riza Putri Irjayanto · NRP 5054241028"
        mp.font.size = Pt(18)
        mp.font.bold = True
        mp.font.color.rgb = WHITE
        mp2 = meta.text_frame.add_paragraph()
        mp2.text = "EA234503 Visi Komputer · Departemen Teknik Informatika · Institut Teknologi Sepuluh Nopember"
        mp2.font.size = Pt(13)
        mp2.font.color.rgb = WHITE

    # === SLIDE 2: Penugasan NRP ===
    s2 = new_content_slide("Penugasan Berbasis NRP (5054241028)", 2)
    df_nrp = pd.DataFrame(
        [
            ["Digit Terakhir", "D1 = 8 (Genap)", "Track I — Image Inpainting"],
            ["Baseline Wajib", "Track I", "cv2.inpaint Telea (klasik) + LaMa pretrained (deep learning)"],
            ["Metode Ketiga", "D2 = 2 → 2 mod 3 = 2", "Patch-Based Inpainting buatan sendiri (SSD + isi dari tepi ke dalam)"],
            ["Variasi Eksperimen", "D3 = 0 → 0 mod 3 = 0", "Mask persegi dengan rasio luas 10%, 25%, dan 40%"],
        ],
        columns=["Komponen", "Perhitungan NRP", "Ketentuan Wajib"],
    )
    _add_table(s2, df_nrp, 0.65, 1.35, 12.0, 2.8, font_size=13)
    _add_bullets(
        s2,
        0.65,
        4.45,
        12.0,
        2.2,
        [
            "Lingkungan eksperimen lokal: Python 3.13, OpenCV, PyTorch + CUDA (NVIDIA RTX 3050 6GB Laptop GPU).",
            "Reproducibility: seluruh tabel dan gambar direproduksi satu perintah via `python run_all.py` dengan seed tetap (42).",
            "Bobot pretrained Big-LaMa tidak di-commit ke Git; diunduh otomatis melalui `download_models.py`.",
        ],
        font_size=14,
    )

    # === SLIDE 3: Data Personal ===
    s3 = new_content_slide("Data Personal: 10+ Foto Asli, Frame NRP, & Kondisi Sulit", 3)
    _add_picture_fit(s3, figs_dir / "kolase_data_personal.png", 0.55, 1.15, 7.8, 5.65)
    exif_notes = [
        "Minimal 10 foto pribadi dipotret sendiri di kampus ITS / lingkungan pribadi dengan EXIF utuh di data/raw/.",
        "Setiap foto dilengkapi 1 frame NRP pendamping (kertas NRP 5054241028 + tanggal di lokasi sama).",
        "Kondisi sulit wajib Track I: ≥ 2 foto bertekstur (rumput/bata/kain) & ≥ 1 kasus mask besar memotong struktur bangunan.",
        "Ground truth diperoleh dari foto asli sebelum diberi mask persegi 10%, 25%, dan 40%.",
    ]
    exif_csv = tables_dir / "exif_report.csv"
    if exif_csv.exists():
        df_ex = pd.read_csv(exif_csv)
        df_p = df_ex[~df_ex["is_external"]] if "is_external" in df_ex.columns else df_ex
        exif_notes.append(
            f"Audit otomatis: {len(df_p)} foto personal, EXIF utuh {int(df_p['exif_intact'].sum())}/{len(df_p)}, "
            f"frame NRP {int(df_p['has_nrp_frame'].sum())}/{len(df_p)}."
        )
    _add_bullets(s3, 8.55, 1.35, 4.3, 5.4, exif_notes, font_size=13)

    # === SLIDE 4: Hipotesis (dari HIPOTESIS.md + tanggal commit) ===
    s4 = new_content_slide("Hipotesis Pra-Eksperimen (HIPOTESIS.md)", 4)
    _add_bullets(
        s4,
        0.65,
        1.25,
        12.0,
        5.5,
        [
            f"Bukti commit pra-eksperimen: {commit_info}",
            "H1 (Mask 25%–40%): LaMa diprediksi unggul pada LPIPS, SSIM, dan PSNR berkat receptive field global (FFC) dan loss perseptual + adversarial.",
            "H2 (Degradasi Telea): Telea akan menurun drastis pada mask 25%–40% akibat difusi lokal (blur dan color bleeding).",
            "H3 (Patch-Based SSD): Unggul atas Telea pada tekstur repetitif (rumput, bata, kain), namun gagal (patch mismatch/seam) saat lubang 40% memotong struktur unik.",
            "H4 (Metrik & Subyektif): Metrik area mask lebih kontras daripada seluruh citra; LPIPS lebih selaras dengan pilihan responden daripada PSNR.",
            "H5 (Waktu Proses): Telea (CPU) & LaMa (GPU) jauh lebih cepat daripada Patch-Based SSD (pencarian iteratif).",
        ],
        font_size=14,
    )

    # === SLIDE 5: Metode 1 & 2 (Telea & LaMa) ===
    s5 = new_content_slide("Metode: Baseline Klasik (Telea) & Deep Learning (LaMa)", 5)
    _add_bullets(
        s5,
        0.65,
        1.25,
        5.8,
        5.5,
        [
            "1. Telea (cv2.INPAINT_TELEA, 2004):",
            "Mengisi lubang dari batas luar ke dalam mengikuti urutan Fast Marching Method (jarak Eikonal |∇T| = 1).",
            "Estimasi piksel p = Σ w(p,q) [I(q) + ∇I(q)·(p−q)] / Σ w(p,q) dengan bobot arah, jarak, dan level-set.",
            "Keunggulan: sangat cepat O(N log N) di CPU. Kelemahan: efek low-pass blur pada mask besar.",
        ],
        font_size=13,
    )
    _add_bullets(
        s5,
        6.75,
        1.25,
        5.9,
        5.5,
        [
            "2. LaMa — Large Mask Inpainting (Suvorov et al., 2022):",
            "Menggunakan Fast Fourier Convolutions (FFC): cabang lokal (konvolusi spasial) + cabang global (FFT 2D → conv spektral → iFFT).",
            "Receptive field mencakup seluruh citra sejak lapisan awal sehingga mampu merekonstruksi struktur geometris periodik/panjang.",
            "Desain Loss: High Receptive Field Perceptual Loss (HRFPL) + Adversarial Loss (PatchGAN) + Feature Matching + R1 regularization (menghindari blur L2).",
        ],
        font_size=13,
    )

    # === SLIDE 6: Metode 3 (Patch-Based SSD) & Pipeline ===
    s6 = new_content_slide("Metode Buatan Sendiri (Patch-Based SSD) & Pipeline Eksperimen", 6)
    _add_bullets(
        s6,
        0.65,
        1.25,
        12.0,
        5.5,
        [
            "3. Patch-Based SSD (Implementasi Sendiri ala Criminisi et al., 2004):",
            "Langkah 1 (Batas lubang): deteksi fill front δΩ dengan erosi morfologi 3×3.",
            "Langkah 2 (Prioritas tepi ke dalam): P(p) = C(p) · D(p), di mana C(p) = rata-rata confidence patch dan D(p) = |∇I_p^⊥ · n_p| / 255 + ε (kekuatan isophote menabrak normal batas).",
            "Langkah 3 (Pencarian patch SSD di ruang warna CIE L*a*b*): cari patch valid q* yang meminimalkan SSD(p*, q) = Σ_{u∈Ψ} W(u) ||Φ(p*+u) − Φ(q+u)||² (sebanding jarak perseptual ΔE_76², diekspansi eksak lewat korelasi cepat; opsi RGB juga tersedia).",
            "Langkah 4 (Pengisian & update): salin hanya piksel kosong dari Ψ_{q*} ke Ψ_{p*}, set C(u) = C(p*), ulangi hingga seluruh lubang tertutup.",
            "Pipeline Reproduksi: data/raw/ → audit EXIF → mask persegi 10/25/40% → 3 metode → metrik (mask & full) + ablasi + blind test → laporan & live demo (`infer_single.py`).",
        ],
        font_size=13,
    )

    # === SLIDE 7: Hasil Kuantitatif ===
    s7 = new_content_slide("Hasil Kuantitatif: Metrik Mask & Seluruh Citra + Waktu Proses", 7)
    _add_picture_fit(s7, figs_dir / "perbandingan_metrik.png", 0.55, 1.08, 12.2, 2.85)
    sum_csv = tables_dir / "ringkasan_per_metode_rasio.csv"
    if sum_csv.exists():
        df_s = pd.read_csv(sum_csv)
        def _short_dev(d: str) -> str:
            s = str(d)
            if "RTX 3050" in s:
                return "GPU (RTX 3050)"
            return s
        disp = pd.DataFrame(
            {
                "Mask": (df_s["mask_ratio"] * 100).round(0).astype(int).astype(str) + "%",
                "Metode": df_s["method"],
                "PSNR(mask)": df_s["psnr_mask_mean"].map(lambda v: f"{v:.2f}"),
                "SSIM(mask)": df_s["ssim_mask_mean"].map(lambda v: f"{v:.3f}"),
                "LPIPS(mask)": df_s["lpips_mask_mean"].map(lambda v: f"{v:.3f}"),
                "PSNR(full)": df_s["psnr_full_mean"].map(lambda v: f"{v:.2f}"),
                "LPIPS(full)": df_s["lpips_full_mean"].map(lambda v: f"{v:.3f}"),
                "Waktu(s)": df_s["runtime_sec_mean"].map(lambda v: f"{v:.3f}"),
                "Perangkat": df_s["device"].map(_short_dev),
            }
        )
        _add_table(s7, disp, 0.55, 4.02, 12.2, 2.75, font_size=9.5)
    else:
        _add_bullets(s7, 0.65, 4.4, 12.0, 2.0, ["Tabel ringkasan metrik akan terisi otomatis setelah menjalankan `python run_all.py`."], font_size=13)

    # === SLIDE 8: Hasil Kualitatif & Penilaian Subyektif ===
    s8 = new_content_slide("Hasil Kualitatif: Grid Perbandingan + Zoom & Survei Responden", 8)
    grids_dir = figs_dir / "grids"
    grid_tex = grids_dir / "grid_foto_06_r25.png"
    grid_str = grids_dir / "grid_foto_08_r25.png"
    if not grid_tex.exists():
        grid_imgs = sorted(grids_dir.glob("*_r25.png")) if grids_dir.exists() else []
        grid_tex = grid_imgs[0] if grid_imgs else (grids_dir / "grid_sample_r25.png")
    _add_picture_fit(s8, grid_tex, 0.45, 1.12, 8.2, 2.75)
    if grid_str.exists():
        _add_picture_fit(s8, grid_str, 0.45, 4.02, 8.2, 2.75)
    sub_fig = figs_dir / "penilaian_subyektif.png"
    if sub_fig.exists():
        _add_picture_fit(s8, sub_fig, 8.8, 1.2, 4.1, 3.1)
    else:
        _add_bullets(
            s8,
            8.8,
            1.25,
            4.1,
            3.1,
            [
                "Survei blind test (≥ 5 responden, urutan A/B/C diacak) siap di outputs/survey/blind_survey.html.",
                "Simpan hasil suara ke data/subjective_votes.csv lalu jalankan ulang `python run_all.py` untuk memperbarui grafik ini.",
            ],
            font_size=11.5,
        )
    _add_bullets(
        s8,
        8.8,
        4.45,
        4.1,
        2.45,
        [
            "foto_06 (rumput 25%): Telea blur silang-X (LPIPS 0,898); Patch-SSD CIE Lab tajam (0,316); LaMa paling alami (0,287).",
            "foto_08 (rel vertikal 25%): Patch-SSD CIE Lab menyambung garis lurus dengan LPIPS 0,106 (mengungguli LaMa 0,118).",
        ],
        font_size=11.5,
    )

    # === SLIDE 9: Studi Ablasi ===
    s9 = new_content_slide("Studi Ablasi Parameter (≥ 4 Nilai) & Interpretasi", 9)
    _add_picture_fit(s9, figs_dir / "ablasi_patch_size.png", 0.55, 1.12, 12.2, 2.55)
    _add_picture_fit(s9, figs_dir / "ablasi_telea_radius.png", 0.55, 3.72, 12.2, 2.55)
    _add_bullets(
        s9,
        0.55,
        6.30,
        12.2,
        0.75,
        [
            "Patch-SSD (CIE Lab): patch_size=13 optimal PSNR (12,58 dB, 9,85 s — 6,3× lebih cepat dari patch=5); CIE Lab vs RGB (11 foto, 25%): PSNR 15,74 vs 15,09 dB (+0,65 dB), LPIPS 0,456 vs 0,508 (-10,3%). Telea: radius 3→31 memperburuk LPIPS monoton (0,712→0,793).",
        ],
        font_size=11,
    )

    # === SLIDE 10: Hipotesis vs Hasil ===
    s10 = new_content_slide("Perbandingan Hipotesis vs. Hasil Eksperimen (11 Foto Personal)", 10)
    df_hv = pd.DataFrame(
        [
            ["H1 (LaMa unggul 25–40%)", "LaMa terbaik LPIPS, SSIM, PSNR", "Terbukti Penuh — 25%: 18,75 dB / 0,509 / 0,363; 40%: 17,48 dB / 0,504 / 0,426", "FFC receptive field global + HRFPL + adversarial loss"],
            ["H2 (Telea blur 25–40%)", "Degradasi tajam & color bleeding", "Terbukti Sebagian — LPIPS terburuk (0,622→0,679); kalah PSNR 10–25% dari Patch-SSD Lab", "Low-pass FMM blur menekan MSE di 40% namun sangat kabur secara visual"],
            ["H3 (Patch-SSD tekstur)", "Unggul di tekstur, gagal objek unik", "Terbukti Penuh — LPIPS tekstur 0,445 vs Telea 0,779; gagal di foto_02 (0,682)", "SSD CIE Lab ΔE_76² unggul di rumput/rel, tetap gagal tanpa exemplar objek unik"],
            ["H4 (Mask vs full & LPIPS)", "Area mask kontras; LPIPS akurat", "Terbukti Penuh — foto_06 Telea PSNR tertinggi (13,50) tapi LPIPS 0,898", "Piksel luar mask mendilusi PSNR full; LPIPS tangkap blur"],
            ["H5 (Waktu komputasi)", "Telea ≈ LaMa(GPU) ≪ Patch-SSD", "Terbukti Penuh — Telea 0,02–0,05s; LaMa 0,33–0,86s; Patch-SSD 5,3–30,2s", "FMM lokal & forward pass GPU paralel vs pencarian SSD iteratif"],
        ],
        columns=["Hipotesis", "Prediksi Awal", "Status & Hasil Aktual", "Analisis Mengapa"],
    )
    _add_table(s10, df_hv, 0.45, 1.2, 12.4, 5.5, font_size=10.5)

    # === SLIDE 11 & 12: Kasus Gagal (>= 3) ===
    fail_figs = sorted(figs_dir.glob("kasus_gagal_*.png")) if figs_dir.exists() else []
    s11 = new_content_slide("Analisis Kasus Gagal #1 dan #2 (Gambar, Zoom, & Teori)", 11)
    _add_picture_fit(s11, fail_figs[0] if len(fail_figs) >= 1 else figs_dir / "kasus_gagal_1.png", 0.5, 1.12, 12.3, 2.75)
    _add_picture_fit(s11, fail_figs[1] if len(fail_figs) >= 2 else figs_dir / "kasus_gagal_2.png", 0.5, 4.05, 12.3, 2.75)

    s12 = new_content_slide("Analisis Kasus Gagal #3 & Usulan Perbaikan", 12)
    _add_picture_fit(s12, fail_figs[2] if len(fail_figs) >= 3 else figs_dir / "kasus_gagal_3.png", 0.5, 1.12, 12.3, 3.05)
    _add_bullets(
        s12,
        0.6,
        4.32,
        12.1,
        2.55,
        [
            "#1 Telea (foto_06 rumput 40%, LPIPS 0,916): difusi FMM orde-1 menciptakan pola kabur silang-X → perbaiki dengan metode exemplar atau FFC.",
            "#2 Patch-SSD (foto_02 bantal Kinder Joy 25%, LPIPS 0,682; turun dari 0,721 setelah upgrade CIE Lab): tidak ada exemplar logo tengah sehingga menyalin teks 'SURPRISE' → perbaiki lebih lanjut dengan PatchMatch multi-skala / prior semantik.",
            "#3 LaMa (foto_04 Kotak P3K 40%, PSNR 8,89 dB): seluruh isi kaca tertutup mask sehingga generator mengganti pintu menjadi panel putih solid (semantic ambiguity) → perbaiki dengan edge/text-guided diffusion inpainting.",
        ],
        font_size=12.5,
    )

    # === SLIDE 13: Deklarasi AI ===
    s13 = new_content_slide("Deklarasi Penggunaan AI (AI_DECLARATION.md)", 13)
    df_ai = pd.DataFrame(
        [
            ["Antigravity (Gemini)", "Implementasi modul Telea, LaMa, Patch-SSD, evaluasi, visualisasi, & laporan", "src/*.py, run_all.py, infer_single.py, build_pptx.py", "Seluruh data personal 11 foto + frame NRP diambil sendiri; hasil diverifikasi"],
            ["Koreksi #1 (Git Path)", "Set-Location PowerShell tanpa -LiteralPath gagal pada kurung siku [5]", "Inisialisasi Git", "Dideteksi dari stderr; hapus .git salah lokasi & pakai -LiteralPath"],
            ["Koreksi #2 (Numerik SSD)", "Tie-breaking float32 negatif (-1e-7) & warmup LaMa 64×64 bias timing", "src/patch_ssd.py, src/lama.py", "Dideteksi lewat visualisasi & runtime; tambah clamp 0 + spatial tie-break + warmup per shape"],
            ["Koreksi #3 (Memori & EXIF)", "_ArrayMemoryError di loop Patch-SSD + kolase tanpa exif_transpose", "src/patch_ssd.py, run_all.py, src/visualize.py", "Optimasi ROI + grayscale inkremental + hapus cache RAM + exif_transpose"],
        ],
        columns=["Kategori", "Temuan / Peran", "Bagian Terkait", "Deteksi & Perbaikan"],
    )
    _add_table(s13, df_ai, 0.45, 1.25, 12.4, 5.2, font_size=10.5)

    # === SLIDE 14: Kesimpulan, Etika, & Referensi ===
    s14 = new_content_slide("Kesimpulan, Etika Computational Photography, & Referensi", 14)
    _add_bullets(
        s14,
        0.65,
        1.25,
        12.0,
        5.5,
        [
            "Kesimpulan: Kualitas inpainting bergantung kuat pada luas mask dan sifat konten (halus vs. tekstur repetitif vs. struktur global). LaMa unggul pada mask besar & struktur global, Patch-SSD mempertahankan ketajaman tekstur lokal, sedangkan Telea paling ringan namun gagal pada lubang luas.",
            "Etika & Integritas Citra: Teknik inpainting dapat menghapus bukti visual atau memanipulasi foto jurnalistik/forensik. Pengambilan data wajib menghormati izin subjek foto, dan hasil rekayasa inpainting wajib disertai keterbukaan (disclosure) serta metadata provenance.",
            "Referensi Utama:",
            "  [1] Telea, A. (2004). An Image Inpainting Technique Based on the Fast Marching Method. Journal of Graphics Tools, 9(1), 23–34.",
            "  [2] Criminisi, A., Pérez, P., & Toyama, K. (2004). Region Filling and Object Removal by Exemplar-Based Image Inpainting. IEEE TIP, 13(9), 1200–1212.",
            "  [3] Suvorov, R. et al. (2022). Resolution-robust Large Mask Inpainting with Fourier Convolutions (LaMa). IEEE/CVF WACV.",
            "  [4] Zhang, R. et al. (2018). The Unreasonable Effectiveness of Deep Features as a Perceptual Metric (LPIPS). IEEE/CVF CVPR.",
        ],
        font_size=12.5,
    )

    out_pptx.parent.mkdir(parents=True, exist_ok=True)
    prs.save(str(out_pptx))
    print(f"[OK] Presentasi disimpan: {out_pptx} (template={'IF_PPT_Template_1' if using_template else 'fallback ITS/IF'})")

    if do_export_pdf:
        pdf_path = out_pptx.with_suffix(".pdf")
        if export_pptx_to_pdf(out_pptx, pdf_path):
            print(f"[OK] PDF diekspor via PowerPoint: {pdf_path}")
        else:
            print(f"[WARN] Ekspor PDF otomatis gagal (PowerPoint COM tidak tersedia). Ekspor manual dari {out_pptx} ke PDF.")

    return out_pptx


def main() -> None:
    parser = argparse.ArgumentParser(description="Bangun presentasi 14 slide wajib Tugas CPMK 4.")
    parser.add_argument(
        "--template",
        type=Path,
        default=Path("templates/IF_PPT_Template_1.pptx"),
        help="Path ke template IF_PPT_Template_1.pptx (jika sudah diunduh).",
    )
    parser.add_argument("--outputs-dir", type=Path, default=Path("outputs"), help="Folder keluaran eksperimen.")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("presentasi/5054241028_KaylaRizaPutriIrjayanto_CPMK4_Inpainting.pptx"),
        help="Path output .pptx.",
    )
    parser.add_argument("--export-pdf", action="store_true", help="Ekspor otomatis ke .pdf via PowerPoint COM.")
    args = parser.parse_args()

    repo_dir = Path(__file__).resolve().parent
    build_presentation(
        repo_dir=repo_dir,
        outputs_dir=args.outputs_dir,
        template_path=args.template if args.template.exists() else None,
        out_pptx=args.out,
        do_export_pdf=args.export_pdf,
    )


if __name__ == "__main__":
    main()
