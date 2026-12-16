"""Satu perintah reproduksi penuh: `python run_all.py`.

Mereproduksi seluruh tabel metrik, grafik perbandingan, grid kualitatif + zoom,
studi ablasi (>= 4 nilai parameter), 3 kasus gagal, kolase data personal, dan
survei penilaian subyektif (blind test) langsung dari `data/raw/`.

Penugasan NRP 5054241028 (D3=0, D2=2, D1=8):
- Track I: Image Inpainting
- Metode: Telea (cv2.INPAINT_TELEA) vs. LaMa (pretrained) vs. Patch-Based SSD (sendiri)
- Variasi: Mask persegi rasio luas 10%, 25%, dan 40%
"""

from __future__ import annotations

import argparse
import gc
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import pandas as pd
from tqdm import tqdm

from download_models import download_lama_weights
from src.exif_prep import discover_dataset
from src.lama import LamaInpainter
from src.masks import MASK_RATIOS, create_square_mask
from src.metrics import MetricsEvaluator
from src.patch_ssd import inpaint_patch_ssd
from src.telea import inpaint_telea
from src.utils import load_image_rgb, save_image_rgb, set_seed
from src.visualize import (
    aggregate_subjective_votes,
    build_blind_survey_html,
    plot_ablation_curves,
    plot_metric_comparison,
    save_comparison_grid,
    save_dataset_collage,
    save_failure_case_figure,
)


PATCH_ABLATION_VALUES = (5, 9, 13, 17)
TELEA_ABLATION_VALUES = (3, 7, 15, 31)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Reproduksi penuh eksperimen Tugas CPMK 4 (NRP 5054241028).")
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw"), help="Folder foto asli + frame NRP.")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("data/photo_manifest.csv"),
        help="CSV opsional berisi kategori kondisi sulit & posisi pusat mask (center_x, center_y).",
    )
    parser.add_argument(
        "--votes-csv",
        type=Path,
        default=Path("data/subjective_votes.csv"),
        help="CSV hasil penilaian subyektif >= 5 responden (jika sudah terkumpul).",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("outputs"), help="Folder keluaran tabel & gambar.")
    parser.add_argument("--max-side", type=int, default=384, help="Resolusi sisi terpanjang citra eksperimen (default: 384).")
    parser.add_argument("--seed", type=int, default=42, help="Seed acak tetap untuk reproducibility.")
    parser.add_argument("--cpu", action="store_true", help="Paksa LaMa & LPIPS berjalan di CPU.")
    parser.add_argument(
        "--ablation-ratio",
        type=float,
        default=0.25,
        help="Rasio mask persegi untuk studi ablasi parameter (default: 0.25).",
    )
    parser.add_argument(
        "--ablation-max-images",
        type=int,
        default=5,
        help="Jumlah foto personal yang dipakai pada studi ablasi (default: 5, 0 = semua foto).",
    )
    parser.add_argument(
        "--patch-color-space",
        choices=["lab", "rgb"],
        default="lab",
        help="Ruang warna pencarian Patch-Based SSD pada eksperimen utama (default: lab).",
    )
    parser.add_argument(
        "--skip-main",
        action="store_true",
        help="Lewati eksperimen utama (muat hasil_per_citra.csv yang ada) dan lanjut ke ablasi & survei.",
    )
    return parser.parse_args()


def _build_failure_diagnosis(method: str, category: str, ratio_pct: int) -> str:
    if method == "telea":
        return (
            f"Penyebab (Teori): Fast Marching Method (Telea) mengisi dari tepi dengan rata-rata berbobot lokal "
            f"orde pertama. Pada mask persegi {ratio_pct}% ({category}), propagasi lokal kehilangan frekuensi "
            f"tinggi sehingga terjadi difusi kabur (blur) dan color bleeding ke tengah lubang. "
            f"Perbaikan: gunakan exemplar/patch-based untuk tekstur atau model receptive-field global (LaMa)."
        )
    if method == "patch_ssd":
        return (
            f"Penyebab (Teori): Pencarian patch SSD (CIE Lab) menyalin tekstur lokal secara verbatim, namun pada lubang "
            f"{ratio_pct}% ({category}) tidak tersedia patch sumber yang cocok dengan geometri/objek unik "
            f"sehingga terjadi patch mismatch, pengulangan berlebih, atau patah struktur (seam). "
            f"Perbaikan: tambahkan PatchMatch multi-skala/rotasi, optimasi energi global, atau prior semantik."
        )
    return (
        f"Penyebab (Teori): Meskipun FFC pada LaMa memiliki receptive field global, pada mask besar {ratio_pct}% "
        f"({category}) informasi struktur unik yang hilang terlalu luas sehingga generator menghasilkan halusinasi "
        f"struktur, pergeseran warna (color bleeding), atau tekstur yang lebih halus dibanding asli. "
        f"Perbaikan: gunakan model inpainting kondisional berbasis difusi atau panduan struktur (edge/line map)."
    )


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    tables_dir = args.output_dir / "tables"
    figs_dir = args.output_dir / "figures"
    grids_dir = figs_dir / "grids"
    preds_dir = args.output_dir / "predictions"
    survey_dir = args.output_dir / "survey"
    for d in (tables_dir, figs_dir, grids_dir, preds_dir, survey_dir):
        d.mkdir(parents=True, exist_ok=True)

    # 1. Audit data personal di data/raw/
    records, df_exif = discover_dataset(args.data_dir, manifest_path=args.manifest)
    if not records:
        print(
            f"[ERROR] Tidak ada foto ditemukan di `{args.data_dir}`.\n"
            f"Silakan taruh minimal 10 foto asli (+ frame NRP pendamping `*_nrp.jpg`) dengan EXIF utuh di `{args.data_dir}`.\n"
            f"Lihat PANDUAN_FOTO_DAN_DEMO.md untuk daftar foto yang dibutuhkan."
        )
        sys.exit(1)

    df_exif.to_csv(tables_dir / "exif_report.csv", index=False)
    personal_records = [r for r in records if not r["is_external"]]
    n_personal = len(personal_records)
    n_exif_ok = int(df_exif[~df_exif["is_external"]]["exif_intact"].sum()) if not df_exif.empty else 0
    n_nrp_ok = int(df_exif[~df_exif["is_external"]]["has_nrp_frame"].sum()) if not df_exif.empty else 0

    print("=== AUDIT DATA PERSONAL ===")
    print(f"Total foto personal : {n_personal} (syarat minimum: 10)")
    print(f"EXIF utuh           : {n_exif_ok}/{n_personal}")
    print(f"Frame NRP tersedia  : {n_nrp_ok}/{n_personal}")
    if n_personal < 10:
        print("[WARN] Jumlah foto personal masih < 10. Lengkapi sebelum pengumpulan final!")
    if n_exif_ok < n_personal:
        print("[WARN] Sebagian foto tidak memiliki EXIF utuh. Pastikan salin file asli (bukan lewat WA)!")
    if n_nrp_ok < n_personal:
        print("[WARN] Sebagian foto belum memiliki frame NRP pendamping (`<nama>_nrp.jpg`).")

    save_dataset_collage(records, figs_dir / "kolase_data_personal.png")

    # 2. Siapkan model LaMa pretrained dan evaluator metrik
    evaluator = MetricsEvaluator(use_lpips=True, prefer_cuda=not args.cpu)
    lama = None
    if not args.skip_main:
        download_lama_weights()
        lama = LamaInpainter(prefer_cuda=not args.cpu)
        print(f"[INFO] Perangkat LaMa/LPIPS: {lama.device_label} | Telea & Patch-SSD: CPU")
    else:
        print("[INFO] Mode --skip-main: memuat hasil eksperimen utama yang sudah tersimpan.")

    # 3. Eksperimen utama: 3 metode x 3 rasio mask persegi (10%, 25%, 40%)
    all_rows: List[Dict[str, Any]] = []
    rec_lookup: Dict[str, Dict[str, Any]] = {r["id"]: r for r in records}
    survey_meta: List[Dict[str, Any]] = []

    if args.skip_main and (tables_dir / "hasil_per_citra.csv").exists():
        df_all = pd.read_csv(tables_dir / "hasil_per_citra.csv")
        for rec in records:
            if not rec["is_external"]:
                survey_meta.append({"image_id": rec["id"], "mask_ratio": 0.25})
    else:
        assert lama is not None
        print("\n=== EKSPERIMEN UTAMA (Telea vs Patch-SSD vs LaMa | Mask 10%, 25%, 40%) ===")
        for rec in tqdm(records, desc="Citra"):
            img_id = rec["id"]
            img_rgb = load_image_rgb(rec["path"], max_side=args.max_side)
            h, w = img_rgb.shape[:2]

            for ratio in MASK_RATIOS:
                ratio_pct = int(round(ratio * 100))
                mask_u8, bbox = create_square_mask((h, w), area_ratio=ratio, center_frac=rec["center_frac"])
                actual_ratio = float((mask_u8 > 127).mean())

                res_telea, t_telea = inpaint_telea(img_rgb, mask_u8, inpaint_radius=3)
                res_patch, t_patch = inpaint_patch_ssd(
                    img_rgb,
                    mask_u8,
                    patch_size=9,
                    search_radius=0,
                    use_data_term=True,
                    color_space=args.patch_color_space,
                )
                res_lama, t_lama = lama.inpaint(img_rgb, mask_u8)

                method_pack = [
                    ("telea", res_telea, t_telea, "CPU"),
                    ("patch_ssd", res_patch, t_patch, "CPU"),
                    ("lama", res_lama, t_lama, lama.device_label),
                ]

                results_dict: Dict[str, np.ndarray] = {}
                metrics_dict: Dict[str, Dict[str, float]] = {}

                for m_name, pred_rgb, elapsed, dev_label in method_pack:
                    met = evaluator.evaluate(pred_rgb, img_rgb, mask_u8)
                    met["runtime_sec"] = elapsed
                    results_dict[m_name] = pred_rgb
                    metrics_dict[m_name] = met

                    save_image_rgb(preds_dir / f"{img_id}_r{ratio_pct}_{m_name}.png", pred_rgb)

                    all_rows.append(
                        {
                            "image_id": img_id,
                            "is_external": rec["is_external"],
                            "category": rec["category"],
                            "width": w,
                            "height": h,
                            "mask_ratio": ratio,
                            "actual_mask_ratio": round(actual_ratio, 4),
                            "method": m_name,
                            "psnr_mask": met["psnr_mask"],
                            "ssim_mask": met["ssim_mask"],
                            "lpips_mask": met["lpips_mask"],
                            "psnr_full": met["psnr_full"],
                            "ssim_full": met["ssim_full"],
                            "lpips_full": met["lpips_full"],
                            "runtime_sec": elapsed,
                            "device": dev_label,
                        }
                    )

                save_comparison_grid(
                    out_path=grids_dir / f"grid_{img_id}_r{ratio_pct}.png",
                    img_gt=img_rgb,
                    mask_u8=mask_u8,
                    results=results_dict,
                    metrics_by_method=metrics_dict,
                    title=f"{img_id} ({rec['category']}) — Mask Persegi {ratio_pct}% ({w}x{h})",
                )

                if not rec["is_external"] and abs(ratio - 0.25) < 1e-6:
                    survey_meta.append({"image_id": img_id, "mask_ratio": ratio})

                del results_dict, metrics_dict, res_telea, res_patch, res_lama, mask_u8
            del img_rgb
            gc.collect()

        # Bebaskan model LaMa setelah eksperimen utama selesai (tidak dipakai di ablasi)
        del lama
        try:
            import torch
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except Exception:
            pass
        gc.collect()

        df_all = pd.DataFrame(all_rows)
        df_all.to_csv(tables_dir / "hasil_per_citra.csv", index=False)

    df_personal = df_all[~df_all["is_external"]].copy()
    if df_personal.empty:
        df_personal = df_all.copy()

    metric_cols = ["psnr_mask", "ssim_mask", "lpips_mask", "psnr_full", "ssim_full", "lpips_full", "runtime_sec"]
    df_summary = (
        df_personal.groupby(["mask_ratio", "method", "device"], as_index=False)[metric_cols]
        .agg(["mean", "std"])
    )
    df_summary.columns = [
        f"{c[0]}_{c[1]}" if c[1] else c[0] for c in df_summary.columns.to_flat_index()
    ]
    df_summary.to_csv(tables_dir / "ringkasan_per_metode_rasio.csv", index=False)

    df_cat = (
        df_personal.groupby(["category", "method"], as_index=False)[metric_cols]
        .mean()
    )
    df_cat.to_csv(tables_dir / "ringkasan_per_kondisi.csv", index=False)

    plot_metric_comparison(df_personal, figs_dir / "perbandingan_metrik.png")

    # 4. Identifikasi & visualisasi >= 3 kasus gagal (1 per metode pada rasio terberat / LPIPS terburuk)
    print("\n=== ANALISIS 3 KASUS GAGAL ===")
    fail_rows = []
    used_images: set[str] = set()
    for idx_f, m_name in enumerate(("telea", "patch_ssd", "lama"), start=1):
        sub_m = df_personal[df_personal["method"] == m_name].sort_values(
            ["lpips_mask", "psnr_mask"], ascending=[False, True]
        )
        chosen = None
        for _, cand in sub_m.iterrows():
            if cand["image_id"] not in used_images or len(df_personal["image_id"].unique()) < 3:
                chosen = cand
                break
        if chosen is None:
            chosen = sub_m.iloc[0]

        img_id = str(chosen["image_id"])
        ratio = float(chosen["mask_ratio"])
        ratio_pct = int(round(ratio * 100))
        used_images.add(img_id)

        rec_f = rec_lookup[img_id]
        gt_f = load_image_rgb(rec_f["path"], max_side=args.max_side)
        mask_f, _ = create_square_mask(gt_f.shape[:2], area_ratio=ratio, center_frac=rec_f["center_frac"])
        pred_f = load_image_rgb(preds_dir / f"{img_id}_r{ratio_pct}_{m_name}.png", max_side=None)
        met_f = {
            "psnr_mask": float(chosen["psnr_mask"]),
            "ssim_mask": float(chosen["ssim_mask"]),
            "lpips_mask": float(chosen["lpips_mask"]),
        }
        diag = _build_failure_diagnosis(m_name, rec_f["category"], ratio_pct)
        save_failure_case_figure(
            out_path=figs_dir / f"kasus_gagal_{idx_f}_{m_name}_{img_id}_r{ratio_pct}.png",
            img_gt=gt_f,
            mask_u8=mask_f,
            pred_rgb=pred_f,
            method_name=m_name,
            title=f"Kasus Gagal #{idx_f}: {m_name.upper()} pada {img_id} ({rec_f['category']}, Mask {ratio_pct}%)",
            diagnosis_note=diag,
            metrics=met_f,
        )
        fail_rows.append(
            {
                "case_no": idx_f,
                "method": m_name,
                "image_id": img_id,
                "category": rec_f["category"],
                "mask_ratio": ratio,
                "psnr_mask": chosen["psnr_mask"],
                "ssim_mask": chosen["ssim_mask"],
                "lpips_mask": chosen["lpips_mask"],
                "diagnosis": diag,
            }
        )
        del gt_f, mask_f, pred_f
    pd.DataFrame(fail_rows).to_csv(tables_dir / "kasus_gagal.csv", index=False)
    gc.collect()

    # 5. Studi Ablasi (>= 4 nilai parameter): Patch-SSD patch_size & Telea inpaintRadius
    print("\n=== STUDI ABLASI (patch_size & telea_radius) ===")
    abl_records = personal_records if personal_records else records
    if args.ablation_max_images > 0:
        abl_records = abl_records[: args.ablation_max_images]

    patch_abl_rows = []
    telea_abl_rows = []
    for rec in tqdm(abl_records, desc="Ablasi"):
        img_rgb = load_image_rgb(rec["path"], max_side=args.max_side)
        mask_u8, _ = create_square_mask(img_rgb.shape[:2], area_ratio=args.ablation_ratio, center_frac=rec["center_frac"])

        for ps in PATCH_ABLATION_VALUES:
            pred, elapsed = inpaint_patch_ssd(
                img_rgb,
                mask_u8,
                patch_size=ps,
                search_radius=0,
                use_data_term=True,
                color_space=args.patch_color_space,
            )
            met = evaluator.evaluate(pred, img_rgb, mask_u8)
            patch_abl_rows.append(
                {
                    "image_id": rec["id"],
                    "category": rec["category"],
                    "mask_ratio": args.ablation_ratio,
                    "patch_size": ps,
                    "psnr_mask": met["psnr_mask"],
                    "ssim_mask": met["ssim_mask"],
                    "lpips_mask": met["lpips_mask"],
                    "runtime_sec": elapsed,
                }
            )

        for rad in TELEA_ABLATION_VALUES:
            pred, elapsed = inpaint_telea(img_rgb, mask_u8, inpaint_radius=rad)
            met = evaluator.evaluate(pred, img_rgb, mask_u8)
            telea_abl_rows.append(
                {
                    "image_id": rec["id"],
                    "category": rec["category"],
                    "mask_ratio": args.ablation_ratio,
                    "inpaint_radius": rad,
                    "psnr_mask": met["psnr_mask"],
                    "ssim_mask": met["ssim_mask"],
                    "lpips_mask": met["lpips_mask"],
                    "runtime_sec": elapsed,
                }
            )
            del pred
        del img_rgb, mask_u8
        gc.collect()

    df_abl_patch = pd.DataFrame(patch_abl_rows)
    df_abl_patch.to_csv(tables_dir / "ablasi_patch_size.csv", index=False)
    plot_ablation_curves(
        df_abl_patch,
        param_col="patch_size",
        param_label="Ukuran Patch (piksel)",
        title=f"Ablasi Patch-Based SSD ({args.patch_color_space.upper()}): Pengaruh patch_size (Mask {int(round(args.ablation_ratio * 100))}%)",
        out_path=figs_dir / "ablasi_patch_size.png",
    )

    df_abl_telea = pd.DataFrame(telea_abl_rows)
    df_abl_telea.to_csv(tables_dir / "ablasi_telea_radius.csv", index=False)
    plot_ablation_curves(
        df_abl_telea,
        param_col="inpaint_radius",
        param_label="Radius Inpainting Telea (piksel)",
        title=f"Ablasi Telea: Pengaruh inpaintRadius (Mask {int(round(args.ablation_ratio * 100))}%)",
        out_path=figs_dir / "ablasi_telea_radius.png",
    )

    # 5b. Perbandingan ruang warna Patch-SSD: RGB vs CIE Lab pada seluruh foto personal (mask 25%)
    print("\n=== PERBANDINGAN RUANG WARNA PATCH-SSD (RGB vs CIE Lab | Mask 25%) ===")
    cs_rows = []
    cs_records = personal_records if personal_records else records
    primary_cs = args.patch_color_space
    other_cs = "rgb" if primary_cs == "lab" else "lab"
    primary_lookup = {}
    sub_primary = df_personal[
        (df_personal["method"] == "patch_ssd")
        & (np.isclose(df_personal["mask_ratio"], args.ablation_ratio))
    ]
    for _, row_p in sub_primary.iterrows():
        primary_lookup[str(row_p["image_id"])] = row_p

    for rec in tqdm(cs_records, desc="RGB vs Lab"):
        img_id = rec["id"]
        if img_id in primary_lookup:
            rp = primary_lookup[img_id]
            cs_rows.append(
                {
                    "image_id": img_id,
                    "category": rec["category"],
                    "mask_ratio": args.ablation_ratio,
                    "color_space": primary_cs,
                    "psnr_mask": float(rp["psnr_mask"]),
                    "ssim_mask": float(rp["ssim_mask"]),
                    "lpips_mask": float(rp["lpips_mask"]),
                    "runtime_sec": float(rp["runtime_sec"]),
                }
            )
        img_rgb = load_image_rgb(rec["path"], max_side=args.max_side)
        mask_u8, _ = create_square_mask(img_rgb.shape[:2], area_ratio=args.ablation_ratio, center_frac=rec["center_frac"])
        pred, elapsed = inpaint_patch_ssd(
            img_rgb, mask_u8, patch_size=9, search_radius=0, use_data_term=True, color_space=other_cs
        )
        met = evaluator.evaluate(pred, img_rgb, mask_u8)
        cs_rows.append(
            {
                "image_id": img_id,
                "category": rec["category"],
                "mask_ratio": args.ablation_ratio,
                "color_space": other_cs,
                "psnr_mask": met["psnr_mask"],
                "ssim_mask": met["ssim_mask"],
                "lpips_mask": met["lpips_mask"],
                "runtime_sec": elapsed,
            }
        )
        del img_rgb, mask_u8, pred
        gc.collect()
    df_cs = pd.DataFrame(cs_rows)
    df_cs.to_csv(tables_dir / "ablasi_color_space.csv", index=False)
    df_cs_sum = df_cs.groupby("color_space", as_index=False)[["psnr_mask", "ssim_mask", "lpips_mask", "runtime_sec"]].mean()
    print(df_cs_sum.round(4).to_string(index=False))

    # 6. Bangun Survei Penilaian Subyektif (Blind Test) & agregasi suara jika CSV sudah ada
    if survey_meta:
        survey_items = []
        for sm in survey_meta:
            sid = sm["image_id"]
            sratio = sm["mask_ratio"]
            spct = int(round(sratio * 100))
            srec = rec_lookup[sid]
            sgt = load_image_rgb(srec["path"], max_side=args.max_side)
            smask, _ = create_square_mask(sgt.shape[:2], area_ratio=sratio, center_frac=srec["center_frac"])
            sres = {
                m: load_image_rgb(preds_dir / f"{sid}_r{spct}_{m}.png", max_side=None)
                for m in ("telea", "patch_ssd", "lama")
            }
            survey_items.append({"image_id": sid, "mask_ratio": sratio, "gt": sgt, "mask": smask, "results": sres})
        survey_html = build_blind_survey_html(survey_items, survey_dir, seed=args.seed)
        del survey_items
        gc.collect()
        print(f"\n[OK] Survei blind test dibuat: {survey_html}")
        summary_sub = aggregate_subjective_votes(
            votes_csv=args.votes_csv,
            survey_key_json=survey_dir / "survey_key.json",
            out_csv=tables_dir / "penilaian_subyektif.csv",
            out_fig=figs_dir / "penilaian_subyektif.png",
        )
        if summary_sub is not None:
            print("[OK] Penilaian subyektif berhasil diagregasi:")
            print(summary_sub.to_string(index=False))
        else:
            print(
                f"[INFO] Belum ada data suara di `{args.votes_csv}`. "
                f"Buka `{survey_html}` untuk mengumpulkan suara dari >= 5 responden, lalu gabungkan ke `{args.votes_csv}`."
            )

    print("\n=== RINGKASAN METRIK RATA-RATA (DATA PERSONAL) ===")
    cols_show = ["mask_ratio", "method", "psnr_mask_mean", "ssim_mask_mean", "lpips_mask_mean", "runtime_sec_mean"]
    print(df_summary[cols_show].round(4).to_string(index=False))
    print(f"\n[SELESAI] Seluruh tabel dan gambar tersimpan di `{args.output_dir}`.")


if __name__ == "__main__":
    main()
