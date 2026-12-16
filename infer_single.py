"""CLI Live Demo Unseen Input (Bobot Penilaian K1 = 50%).

Menerima path citra baru dan mask (atau rasio mask persegi) langsung sebagai argumen,
menjalankan metode wajib Track I (Telea, Patch-Based SSD, LaMa), mengubah parameter
secara dinamis sesuai permintaan dosen, menampilkan metrik & waktu proses, serta
menyimpan visualisasi grid berdampingan + zoom wilayah kritis.

Contoh pemakaian saat live demo:
    python infer_single.py --image path/to/unseen.jpg --mask path/to/mask.png
    python infer_single.py --image path/to/unseen.jpg --mask path/to/mask.png --patch-size 13 --telea-radius 15
    python infer_single.py --image path/to/unseen.jpg --mask-ratio 0.25 --no-data-term
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict

import pandas as pd

from src.lama import LamaInpainter
from src.masks import create_square_mask
from src.metrics import MetricsEvaluator
from src.patch_ssd import inpaint_patch_ssd
from src.telea import inpaint_telea
from src.utils import load_image_rgb, load_mask_binary, save_image_rgb, set_seed
from src.visualize import save_comparison_grid


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live Demo Pipeline — Track I Inpainting (NRP 5054241028)."
    )
    parser.add_argument("--image", type=Path, required=True, help="Path citra masukan (JPG/PNG/HEIC).")
    parser.add_argument(
        "--mask",
        type=Path,
        default=None,
        help="Path citra mask biner (putih >127 = area hilang). Jika kosong, dibuat mask persegi.",
    )
    parser.add_argument(
        "--mask-ratio",
        type=float,
        default=0.25,
        help="Rasio luas mask persegi jika --mask tidak diberikan (default: 0.25).",
    )
    parser.add_argument(
        "--methods",
        nargs="+",
        default=["telea", "patch_ssd", "lama"],
        choices=["telea", "patch_ssd", "lama"],
        help="Daftar metode yang dijalankan (default: telea patch_ssd lama).",
    )
    parser.add_argument("--telea-radius", type=int, default=3, help="Parameter inpaintRadius untuk Telea.")
    parser.add_argument("--patch-size", type=int, default=9, help="Ukuran patch ganjil untuk Patch-Based SSD.")
    parser.add_argument(
        "--search-radius",
        type=int,
        default=0,
        help="Radius pencarian patch SSD (0 = seluruh citra valid).",
    )
    parser.add_argument(
        "--no-data-term",
        action="store_true",
        help="Nonaktifkan data term isophote D(p) pada Patch-SSD (hanya confidence C(p)).",
    )
    parser.add_argument(
        "--color-space",
        choices=["lab", "rgb"],
        default="lab",
        help="Ruang warna pencarian SSD pada Patch-SSD: 'lab' (CIE Lab perseptual, default) atau 'rgb'.",
    )
    parser.add_argument("--max-side", type=int, default=384, help="Sisi maksimum citra saat diproses (default: 384).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    parser.add_argument("--cpu", action="store_true", help="Paksa inferensi LaMa & LPIPS di CPU.")
    parser.add_argument("--no-lpips", action="store_true", help="Lewati perhitungan LPIPS (lebih cepat).")
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("outputs/live_demo"),
        help="Direktori penyimpanan hasil demo.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    img_rgb = load_image_rgb(args.image, max_side=args.max_side)
    h, w = img_rgb.shape[:2]

    if args.mask is not None:
        mask_u8 = load_mask_binary(args.mask, target_shape=(h, w))
        mask_desc = f"mask={args.mask.name} ({(mask_u8 > 127).mean() * 100:.1f}%)"
    else:
        mask_u8, _ = create_square_mask((h, w), area_ratio=args.mask_ratio)
        mask_desc = f"square {int(round(args.mask_ratio * 100))}%"

    print(f"[INFO] Citra: {args.image} ({w}x{h}) | {mask_desc}")
    print(
        f"[INFO] Parameter: telea_radius={args.telea_radius}, "
        f"patch_size={args.patch_size}, color_space={args.color_space}, "
        f"search_radius={args.search_radius}, use_data_term={not args.no_data_term}"
    )

    evaluator = MetricsEvaluator(use_lpips=not args.no_lpips, prefer_cuda=not args.cpu)
    lama = LamaInpainter(prefer_cuda=not args.cpu) if "lama" in args.methods else None

    results: Dict[str, any] = {}
    metrics_map: Dict[str, Dict[str, float]] = {}
    rows = []

    out_dir = args.output_dir / args.image.stem
    out_dir.mkdir(parents=True, exist_ok=True)
    save_image_rgb(out_dir / "ground_truth.png", img_rgb)
    save_image_rgb(out_dir / "mask.png", mask_u8)

    for method in args.methods:
        if method == "telea":
            pred, elapsed = inpaint_telea(img_rgb, mask_u8, inpaint_radius=args.telea_radius)
            device_used = "CPU"
        elif method == "patch_ssd":
            pred, elapsed = inpaint_patch_ssd(
                img_rgb,
                mask_u8,
                patch_size=args.patch_size,
                search_radius=args.search_radius,
                use_data_term=not args.no_data_term,
                color_space=args.color_space,
            )
            device_used = "CPU"
        elif method == "lama":
            assert lama is not None
            pred, elapsed = lama.inpaint(img_rgb, mask_u8)
            device_used = lama.device_label
        else:
            continue

        met = evaluator.evaluate(pred, img_rgb, mask_u8)
        met["runtime_sec"] = elapsed
        results[method] = pred
        metrics_map[method] = met
        save_image_rgb(out_dir / f"pred_{method}.png", pred)

        rows.append(
            {
                "method": method,
                "psnr_mask": round(met["psnr_mask"], 3),
                "ssim_mask": round(met["ssim_mask"], 4),
                "lpips_mask": round(met["lpips_mask"], 4),
                "psnr_full": round(met["psnr_full"], 3),
                "ssim_full": round(met["ssim_full"], 4),
                "lpips_full": round(met["lpips_full"], 4),
                "runtime_sec": round(elapsed, 4),
                "device": device_used,
            }
        )

    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "metrics.csv", index=False)

    grid_path = out_dir / "comparison_grid.png"
    save_comparison_grid(
        out_path=grid_path,
        img_gt=img_rgb,
        mask_u8=mask_u8,
        results=results,
        metrics_by_method=metrics_map,
        title=(
            f"Live Demo: {args.image.name} ({mask_desc}) | "
            f"patch={args.patch_size} ({args.color_space.upper()}), telea_r={args.telea_radius}"
        ),
        method_order=args.methods,
    )

    print("\n=== HASIL LIVE DEMO ===")
    print(df.to_string(index=False))
    print(f"\n[OK] Grid perbandingan disimpan ke: {grid_path}")


if __name__ == "__main__":
    main()
