"""Visualisasi ilmiah: grid perbandingan + zoom, grafik metrik, ablasi, kasus gagal, kolase, dan survei buta."""

from __future__ import annotations

import base64
import io
import json
import random
from pathlib import Path
from typing import Any, Dict, List, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass

from src.masks import get_mask_bbox
from src.utils import apply_mask_overlay


METHOD_DISPLAY = {
    "telea": "Telea (Klasik)",
    "patch_ssd": "Patch-SSD (Buatan Sendiri)",
    "lama": "LaMa (Deep Learning)",
}

METHOD_COLORS = {
    "telea": "#D95F02",
    "patch_ssd": "#1B9E77",
    "lama": "#005BAC",
}

plt.rcParams.update(
    {
        "font.family": "DejaVu Sans",
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "grid.alpha": 0.25,
        "figure.dpi": 180,
    }
)


def _compute_zoom_window(
    shape_hw: Tuple[int, int],
    mask_u8: np.ndarray,
    pad_frac: float = 0.22,
) -> Tuple[int, int, int, int]:
    """Tentukan jendela zoom di sekitar batas kritis mask (termasuk margin luar mask)."""
    h, w = shape_hw
    y0, x0, y1, x1 = get_mask_bbox(mask_u8)
    bh, bw = y1 - y0, x1 - x0
    py = max(16, int(round(bh * pad_frac)))
    px = max(16, int(round(bw * pad_frac)))
    zy0 = max(0, y0 - py)
    zx0 = max(0, x0 - px)
    zy1 = min(h, y1 + py)
    zx1 = min(w, x1 + px)
    return zy0, zx0, zy1, zx1


def save_comparison_grid(
    out_path: Path,
    img_gt: np.ndarray,
    mask_u8: np.ndarray,
    results: Dict[str, np.ndarray],
    metrics_by_method: Dict[str, Dict[str, float]],
    title: str,
    method_order: List[str] | None = None,
) -> None:
    """Simpan grid berdampingan: Baris 1 = citra penuh + kotak zoom, Baris 2 = potongan zoom wilayah kritis."""
    if method_order is None:
        method_order = [m for m in ("telea", "patch_ssd", "lama") if m in results]

    masked_vis = apply_mask_overlay(img_gt, mask_u8, fill_color=(240, 240, 240))
    zy0, zx0, zy1, zx1 = _compute_zoom_window(img_gt.shape[:2], mask_u8)

    panels: List[Tuple[str, np.ndarray, str]] = [("Masukan (Masked)", masked_vis, "")]
    for m in method_order:
        met = metrics_by_method.get(m, {})
        sub = ""
        if met:
            psnr_v = met.get("psnr_mask", float("nan"))
            ssim_v = met.get("ssim_mask", float("nan"))
            lpips_v = met.get("lpips_mask", float("nan"))
            t_v = met.get("runtime_sec", float("nan"))
            sub = f"PSNR {psnr_v:.2f} | SSIM {ssim_v:.3f}\nLPIPS {lpips_v:.3f} | {t_v:.2f}s"
        panels.append((METHOD_DISPLAY.get(m, m), results[m], sub))
    panels.append(("Acuan (Ground Truth)", img_gt, ""))

    ncols = len(panels)
    fig, axes = plt.subplots(2, ncols, figsize=(3.3 * ncols, 6.2), gridspec_kw={"hspace": 0.18, "wspace": 0.06})

    for col, (label, img, sub) in enumerate(panels):
        ax_top = axes[0, col]
        ax_bot = axes[1, col]

        ax_top.imshow(img)
        rect = patches.Rectangle(
            (zx0, zy0),
            zx1 - zx0,
            zy1 - zy0,
            linewidth=1.5,
            edgecolor="#FFCC00",
            facecolor="none",
            linestyle="--",
        )
        ax_top.add_patch(rect)
        ax_top.set_title(label, fontsize=10, fontweight="bold", pad=6)
        ax_top.axis("off")

        crop = img[zy0:zy1, zx0:zx1]
        ax_bot.imshow(crop)
        if sub:
            ax_bot.set_xlabel(sub, fontsize=8.5, labelpad=4)
        ax_bot.set_xticks([])
        ax_bot.set_yticks([])
        for sp in ax_bot.spines.values():
            sp.set_visible(True)
            sp.set_edgecolor("#FFCC00")
            sp.set_linewidth(1.2)

    axes[0, 0].set_ylabel("Citra Penuh", fontsize=9, fontweight="bold")
    axes[1, 0].set_ylabel("Zoom Batas Mask", fontsize=9, fontweight="bold")

    fig.suptitle(title, fontsize=12, fontweight="bold", y=0.98)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_failure_case_figure(
    out_path: Path,
    img_gt: np.ndarray,
    mask_u8: np.ndarray,
    pred_rgb: np.ndarray,
    method_name: str,
    title: str,
    diagnosis_note: str,
    metrics: Dict[str, float],
) -> None:
    """Visualisasi khusus kasus gagal: Input Masked, Hasil Metode, Zoom Kritis, Ground Truth Zoom, & Peta Error."""
    masked_vis = apply_mask_overlay(img_gt, mask_u8, fill_color=(240, 240, 240))
    zy0, zx0, zy1, zx1 = _compute_zoom_window(img_gt.shape[:2], mask_u8, pad_frac=0.18)

    err_map = np.mean(np.abs(pred_rgb.astype(np.float32) - img_gt.astype(np.float32)), axis=2)
    err_crop = err_map[zy0:zy1, zx0:zx1]

    fig, axes = plt.subplots(1, 5, figsize=(16.5, 3.8), gridspec_kw={"wspace": 0.08})

    axes[0].imshow(masked_vis)
    axes[0].set_title("Masukan (Masked)", fontsize=9.5, fontweight="bold")
    axes[0].axis("off")

    axes[1].imshow(pred_rgb)
    rect = patches.Rectangle((zx0, zy0), zx1 - zx0, zy1 - zy0, lw=1.6, ec="#FF3B30", fc="none")
    axes[1].add_patch(rect)
    axes[1].set_title(f"Hasil: {METHOD_DISPLAY.get(method_name, method_name)}", fontsize=9.5, fontweight="bold")
    axes[1].axis("off")

    axes[2].imshow(pred_rgb[zy0:zy1, zx0:zx1])
    axes[2].set_title("Zoom Wilayah Gagal", fontsize=9.5, fontweight="bold")
    axes[2].set_xticks([])
    axes[2].set_yticks([])

    axes[3].imshow(img_gt[zy0:zy1, zx0:zx1])
    axes[3].set_title("Zoom Acuan (GT)", fontsize=9.5, fontweight="bold")
    axes[3].set_xticks([])
    axes[3].set_yticks([])

    im = axes[4].imshow(err_crop, cmap="inferno", vmin=0, vmax=120)
    axes[4].set_title("Peta Error |Pred - GT|", fontsize=9.5, fontweight="bold")
    axes[4].set_xticks([])
    axes[4].set_yticks([])
    plt.colorbar(im, ax=axes[4], fraction=0.046, pad=0.04)

    met_txt = (
        f"PSNR(mask)={metrics['psnr_mask']:.2f} dB | "
        f"SSIM(mask)={metrics['ssim_mask']:.3f} | "
        f"LPIPS(mask)={metrics['lpips_mask']:.3f}"
    )
    fig.suptitle(f"{title}\n{met_txt}", fontsize=11, fontweight="bold", y=1.03)
    fig.text(0.5, -0.05, diagnosis_note, ha="center", va="top", fontsize=9, style="italic", wrap=True)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_metric_comparison(df_results: pd.DataFrame, out_path: Path) -> None:
    """Plot 4 panel: PSNR (mask), SSIM (mask), LPIPS (mask), dan Runtime vs Rasio Mask (10%, 25%, 40%)."""
    df_p = df_results[~df_results["is_external"]].copy()
    if df_p.empty:
        df_p = df_results.copy()

    ratios = sorted(df_p["mask_ratio"].unique())
    methods = [m for m in ("telea", "patch_ssd", "lama") if m in df_p["method"].unique()]

    fig, axes = plt.subplots(1, 4, figsize=(16.5, 4.2))
    specs = [
        ("psnr_mask", "PSNR Wilayah Mask (dB) ↑", False),
        ("ssim_mask", "SSIM Wilayah Mask ↑", False),
        ("lpips_mask", "LPIPS Wilayah Mask ↓", False),
        ("runtime_sec", "Waktu Proses / Citra (detik) ↓", True),
    ]

    for ax, (col, ylabel, log_scale) in zip(axes, specs):
        for m in methods:
            sub = df_p[df_p["method"] == m]
            means = [sub[sub["mask_ratio"] == r][col].mean() for r in ratios]
            stds = [sub[sub["mask_ratio"] == r][col].std(ddof=0) for r in ratios]
            x_pct = [int(round(r * 100)) for r in ratios]
            ax.errorbar(
                x_pct,
                means,
                yerr=stds,
                marker="o",
                linewidth=2.2,
                capsize=4,
                label=METHOD_DISPLAY.get(m, m),
                color=METHOD_COLORS.get(m, None),
            )
        ax.set_xlabel("Rasio Luas Mask Persegi (%)")
        ax.set_ylabel(ylabel)
        ax.set_xticks([int(round(r * 100)) for r in ratios])
        if log_scale:
            ax.set_yscale("log")

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=len(methods), frameon=False, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle("Perbandingan Kuantitatif Metode Inpainting pada Mask Persegi 10%, 25%, 40%", fontsize=12, fontweight="bold", y=1.12)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def plot_ablation_curves(
    df_ablation: pd.DataFrame,
    param_col: str,
    param_label: str,
    title: str,
    out_path: Path,
) -> None:
    """Plot grafik studi ablasi (>= 4 nilai parameter) terhadap PSNR, SSIM, LPIPS (mask), dan waktu."""
    agg = (
        df_ablation.groupby(param_col, as_index=False)[
            ["psnr_mask", "ssim_mask", "lpips_mask", "runtime_sec"]
        ]
        .agg(["mean", "std"])
    )
    x_vals = agg[param_col].values

    fig, axes = plt.subplots(1, 4, figsize=(16.0, 3.9))
    specs = [
        ("psnr_mask", "PSNR Wilayah Mask (dB) ↑", "#005BAC"),
        ("ssim_mask", "SSIM Wilayah Mask ↑", "#1B9E77"),
        ("lpips_mask", "LPIPS Wilayah Mask ↓", "#D95F02"),
        ("runtime_sec", "Waktu Proses (detik) ↓", "#7570B3"),
    ]
    for ax, (col, ylabel, color) in zip(axes, specs):
        y_mean = agg[(col, "mean")].values
        y_std = np.nan_to_num(agg[(col, "std")].values, nan=0.0)
        ax.errorbar(x_vals, y_mean, yerr=y_std, marker="s", linewidth=2.2, capsize=4, color=color)
        for xv, ym in zip(x_vals, y_mean):
            ax.annotate(f"{ym:.2f}", (xv, ym), textcoords="offset points", xytext=(0, 7), ha="center", fontsize=8)
        ax.set_xlabel(param_label)
        ax.set_ylabel(ylabel)
        ax.set_xticks(x_vals)

    fig.suptitle(title, fontsize=12, fontweight="bold", y=1.04)
    plt.tight_layout()
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def save_dataset_collage(records: List[Dict[str, Any]], out_path: Path, thumb_size: Tuple[int, int] = (240, 180)) -> None:
    """Buat kolase seluruh foto personal beserta frame NRP pendamping (untuk Slide 3 presentasi)."""
    personal = [r for r in records if not r["is_external"]]
    if not personal:
        return

    n = len(personal)
    cols = min(6, n) if n > 10 else min(5, n)
    rows = int(np.ceil(n / cols))

    fig, axes = plt.subplots(rows * 2, cols, figsize=(cols * 2.5, rows * 4.2), gridspec_kw={"hspace": 0.28, "wspace": 0.08})
    axes = np.atleast_2d(axes)

    for idx in range(rows * cols):
        r_block = idx // cols
        c = idx % cols
        ax_main = axes[r_block * 2, c]
        ax_nrp = axes[r_block * 2 + 1, c]

        if idx >= n:
            ax_main.axis("off")
            ax_nrp.axis("off")
            continue

        rec = personal[idx]
        with Image.open(rec["path"]) as im:
            im = ImageOps.exif_transpose(im).convert("RGB")
            im.thumbnail((260, 260), Image.Resampling.LANCZOS)
            ax_main.imshow(im)
        cat = rec.get("category", "umum")
        exif_ok = "EXIF OK" if rec["exif"].get("exif_intact") else "No EXIF!"
        ax_main.set_title(f"{rec['id']} ({cat})\n[{exif_ok}]", fontsize=8, fontweight="bold")
        ax_main.axis("off")

        if rec["nrp_path"] is not None:
            with Image.open(rec["nrp_path"]) as im_n:
                im_n = ImageOps.exif_transpose(im_n).convert("RGB")
                im_n.thumbnail((260, 260), Image.Resampling.LANCZOS)
                ax_nrp.imshow(im_n)
            ax_nrp.set_title("Frame NRP", fontsize=7.5, color="#005BAC")
        else:
            ax_nrp.text(0.5, 0.5, "Frame NRP\nBelum Ada", ha="center", va="center", fontsize=8, color="red")
            ax_nrp.set_facecolor("#FDECEC")
        ax_nrp.axis("off")

    fig.suptitle(f"Kolase Data Personal ({n} Foto Asli + Frame NRP Pendamping)", fontsize=13, fontweight="bold", y=0.995)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def _img_to_base64_jpeg(img_rgb: np.ndarray, max_dim: int = 360) -> str:
    im = Image.fromarray(img_rgb)
    if max(im.size) > max_dim:
        im.thumbnail((max_dim, max_dim), Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=85)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def build_blind_survey_html(
    items: List[Dict[str, Any]],
    out_dir: Path,
    seed: int = 42,
) -> Path:
    """Bangun kuesioner HTML mandiri (urutan metode A/B/C diacak per soal) untuk >= 5 responden."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    key_map: Dict[str, Dict[str, str]] = {}
    cards_html: List[str] = []

    for q_idx, item in enumerate(items, start=1):
        qid = f"Q{q_idx:02d}_{item['image_id']}_r{int(round(item['mask_ratio'] * 100))}"
        methods = list(item["results"].keys())
        rng.shuffle(methods)
        labels = ["A", "B", "C"][: len(methods)]
        key_map[qid] = {lbl: m for lbl, m in zip(labels, methods)}

        masked_b64 = _img_to_base64_jpeg(apply_mask_overlay(item["gt"], item["mask"]))
        opt_html = []
        for lbl, m in zip(labels, methods):
            b64 = _img_to_base64_jpeg(item["results"][m])
            opt_html.append(
                f"""
                <label class="opt">
                  <input type="radio" name="{qid}" value="{lbl}" required>
                  <span class="badge">Opsi {lbl}</span>
                  <img src="data:image/jpeg;base64,{b64}" alt="Opsi {lbl}">
                </label>
                """
            )

        cards_html.append(
            f"""
            <section class="card">
              <h3>Soal {q_idx}: {item['image_id']} (Mask {int(round(item['mask_ratio'] * 100))}%)</h3>
              <div class="row">
                <div class="input-box">
                  <span class="badge ref">Citra Rusak (Masukan)</span>
                  <img src="data:image/jpeg;base64,{masked_b64}" alt="Masked">
                </div>
                {''.join(opt_html)}
              </div>
            </section>
            """
        )

    key_path = out_dir / "survey_key.json"
    key_path.write_text(json.dumps(key_map, indent=2), encoding="utf-8")

    html = f"""<!doctype html>
<html lang="id">
<head>
  <meta charset="utf-8">
  <title>Penilaian Subyektif Inpainting — Tugas CPMK 4 (5054241028)</title>
  <style>
    body {{ font-family: system-ui, Segoe UI, sans-serif; max-width: 1180px; margin: 24px auto; padding: 0 16px; background: #f6f8fb; color: #1a2433; }}
    h1 {{ color: #005bac; }}
    .card {{ background: #fff; border-radius: 12px; padding: 16px; margin-bottom: 18px; box-shadow: 0 2px 8px rgba(0,0,0,.06); }}
    .row {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 12px; align-items: start; }}
    .opt, .input-box {{ display: flex; flex-direction: column; align-items: center; gap: 6px; padding: 8px; border: 2px solid #e2e8f0; border-radius: 10px; cursor: pointer; }}
    .opt:has(input:checked) {{ border-color: #005bac; background: #eef6ff; }}
    img {{ width: 100%; border-radius: 6px; }}
    .badge {{ font-weight: 700; font-size: 13px; color: #005bac; }}
    .badge.ref {{ color: #555; }}
    .bar {{ display: flex; gap: 12px; align-items: center; margin: 16px 0; }}
    input[type=text] {{ padding: 8px 12px; border: 1px solid #cbd5e1; border-radius: 8px; font-size: 14px; }}
    button {{ background: #005bac; color: #fff; border: none; padding: 10px 18px; border-radius: 8px; font-weight: 600; cursor: pointer; }}
  </style>
</head>
<body>
  <h1>Survei Blind Test — Evaluasi Kualitatif Image Inpainting</h1>
  <p>Untuk setiap soal, pilih <b>satu hasil (A, B, atau C)</b> yang menurut Anda <b>paling realistis dan mulus</b> mengisi area kosong. Urutan metode diacak secara otomatis pada tiap soal.</p>
  <form id="surveyForm">
    <div class="bar">
      <label><b>Nama / Inisial Responden:</b> <input type="text" id="respName" required placeholder="misal: R01_Budi"></label>
      <button type="submit">Unduh Jawaban (CSV)</button>
    </div>
    {''.join(cards_html)}
    <div class="bar">
      <button type="submit">Simpan & Unduh CSV Jawaban</button>
    </div>
  </form>
  <script>
    const qids = {json.dumps(list(key_map.keys()))};
    document.getElementById('surveyForm').addEventListener('submit', (e) => {{
      e.preventDefault();
      const resp = document.getElementById('respName').value.trim().replaceAll(',', '_');
      let lines = ['respondent,question_id,choice'];
      for (const q of qids) {{
        const el = document.querySelector(`input[name="${{q}}"]:checked`);
        if (!el) {{ alert('Mohon lengkapi semua soal terlebih dahulu.'); return; }}
        lines.push(`${{resp}},${{q}},${{el.value}}`);
      }}
      const blob = new Blob([lines.join('\\n') + '\\n'], {{type: 'text/csv;charset=utf-8;'}});
      const a = document.createElement('a');
      a.href = URL.createObjectURL(blob);
      a.download = `vote_${{resp}}.csv`;
      a.click();
    }});
  </script>
</body>
</html>
"""
    html_path = out_dir / "blind_survey.html"
    html_path.write_text(html, encoding="utf-8")
    return html_path


def aggregate_subjective_votes(
    votes_csv: Path,
    survey_key_json: Path,
    out_csv: Path,
    out_fig: Path,
) -> pd.DataFrame | None:
    """Dekode jawaban responden (A/B/C -> metode asli), simpan tabel suara dan grafik batang."""
    if not votes_csv.exists() or not survey_key_json.exists():
        return None
    df_votes = pd.read_csv(votes_csv)
    if df_votes.empty:
        return None
    key_map = json.loads(survey_key_json.read_text(encoding="utf-8"))

    decoded_methods = []
    for _, row in df_votes.iterrows():
        q = str(row["question_id"]).strip()
        c = str(row["choice"]).strip().upper()
        decoded_methods.append(key_map.get(q, {}).get(c, "unknown"))
    df_votes["method"] = decoded_methods

    summary = (
        df_votes[df_votes["method"] != "unknown"]
        .groupby("method", as_index=False)
        .size()
        .rename(columns={"size": "votes"})
    )
    total_votes = int(summary["votes"].sum())
    n_resp = int(df_votes["respondent"].nunique())
    summary["percentage"] = summary["votes"] / max(total_votes, 1) * 100.0
    summary["n_respondents"] = n_resp
    summary["total_votes"] = total_votes
    summary = summary.sort_values("votes", ascending=False)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(out_csv, index=False)

    fig, ax = plt.subplots(figsize=(6.4, 3.8))
    colors = [METHOD_COLORS.get(m, "#555") for m in summary["method"]]
    labels = [METHOD_DISPLAY.get(m, m) for m in summary["method"]]
    bars = ax.bar(labels, summary["votes"], color=colors, width=0.55)
    for bar, (_, row) in zip(bars, summary.iterrows()):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height() + 0.3,
            f"{int(row['votes'])} ({row['percentage']:.1f}%)",
            ha="center",
            va="bottom",
            fontsize=9.5,
            fontweight="bold",
        )
    ax.set_ylabel("Jumlah Suara Pilihan Paling Realistis")
    ax.set_title(f"Penilaian Subyektif Blind Test ({n_resp} Responden, {total_votes} Suara)", fontweight="bold")
    ax.set_ylim(0, max(summary["votes"].max() * 1.22, 5))
    plt.tight_layout()
    out_fig.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_fig, bbox_inches="tight")
    plt.close(fig)
    return summary
