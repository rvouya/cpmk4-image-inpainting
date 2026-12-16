"""Metode 3 (Implementasi Sendiri, D2 = 2 -> 2 mod 3 = 2):
Patch-Based Inpainting dengan Pencarian Patch SSD dan Pengisian Prioritas dari Tepi ke Dalam.

Mengacu pada algoritma Exemplar-Based Image Inpainting (Criminisi et al., 2004):
1. Deteksi batas lubang (fill front delta_Omega) menggunakan operasi morfologi.
2. Hitung prioritas setiap piksel batas p:
       P(p) = C(p) * D(p)
   - Confidence term C(p): rata-rata kepercayaan piksel valid pada jendela patch di sekitar p.
   - Data term D(p) = |grad_perp(I_p) . n_p| / 255 + eps: kekuatan isophote (garis struktur)
     yang menabrak vektor normal batas n_p agar tepi struktur diperpanjang lebih dulu.
3. Cari patch exemplar terbaik q* di wilayah valid citra asal yang meminimalkan
   Sum of Squared Differences (SSD) khusus pada piksel yang sudah diketahui pada
   ruang warna perseptual CIE L*a*b* (sebanding langsung dengan Delta E_76^2;
   ruang warna RGB juga tersedia untuk perbandingan/ablasi):
       SSD(p*, q) = sum_{u in Psi} W(u) * || Phi(p* + u) - Phi(q + u) ||_2^2
4. Salin piksel yang masih kosong di patch target Psi_{p*} dari patch sumber Psi_{q*},
   perbarui confidence C(u) = C(p*), dan ulangi dari tepi menuju pusat lubang hingga selesai.
"""

from __future__ import annotations

import time
from typing import Tuple

import cv2
import numpy as np


def _compute_masked_isophote(gray_f32: np.ndarray, filled: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Hitung isophote (-gy, gx) hanya pada piksel valid interior agar bebas gradien tepi semu."""
    valid = filled.astype(np.uint8)
    interior = cv2.erode(valid, np.ones((3, 3), dtype=np.uint8)) > 0

    gx = cv2.Sobel(gray_f32, cv2.CV_32F, 1, 0, ksize=3) * (1.0 / 8.0)
    gy = cv2.Sobel(gray_f32, cv2.CV_32F, 0, 1, ksize=3) * (1.0 / 8.0)

    gx[~interior] = 0.0
    gy[~interior] = 0.0
    # Isophote = rotasi 90 derajat dari vektor gradien: (-gy, gx)
    return -gy, gx


def _compute_boundary_normals(filled: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Hitung vektor normal satuan (nx, ny) pada batas lubang dari gradien mask terisi."""
    filled_f = filled.astype(np.float32)
    nx = cv2.Sobel(filled_f, cv2.CV_32F, 1, 0, ksize=3)
    ny = cv2.Sobel(filled_f, cv2.CV_32F, 0, 1, ksize=3)
    norm = np.hypot(nx, ny)
    norm = np.where(norm > 1e-6, norm, 1.0)
    nx /= norm
    ny /= norm
    return nx, ny


def _find_best_patch_ssd(
    source_img_01: np.ndarray,
    source_sq_01: np.ndarray,
    valid_source_centers: np.ndarray,
    target_patch_01: np.ndarray,
    known_mask: np.ndarray,
    center_yx: Tuple[int, int],
    patch_size: int,
    search_radius: int = 0,
) -> Tuple[int, int]:
    """Cari pusat patch sumber (sy, sx) dengan SSD terkecil terhadap piksel valid di target_patch.

    Menggunakan ekspansi aljabar eksak dari Masked SSD:
        SSD(q) = sum_c [ (I_c^2 * W)(q) - 2 (I_c * (W * T_c))(q) + sum(W * T_c^2) ]
    ditambah tie-breaker jarak spasial mikro (1e-4) agar pada area polos (SSD = 0)
    pemilihan patch tidak terganggu noise pembulatan float32 dan memilih exemplar terdekat.
    """
    h, w, _ = source_img_01.shape
    r = patch_size // 2
    py, px = center_yx

    if search_radius > 0:
        y_min = max(r, py - search_radius)
        y_max = min(h - r - 1, py + search_radius)
        x_min = max(r, px - search_radius)
        x_max = min(w - r - 1, px + search_radius)
        if not np.any(valid_source_centers[y_min : y_max + 1, x_min : x_max + 1]):
            y_min, y_max, x_min, x_max = r, h - r - 1, r, w - r - 1
    else:
        y_min, y_max, x_min, x_max = r, h - r - 1, r, w - r - 1

    roi = source_img_01[y_min - r : y_max + r + 1, x_min - r : x_max + r + 1]
    roi_sq = source_sq_01[y_min - r : y_max + r + 1, x_min - r : x_max + r + 1]
    valid_roi = valid_source_centers[y_min : y_max + 1, x_min : x_max + 1]

    w_mask = known_mask.astype(np.float32)
    ssd_map = np.zeros(valid_roi.shape, dtype=np.float32)
    for c in range(3):
        roi_c = roi[:, :, c]
        roi_sq_c = roi_sq[:, :, c]
        t_c = target_patch_01[:, :, c]
        wt_c = w_mask * t_c

        term_i2 = cv2.matchTemplate(roi_sq_c, w_mask, cv2.TM_CCORR)
        term_it = cv2.matchTemplate(roi_c, wt_c, cv2.TM_CCORR)
        term_t2 = float(np.sum(wt_c * t_c))

        ssd_map += term_i2
        ssd_map -= 2.0 * term_it
        ssd_map += term_t2

    np.maximum(ssd_map, 0.0, out=ssd_map)
    ys = np.arange(y_min, y_max + 1, dtype=np.float32)[:, None] - float(py)
    xs = np.arange(x_min, x_max + 1, dtype=np.float32)[None, :] - float(px)
    ssd_map += (1e-4 / float(h * h + w * w)) * (ys * ys + xs * xs)

    ssd_map[~valid_roi] = np.inf

    best_flat = int(np.argmin(ssd_map))
    rel_y, rel_x = divmod(best_flat, ssd_map.shape[1])
    return y_min + rel_y, x_min + rel_x


def inpaint_patch_ssd(
    img_rgb: np.ndarray,
    mask_u8: np.ndarray,
    patch_size: int = 9,
    search_radius: int = 0,
    use_data_term: bool = True,
    color_space: str = "lab",
    max_iters: int = 20000,
) -> Tuple[np.ndarray, float]:
    """Jalankan patch-based inpainting (SSD + isi dari tepi ke dalam) pada citra RGB uint8.

    Parameters
    ----------
    img_rgb : np.ndarray
        Citra masukan (H, W, 3), dtype uint8, RGB.
    mask_u8 : np.ndarray
        Mask biner (H, W), dtype uint8 (> 127 menandakan area hilang).
    patch_size : int
        Ukuran sisi patch (bilangan ganjil >= 3, misal 5, 9, 13, 17).
    search_radius : int
        Radius pencarian exemplar di sekitar target (0 = seluruh citra valid).
    use_data_term : bool
        Jika True, prioritas P(p) = C(p) * D(p); jika False, hanya C(p) (untuk ablasi/demo).
    color_space : str
        Ruang warna pencarian SSD: 'lab' (CIE L*a*b* perseptual, default) atau 'rgb'.
    max_iters : int
        Batas aman jumlah iterasi pengisian patch.

    Returns
    -------
    result_rgb : np.ndarray
        Citra hasil inpainting RGB uint8.
    elapsed_sec : float
        Waktu eksekusi dalam detik (CPU).
    """
    if patch_size < 3 or patch_size % 2 == 0:
        raise ValueError(f"patch_size harus bilangan ganjil >= 3, diterima: {patch_size}")
    color_space_norm = color_space.strip().lower()
    if color_space_norm not in ("lab", "rgb"):
        raise ValueError(f"color_space harus 'lab' atau 'rgb', diterima: {color_space!r}")

    t0 = time.perf_counter()

    h, w = img_rgb.shape[:2]
    r = patch_size // 2
    mask_bin = mask_u8 > 127

    if not np.any(mask_bin):
        return img_rgb.copy(), time.perf_counter() - t0

    # Citra RGB keluaran, peta fitur pencarian SSD (CIE Lab / RGB), dan grayscale dipelihara inkremental
    work_rgb = img_rgb.copy()
    source_rgb_01 = img_rgb.astype(np.float32) * (1.0 / 255.0)
    if color_space_norm == "lab":
        # Float32 RGB [0,1] -> CIE L*a*b* sejati (L* in [0,100], a*,b* in [-127,127]);
        # pembagian 100 mempertahankan proporsi jarak perseptual Delta E_76^2 secara eksak.
        source_feat = cv2.cvtColor(source_rgb_01, cv2.COLOR_RGB2LAB) * (1.0 / 100.0)
    else:
        source_feat = source_rgb_01
    source_sq_feat = source_feat * source_feat
    work_feat = source_feat.copy()
    work_feat[mask_bin] = 0.0

    source_gray = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    work_gray = source_gray.copy()
    work_gray[mask_bin] = 0.0

    filled = ~mask_bin
    confidence = filled.astype(np.float32)

    # Peta pusat patch sumber yang 100% berisi piksel valid asli
    init_valid_u8 = filled.astype(np.uint8)
    valid_source_centers = cv2.erode(init_valid_u8, np.ones((patch_size, patch_size), dtype=np.uint8)) > 0
    valid_source_centers[:r, :] = False
    valid_source_centers[h - r :, :] = False
    valid_source_centers[:, :r] = False
    valid_source_centers[:, w - r :] = False

    if not np.any(valid_source_centers):
        raise ValueError(
            "Tidak ada patch sumber valid yang muat di luar mask. Perkecil patch_size atau ukuran mask."
        )

    # ROI mask + margin untuk komputasi prioritas batas yang cepat & hemat RAM
    my, mx = np.nonzero(mask_bin)
    roi_y0 = max(0, int(my.min()) - r - 3)
    roi_y1 = min(h, int(my.max()) + r + 4)
    roi_x0 = max(0, int(mx.min()) - r - 3)
    roi_x1 = min(w, int(mx.max()) + r + 4)

    kernel_3x3 = np.ones((3, 3), dtype=np.uint8)
    eps = 1e-3

    for _ in range(max_iters):
        filled_roi = filled[roi_y0:roi_y1, roi_x0:roi_x1]
        missing_roi = ~filled_roi
        if not np.any(missing_roi):
            break

        # 1. Deteksi batas lubang (fill front delta_Omega) pada ROI mask
        missing_u8 = missing_roi.astype(np.uint8)
        eroded = cv2.erode(missing_u8, kernel_3x3)
        boundary_roi = (missing_u8 - eroded) > 0
        if not np.any(boundary_roi):
            boundary_roi = missing_roi

        ry, rx = np.nonzero(boundary_roi)

        # 2. Confidence term C(p) pada ROI mask
        conf_roi = cv2.boxFilter(
            confidence[roi_y0:roi_y1, roi_x0:roi_x1],
            ddepth=cv2.CV_32F,
            ksize=(patch_size, patch_size),
            normalize=True,
            borderType=cv2.BORDER_CONSTANT,
        )
        c_vals = conf_roi[ry, rx]

        # 3. Data term D(p) = |isophote . normal| / 255 + eps pada ROI mask
        if use_data_term:
            gray_roi = work_gray[roi_y0:roi_y1, roi_x0:roi_x1]
            iso_x, iso_y = _compute_masked_isophote(gray_roi, filled_roi)
            nx, ny = _compute_boundary_normals(filled_roi)

            iso_mag = np.hypot(iso_x, iso_y)
            rh, rw = gray_roi.shape
            d_vals = np.empty(len(ry), dtype=np.float32)
            for idx, (y, x) in enumerate(zip(ry, rx)):
                y0, y1 = max(0, y - r), min(rh, y + r + 1)
                x0, x1 = max(0, x - r), min(rw, x + r + 1)
                mag_patch = iso_mag[y0:y1, x0:x1]
                best_k = int(np.argmax(mag_patch))
                ky, kx = divmod(best_k, mag_patch.shape[1])
                ix = iso_x[y0 + ky, x0 + kx]
                iy = iso_y[y0 + ky, x0 + kx]
                d_vals[idx] = abs(ix * nx[y, x] + iy * ny[y, x]) * (1.0 / 255.0) + eps
            priorities = c_vals * d_vals
        else:
            priorities = c_vals + eps

        best_idx = int(np.argmax(priorities))
        py = int(np.clip(roi_y0 + int(ry[best_idx]), r, h - r - 1))
        px = int(np.clip(roi_x0 + int(rx[best_idx]), r, w - r - 1))
        c_star = float(conf_roi[ry[best_idx], rx[best_idx]])

        # 4. Cari patch sumber terbaik q* menggunakan Masked SSD pada ruang warna terpilih (CIE Lab / RGB)
        target_patch = work_feat[py - r : py + r + 1, px - r : px + r + 1]
        known_mask = filled[py - r : py + r + 1, px - r : px + r + 1]

        sy, sx = _find_best_patch_ssd(
            source_img_01=source_feat,
            source_sq_01=source_sq_feat,
            valid_source_centers=valid_source_centers,
            target_patch_01=target_patch,
            known_mask=known_mask,
            center_yx=(py, px),
            patch_size=patch_size,
            search_radius=search_radius,
        )

        # 5. Salin hanya piksel kosong dari Psi_{q*} ke Psi_{p*} (RGB + fitur Lab/RGB + grayscale + confidence)
        to_fill = ~known_mask

        work_rgb[py - r : py + r + 1, px - r : px + r + 1][to_fill] = img_rgb[
            sy - r : sy + r + 1, sx - r : sx + r + 1
        ][to_fill]
        work_feat[py - r : py + r + 1, px - r : px + r + 1][to_fill] = source_feat[
            sy - r : sy + r + 1, sx - r : sx + r + 1
        ][to_fill]
        work_gray[py - r : py + r + 1, px - r : px + r + 1][to_fill] = source_gray[
            sy - r : sy + r + 1, sx - r : sx + r + 1
        ][to_fill]
        confidence[py - r : py + r + 1, px - r : px + r + 1][to_fill] = c_star
        filled[py - r : py + r + 1, px - r : px + r + 1] = True

    elapsed = time.perf_counter() - t0
    return work_rgb, elapsed
