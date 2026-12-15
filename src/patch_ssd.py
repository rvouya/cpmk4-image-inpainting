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
   Sum of Squared Differences (SSD) khusus pada piksel yang sudah diketahui:
       SSD(p*, q) = sum_{u in Psi} W(u) * || I(p* + u) - I(q + u) ||_2^2
4. Salin piksel yang masih kosong di patch target Psi_{p*} dari patch sumber Psi_{q*},
   perbarui confidence C(u) = C(p*), dan ulangi dari tepi menuju pusat lubang hingga selesai.
"""

from __future__ import annotations

import time
from typing import Tuple

import cv2
import numpy as np


def _compute_masked_isophote(gray_f32: np.ndarray, filled: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Hitung gradien citra (gx, gy) hanya pada piksel valid yang tetangganya juga valid.

    Mencegah gradien semu (artificial edge) yang sangat besar di tepi lubang bernilai 0.
    """
    valid = filled.astype(np.uint8)
    # Piksel interior valid: semua tetangga 3x3 sudah terisi
    interior = cv2.erode(valid, np.ones((3, 3), dtype=np.uint8)) > 0

    gx = cv2.Sobel(gray_f32, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(gray_f32, cv2.CV_32F, 0, 1, ksize=3) / 8.0

    gx = np.where(interior, gx, 0.0)
    gy = np.where(interior, gy, 0.0)
    # Isophote = rotasi 90 derajat dari vektor gradien: (-gy, gx)
    iso_x = -gy
    iso_y = gx
    return iso_x, iso_y


def _compute_boundary_normals(filled: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Hitung vektor normal satuan (nx, ny) pada batas lubang dari gradien mask terisi."""
    filled_f = filled.astype(np.float32)
    nx = cv2.Sobel(filled_f, cv2.CV_32F, 1, 0, ksize=3)
    ny = cv2.Sobel(filled_f, cv2.CV_32F, 0, 1, ksize=3)
    norm = np.hypot(nx, ny)
    norm = np.where(norm > 1e-6, norm, 1.0)
    return nx / norm, ny / norm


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

    # Tentukan jendela pencarian (search_radius <= 0 berarti seluruh citra valid)
    if search_radius > 0:
        y_min = max(r, py - search_radius)
        y_max = min(h - r - 1, py + search_radius)
        x_min = max(r, px - search_radius)
        x_max = min(w - r - 1, px + search_radius)
        if not np.any(valid_source_centers[y_min : y_max + 1, x_min : x_max + 1]):
            y_min, y_max, x_min, x_max = r, h - r - 1, r, w - r - 1
    else:
        y_min, y_max, x_min, x_max = r, h - r - 1, r, w - r - 1

    # Potong ROI sumber termasuk margin setengah patch r
    roi = source_img_01[y_min - r : y_max + r + 1, x_min - r : x_max + r + 1]
    roi_sq = source_sq_01[y_min - r : y_max + r + 1, x_min - r : x_max + r + 1]
    valid_roi = valid_source_centers[y_min : y_max + 1, x_min : x_max + 1]

    w_mask = known_mask.astype(np.float32)
    # Ekspansi eksak Masked SSD per kanal warna (R, G, B) dengan cv2.matchTemplate (TM_CCORR)
    ssd_map = np.zeros(valid_roi.shape, dtype=np.float32)
    for c in range(3):
        roi_c = roi[:, :, c]
        roi_sq_c = roi_sq[:, :, c]
        t_c = target_patch_01[:, :, c]
        wt_c = w_mask * t_c

        term_i2 = cv2.matchTemplate(roi_sq_c, w_mask, cv2.TM_CCORR)
        term_it = cv2.matchTemplate(roi_c, wt_c, cv2.TM_CCORR)
        term_t2 = float(np.sum(wt_c * t_c))

        ssd_map += term_i2 - 2.0 * term_it + term_t2

    # Hilangkan noise negatif pembulatan float32 dan tambahkan tie-breaker kedekatan spasial mikro
    ssd_map = np.maximum(ssd_map, 0.0)
    ys = np.arange(y_min, y_max + 1, dtype=np.float32)[:, None] - float(py)
    xs = np.arange(x_min, x_max + 1, dtype=np.float32)[None, :] - float(px)
    spatial_tiebreak = 1e-4 * (ys * ys + xs * xs) / float(h * h + w * w)
    ssd_map = ssd_map + spatial_tiebreak

    # Hanya izinkan patch sumber yang 100% berada di area valid citra asli
    ssd_map = np.where(valid_roi, ssd_map, np.inf)

    best_flat = int(np.argmin(ssd_map))
    rel_y, rel_x = divmod(best_flat, ssd_map.shape[1])
    return y_min + rel_y, x_min + rel_x


def inpaint_patch_ssd(
    img_rgb: np.ndarray,
    mask_u8: np.ndarray,
    patch_size: int = 9,
    search_radius: int = 0,
    use_data_term: bool = True,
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

    t0 = time.perf_counter()

    h, w = img_rgb.shape[:2]
    r = patch_size // 2
    mask_bin = mask_u8 > 127

    if not np.any(mask_bin):
        return img_rgb.copy(), time.perf_counter() - t0

    # Citra kerja ternormalisasi [0, 1] untuk stabilitas numerik SSD
    source_01 = img_rgb.astype(np.float32) / 255.0
    source_sq_01 = source_01 * source_01
    work_01 = source_01.copy()
    work_01[mask_bin] = 0.0

    filled = ~mask_bin
    confidence = filled.astype(np.float32)

    # Peta pusat patch sumber yang 100% berisi piksel valid asli (tidak tumpang tindih dengan mask awal)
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

    kernel_3x3 = np.ones((3, 3), dtype=np.uint8)
    eps = 1e-3

    for _ in range(max_iters):
        missing = ~filled
        if not np.any(missing):
            break

        # 1. Deteksi batas lubang (fill front delta_Omega): piksel hilang yang bersebelahan dengan piksel valid
        missing_u8 = missing.astype(np.uint8)
        eroded = cv2.erode(missing_u8, kernel_3x3)
        boundary = (missing_u8 - eroded) > 0
        if not np.any(boundary):
            boundary = missing

        by, bx = np.nonzero(boundary)

        # 2. Hitung Confidence term C(p): rata-rata confidence pada jendela patch_size x patch_size
        conf_map = cv2.boxFilter(
            confidence,
            ddepth=cv2.CV_32F,
            ksize=(patch_size, patch_size),
            normalize=True,
            borderType=cv2.BORDER_CONSTANT,
        )
        c_vals = conf_map[by, bx]

        # 3. Hitung Data term D(p) = |isophote . normal| / 255 + eps
        if use_data_term:
            gray_f32 = cv2.cvtColor((work_01 * 255.0).astype(np.float32), cv2.COLOR_RGB2GRAY)
            iso_x, iso_y = _compute_masked_isophote(gray_f32, filled)
            nx, ny = _compute_boundary_normals(filled)

            # Ambil isophote terkuat dalam patch di sekitar setiap piksel batas
            iso_mag = np.hypot(iso_x, iso_y)
            d_vals = np.empty(len(by), dtype=np.float32)
            for idx, (y, x) in enumerate(zip(by, bx)):
                y0, y1 = max(0, y - r), min(h, y + r + 1)
                x0, x1 = max(0, x - r), min(w, x + r + 1)
                mag_patch = iso_mag[y0:y1, x0:x1]
                best_k = int(np.argmax(mag_patch))
                ky, kx = divmod(best_k, mag_patch.shape[1])
                ix = iso_x[y0 + ky, x0 + kx]
                iy = iso_y[y0 + ky, x0 + kx]
                d_vals[idx] = abs(ix * nx[y, x] + iy * ny[y, x]) / 255.0 + eps
            priorities = c_vals * d_vals
        else:
            priorities = c_vals + eps

        # Pilih piksel batas p* dengan prioritas tertinggi
        best_idx = int(np.argmax(priorities))
        py = int(np.clip(by[best_idx], r, h - r - 1))
        px = int(np.clip(bx[best_idx], r, w - r - 1))
        c_star = float(conf_map[py, px])

        # 4. Cari patch sumber terbaik q* menggunakan Masked SSD
        target_patch = work_01[py - r : py + r + 1, px - r : px + r + 1]
        known_mask = filled[py - r : py + r + 1, px - r : px + r + 1]

        sy, sx = _find_best_patch_ssd(
            source_img_01=source_01,
            source_sq_01=source_sq_01,
            valid_source_centers=valid_source_centers,
            target_patch_01=target_patch,
            known_mask=known_mask,
            center_yx=(py, px),
            patch_size=patch_size,
            search_radius=search_radius,
        )

        # 5. Salin hanya piksel yang masih kosong dari patch sumber Psi_{q*} ke Psi_{p*}
        src_patch = source_01[sy - r : sy + r + 1, sx - r : sx + r + 1]
        to_fill = ~known_mask

        work_slice = work_01[py - r : py + r + 1, px - r : px + r + 1]
        work_slice[to_fill] = src_patch[to_fill]

        conf_slice = confidence[py - r : py + r + 1, px - r : px + r + 1]
        conf_slice[to_fill] = c_star

        filled[py - r : py + r + 1, px - r : px + r + 1] = True

    elapsed = time.perf_counter() - t0
    result_u8 = np.clip(np.round(work_01 * 255.0), 0, 255).astype(np.uint8)
    out = img_rgb.copy()
    out[mask_bin] = result_u8[mask_bin]
    return out, elapsed
