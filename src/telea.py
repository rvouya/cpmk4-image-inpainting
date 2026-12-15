"""Metode 1 (Baseline Klasik): Inpainting Telea berbasis Fast Marching Method (cv2.INPAINT_TELEA)."""

from __future__ import annotations

import time
from typing import Tuple

import cv2
import numpy as np


def inpaint_telea(
    img_rgb: np.ndarray,
    mask_u8: np.ndarray,
    inpaint_radius: int = 3,
) -> Tuple[np.ndarray, float]:
    """Jalankan OpenCV Telea inpainting pada citra RGB uint8 dan mask biner {0, 255}.

    Parameters
    ----------
    img_rgb : np.ndarray
        Citra masukan berbentuk (H, W, 3), dtype uint8, ruang warna RGB.
    mask_u8 : np.ndarray
        Mask biner berbentuk (H, W), dtype uint8, nilai > 0 menandakan area hilang.
    inpaint_radius : int
        Radius tetangga melingkar untuk estimasi berbobot Fast Marching Method (FMM).

    Returns
    -------
    result_rgb : np.ndarray
        Citra hasil inpainting berbentuk (H, W, 3), dtype uint8.
    elapsed_sec : float
        Waktu eksekusi dalam detik (CPU).
    """
    mask_bin = np.where(mask_u8 > 127, 255, 0).astype(np.uint8)
    img_bgr = cv2.cvtColor(img_rgb, cv2.COLOR_RGB2BGR)

    t0 = time.perf_counter()
    res_bgr = cv2.inpaint(img_bgr, mask_bin, float(inpaint_radius), cv2.INPAINT_TELEA)
    elapsed = time.perf_counter() - t0

    res_rgb = cv2.cvtColor(res_bgr, cv2.COLOR_BGR2RGB)
    # Pastikan piksel di luar mask identik dengan citra masukan
    out = img_rgb.copy()
    out[mask_bin > 0] = res_rgb[mask_bin > 0]
    return out, elapsed
