"""Generator mask persegi deterministik untuk variasi D3 = 0 (rasio luas 10%, 25%, dan 40%)."""

from __future__ import annotations

import math
from typing import Tuple

import numpy as np


MASK_RATIOS = (0.10, 0.25, 0.40)


def create_square_mask(
    shape_hw: Tuple[int, int],
    area_ratio: float,
    center_frac: Tuple[float, float] = (0.5, 0.5),
    border_margin: int = 12,
) -> Tuple[np.ndarray, Tuple[int, int, int, int]]:
    """Buat mask persegi biner uint8 {0, 255} dengan luas mendekati `area_ratio * H * W`.

    Parameters
    ----------
    shape_hw : Tuple[int, int]
        Ukuran citra (H, W).
    area_ratio : float
        Proporsi luas mask terhadap seluruh citra (misal 0.10, 0.25, 0.40).
    center_frac : Tuple[float, float]
        Posisi pusat relatif (cx_frac, cy_frac) dalam rentang [0, 1].
    border_margin : int
        Margin minimum dari tepi citra agar selalu tersedia area valid di sekeliling mask.

    Returns
    -------
    mask_u8 : np.ndarray
        Mask biner uint8 {0, 255}, nilai 255 = area hilang.
    bbox : Tuple[int, int, int, int]
        Koordinat kotak mask (y0, x0, y1, x1).
    """
    h, w = shape_hw
    if not (0.0 < area_ratio < 0.85):
        raise ValueError(f"area_ratio harus berada di antara 0 dan 0.85, diterima: {area_ratio}")

    target_area = area_ratio * float(h * w)
    max_side = max(8, min(h, w) - 2 * border_margin)
    side = int(round(math.sqrt(target_area)))
    side = max(8, min(side, max_side))

    cx = int(round(center_frac[0] * w))
    cy = int(round(center_frac[1] * h))

    x0 = cx - side // 2
    y0 = cy - side // 2

    # Pastikan kotak tidak keluar dari margin citra
    x0 = max(border_margin, min(x0, w - border_margin - side))
    y0 = max(border_margin, min(y0, h - border_margin - side))
    x1 = x0 + side
    y1 = y0 + side

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[y0:y1, x0:x1] = 255
    return mask, (y0, x0, y1, x1)


def get_mask_bbox(mask_u8: np.ndarray) -> Tuple[int, int, int, int]:
    """Ambil bounding box ketat (y0, x0, y1, x1) dari mask biner."""
    ys, xs = np.nonzero(mask_u8 > 127)
    if len(ys) == 0:
        h, w = mask_u8.shape[:2]
        return (0, 0, h, w)
    return int(ys.min()), int(xs.min()), int(ys.max()) + 1, int(xs.max()) + 1
