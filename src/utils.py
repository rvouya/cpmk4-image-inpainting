"""Utilitas umum: seed deterministik, I/O citra (termasuk HEIC + EXIF orientasi), dan info perangkat."""

from __future__ import annotations

import os
import random
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np
import torch
from PIL import Image, ImageOps

try:
    import pillow_heif

    pillow_heif.register_heif_opener()
except ImportError:
    pass


SUPPORTED_IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".heic", ".heif", ".webp", ".bmp", ".tif", ".tiff"}


def set_seed(seed: int = 42) -> None:
    """Tetapkan seluruh random seed untuk reproducibility penuh."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def get_device(prefer_cuda: bool = True) -> torch.device:
    """Pilih perangkat komputasi (CUDA jika tersedia dan diizinkan, selain itu CPU)."""
    if prefer_cuda and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def get_device_label(device: torch.device | None = None) -> str:
    """Kembalikan label perangkat yang mudah dibaca untuk tabel evaluasi."""
    if device is None:
        device = get_device()
    if device.type == "cuda" and torch.cuda.is_available():
        return f"GPU ({torch.cuda.get_device_name(0)})"
    return "CPU"


def load_image_rgb(path: str | Path, max_side: int | None = 512) -> np.ndarray:
    """Baca citra (JPG/PNG/HEIC) sebagai RGB uint8 dengan koreksi orientasi EXIF dan resize opsional."""
    img = Image.open(path)
    img = ImageOps.exif_transpose(img).convert("RGB")
    if max_side is not None and max(img.size) > max_side:
        w, h = img.size
        scale = max_side / float(max(w, h))
        new_w = max(8, int(round(w * scale)))
        new_h = max(8, int(round(h * scale)))
        img = img.resize((new_w, new_h), Image.Resampling.LANCZOS)
    return np.asarray(img, dtype=np.uint8)


def load_mask_binary(path: str | Path, target_shape: Tuple[int, int] | None = None) -> np.ndarray:
    """Baca mask grayscale dan konversi ke biner uint8 {0, 255} (255 = area hilang/mask)."""
    m = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if m is None:
        raise FileNotFoundError(f"Mask tidak ditemukan atau tidak valid: {path}")
    if target_shape is not None and m.shape[:2] != target_shape:
        h, w = target_shape
        m = cv2.resize(m, (w, h), interpolation=cv2.INTER_NEAREST)
    return np.where(m > 127, 255, 0).astype(np.uint8)


def save_image_rgb(path: str | Path, img_rgb: np.ndarray) -> None:
    """Simpan array RGB uint8 ke disk."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(img_rgb, 0, 255).astype(np.uint8)).save(out_path)


def apply_mask_overlay(
    img_rgb: np.ndarray,
    mask_u8: np.ndarray,
    fill_color: Tuple[int, int, int] = (255, 255, 255),
) -> np.ndarray:
    """Tampilkan citra rusak dengan area mask diisi warna tertentu (default putih)."""
    out = img_rgb.copy()
    out[mask_u8 > 127] = np.array(fill_color, dtype=np.uint8)
    return out
