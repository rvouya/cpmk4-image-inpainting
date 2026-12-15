"""Metode 2 (Baseline Deep Learning): LaMa (Large Mask Inpainting) pretrained berbasis FFC."""

from __future__ import annotations

import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn.functional as F

from download_models import DEFAULT_MODEL_PATH, download_lama_weights
from src.utils import get_device, get_device_label


class LamaInpainter:
    """Wrapper inferensi Big-LaMa (TorchScript) dengan padding kelipatan 8 dan timing presisi."""

    def __init__(
        self,
        model_path: str | Path = DEFAULT_MODEL_PATH,
        prefer_cuda: bool = True,
        auto_download: bool = True,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            if auto_download:
                download_lama_weights(self.model_path)
            else:
                raise FileNotFoundError(
                    f"Bobot LaMa tidak ditemukan di {self.model_path}. Jalankan `python download_models.py`."
                )

        self.device = get_device(prefer_cuda=prefer_cuda)
        self.device_label = get_device_label(self.device)
        self.model = torch.jit.load(str(self.model_path), map_location=self.device)
        self.model.eval()
        self._warmed_shapes: set[tuple[int, int]] = set()

    def warmup(self, shape_hw: Tuple[int, int] = (64, 64)) -> None:
        """Lakukan 1 kali dummy forward pass per resolusi agar timing GPU bebas overhead kompilasi cuFFT/cuDNN."""
        if shape_hw in self._warmed_shapes:
            return
        h_p, w_p = shape_hw
        dummy_img = torch.zeros((1, 3, h_p, w_p), dtype=torch.float32, device=self.device)
        dummy_mask = torch.zeros((1, 1, h_p, w_p), dtype=torch.float32, device=self.device)
        with torch.inference_mode():
            _ = self.model(dummy_img, dummy_mask)
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        self._warmed_shapes.add(shape_hw)

    @staticmethod
    def _pad_to_modulo(tensor: torch.Tensor, mod: int = 8, mode: str = "reflect") -> Tuple[torch.Tensor, int, int]:
        """Pad sisi kanan dan bawah agar H dan W habis dibagi `mod` (syarat arsitektur FFC LaMa)."""
        _, _, h, w = tensor.shape
        pad_h = (mod - h % mod) % mod
        pad_w = (mod - w % mod) % mod
        if pad_h == 0 and pad_w == 0:
            return tensor, 0, 0
        if mode == "reflect":
            padded = F.pad(tensor, (0, pad_w, 0, pad_h), mode="reflect")
        else:
            padded = F.pad(tensor, (0, pad_w, 0, pad_h), mode="constant", value=0.0)
        return padded, pad_h, pad_w

    def inpaint(self, img_rgb: np.ndarray, mask_u8: np.ndarray) -> Tuple[np.ndarray, float]:
        """Jalankan inferensi LaMa pada citra RGB uint8 dan mask biner {0, 255}.

        Returns
        -------
        result_rgb : np.ndarray
            Hasil inpainting RGB uint8 dengan piksel di luar mask identik dengan citra asal.
        elapsed_sec : float
            Waktu inferensi per citra (detik) pada perangkat aktif.
        """
        h, w = img_rgb.shape[:2]
        mask_bin = (mask_u8 > 127).astype(np.float32)

        img_t = torch.from_numpy(img_rgb.astype(np.float32) / 255.0).permute(2, 0, 1).unsqueeze(0)
        mask_t = torch.from_numpy(mask_bin).unsqueeze(0).unsqueeze(0)

        img_t, _, _ = self._pad_to_modulo(img_t, mod=8, mode="reflect")
        mask_t, _, _ = self._pad_to_modulo(mask_t, mod=8, mode="constant")
        self.warmup((int(img_t.shape[2]), int(img_t.shape[3])))

        img_t = img_t.to(self.device, non_blocking=True)
        mask_t = mask_t.to(self.device, non_blocking=True)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()

        with torch.inference_mode():
            pred = self.model(img_t, mask_t)

        if self.device.type == "cuda":
            torch.cuda.synchronize()
        elapsed = time.perf_counter() - t0

        pred_np = pred[0, :, :h, :w].permute(1, 2, 0).detach().cpu().numpy()
        # TorchScript big-lama.pt mengeluarkan rentang [0, 255] atau [0, 1] tergantung ekspor
        if pred_np.max() <= 1.5:
            pred_np = pred_np * 255.0
        pred_u8 = np.clip(np.round(pred_np), 0, 255).astype(np.uint8)

        out = img_rgb.copy()
        out[mask_u8 > 127] = pred_u8[mask_u8 > 127]
        return out, elapsed
