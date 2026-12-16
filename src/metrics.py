"""Evaluasi kuantitatif Track I: PSNR, SSIM, dan LPIPS pada wilayah mask dan seluruh citra."""

from __future__ import annotations

import math
from typing import Dict

import numpy as np
import torch
from skimage.metrics import structural_similarity as ssim

from src.masks import get_mask_bbox
from src.utils import get_device


class MetricsEvaluator:
    """Evaluator terpadu untuk PSNR, SSIM, dan LPIPS (wilayah mask dan seluruh citra)."""

    def __init__(self, use_lpips: bool = True, lpips_net: str = "alex", prefer_cuda: bool = True) -> None:
        self.use_lpips = use_lpips
        self.device = get_device(prefer_cuda=prefer_cuda)
        self.lpips_model = None
        if self.use_lpips:
            import lpips

            self.lpips_model = lpips.LPIPS(net=lpips_net).to(self.device)
            self.lpips_model.eval()

    @staticmethod
    def _to_lpips_tensor(img_rgb: np.ndarray, device: torch.device) -> torch.Tensor:
        """Konversi RGB uint8 [0, 255] ke tensor float32 (1, 3, H, W) dalam rentang [-1, 1]."""
        t = torch.from_numpy(img_rgb.astype(np.float32) / 127.5 - 1.0)
        return t.permute(2, 0, 1).unsqueeze(0).to(device)

    @staticmethod
    def compute_psnr(pred_rgb: np.ndarray, gt_rgb: np.ndarray, mask_bin: np.ndarray | None = None) -> float:
        """Hitung PSNR (dB) pada seluruh citra atau khusus pada piksel di dalam mask."""
        pred_f = pred_rgb.astype(np.float32)
        gt_f = gt_rgb.astype(np.float32)
        if mask_bin is not None:
            diff = pred_f[mask_bin] - gt_f[mask_bin]
            mse = float(np.mean(diff * diff))
        else:
            diff = pred_f - gt_f
            mse = float(np.mean(diff * diff))
        if mse <= 1e-12:
            return 100.0
        return float(10.0 * math.log10((255.0 * 255.0) / mse))

    @staticmethod
    def compute_ssim(pred_rgb: np.ndarray, gt_rgb: np.ndarray, mask_bin: np.ndarray | None = None) -> float:
        """Hitung SSIM rata-rata pada seluruh citra atau khusus di piksel mask (dari peta SSIM penuh)."""
        h, w = gt_rgb.shape[:2]
        win_size = min(7, h if h % 2 == 1 else h - 1, w if w % 2 == 1 else w - 1)
        win_size = max(3, win_size)
        score, ssim_map = ssim(
            gt_rgb,
            pred_rgb,
            data_range=255,
            channel_axis=2,
            win_size=win_size,
            full=True,
        )
        if mask_bin is None:
            return float(score)
        # ssim_map berbentuk (H, W, 3) -> rata-ratakan kanal lalu ambil area mask
        ssim_2d = np.mean(ssim_map, axis=2)
        return float(np.mean(ssim_2d[mask_bin]))

    def compute_lpips(self, pred_rgb: np.ndarray, gt_rgb: np.ndarray, mask_u8: np.ndarray | None = None) -> float:
        """Hitung LPIPS (semakin rendah semakin realistis) pada seluruh citra atau crop bounding box mask."""
        if not self.use_lpips or self.lpips_model is None:
            return float("nan")

        if mask_u8 is not None:
            h, w = gt_rgb.shape[:2]
            y0, x0, y1, x1 = get_mask_bbox(mask_u8)
            # Pastikan ukuran crop minimal 32x32 agar layer konvolusi AlexNet/VGG aman
            min_side = 32
            if (y1 - y0) < min_side:
                pad = (min_side - (y1 - y0)) // 2 + 1
                y0 = max(0, y0 - pad)
                y1 = min(h, y0 + min_side)
                y0 = max(0, y1 - min_side)
            if (x1 - x0) < min_side:
                pad = (min_side - (x1 - x0)) // 2 + 1
                x0 = max(0, x0 - pad)
                x1 = min(w, x0 + min_side)
                x0 = max(0, x1 - min_side)
            p_in = pred_rgb[y0:y1, x0:x1]
            g_in = gt_rgb[y0:y1, x0:x1]
        else:
            p_in = pred_rgb
            g_in = gt_rgb

        t_pred = self._to_lpips_tensor(p_in, self.device)
        t_gt = self._to_lpips_tensor(g_in, self.device)
        with torch.inference_mode():
            val = self.lpips_model(t_pred, t_gt)
        return float(val.item())

    def evaluate(self, pred_rgb: np.ndarray, gt_rgb: np.ndarray, mask_u8: np.ndarray) -> Dict[str, float]:
        """Hitung seluruh metrik kuantitatif minimum Track I pada wilayah mask dan seluruh citra."""
        mask_bin = mask_u8 > 127
        return {
            "psnr_mask": self.compute_psnr(pred_rgb, gt_rgb, mask_bin=mask_bin),
            "ssim_mask": self.compute_ssim(pred_rgb, gt_rgb, mask_bin=mask_bin),
            "lpips_mask": self.compute_lpips(pred_rgb, gt_rgb, mask_u8=mask_u8),
            "psnr_full": self.compute_psnr(pred_rgb, gt_rgb, mask_bin=None),
            "ssim_full": self.compute_ssim(pred_rgb, gt_rgb, mask_bin=None),
            "lpips_full": self.compute_lpips(pred_rgb, gt_rgb, mask_u8=None),
        }
