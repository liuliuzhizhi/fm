"""
metrics.py
----------
Evaluation metrics for wind field downscaling.

All functions operate on torch tensors of shape (B, H, W) or (H, W).
"""

import numpy as np
import torch


def rmse(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """Root Mean Squared Error (scalar). If mask is provided, compute over ocean only."""
    diff2 = (pred - target).pow(2)
    if mask is None:
        return diff2.mean().sqrt()
    if mask.ndim == 3:
        mask = mask
    masked = diff2 * mask
    denom = mask.sum().clamp(min=1.0)
    return (masked.sum() / denom).sqrt()


def acc(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    """
    Anomaly Correlation Coefficient.
    Anomalies are computed w.r.t. the batch mean (proxy for climatology).
    Range: [-1, 1], higher is better.
    """
    if mask is None:
        pred_anom   = pred   - pred.mean()
        target_anom = target - target.mean()
        num = (pred_anom * target_anom).sum()
        den = pred_anom.pow(2).sum().sqrt() * target_anom.pow(2).sum().sqrt() + 1e-8
        return num / den

    if mask.ndim == 3:
        mask = mask
    denom = mask.sum().clamp(min=1.0)
    pred_mean = (pred * mask).sum() / denom
    target_mean = (target * mask).sum() / denom
    pred_anom = (pred - pred_mean) * mask
    target_anom = (target - target_mean) * mask
    num = (pred_anom * target_anom).sum()
    den = pred_anom.pow(2).sum().sqrt() * target_anom.pow(2).sum().sqrt() + 1e-8
    return num / den


def power_spectrum_1d(field: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Radially-averaged kinetic energy power spectrum.

    Args:
        field: (H, W) 2-D field
    Returns:
        k:    1-D wavenumber array
        psd:  radially-averaged power spectral density
    """
    H, W = field.shape
    fft  = np.fft.fft2(field)
    psd2 = np.abs(np.fft.fftshift(fft)) ** 2 / (H * W)

    # Wavenumber grid
    kx = np.fft.fftfreq(W) * W
    ky = np.fft.fftfreq(H) * H
    kx, ky = np.meshgrid(np.fft.fftshift(kx), np.fft.fftshift(ky))
    kr = np.sqrt(kx**2 + ky**2)

    k_max = int(np.floor(min(H, W) / 2))
    k_bins = np.arange(0, k_max + 1)
    psd_radial = np.zeros(k_max + 1)
    counts     = np.zeros(k_max + 1)
    for i, k in enumerate(k_bins):
        mask = (kr >= k - 0.5) & (kr < k + 0.5)
        if mask.sum() > 0:
            psd_radial[i] = psd2[mask].mean()
            counts[i]     = mask.sum()

    return k_bins, psd_radial


def batch_power_spectrum(
    pred: torch.Tensor,    # (B, H, W)
    target: torch.Tensor,  # (B, H, W)
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Average power spectrum over a batch.

    Returns:
        k:          wavenumber array
        psd_pred:   mean PSD of predictions
        psd_target: mean PSD of targets
    """
    B = pred.shape[0]
    psds_pred, psds_tgt = [], []
    for b in range(B):
        k, p = power_spectrum_1d(pred[b].cpu().numpy())
        _, t = power_spectrum_1d(target[b].cpu().numpy())
        psds_pred.append(p)
        psds_tgt.append(t)

    return k, np.stack(psds_pred).mean(0), np.stack(psds_tgt).mean(0)
