"""
unet.py
-------
Wraps diffusers UNet2DModel for wind field downscaling.

Condition injection: channel-concat (not cross-attention).
  - model input:  [x_t, lr_up]  shape (B, 4, H, W)
  - model output: v_theta        shape (B, 2, H, W)

Longitude circular padding:
  The longitude dimension is periodic (0° = 360°).  Before passing input to
  the UNet, we pad LON_PAD columns on each side using circular mode so that
  convolutions near the patch edges see plausible neighbouring values instead
  of zeros.  The output is cropped back to the original width.
  LON_PAD must be divisible by 8 (= 2^3 for the first three downsampling
  stages) so that all feature-map widths remain integer after downsampling.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import UNet2DModel

# Circular longitude padding (columns).  Must satisfy: (W + 2*LON_PAD) % 16 == 0
# for patch W=256 → 256 + 64 = 320, 320 % 16 == 0 ✓
LON_PAD = 32


class DownscalingUNet(nn.Module):
    """
    Thin wrapper around diffusers UNet2DModel.

    The LR wind field (bicubic-upsampled to HR size) is concatenated with
    the noisy sample x_t along the channel dimension before being passed
    to the UNet.  This is the simplest and most stable conditioning approach.

    Args:
        cfg: model config dict (from base.yaml under 'model' key)
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.unet = UNet2DModel(
            in_channels          = cfg["in_channels"],           # 4
            out_channels         = cfg["out_channels"],          # 2
            block_out_channels   = tuple(cfg["block_out_channels"]),
            down_block_types     = tuple(cfg["down_block_types"]),
            up_block_types       = tuple(cfg["up_block_types"]),
            layers_per_block     = cfg["layers_per_block"],
            norm_num_groups      = cfg["norm_num_groups"],
            attention_head_dim   = cfg["attention_head_dim"],
        )

    def forward(
        self,
        x_t: torch.Tensor,      # (B, 2, H, W)  noisy HR sample at time t
        t: torch.Tensor,         # (B,)           flow matching time ∈ [0, 1]
        lr_up: torch.Tensor,     # (B, 2, H, W)  bicubic-upsampled LR condition
    ) -> torch.Tensor:
        """
        Returns:
            v_theta: (B, 2, H, W)  predicted velocity field
        """
        # Concatenate condition along channel dim → (B, 4, H, W)
        model_input = torch.cat([x_t, lr_up], dim=1)

        # Circular padding in the longitude (width) dimension so that
        # convolutions near patch edges see the correct periodic neighbours.
        # (B, 4, H, W) → (B, 4, H, W + 2*LON_PAD)
        model_input = F.pad(model_input, (LON_PAD, LON_PAD, 0, 0), mode="circular")

        # Scale flow-matching time t ∈ [0, 1] to the integer range [0, 999]
        # that diffusers UNet2DModel uses for its sinusoidal time embedding.
        # round() before long() gives nearest-integer rounding, halving
        # the maximum quantisation error vs. truncation.
        t_scaled = (t * 999).round().long()

        out = self.unet(model_input, timestep=t_scaled)

        # Crop back to original spatial width
        result = out.sample[:, :, :, LON_PAD:-LON_PAD]
        return result


def build_unet(cfg: dict) -> DownscalingUNet:
    """Convenience factory used by the LightningModule."""
    return DownscalingUNet(cfg["model"])
