"""
cfm.py
------
Wraps torchcfm's OT-CFM for training.

Handles:
  - Sampling (t, x_t, u_t) from the OT-CFM path
  - CFG condition dropout: replaces lr_up with zeros with probability p_uncond
  - FM loss computation
"""

import torch
import torch.nn as nn
from torchcfm.conditional_flow_matching import ExactOptimalTransportConditionalFlowMatcher


class CFMTrainer(nn.Module):
    """
    Encapsulates the flow matching training step.

    OT-CFM with sigma=0 gives straight-line paths x_t = (1-t)*x0 + t*x1,
    and the target velocity is simply u_t = x1 - x0 (constant along the path).
    This is the simplest and most stable variant.
    """

    def __init__(self, cfg: dict):
        super().__init__()
        flow_cfg = cfg["flow"]
        self.FM = ExactOptimalTransportConditionalFlowMatcher(
            sigma=flow_cfg["sigma"]   # 0.0 → straight OT paths
        )
        self.p_uncond = flow_cfg["p_uncond"]   # CFG dropout probability

    def get_train_tuple(
        self,
        x1: torch.Tensor,    # (B, 2, H, W)  HR target (normalized)
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        Sample a training tuple (t, x_t, u_t) from the OT-CFM path.

        x0 ~ N(0, I) is sampled inside torchcfm.

        Returns:
            t:    (B,)          flow time ∈ [0, 1]
            x_t:  (B, 2, H, W) noisy interpolated sample
            u_t:  (B, 2, H, W) target velocity (x1 - x0 for sigma=0)
        """
        x0 = torch.randn_like(x1)
        t, x_t, u_t = self.FM.sample_location_and_conditional_flow(x0, x1)
        return t, x_t, u_t

    def apply_cfg_dropout(
        self,
        lr_up: torch.Tensor,   # (B, 2, H, W)  upsampled LR condition
    ) -> torch.Tensor:
        """
        Randomly zero-out condition for a fraction p_uncond of samples in the batch.
        This trains the model to work both conditionally and unconditionally,
        enabling CFG at inference.

        Returns:
            lr_up_dropped: (B, 2, H, W)  condition with some entries zeroed
        """
        if not self.training or self.p_uncond == 0.0:
            return lr_up

        B = lr_up.shape[0]
        # Per-sample Bernoulli mask: True means DROP the condition
        drop_mask = torch.rand(B, device=lr_up.device) < self.p_uncond
        # Expand mask to (B, 1, 1, 1) for broadcasting
        drop_mask = drop_mask.view(B, 1, 1, 1)
        return lr_up * (~drop_mask).float()

    def loss(
        self,
        v_pred: torch.Tensor,   # (B, 2, H, W)  model prediction
        u_t:    torch.Tensor,   # (B, 2, H, W)  target velocity
        mask:   torch.Tensor | None = None,  # (B, 1, H, W) ocean=1, land=0
    ) -> torch.Tensor:
        """
        MSE loss between predicted and target velocity.
        If mask is provided, compute masked MSE over ocean only.
        """
        mse = (v_pred - u_t).pow(2)
        if mask is None:
            return mse.mean()
        if mask.ndim == 3:
            mask = mask.unsqueeze(1)
        if mask.device != mse.device:
            mask = mask.to(mse.device)
        masked = mse * mask
        # If mask has 1 channel, account for both U/V
        denom = mask.sum()
        if mask.shape[1] == 1 and v_pred.shape[1] > 1:
            denom = denom * v_pred.shape[1]
        return masked.sum() / denom.clamp(min=1.0)


def build_cfm(cfg: dict) -> CFMTrainer:
    return CFMTrainer(cfg)
