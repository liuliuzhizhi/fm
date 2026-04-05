"""
sampling.py
-----------
ODE-based inference for the trained flow matching model.

CFG formula:
    v_guided = v_uncond + w * (v_cond - v_uncond)

where w is the guidance scale (default 1.5).

Two forward passes are needed per ODE step when CFG is enabled.
"""

import torch
from torchdiffeq import odeint


@torch.no_grad()
def sample(
    model,                          # DownscalingUNet
    lr_up: torch.Tensor,            # (B, 2, H, W)  bicubic-upsampled LR condition
    cfg: dict,                      # full config dict
    guidance_scale: float | None = None,
    device: torch.device | None = None,
    generator: torch.Generator | None = None,  # optional RNG for reproducible x0
) -> torch.Tensor:
    """
    Generate HR wind field from Gaussian noise using ODE integration.

    Args:
        model:          trained DownscalingUNet (in eval mode)
        lr_up:          upsampled LR condition tensor
        cfg:            config dict
        guidance_scale: override guidance scale (default: from config)
        device:         target device (default: lr_up.device)
        generator:      optional torch.Generator for deterministic x0 sampling.
                        Pass a spatially-seeded generator during patch-wise
                        inference to improve cross-patch consistency.

    Returns:
        x1: (B, 2, H, W)  generated HR wind field (normalized)
    """
    flow_cfg = cfg["flow"]
    w = guidance_scale if guidance_scale is not None else flow_cfg["guidance_scale"]
    device = device or lr_up.device

    lr_up = lr_up.to(device)
    lr_null = torch.zeros_like(lr_up)

    x0 = torch.randn(
        lr_up.shape[0], cfg["model"]["out_channels"],
        *lr_up.shape[2:],
        device=device,
        generator=generator,
    )

    def ode_func(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        t_batch = t.expand(x.shape[0]).to(device)
        v_cond = model(x, t_batch, lr_up)
        if w == 1.0:
            return v_cond
        v_uncond = model(x, t_batch, lr_null)
        return v_uncond + w * (v_cond - v_uncond)

    t_span = torch.tensor([0.0, 1.0], device=device)
    x1 = odeint(
        ode_func,
        x0,
        t_span,
        method  = flow_cfg["ode_solver"],
        rtol    = flow_cfg["ode_rtol"],
        atol    = flow_cfg["ode_atol"],
        options = {"max_num_steps": flow_cfg["ode_steps"]},
    )[-1]
    return x1


@torch.no_grad()
def sample_with_trajectory(
    model,
    lr_up: torch.Tensor,
    cfg: dict,
    n_steps: int = 10,
    guidance_scale: float | None = None,
    device: torch.device | None = None,
    generator: torch.Generator | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Same as sample() but also returns intermediate states for visualisation.
    """
    flow_cfg = cfg["flow"]
    w = guidance_scale if guidance_scale is not None else flow_cfg["guidance_scale"]
    device = device or lr_up.device

    lr_up  = lr_up.to(device)
    lr_null = torch.zeros_like(lr_up)

    x0 = torch.randn(
        lr_up.shape[0], cfg["model"]["out_channels"],
        *lr_up.shape[2:],
        device=device,
        generator=generator,
    )

    def ode_func(t, x):
        t_batch  = t.expand(x.shape[0]).to(device)
        v_cond   = model(x, t_batch, lr_up)
        if w == 1.0:
            return v_cond
        v_uncond = model(x, t_batch, lr_null)
        return v_uncond + w * (v_cond - v_uncond)

    t_span = torch.linspace(0.0, 1.0, n_steps + 1, device=device)
    trajectory = odeint(
        ode_func,
        x0,
        t_span,
        method  = flow_cfg["ode_solver"],
        rtol    = flow_cfg["ode_rtol"],
        atol    = flow_cfg["ode_atol"],
    )
    return trajectory[-1], trajectory
