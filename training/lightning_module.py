"""
lightning_module.py
-------------------
LightningModule: training loop, validation, optimizer, scheduler.
"""

import torch
import torch.nn.functional as F
import pytorch_lightning as pl
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR, LinearLR, SequentialLR

from models.unet import build_unet
from flow.cfm import build_cfm
from flow.sampling import sample
from data.transforms import WindNormalizer
from eval.metrics import rmse

# Number of validation batches used for ODE-based generation metrics.
# Keeping this small avoids spending too much time on ODE solves during validation.
_N_VAL_GEN = 5


class DownscalingModule(pl.LightningModule):
    """
    Encapsulates the full training logic:
      1. CFG dropout on LR condition (already at HR resolution from the dataset)
      2. OT-CFM: sample (t, x_t, u_t)
      3. Model forward → v_pred
      4. Masked MSE loss
    """

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg  = cfg
        self.save_hyperparameters(cfg)

        self.model    = build_unet(cfg)
        self.cfm      = build_cfm(cfg)

        # Denormaliser for HR outputs (CCMP statistics)
        ccmp_vars = tuple(cfg["data"]["ccmp_variables"])
        self.normalizer = WindNormalizer.from_file(
            cfg["data"]["stats_path"], variables=ccmp_vars, source="ccmp"
        )

        self._patch_h, self._patch_w = cfg["data"]["patch_size"]

    # ------------------------------------------------------------------
    # Forward / step helpers
    # ------------------------------------------------------------------

    def _step(self, batch: dict) -> torch.Tensor:
        lr   = batch["lr"]    # (B, 2, H, W) — already at HR resolution, S2S-normalised
        hr   = batch["hr"]    # (B, 2, H, W) — CCMP-normalised
        mask = batch["mask"]  # (B, H, W)

        # CFG dropout: randomly zero the condition for p_uncond fraction of samples
        lr_drop = self.cfm.apply_cfg_dropout(lr)

        # Sample flow matching training tuple
        t, x_t, u_t = self.cfm.get_train_tuple(hr)

        # Model forward
        v_pred = self.model(x_t, t, lr_drop)

        return self.cfm.loss(v_pred, u_t, mask=mask.unsqueeze(1))

    # ------------------------------------------------------------------
    # Training
    # ------------------------------------------------------------------

    def training_step(self, batch: dict, batch_idx: int) -> torch.Tensor:
        loss = self._step(batch)
        self.log("train/loss", loss, on_step=True, on_epoch=True,
                 prog_bar=True, sync_dist=True)
        return loss

    # ------------------------------------------------------------------
    # Validation
    # ------------------------------------------------------------------

    def validation_step(self, batch: dict, batch_idx: int):
        lr   = batch["lr"]
        hr   = batch["hr"]
        mask = batch["mask"]

        # FM loss (no ODE, fast)
        loss = self._step(batch)
        self.log("val/loss", loss, on_epoch=True, sync_dist=True)

        # ODE-based generation + RMSE for the first _N_VAL_GEN batches
        if batch_idx < _N_VAL_GEN:
            self.model.eval()
            with torch.no_grad():
                hr_pred_norm = sample(
                    self.model, lr, self.cfg,
                    device=self.device,
                )
            self.model.train()

            # Denormalize to physical units (m/s) for interpretable metrics
            hr_pred  = self.normalizer.denormalize(hr_pred_norm.cpu())
            hr_true  = self.normalizer.denormalize(hr.cpu())
            mask_cpu = mask.cpu()

            rmse_u = rmse(hr_pred[:, 0], hr_true[:, 0], mask_cpu)
            rmse_v = rmse(hr_pred[:, 1], hr_true[:, 1], mask_cpu)

            # on_epoch=True: Lightning averages these across all _N_VAL_GEN calls
            self.log("val/rmse_u", rmse_u, on_epoch=True, sync_dist=True)
            self.log("val/rmse_v", rmse_v, on_epoch=True, sync_dist=True)

    # ------------------------------------------------------------------
    # Optimizer & scheduler
    # ------------------------------------------------------------------

    def configure_optimizers(self):
        tcfg  = self.cfg["training"]
        ocfg  = self.cfg["optimizer"]
        scfg  = self.cfg["scheduler"]

        optimizer = AdamW(
            self.model.parameters(),
            lr           = tcfg["learning_rate"],
            weight_decay = tcfg["weight_decay"],
            betas        = tuple(ocfg["betas"]),
            eps          = ocfg["eps"],
        )

        warmup_epochs = scfg.get("warmup_epochs", 0)
        if warmup_epochs > 0:
            warmup = LinearLR(
                optimizer,
                start_factor = 0.1,
                end_factor   = 1.0,
                total_iters  = warmup_epochs,
            )
            cosine = CosineAnnealingLR(
                optimizer,
                T_max   = tcfg["max_epochs"] - warmup_epochs,
                eta_min = scfg["eta_min"],
            )
            scheduler = SequentialLR(
                optimizer,
                schedulers = [warmup, cosine],
                milestones = [warmup_epochs],
            )
        else:
            scheduler = CosineAnnealingLR(
                optimizer,
                T_max   = tcfg["max_epochs"],
                eta_min = scfg["eta_min"],
            )

        return {
            "optimizer":  optimizer,
            "lr_scheduler": {
                "scheduler": scheduler,
                "interval":  "epoch",
                "frequency": 1,
            },
        }
