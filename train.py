"""
train.py
--------
Training entry point. Usage:

    python train.py --config configs/base.yaml [--resume path/to/checkpoint.ckpt]
"""

import argparse
from pathlib import Path

import yaml
import pytorch_lightning as pl
from pytorch_lightning.callbacks import (
    ModelCheckpoint,
    LearningRateMonitor,
    EarlyStopping,
)
from pytorch_lightning.loggers import WandbLogger, CSVLogger

import csv
import matplotlib.pyplot as plt

from data.dataset import DownscalingDataModule
from training.lightning_module import DownscalingModule


def load_config(path: str) -> dict:
    with open(path, "r") as f:
        return yaml.safe_load(f)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=str, default="configs/base.yaml")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    args = parser.parse_args()

    cfg = load_config(args.config)
    pl.seed_everything(cfg["training"]["seed"], workers=True)

    # ------------------------------------------------------------------
    # Data
    # ------------------------------------------------------------------
    datamodule = DownscalingDataModule(cfg)

    # ------------------------------------------------------------------
    # Model
    # ------------------------------------------------------------------
    if args.resume:
        print(f"Resuming from checkpoint: {args.resume}")
        module = DownscalingModule.load_from_checkpoint(args.resume, cfg=cfg)
    else:
        module = DownscalingModule(cfg)

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------
    lcfg = cfg["logging"]
    checkpoint_cb = ModelCheckpoint(
        dirpath    = lcfg["checkpoint_dir"],
        filename   = "epoch={epoch:03d}-val_rmse_u={val/rmse_u:.4f}",
        monitor    = lcfg["monitor"],
        mode       = lcfg["mode"],
        save_top_k = lcfg["save_top_k"],
        save_last  = True,   # always keep last.ckpt for resuming
        auto_insert_metric_name = False,
    )
    lr_monitor = LearningRateMonitor(logging_interval="epoch")
    early_stop = EarlyStopping(
        monitor  = lcfg["monitor"],
        patience = 50,   # increased from 15: each epoch is shorter after removing ×25 from dataset
        mode     = lcfg["mode"],
    )

    callbacks = [checkpoint_cb, lr_monitor, early_stop]

    # ------------------------------------------------------------------
    # Logger
    # ------------------------------------------------------------------
    wandb_logger = WandbLogger(
        project  = lcfg["project"],
        name     = lcfg["run_name"],
        save_dir = lcfg["save_dir"],
    )
    csv_logger = CSVLogger(
        save_dir=lcfg["save_dir"],
        name="csv_logs",
    )

    class LossCurveCallback(pl.Callback):
        def on_train_end(self, trainer, pl_module):
            metrics_path = Path(csv_logger.log_dir) / "metrics.csv"
            if not metrics_path.exists():
                print(f"[LossCurve] metrics.csv not found: {metrics_path}")
                return

            rows = []
            with open(metrics_path, "r", newline="") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    rows.append(row)

            # Collect last value per epoch
            train_loss = {}
            val_loss = {}
            for r in rows:
                if r.get("epoch", "") == "":
                    continue
                epoch = int(float(r["epoch"]))
                if r.get("train/loss_epoch"):
                    try:
                        train_loss[epoch] = float(r["train/loss_epoch"])
                    except ValueError:
                        pass
                if r.get("val/loss"):
                    try:
                        val_loss[epoch] = float(r["val/loss"])
                    except ValueError:
                        pass

            if not train_loss and not val_loss:
                print("[LossCurve] No loss values found in metrics.csv")
                return

            epochs = sorted(set(train_loss.keys()) | set(val_loss.keys()))
            plt.figure(figsize=(7, 4))
            if train_loss:
                plt.plot(epochs, [train_loss.get(e, None) for e in epochs], label="train/loss")
            if val_loss:
                plt.plot(epochs, [val_loss.get(e, None) for e in epochs], label="val/loss")
            plt.xlabel("Epoch")
            plt.ylabel("Loss")
            plt.title("Loss Curve")
            plt.legend()
            plt.tight_layout()

            out_path = Path(lcfg["save_dir"]) / "loss_curve.png"
            plt.savefig(out_path, dpi=150)
            plt.close()
            print(f"[LossCurve] Saved: {out_path}")

    # ------------------------------------------------------------------
    # Trainer
    # ------------------------------------------------------------------
    tcfg = cfg["training"]
    trainer = pl.Trainer(
        accelerator="gpu",
        devices=1,
        strategy="auto",
        max_epochs              = tcfg["max_epochs"],
        precision               = tcfg["precision"],
        gradient_clip_val       = tcfg["grad_clip"],
        accumulate_grad_batches = tcfg["accumulate_grad_batches"],
        log_every_n_steps       = tcfg["log_every_n_steps"],
        val_check_interval      = tcfg["val_check_interval"],
        num_sanity_val_steps    = tcfg["num_sanity_val_steps"],
        callbacks               = callbacks + [LossCurveCallback()],
        logger                  = [wandb_logger, csv_logger],
    )

    trainer.fit(module, datamodule=datamodule, ckpt_path=args.resume)
    print(f"Best checkpoint: {checkpoint_cb.best_model_path}")


if __name__ == "__main__":
    main()
