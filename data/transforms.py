"""
transforms.py
-------------
Per-variable normalization for U/V wind fields.

Stats are stored in a two-level JSON:
  {
    "ccmp": {"uwnd": {"mean": ..., "std": ...}, "vwnd": {...}},
    "s2s":  {"u10":  {"mean": ..., "std": ...}, "v10":  {...}}
  }

Use `source="ccmp"` for HR targets and `source="s2s"` for LR conditions
so each dataset is normalised with its own statistics.
"""

import json
from pathlib import Path

import numpy as np
import torch


class WindNormalizer:
    """
    Z-score normalization per variable (U, V).
    Operates on torch tensors of shape (..., C, H, W) where C=2 (U, V).
    """

    def __init__(self, stats: dict, variables: tuple[str, str] = ("u10", "v10")):
        """
        Args:
            stats: dict with keys matching `variables`, each containing 'mean' and 'std'.
                   Example: {"uwnd": {'mean': 0.5, 'std': 6.2}, "vwnd": {...}}
        """
        self.stats = stats
        u_key, v_key = variables
        means = [stats[u_key]["mean"], stats[v_key]["mean"]]
        stds  = [stats[u_key]["std"],  stats[v_key]["std"]]
        self.mean = torch.tensor(means, dtype=torch.float32).view(2, 1, 1)
        self.std  = torch.tensor(stds,  dtype=torch.float32).view(2, 1, 1)

    def normalize(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., 2, H, W) → normalized"""
        mean = self.mean.to(x.device)
        std  = self.std.to(x.device)
        return (x - mean) / std

    def denormalize(self, x: torch.Tensor) -> torch.Tensor:
        """x: (..., 2, H, W) → physical units (m/s)"""
        mean = self.mean.to(x.device)
        std  = self.std.to(x.device)
        return x * std + mean

    @classmethod
    def from_file(
        cls,
        stats_path: str | Path,
        variables: tuple[str, str] = ("u10", "v10"),
        source: str | None = None,
    ) -> "WindNormalizer":
        """
        Load normalizer from stats JSON.

        Args:
            stats_path: path to stats.json
            variables:  variable names to look up in the stats dict
            source:     top-level key to select sub-dict, e.g. "ccmp" or "s2s".
                        If None, the JSON is used as-is (legacy flat format).
        """
        with open(stats_path, "r") as f:
            stats = json.load(f)
        if source is not None:
            stats = stats[source]
        return cls(stats, variables=variables)

    def save(self, stats_path: str | Path):
        with open(stats_path, "w") as f:
            json.dump(self.stats, f, indent=2)


def compute_stats(
    s2s_files: list[Path],
    ccmp_files: list[Path],
    s2s_u_var: str = "u10",
    s2s_v_var: str = "v10",
    ccmp_u_var: str = "uwnd",
    ccmp_v_var: str = "vwnd",
    max_samples: int = 500,
) -> dict:
    """
    Compute mean and std over a subset of training files for both CCMP and S2S.
    Run this once before training and save to stats.json.

    Returns a two-level dict:
        {
          "ccmp": {"uwnd": {"mean": ..., "std": ...}, "vwnd": {...}},
          "s2s":  {"u10":  {"mean": ..., "std": ...}, "v10":  {...}}
        }
    """
    import xarray as xr

    rng = np.random.default_rng(0)
    s2s_sample  = rng.choice(s2s_files,  min(max_samples, len(s2s_files)),  replace=False)
    ccmp_sample = rng.choice(ccmp_files, min(max_samples, len(ccmp_files)), replace=False)

    def _get_fill_value(attrs: dict):
        """xarray decode_cf 只认标准 _FillValue；CCMP 用的是 _Fillvalue（小写v），需手动处理。"""
        for key in ('_FillValue', '_Fillvalue', 'missing_value'):
            fv = attrs.get(key)
            if fv is not None:
                return float(fv)
        return None

    def _running_stats(files, u_var, v_var, decode_cf: bool = False):
        u_sum = u_sq = v_sum = v_sq = 0.0
        n_u = n_v = 0.0  # track U and V counts separately in case NaN patterns differ
        for f in files:
            ds = xr.open_dataset(f, decode_cf=decode_cf)
            u = ds[u_var].values.ravel().astype(np.float64)
            v = ds[v_var].values.ravel().astype(np.float64)
            # 屏蔽非标准 fill value（如 CCMP 的 _Fillvalue=-9999，isfinite 拦不住）
            fv_u = _get_fill_value(ds[u_var].attrs)
            fv_v = _get_fill_value(ds[v_var].attrs)
            if fv_u is not None:
                u[u == fv_u] = np.nan
            if fv_v is not None:
                v[v == fv_v] = np.nan
            u = u[np.isfinite(u)]
            v = v[np.isfinite(v)]
            u_sum += u.sum();  u_sq += (u ** 2).sum();  n_u += len(u)
            v_sum += v.sum();  v_sq += (v ** 2).sum();  n_v += len(v)
            ds.close()
        mean_u = u_sum / n_u
        std_u  = np.sqrt(u_sq / n_u - mean_u ** 2)
        mean_v = v_sum / n_v
        std_v  = np.sqrt(v_sq / n_v - mean_v ** 2)
        return mean_u, std_u, mean_v, std_v

    print("Computing stats from CCMP (HR) files ...")
    # decode_cf=True: 让 xarray 正确屏蔽 _FillValue / 应用 scale_factor，避免陆地填充值混入统计
    ccmp_mu, ccmp_su, ccmp_mv, ccmp_sv = _running_stats(ccmp_sample, ccmp_u_var, ccmp_v_var, decode_cf=True)
    print(f"  CCMP  {ccmp_u_var}: mean={ccmp_mu:.3f}, std={ccmp_su:.3f}")
    print(f"  CCMP  {ccmp_v_var}: mean={ccmp_mv:.3f}, std={ccmp_sv:.3f}")

    print("Computing stats from S2S (LR) files ...")
    # decode_cf=False: 避免 S2S step 变量的 dtype 冲突
    s2s_mu, s2s_su, s2s_mv, s2s_sv = _running_stats(s2s_sample, s2s_u_var, s2s_v_var, decode_cf=False)
    print(f"  S2S   {s2s_u_var}:  mean={s2s_mu:.3f}, std={s2s_su:.3f}")
    print(f"  S2S   {s2s_v_var}:  mean={s2s_mv:.3f}, std={s2s_sv:.3f}")

    return {
        "ccmp": {
            ccmp_u_var: {"mean": float(ccmp_mu), "std": float(ccmp_su)},
            ccmp_v_var: {"mean": float(ccmp_mv), "std": float(ccmp_sv)},
        },
        "s2s": {
            s2s_u_var: {"mean": float(s2s_mu), "std": float(s2s_su)},
            s2s_v_var: {"mean": float(s2s_mv), "std": float(s2s_sv)},
        },
    }
