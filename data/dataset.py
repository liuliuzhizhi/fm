"""
dataset.py
----------
Paired dataset: ECMWF S2S (LR condition) + CCMP (HR target).

S2S files are monthly and contain dimensions:
  time (init time), step (lead), latitude, longitude
with a valid_time(time, step) coordinate.

This dataset uses ALL steps:
  For each S2S file, every (time, step) whose valid_time date exists in CCMP
  becomes a training sample.

CCMP files are daily and named like: ccmp_YYYYMMDD.nc
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
import torch.nn.functional as F
import xarray as xr
from torch.utils.data import Dataset, DataLoader

import pytorch_lightning as pl

from data.transforms import WindNormalizer


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _parse_ccmp_date(path: Path) -> datetime | None:
    """Extract YYYYMMDD from CCMP filename."""
    name = path.stem
    for part in name.split("_"):
        if len(part) == 8 and part.isdigit():
            try:
                return datetime.strptime(part, "%Y%m%d")
            except ValueError:
                continue
    return None


def _iter_nc_files(root: Path) -> Iterable[Path]:
    return sorted(root.rglob("*.nc"))


def _valid_time_dates(ds: xr.Dataset) -> np.ndarray:
    """
    Return valid_time as array of strings YYYYMMDD with shape (time, step).
    Handles numeric valid_time with units like 'days since ...'.
    """
    if "valid_time" not in ds:
        raise ValueError("S2S file missing 'valid_time' coordinate.")
    vt = ds["valid_time"].values
    if str(vt.dtype).startswith("datetime64"):
        vt_str = np.vectorize(lambda x: np.datetime_as_string(x, unit="D").replace("-", ""))(vt)
        return vt_str

    units = ds["valid_time"].attrs.get("units", "")
    import re
    m = re.search(r"days since (\d{4}-\d{2}-\d{2})(?: (\d{2}:\d{2}:\d{2}))?", units)
    if not m:
        raise ValueError(f"Cannot parse valid_time units: {units}")
    base_date = m.group(1)
    base_time = m.group(2) or "00:00:00"
    from datetime import datetime, timedelta
    base = datetime.strptime(base_date + " " + base_time, "%Y-%m-%d %H:%M:%S")
    vt_days = vt.astype("float64")
    vt_str = np.vectorize(lambda d: (base + timedelta(days=float(d))).strftime("%Y%m%d"))(vt_days)
    return vt_str


@dataclass(frozen=True)
class S2SSample:
    s2s_path: Path
    time_idx: int
    step_idx: int
    ccmp_path: Path
    target_date: str  # YYYYMMDD


# ---------------------------------------------------------------------------
# Dataset
# ---------------------------------------------------------------------------

class DownscalingDataset(Dataset):
    """
    Each sample:
      lr: (2, pH, pW) normalized with S2S statistics (S2S forecast at valid_time)
      hr: (2, pH, pW) normalized with CCMP statistics (CCMP observation on same date)
      mask: (pH, pW) ocean=1, land=0 (from CCMP finite-value mask)

    LR and HR are normalised with their own per-source statistics to account
    for systematic differences between the model output and observations.
    """

    def __init__(
        self,
        s2s_dir: str | Path,
        ccmp_dir: str | Path,
        stats_path: str | Path,
        years: tuple[int, int],           # (start_year, end_year)
        patch_size: tuple[int, int] = (128, 256),
        scale_factor: int = 6,
        lat_weighted: bool = True,
        s2s_u_var: str = "u10",
        s2s_v_var: str = "v10",
        ccmp_u_var: str = "uwnd",
        ccmp_v_var: str = "vwnd",
        augment: bool = True,
        seed: int = 42,
    ):
        self.s2s_dir = Path(s2s_dir)
        self.ccmp_dir = Path(ccmp_dir)
        self.patch_h, self.patch_w = patch_size
        self.scale = scale_factor
        self.s2s_u_var = s2s_u_var
        self.s2s_v_var = s2s_v_var
        self.ccmp_u_var = ccmp_u_var
        self.ccmp_v_var = ccmp_v_var
        self.augment = augment

        # Separate normalizers: HR uses CCMP stats, LR uses S2S stats
        self.hr_normalizer = WindNormalizer.from_file(
            stats_path, variables=(ccmp_u_var, ccmp_v_var), source="ccmp"
        )
        self.lr_normalizer = WindNormalizer.from_file(
            stats_path, variables=(s2s_u_var, s2s_v_var), source="s2s"
        )

        self.samples = self._build_samples(years)
        if len(self.samples) == 0:
            raise RuntimeError(
                f"No matched S2S/CCMP samples found for years {years}. "
                "Check CCMP filenames and S2S valid_time."
            )
        print(f"[Dataset] {len(self.samples)} (time, step) pairs for years {years}")

        self._init_grid(self.samples[0].ccmp_path)
        self._init_s2s_grid(self.samples[0].s2s_path)
        self._build_patch_weights(lat_weighted)
        self.rng = np.random.default_rng(seed)

    def _build_samples(self, years: tuple[int, int]) -> list[S2SSample]:
        start, end = years

        # Index CCMP files by YYYYMMDD
        ccmp_map: dict[str, Path] = {}
        for p in _iter_nc_files(self.ccmp_dir):
            d = _parse_ccmp_date(p)
            if d is None:
                continue
            if start <= d.year <= end:
                ccmp_map[d.strftime("%Y%m%d")] = p

        samples: list[S2SSample] = []
        for s2s_path in _iter_nc_files(self.s2s_dir):
            try:
                ds = xr.open_dataset(s2s_path, decode_cf=False)
                vt_str = _valid_time_dates(ds)  # (time, step)
                ds.close()
            except Exception:
                continue

            n_time, n_step = vt_str.shape
            for ti in range(n_time):
                for si in range(n_step):
                    date_str = vt_str[ti, si]
                    if date_str in ccmp_map:
                        year = int(date_str[:4])
                        if start <= year <= end:
                            samples.append(
                                S2SSample(
                                    s2s_path=s2s_path,
                                    time_idx=ti,
                                    step_idx=si,
                                    ccmp_path=ccmp_map[date_str],
                                    target_date=date_str,
                                )
                            )
        return samples

    def _init_grid(self, ccmp_path: Path):
        ds = xr.open_dataset(ccmp_path)
        lat_name = "lat" if "lat" in ds.dims else "latitude"
        lon_name = "lon" if "lon" in ds.dims else "longitude"
        self.lats = ds[lat_name].values.astype(np.float32)
        self.lons = ds[lon_name].values.astype(np.float32)
        self.nlat = len(self.lats)
        self.nlon = len(self.lons)
        ds.close()

        # Detect and warn if CCMP latitudes are south-to-north (expected)
        # vs north-to-south (ECMWF convention); _load_lr must match.
        if self.lats[0] > self.lats[-1]:
            import warnings
            warnings.warn(
                "CCMP latitudes appear to be north-to-south. "
                "Ensure S2S latitudes share the same ordering.",
                stacklevel=2,
            )

        self.valid_i = np.arange(0, self.nlat - self.patch_h + 1)
        self.valid_j = np.arange(0, self.nlon)

    def _init_s2s_grid(self, s2s_path: Path):
        """Read LR grid lat coordinates for coordinate-based HR↔LR alignment."""
        ds = xr.open_dataset(str(s2s_path), decode_cf=False)
        lat_name = "lat" if "lat" in ds.dims else "latitude"
        self.lr_lats = ds[lat_name].values.astype(np.float32)
        self.lr_nlat = len(self.lr_lats)
        ds.close()
        # True 表示 S2S 纬度 N→S 存储（与 CCMP S→N 相反）
        self.s2s_lat_descending = bool(self.lr_lats[0] > self.lr_lats[-1])
        # Detect S2S lat direction: True if descending (N→S), i.e. opposite to CCMP (S→N)
        self.s2s_lat_descending = bool(self.lr_lats[0] > self.lr_lats[-1])

    def _build_patch_weights(self, lat_weighted: bool):
        if lat_weighted:
            centres = self.lats[self.valid_i + self.patch_h // 2]
            weights = np.cos(np.deg2rad(centres)).clip(min=0)
            weights /= weights.sum()
        else:
            weights = np.ones(len(self.valid_i)) / len(self.valid_i)
        self.row_weights = weights

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        sample = self.samples[idx % len(self.samples)]

        i = int(self.rng.choice(self.valid_i, p=self.row_weights))
        j = int(self.rng.integers(0, self.nlon))

        hr, mask = self._load_hr(sample.ccmp_path, i, j)
        lr = self._load_lr(sample.s2s_path, sample.time_idx, sample.step_idx, i, j)

        # Normalise each source with its own statistics
        hr = self.hr_normalizer.normalize(hr)
        # Land pixels are NaN in physical space → zero in normalised space (≈ mean)
        hr = torch.nan_to_num(hr, nan=0.0)

        lr = self.lr_normalizer.normalize(lr)

        if self.augment and self.rng.random() < 0.5:
            hr = self._hflip_wind(hr)
            lr = self._hflip_wind(lr)
            mask = mask.flip(-1)

        return {"lr": lr, "hr": hr, "mask": mask}

    # ------------------------------------------------------------------
    # Patch extraction
    # ------------------------------------------------------------------

    def _load_hr(self, path: Path, i: int, j: int) -> tuple[torch.Tensor, torch.Tensor]:
        # decode_cf=True: 让 xarray 正确屏蔽 _FillValue，陆地像素保持 NaN
        ds = xr.open_dataset(path)
        u_np = self._extract_2d(ds, self.ccmp_u_var, i, j, self.patch_h, self.patch_w)
        v_np = self._extract_2d(ds, self.ccmp_v_var, i, j, self.patch_h, self.patch_w)
        # 显式屏蔽非标准 fill value（CCMP 用 _Fillvalue 小写v，decode_cf 和 isfinite 都拦不住）
        for arr, var in [(u_np, self.ccmp_u_var), (v_np, self.ccmp_v_var)]:
            for key in ('_FillValue', '_Fillvalue', 'missing_value'):
                fv = ds[var].attrs.get(key)
                if fv is not None:
                    arr[arr == float(fv)] = np.nan
                    break
        ds.close()
        # Dynamic ocean mask: True where both U and V are finite (land → NaN in CCMP)
        mask = np.isfinite(u_np) & np.isfinite(v_np)
        # Keep NaN for land here; nan_to_num is applied AFTER normalisation in __getitem__
        data = np.stack([u_np, v_np], axis=0).astype(np.float32)
        return torch.from_numpy(data), torch.from_numpy(mask.astype(np.float32))

    def _load_lr(self, path: Path, time_idx: int, step_idx: int, i: int, j: int) -> torch.Tensor:
        ds = xr.open_dataset(path, decode_cf=False)

        lat_name = "lat" if "lat" in ds.dims else "latitude"
        lon_name = "lon" if "lon" in ds.dims else "longitude"
        lr_nlat = ds.sizes[lat_name]
        lr_nlon = ds.sizes[lon_name]

        # Coordinate-based lat alignment: find LR rows that span the HR patch
        # lat range.  This is necessary because CCMP starts at ~-78.375° while
        # S2S starts at -90°, so a simple i//scale offset would be wrong.
        hr_lat_lo = self.lats[i]
        hr_lat_hi = self.lats[min(i + self.patch_h - 1, self.nlat - 1)]
        li_lo = int(np.argmin(np.abs(self.lr_lats - hr_lat_lo)))
        li_hi = int(np.argmin(np.abs(self.lr_lats - hr_lat_hi)))
        li     = max(0, min(li_lo, li_hi) - 1)                          # 1-cell margin
        li_end = min(self.lr_nlat - 1, max(li_lo, li_hi) + 1)
        lh     = li_end - li + 1

        lj = j // self.scale
        lw = self.patch_w // self.scale + 3

        u_np = self._extract_2d_lr(ds, self.s2s_u_var, time_idx, step_idx, li, lj, lh, lw, lr_nlat, lr_nlon)
        v_np = self._extract_2d_lr(ds, self.s2s_v_var, time_idx, step_idx, li, lj, lh, lw, lr_nlat, lr_nlon)
        ds.close()

        data = np.stack([u_np, v_np], axis=0).astype(np.float32)
        data = np.nan_to_num(data, nan=0.0)  # S2S is a global model; NaN is rare but guarded

        # Flip S2S rows to match CCMP S→N ordering if S2S is stored N→S
        ccmp_ascending = self.lats[0] < self.lats[-1]
        if self.s2s_lat_descending and ccmp_ascending:
            data = data[:, ::-1, :].copy()

        t = torch.from_numpy(data).unsqueeze(0)
        t = F.interpolate(
            t,
            size=(self.patch_h, self.patch_w),
            mode="bicubic",
            align_corners=False,
        ).squeeze(0)
        return t

    # ------------------------------------------------------------------
    # Low-level extraction
    # ------------------------------------------------------------------

    def _extract_2d(self, ds: xr.Dataset, var: str, i: int, j: int, h: int, w: int) -> np.ndarray:
        arr = ds[var].values
        if arr.ndim == 3:
            arr = arr[0]
        nlat, nlon = arr.shape
        rows = np.arange(i, i + h)
        cols = np.arange(j, j + w) % nlon
        return arr[np.ix_(rows, cols)]

    def _extract_2d_lr(
        self,
        ds: xr.Dataset,
        var: str,
        time_idx: int,
        step_idx: int,
        li: int,
        lj: int,
        lh: int,
        lw: int,
        lr_nlat: int,
        lr_nlon: int,
    ) -> np.ndarray:
        arr = ds[var].values
        if arr.ndim == 4:
            arr = arr[time_idx, step_idx]
        elif arr.ndim == 3:
            arr = arr[time_idx]
        rows = np.arange(li, li + lh).clip(0, lr_nlat - 1)
        cols = np.arange(lj, lj + lw) % lr_nlon
        return arr[np.ix_(rows, cols)]

    @staticmethod
    def _hflip_wind(x: torch.Tensor) -> torch.Tensor:
        x = x.flip(-1).clone()
        x[0] = -x[0]
        return x


# ---------------------------------------------------------------------------
# DataModule
# ---------------------------------------------------------------------------

class DownscalingDataModule(pl.LightningDataModule):

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = cfg

    def setup(self, stage: str | None = None):
        dcfg = self.cfg["data"]
        common = dict(
            s2s_dir=dcfg["s2s_dir"],
            ccmp_dir=dcfg["ccmp_dir"],
            stats_path=dcfg["stats_path"],
            patch_size=tuple(dcfg["patch_size"]),
            scale_factor=dcfg["scale_factor"],
            lat_weighted=dcfg["lat_weighted_sampling"],
            s2s_u_var=dcfg["s2s_variables"][0],
            s2s_v_var=dcfg["s2s_variables"][1],
            ccmp_u_var=dcfg["ccmp_variables"][0],
            ccmp_v_var=dcfg["ccmp_variables"][1],
        )
        if stage in ("fit", None):
            self.train_ds = DownscalingDataset(
                years=tuple(dcfg["train_years"]), augment=True, **common
            )
            self.val_ds = DownscalingDataset(
                years=tuple(dcfg["val_years"]), augment=False, **common
            )
        if stage in ("test", None):
            self.test_ds = DownscalingDataset(
                years=tuple(dcfg["test_years"]), augment=False, **common
            )

    def train_dataloader(self):
        return self._make_loader(self.train_ds, shuffle=True)

    def val_dataloader(self):
        return self._make_loader(self.val_ds, shuffle=False)

    def test_dataloader(self):
        return self._make_loader(self.test_ds, shuffle=False)

    @staticmethod
    def _worker_init_fn(worker_id: int):
        """Give each DataLoader worker a unique RNG seed to avoid correlated batches."""
        worker_info = torch.utils.data.get_worker_info()
        if worker_info is not None:
            base_seed = worker_info.dataset.rng.integers(0, 2**31)
            worker_info.dataset.rng = np.random.default_rng(int(base_seed) + worker_id)

    @staticmethod
    def _worker_init_fn(worker_id: int):
        """为每个 DataLoader worker 分配独立随机种子，避免批次相关。"""
        info = torch.utils.data.get_worker_info()
        if info is not None:
            base = int(info.dataset.rng.integers(0, 2**31))
            info.dataset.rng = np.random.default_rng(base + worker_id)

    def _make_loader(self, ds, shuffle: bool):
        dcfg = self.cfg["data"]
        tcfg = self.cfg["training"]
        return DataLoader(
            ds,
            batch_size=tcfg["batch_size"],
            shuffle=shuffle,
            num_workers=dcfg["num_workers"],
            prefetch_factor=dcfg["prefetch_factor"],
            pin_memory=True,
            drop_last=shuffle,
            worker_init_fn=self._worker_init_fn,
        )
