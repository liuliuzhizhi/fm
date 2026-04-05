"""
inference.py
------------
Single-sample inference: load a checkpoint, run ODE sampling on one S2S file,
save the generated HR wind field to NetCDF.

Usage:
    python inference.py \
        --config configs/base.yaml \
        --checkpoint checkpoints/best.ckpt \
        --s2s_file /data/s2s/s2s_20190315.nc \
        --ccmp_file /data/ccmp/ccmp_20190315.nc \   # optional, for comparison
        --output output_20190315.nc \
        --guidance_scale 1.5
"""

import argparse
from pathlib import Path

import numpy as np
import torch
import xarray as xr
import yaml
import torch.nn.functional as F
import matplotlib.pyplot as plt
import re

from data.transforms import WindNormalizer
from models.unet import build_unet
from flow.sampling import sample
from training.lightning_module import DownscalingModule


# ---------------------------------------------------------------------------
# Gaussian weight map for patch blending
# ---------------------------------------------------------------------------

def _gaussian_weight_map(h: int, w: int, device: torch.device) -> torch.Tensor:
    """
    2-D Gaussian weight map with peak=1 at the centre, decaying toward edges.
    Shape: (1, 1, h, w).  Used instead of uniform counting to produce smoother
    seams when averaging overlapping patches.
    """
    sigma_h = h / 4.0
    sigma_w = w / 4.0
    y = torch.arange(h, device=device, dtype=torch.float32) - (h - 1) / 2.0
    x = torch.arange(w, device=device, dtype=torch.float32) - (w - 1) / 2.0
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    weights = torch.exp(-(yy ** 2 / (2 * sigma_h ** 2) + xx ** 2 / (2 * sigma_w ** 2)))
    return weights.clamp(min=1e-6).view(1, 1, h, w)


# ---------------------------------------------------------------------------
# Data loading helpers
# ---------------------------------------------------------------------------

def load_wind_field(nc_path: str, u_var: str, v_var: str, target_date: str = None) -> torch.Tensor:
    ds = xr.open_dataset(nc_path)

    if target_date is not None:
        for time_key in ("time", "valid_time", "datetime"):
            if time_key in ds.coords:
                times = ds.coords[time_key].values
                time_strs = np.vectorize(
                    lambda x: np.datetime_as_string(x, unit="D").replace("-", "")
                )(times)
                match_idx = np.where(time_strs == target_date)[0]
                if match_idx.size > 0:
                    ds = ds.isel({time_key: match_idx[0]})
                    break

    u = ds[u_var].values
    v = ds[v_var].values
    if u.ndim == 4:
        u, v = u[0, 0], v[0, 0]
    elif u.ndim == 3:
        u, v = u[0], v[0]

    data = np.stack([u, v], axis=0).astype(np.float32)
    data = np.nan_to_num(data, nan=0.0)
    ds.close()
    return torch.from_numpy(data).unsqueeze(0)


def load_s2s_field_by_date(
    nc_path: str,
    u_var: str,
    v_var: str,
    yyyymmdd: str,
) -> tuple[torch.Tensor, tuple[int, int]]:
    """
    Load S2S U/V from a monthly file by matching valid_time to target date.
    Returns tensor (1, 2, H, W) and (time_idx, step_idx).
    """
    ds = xr.open_dataset(nc_path, decode_cf=False)
    if "valid_time" not in ds:
        ds.close()
        raise ValueError("S2S file missing 'valid_time' coordinate.")

    vt = ds["valid_time"].values
    if str(vt.dtype).startswith("datetime64"):
        vt_str = np.vectorize(lambda x: np.datetime_as_string(x, unit="D").replace("-", ""))(vt)
    else:
        units = ds["valid_time"].attrs.get("units", "")
        m = re.search(r"days since (\d{4}-\d{2}-\d{2})(?: (\d{2}:\d{2}:\d{2}))?", units)
        if not m:
            ds.close()
            raise ValueError(f"Cannot parse valid_time units: {units}")
        base_date = m.group(1)
        base_time = m.group(2) or "00:00:00"
        from datetime import datetime, timedelta
        base = datetime.strptime(base_date + " " + base_time, "%Y-%m-%d %H:%M:%S")
        vt_days = vt.astype("float64")
        vt_str = np.vectorize(lambda d: (base + timedelta(days=float(d))).strftime("%Y%m%d"))(vt_days)

    idx = np.argwhere(vt_str == yyyymmdd)
    if idx.size == 0:
        ds.close()
        raise ValueError(f"No matching valid_time={yyyymmdd} in {nc_path}")

    time_idx, step_idx = map(int, idx[0])
    u = ds[u_var].values[time_idx, step_idx]
    v = ds[v_var].values[time_idx, step_idx]
    ds.close()

    data = np.stack([u, v], axis=0).astype(np.float32)
    data = np.nan_to_num(data, nan=0.0)
    return torch.from_numpy(data).unsqueeze(0), (time_idx, step_idx)


def save_output(
    pred: np.ndarray,           # (2, H, W) in physical units
    output_path: str,
    u_var: str,
    v_var: str,
    template_path: str | None = None,   # CCMP file for coordinate reference
    lats: np.ndarray | None = None,     # fallback lat array if no template
    lons: np.ndarray | None = None,     # fallback lon array if no template
):
    """
    Save predicted HR wind field to NetCDF.

    Coordinate source priority:
      1. template_path (CCMP reference file, preferred)
      2. lats / lons arrays (derived from cfg hr_resolution)
    """
    if template_path is not None:
        ds_ref = xr.open_dataset(template_path)
        lat_name = "lat" if "lat" in ds_ref.dims else "latitude"
        lon_name = "lon" if "lon" in ds_ref.dims else "longitude"
        lats = ds_ref[lat_name].values
        lons = ds_ref[lon_name].values
        ds_ref.close()
    elif lats is None or lons is None:
        raise ValueError("Either template_path or both lats and lons must be provided.")
    else:
        lat_name, lon_name = "latitude", "longitude"

    ds_out = xr.Dataset(
        {
            u_var: xr.DataArray(pred[0], dims=[lat_name, lon_name],
                                attrs={"units": "m/s", "long_name": "10m U wind (predicted)"}),
            v_var: xr.DataArray(pred[1], dims=[lat_name, lon_name],
                                attrs={"units": "m/s", "long_name": "10m V wind (predicted)"}),
        },
        coords={lat_name: lats, lon_name: lons},
    )
    ds_out.attrs["description"] = "Climate downscaling output — OT-CFM with CFG"
    ds_out.to_netcdf(output_path)
    print(f"Saved: {output_path}")


# ---------------------------------------------------------------------------
# Date helpers
# ---------------------------------------------------------------------------

def _extract_yyyymmdd(path: str) -> str | None:
    name = Path(path).stem
    m = re.search(r"(\d{8})", name)
    return m.group(1) if m else None


def _extract_yyyymmdd_from_nc(path: str) -> str | None:
    try:
        ds = xr.open_dataset(path)
        for key in ("time", "valid_time", "datetime"):
            if key in ds.coords:
                t0 = ds.coords[key].values[0]
                if hasattr(t0, "shape") and t0.shape != ():
                    t0 = t0.flat[0]
                ds.close()
                date_str = np.datetime_as_string(t0, unit="D")
                return date_str.replace("-", "")
        ds.close()
    except Exception:
        pass
    return None


def _get_date_tag(path: str) -> str | None:
    return _extract_yyyymmdd(path) or _extract_yyyymmdd_from_nc(path)


# ---------------------------------------------------------------------------
# Visualization
# ---------------------------------------------------------------------------

def _plot_wind_panel(ax, speed: np.ndarray, u: np.ndarray, v: np.ndarray, title: str,
                     vmin: float = None, vmax: float = None):
    im = ax.imshow(speed, cmap="viridis", origin="lower", vmin=vmin, vmax=vmax)
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])

    H, W = speed.shape
    stride = max(1, min(H // 20, W // 40))
    ys = np.arange(0, H, stride)
    xs = np.arange(0, W, stride)
    X, Y = np.meshgrid(xs, ys)
    u_sub = u[ys][:, xs]
    v_sub = v[ys][:, xs]

    # Normalise to unit vectors so arrows show direction only (uniform length).
    # This makes arrows visible regardless of absolute wind speed magnitude and
    # keeps all panels visually consistent.
    spd_sub = np.sqrt(u_sub ** 2 + v_sub ** 2).clip(min=1e-6)
    u_dir = u_sub / spd_sub
    v_dir = v_sub / spd_sub

    ax.quiver(
        X, Y, u_dir, v_dir,
        color="white",
        alpha=0.6,
        scale=30,
        width=0.002,
        headwidth=3,
    )
    return im


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config",          type=str, required=True)
    parser.add_argument("--checkpoint",      type=str, required=True)
    parser.add_argument("--s2s_file",        type=str, required=True)
    parser.add_argument("--ccmp_file",       type=str, default=None,
                        help="Reference HR file for coordinates and optional RMSE")
    parser.add_argument("--output",          type=str, default=None,
                        help="Output .nc path or directory (default: ./output/<date>/pred.nc)")
    parser.add_argument("--guidance_scale",  type=float, default=None)
    parser.add_argument("--device",          type=str, default="cuda")
    args = parser.parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    s2s_u, s2s_v     = cfg["data"]["s2s_variables"]
    ccmp_u, ccmp_v   = cfg["data"]["ccmp_variables"]
    patch_h, patch_w = cfg["data"]["patch_size"]

    # ------------------------------------------------------------------
    # Date alignment (use CCMP date to select S2S valid_time)
    # ------------------------------------------------------------------
    target_date = None
    if args.ccmp_file:
        ccmp_date = _get_date_tag(args.ccmp_file)
        if ccmp_date is None:
            raise ValueError(
                "Unable to determine CCMP date. Ensure filename contains YYYYMMDD "
                "or NetCDF has a time coordinate."
            )
        target_date = ccmp_date

    # ------------------------------------------------------------------
    # Load model
    # ------------------------------------------------------------------
    module = DownscalingModule.load_from_checkpoint(
        args.checkpoint, cfg=cfg, map_location=device
    )
    model = module.model.eval().to(device)

    # Two normalizers: CCMP for denormalising the HR output, S2S for the LR input
    hr_normalizer = WindNormalizer.from_file(
        cfg["data"]["stats_path"], variables=(ccmp_u, ccmp_v), source="ccmp"
    )
    lr_normalizer = WindNormalizer.from_file(
        cfg["data"]["stats_path"], variables=(s2s_u, s2s_v), source="s2s"
    )

    # ------------------------------------------------------------------
    # Load & preprocess LR input
    # ------------------------------------------------------------------
    if target_date is not None:
        lr_raw, (ti, si) = load_s2s_field_by_date(args.s2s_file, s2s_u, s2s_v, target_date)
        print(f"S2S match: time_idx={ti}, step_idx={si}, date={target_date}")
    else:
        lr_raw = load_wind_field(args.s2s_file, s2s_u, s2s_v)
    lr_raw = lr_raw.to(device)  # (1, 2, Hlr, Wlr)

    # Normalise with S2S statistics (not CCMP statistics)
    lr_norm = lr_normalizer.normalize(lr_raw)

    # Determine HR global size and coordinate-aware LR crop.
    # CCMP covers ~-78.375°..+78.375° (628 rows) while S2S covers -90°..+90°
    # (120 rows at 1.5°).  Directly interpolating S2S→628 rows would map polar
    # S2S data into non-polar HR cells.  Instead, first crop S2S to the lat
    # range of the CCMP file, then upsample.
    if args.ccmp_file:
        _ds_meta = xr.open_dataset(args.ccmp_file)
        _lat_name = "lat" if "lat" in _ds_meta.dims else "latitude"
        _lon_name = "lon" if "lon" in _ds_meta.dims else "longitude"
        hr_h = _ds_meta.sizes[_lat_name]
        hr_w = _ds_meta.sizes[_lon_name]
        ccmp_lat_arr = _ds_meta[_lat_name].values.astype(np.float32)
        _ds_meta.close()

        # Load S2S lat coords and find rows overlapping CCMP lat range
        _ds_s2s_meta = xr.open_dataset(args.s2s_file, decode_cf=False)
        _lat_s2s = "lat" if "lat" in _ds_s2s_meta.dims else "latitude"
        s2s_lat_arr = _ds_s2s_meta[_lat_s2s].values.astype(np.float32)
        _ds_s2s_meta.close()
        lat_lo = float(ccmp_lat_arr.min()) - 1.5   # 1-cell S2S margin
        lat_hi = float(ccmp_lat_arr.max()) + 1.5
        s2s_rows = np.where((s2s_lat_arr >= lat_lo) & (s2s_lat_arr <= lat_hi))[0]
        lr_norm_crop = lr_norm[:, :, int(s2s_rows[0]):int(s2s_rows[-1]) + 1, :]

        # 若 S2S 为 N→S 而 CCMP 为 S→N，插值前先翻转
        s2s_ascending = bool(s2s_lat_arr[0] < s2s_lat_arr[-1])
        ccmp_ascending = bool(ccmp_lat_arr[0] < ccmp_lat_arr[-1])
        if s2s_ascending != ccmp_ascending:
            lr_norm_crop = lr_norm_crop.flip(2)

        # Flip S2S to S→N if it is stored N→S (ECMWF convention), so it matches
        # CCMP's S→N ordering before interpolation to HR grid.
        s2s_ascending = bool(s2s_lat_arr[0] < s2s_lat_arr[-1])
        ccmp_ascending = bool(ccmp_lat_arr[0] < ccmp_lat_arr[-1])
        if s2s_ascending != ccmp_ascending:
            lr_norm_crop = lr_norm_crop.flip(2)
    else:
        hr_h = cfg["data"]["hr_lat_size"]   # 628: CCMP actual lat extent
        hr_w = cfg["data"]["hr_lon_size"]   # 1440
        # Without CCMP reference we cannot detect the S2S lat direction; assume
        # it was already handled or is the same as CCMP.
        lr_norm_crop = lr_norm

    lr_up = F.interpolate(lr_norm_crop, size=(hr_h, hr_w), mode="bicubic", align_corners=False)

    # ------------------------------------------------------------------
    # Generate — patch-wise with Gaussian blending and spatial seeds
    # ------------------------------------------------------------------
    print(f"Generating HR wind field ({hr_h}×{hr_w}) in patches of {patch_h}×{patch_w} ...")
    pred_global = torch.zeros(1, 2, hr_h, hr_w, device=device)
    weight_acc  = torch.zeros(1, 1, hr_h, hr_w, device=device)

    stride_h = patch_h // 2
    stride_w = patch_w // 2

    # Gaussian weight map: centre pixels contribute more than edge pixels,
    # producing smoother seams when overlapping patches are blended.
    gauss_w = _gaussian_weight_map(patch_h, patch_w, device)  # (1, 1, H, W)

    for i in range(0, hr_h - patch_h + 1, stride_h):
        for j in range(0, hr_w, stride_w):
            j_idx = torch.arange(j, j + patch_w, device=device) % hr_w

            lr_patch = lr_up[:, :, i:i + patch_h][:, :, :, j_idx]

            # Spatially-seeded RNG: deterministic x0 per patch location so that
            # adjacent patches start from a consistent noise state, reducing
            # the variance of the boundary mismatch before Gaussian blending.
            gen = torch.Generator(device=device).manual_seed(i * hr_w + j)

            with torch.no_grad():
                hr_patch = sample(
                    model, lr_patch, cfg,
                    guidance_scale=args.guidance_scale,
                    device=device,
                    generator=gen,
                )

            # Weighted accumulation
            pred_global[:, :, i:i + patch_h, j_idx] += hr_patch * gauss_w
            weight_acc [:, :, i:i + patch_h, j_idx] += gauss_w

    pred_global = pred_global / weight_acc.clamp(min=1e-6)

    # Denormalise with CCMP statistics → physical units (m/s)
    pred_phys = hr_normalizer.denormalize(pred_global.cpu()).squeeze(0)  # (2, H, W)

    # ------------------------------------------------------------------
    # Output paths
    # ------------------------------------------------------------------
    date_tag = target_date or _get_date_tag(args.s2s_file) or "unknown_date"
    out_dir = Path("output") / date_tag
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.output is None:
        nc_path = out_dir / "pred.nc"
    else:
        out_path = Path(args.output)
        if out_path.suffix.lower() == ".nc":
            nc_path = out_path
        else:
            out_path.mkdir(parents=True, exist_ok=True)
            nc_path = out_path / "pred.nc"

    # ------------------------------------------------------------------
    # Save output NetCDF
    # ------------------------------------------------------------------
    if args.ccmp_file:
        # Use CCMP file as coordinate template (correct resolution)
        save_output(pred_phys.numpy(), str(nc_path), ccmp_u, ccmp_v,
                    template_path=args.ccmp_file)
    else:
        # Derive coordinates from HR resolution config
        hr_res = cfg["data"]["hr_resolution"]
        lats = np.linspace(-90 + hr_res / 2, 90 - hr_res / 2, hr_h).astype(np.float32)
        lons = np.linspace(0, 360 - hr_res, hr_w).astype(np.float32)
        save_output(pred_phys.numpy(), str(nc_path), ccmp_u, ccmp_v,
                    lats=lats, lons=lons)

    # ------------------------------------------------------------------
    # Optional quick RMSE if CCMP reference is provided
    # ------------------------------------------------------------------
    hr_true_raw = None
    if args.ccmp_file:
        hr_true_raw = load_wind_field(args.ccmp_file, ccmp_u, ccmp_v)
        from eval.metrics import rmse
        ru = rmse(pred_phys[0], hr_true_raw[0, 0]).item()
        rv = rmse(pred_phys[1], hr_true_raw[0, 1]).item()
        print(f"RMSE  U: {ru:.4f} m/s   V: {rv:.4f} m/s")

    # ------------------------------------------------------------------
    # Visualization (PNG)
    # ------------------------------------------------------------------
    pred_u     = pred_phys[0].numpy()
    pred_v     = pred_phys[1].numpy()
    pred_speed = np.sqrt(pred_u ** 2 + pred_v ** 2)

    # Must use lr_normalizer (S2S stats) — lr_up was normalized with S2S stats
    lr_up_phys = lr_normalizer.denormalize(lr_up.cpu()).squeeze(0)
    lr_u       = lr_up_phys[0].numpy()
    lr_v       = lr_up_phys[1].numpy()
    lr_speed   = np.sqrt(lr_u ** 2 + lr_v ** 2)

    if hr_true_raw is not None:
        tgt_u     = hr_true_raw[0, 0].numpy()
        tgt_v     = hr_true_raw[0, 1].numpy()
        tgt_speed = np.sqrt(tgt_u ** 2 + tgt_v ** 2)

    ncols = 3 if hr_true_raw is not None else 2
    fig, axes = plt.subplots(1, ncols, figsize=(6 * ncols, 5), constrained_layout=True)
    if ncols == 2:
        axes = list(axes)

    # Use CCMP (or ECMWF if no reference) to set a shared, physically meaningful
    # colour scale so all panels are directly comparable.
    ref_speed = tgt_speed if hr_true_raw is not None else lr_speed
    vmin, vmax = 0.0, float(np.nanpercentile(ref_speed, 99))

    im0 = _plot_wind_panel(axes[0], pred_speed, pred_u, pred_v, "Generated",
                           vmin=vmin, vmax=vmax)
    idx = 1
    if hr_true_raw is not None:
        _plot_wind_panel(axes[1], tgt_speed, tgt_u, tgt_v, "Target (CCMP)",
                         vmin=vmin, vmax=vmax)
        idx = 2
    _plot_wind_panel(axes[idx], lr_speed, lr_u, lr_v, "ECMWF",
                     vmin=vmin, vmax=vmax)

    cbar = fig.colorbar(im0, ax=axes, shrink=0.9)
    cbar.set_label("Wind speed (m/s)")

    png_path = out_dir / "viz.png"
    fig.savefig(png_path, dpi=150)
    plt.close(fig)
    print(f"Saved: {png_path}")


if __name__ == "__main__":
    main()
