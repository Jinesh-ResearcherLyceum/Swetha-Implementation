"""Preprocess ERA5 Atmospheric Indicators and Pressure Level Fields.

Interpolates ERA5 reanalysis fields to the common Cartesian grid (256x256)
over the Southern Great Plains (SGP) domain.

Outputs:
  processed_data/era5/atmospheric_fields/era5_{event_id}_{timestamp}.npz
  processed_data/era5/era5_metadata.csv
"""

from pathlib import Path
import csv
import numpy as np
import xarray as xr
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "dataset"
PL_DIR = DATASET_ROOT / "ERA5_Pressure_Levels"
IND_DIR = DATASET_ROOT / "ERA5_Atmospheric_Indicators"
OUTPUT_DIR = PROJECT_ROOT / "processed_data" / "era5"
FIELDS_DIR = OUTPUT_DIR / "atmospheric_fields"
METADATA_CSV = OUTPUT_DIR / "era5_metadata.csv"

GRID_NY, GRID_NX = 256, 256


def resample_2d(arr: np.ndarray, target_ny: int, target_nx: int) -> np.ndarray:
    """Resample 2D field using bilinear interpolation."""
    img = Image.fromarray(arr.astype(np.float32))
    resampled = img.resize((target_nx, target_ny), resample=Image.Resampling.BILINEAR)
    return np.array(resampled, dtype=np.float32)


def process_event_era5(ind_path: Path, pl_path: Path) -> list[dict]:
    records = []
    ds_ind = xr.open_dataset(ind_path)
    ds_pl = xr.open_dataset(pl_path)

    times = ds_ind["time"].values
    event_id = ds_ind.attrs.get("event_id", ind_path.stem.replace("era5_indicators_", ""))

    print(f"Processing ERA5 for {event_id} ({len(times)} hours)...", flush=True)

    for tidx, t_val in enumerate(times):
        ts_str = str(t_val)[:19] + "Z"
        ts_clean = ts_str.replace("-", "").replace(":", "").replace("T", "_").replace("Z", "")

        # 1. Resample 2D Indicators
        pw = resample_2d(ds_ind["total_column_water_vapour"].isel(time=tidx).values, GRID_NY, GRID_NX)
        shear = resample_2d(ds_ind["bulk_wind_shear_0_6km"].isel(time=tidx).values, GRID_NY, GRID_NX)
        t2m = resample_2d(ds_ind["2m_temperature"].isel(time=tidx).values, GRID_NY, GRID_NX)
        mslp = resample_2d(ds_ind["mean_sea_level_pressure"].isel(time=tidx).values, GRID_NY, GRID_NX)
        sp = resample_2d(ds_ind["surface_pressure"].isel(time=tidx).values, GRID_NY, GRID_NX)
        u10 = resample_2d(ds_ind["10m_u_component_of_wind"].isel(time=tidx).values, GRID_NY, GRID_NX)
        v10 = resample_2d(ds_ind["10m_v_component_of_wind"].isel(time=tidx).values, GRID_NY, GRID_NX)

        # 2. Resample 3D Pressure Levels (13 levels)
        # Variables: temperature, specific_humidity, u, v, geopotential
        levels = ds_pl["level"].values
        n_levels = len(levels)

        t_3d = np.zeros((n_levels, GRID_NY, GRID_NX), dtype=np.float32)
        q_3d = np.zeros((n_levels, GRID_NY, GRID_NX), dtype=np.float32)
        u_3d = np.zeros((n_levels, GRID_NY, GRID_NX), dtype=np.float32)
        v_3d = np.zeros((n_levels, GRID_NY, GRID_NX), dtype=np.float32)
        z_3d = np.zeros((n_levels, GRID_NY, GRID_NX), dtype=np.float32)

        for l_idx in range(n_levels):
            t_3d[l_idx] = resample_2d(ds_pl["temperature"].isel(time=tidx, level=l_idx).values, GRID_NY, GRID_NX)
            q_3d[l_idx] = resample_2d(ds_pl["specific_humidity"].isel(time=tidx, level=l_idx).values, GRID_NY, GRID_NX)
            u_3d[l_idx] = resample_2d(ds_pl["u_component_of_wind"].isel(time=tidx, level=l_idx).values, GRID_NY, GRID_NX)
            v_3d[l_idx] = resample_2d(ds_pl["v_component_of_wind"].isel(time=tidx, level=l_idx).values, GRID_NY, GRID_NX)
            z_3d[l_idx] = resample_2d(ds_pl["geopotential"].isel(time=tidx, level=l_idx).values, GRID_NY, GRID_NX)

        out_name = f"era5_{event_id}_{ts_clean}.npz"
        out_path = FIELDS_DIR / out_name

        np.savez_compressed(
            out_path,
            pw=pw,
            shear=shear,
            t2m=t2m,
            mslp=mslp,
            sp=sp,
            u10=u10,
            v10=v10,
            t_3d=t_3d,
            q_3d=q_3d,
            u_3d=u_3d,
            v_3d=v_3d,
            z_3d=z_3d,
            levels=levels,
            timestamp_utc=ts_str,
            event_id=event_id,
        )

        records.append({
            "event_id": event_id,
            "timestamp_utc": ts_str,
            "processed_file": out_name,
            "size_bytes": out_path.stat().st_size,
            "pw_mean": float(np.mean(pw)),
            "shear_mean": float(np.mean(shear)),
            "t2m_mean": float(np.mean(t2m)),
            "status": "SUCCESS",
        })

    ds_ind.close()
    ds_pl.close()
    return records


def main():
    FIELDS_DIR.mkdir(parents=True, exist_ok=True)
    all_records = []

    ind_files = sorted(list(IND_DIR.glob("*.nc")))
    for ind_f in ind_files:
        event_id = ind_f.stem.replace("era5_indicators_", "")
        pl_f = PL_DIR / f"era5_pressure_levels_{event_id}.nc"
        if pl_f.exists():
            recs = process_event_era5(ind_f, pl_f)
            all_records.extend(recs)

    with open(METADATA_CSV, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "event_id",
            "timestamp_utc",
            "processed_file",
            "size_bytes",
            "pw_mean",
            "shear_mean",
            "t2m_mean",
            "status",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_records)

    print(f"\nCompleted ERA5 preprocessing: {len(all_records)} hourly fields created.")
    print(f"Metadata catalog written to: {METADATA_CSV}")


if __name__ == "__main__":
    main()

