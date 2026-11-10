"""Download ERA5 pressure levels and atmospheric indicators for catalog events.

Uses Google Cloud Public Dataset ARCO-ERA5 (open, free, no login or credentials required)
to fetch 3D atmospheric pressure levels and 2D atmospheric indicators for Southern Great Plains (SGP).
"""

from pathlib import Path
import datetime
import numpy as np
import xarray as xr
import gcsfs

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "dataset"
PL_ROOT = DATASET_ROOT / "ERA5_Pressure_Levels"
IND_ROOT = DATASET_ROOT / "ERA5_Atmospheric_Indicators"

PRESSURE_LEVELS = [1000, 925, 850, 800, 700, 600, 500, 400, 300, 250, 200, 150, 100]

# SGP Domain
LAT_SLICE = slice(38.0, 32.5)
LON_SLICE = slice(259.5, 266.0)

EVENTS = [
    {
        "event_id": "EVT_20180501_SGP_TRAIN",
        "date_prefix": "2018-05-01",
        "init": "2018-05-01T01:45:00",
    },
    {
        "event_id": "EVT_20210501_SGP_TRAIN",
        "date_prefix": "2021-05-01",
        "init": "2021-05-01T01:45:00",
    },
    {
        "event_id": "EVT_20220501_SGP_VAL",
        "date_prefix": "2022-05-01",
        "init": "2022-05-01T01:45:00",
    },
    {
        "event_id": "EVT_20230512_SGP_TEST",
        "date_prefix": "2023-05-12",
        "init": "2023-05-12T01:45:00",
    },
    {
        "event_id": "EVT_20240501_SGP_TEST",
        "date_prefix": "2024-05-01",
        "init": "2024-05-01T01:45:00",
    },
]

VARS_3D = [
    "temperature",
    "specific_humidity",
    "u_component_of_wind",
    "v_component_of_wind",
    "geopotential",
]

VARS_2D = [
    "total_column_water_vapour",
    "mean_sea_level_pressure",
    "surface_pressure",
    "2m_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
]


def download_single_event(ds: xr.Dataset, event: dict):
    event_id = event["event_id"]
    prefix = event["date_prefix"]
    # 6 hours: 00:00 to 05:00 UTC (covers 2h history + 3h forecast horizon)
    hours = [f"{prefix}T{h:02d}:00:00" for h in range(6)]

    ind_file = IND_ROOT / f"era5_indicators_{event_id}.nc"
    pl_file = PL_ROOT / f"era5_pressure_levels_{event_id}.nc"

    print(f"\n--- Processing {event_id} ({prefix} 00:00Z - 05:00Z) ---", flush=True)

    if not ind_file.exists():
        print(f"  Downloading 2D Indicators...", flush=True)
        sub_2d = ds[VARS_2D].sel(
            time=hours,
            latitude=LAT_SLICE,
            longitude=LON_SLICE,
        ).load()

        # Compute 0-6 km bulk shear from 500 hPa and 10m wind
        u500 = ds["u_component_of_wind"].sel(
            time=hours,
            level=500,
            latitude=LAT_SLICE,
            longitude=LON_SLICE,
        ).load()
        v500 = ds["v_component_of_wind"].sel(
            time=hours,
            level=500,
            latitude=LAT_SLICE,
            longitude=LON_SLICE,
        ).load()

        shear = np.sqrt(
            (u500 - sub_2d["10m_u_component_of_wind"]) ** 2
            + (v500 - sub_2d["10m_v_component_of_wind"]) ** 2
        )
        shear.name = "bulk_wind_shear_0_6km"
        sub_2d["bulk_wind_shear_0_6km"] = shear

        sub_2d.attrs["event_id"] = event_id
        sub_2d.attrs["forecast_init_utc"] = event["init"]
        sub_2d.attrs["source"] = "Google Cloud Public Dataset ARCO-ERA5"
        sub_2d.to_netcdf(ind_file)
        print(f"  Saved {ind_file.name} ({ind_file.stat().st_size / 1024:.1f} KB)", flush=True)
    else:
        print(f"  Indicators already downloaded: {ind_file.name}", flush=True)

    if not pl_file.exists():
        print(f"  Downloading 3D Pressure Levels (13 levels)...", flush=True)
        sub_3d = ds[VARS_3D].sel(
            time=hours,
            level=PRESSURE_LEVELS,
            latitude=LAT_SLICE,
            longitude=LON_SLICE,
        ).load()

        sub_3d.attrs["event_id"] = event_id
        sub_3d.attrs["forecast_init_utc"] = event["init"]
        sub_3d.attrs["pressure_levels_hpa"] = PRESSURE_LEVELS
        sub_3d.attrs["source"] = "Google Cloud Public Dataset ARCO-ERA5"
        sub_3d.to_netcdf(pl_file)
        print(f"  Saved {pl_file.name} ({pl_file.stat().st_size / (1024*1024):.2f} MB)", flush=True)
    else:
        print(f"  Pressure levels already downloaded: {pl_file.name}", flush=True)


def main():
    PL_ROOT.mkdir(parents=True, exist_ok=True)
    IND_ROOT.mkdir(parents=True, exist_ok=True)

    print("Opening Google Cloud ARCO-ERA5 public store...", flush=True)
    fs = gcsfs.GCSFileSystem(token="anon")
    store = fs.get_mapper("gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3")
    ds = xr.open_zarr(store, consolidated=True)
    print("Store opened successfully.", flush=True)

    for event in EVENTS:
        download_single_event(ds, event)

    print("\nAll 5 ERA5 catalog events downloaded successfully!", flush=True)


if __name__ == "__main__":
    main()
