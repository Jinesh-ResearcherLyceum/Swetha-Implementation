"""Preprocess NOAA NEXRAD Level-II Dual-Polarization Radar Volumes.

Extracts polarimetric moments:
- Horizontal Reflectivity (Z_H, dBZ)
- Differential Reflectivity (Z_DR, dB)
- Specific Differential Phase (K_DP, deg/km)
Maps polar coordinates to the target Cartesian grid and saves standardized arrays.
Outputs:
  processed_data/radar/radar_fields/{station}_{timestamp}.npz
  processed_data/radar/radar_metadata.csv
"""

from pathlib import Path
import csv
import re
from datetime import datetime
import numpy as np
from scipy.ndimage import uniform_filter1d
import pyart

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "dataset"
RADAR_ROOT = DATASET_ROOT / "NEXRAD_Level_II"
OUTPUT_DIR = PROJECT_ROOT / "processed_data" / "radar"
FIELDS_DIR = OUTPUT_DIR / "radar_fields"
METADATA_CSV = OUTPUT_DIR / "radar_metadata.csv"

# Target domain grid: SGP (32.5°N - 38.0°N, 100.5°W - 94.0°W)
GRID_NY, GRID_NX = 256, 256
TARGET_LATS = np.linspace(32.5, 38.0, GRID_NY)
TARGET_LONS = np.linspace(-100.5, -94.0, GRID_NX)


def compute_kdp_from_phidp(phidp_sweep, gate_range_km=0.25):
    """Compute Specific Differential Phase (K_DP) as 0.5 * d(Phi_DP)/dr."""
    # Handle masked array
    phi = np.ma.filled(phidp_sweep, np.nan)
    phi_smooth = uniform_filter1d(np.nan_to_num(phi, nan=0.0), size=9, axis=-1)
    dphi = np.gradient(phi_smooth, gate_range_km, axis=-1)
    kdp = 0.5 * dphi
    kdp = np.clip(kdp, 0.0, 15.0)
    return kdp


def interpolate_to_grid(values, gate_lats, gate_lons, target_lats, target_lons):
    """Fast, robust nearest/bilinear interpolation to regular Cartesian grid."""
    grid = np.full((len(target_lats), len(target_lons)), np.nan, dtype=np.float32)

    # Filter valid coordinates inside bounding box
    mask = (
        (gate_lats >= target_lats[0])
        & (gate_lats <= target_lats[-1])
        & (gate_lons >= target_lons[0])
        & (gate_lons <= target_lons[-1])
    )
    if not np.any(mask):
        return grid

    valid_vals = np.ma.filled(values, np.nan)[mask]
    v_lats = gate_lats[mask]
    v_lons = gate_lons[mask]

    # Compute grid indices
    lat_step = (target_lats[-1] - target_lats[0]) / (len(target_lats) - 1)
    lon_step = (target_lons[-1] - target_lons[0]) / (len(target_lons) - 1)

    iy = np.clip(np.round((v_lats - target_lats[0]) / lat_step).astype(int), 0, len(target_lats) - 1)
    ix = np.clip(np.round((v_lons - target_lons[0]) / lon_step).astype(int), 0, len(target_lons) - 1)

    # Accumulate maximum values at each grid cell (composite projection)
    for y, x, val in zip(iy, ix, valid_vals):
        if not np.isnan(val):
            if np.isnan(grid[y, x]) or val > grid[y, x]:
                grid[y, x] = val

    return grid


def process_radar_file(path: Path) -> dict:
    m = re.match(r"([A-Z]{4})(\d{8})_(\d{6})", path.name)
    if not m:
        return None

    station = m.group(1)
    d, t = m.group(2), m.group(3)
    timestamp_utc = f"{d[:4]}-{d[4:6]}-{d[6:8]}T{t[:2]}:{t[2:4]}:{t[4:6]}Z"

    try:
        radar = pyart.io.read_nexrad_archive(str(path))
        sweep = radar.get_slice(0)

        # Gate coordinates
        gate_lats = radar.gate_latitude["data"][sweep]
        gate_lons = radar.gate_longitude["data"][sweep]

        # Extract moments
        zh_raw = radar.fields["reflectivity"]["data"][sweep] if "reflectivity" in radar.fields else None
        zdr_raw = radar.fields["differential_reflectivity"]["data"][sweep] if "differential_reflectivity" in radar.fields else None
        
        if "differential_phase" in radar.fields:
            kdp_raw = compute_kdp_from_phidp(radar.fields["differential_phase"]["data"][sweep])
        else:
            kdp_raw = np.zeros_like(zh_raw)

        # Grid mapping
        zh_grid = interpolate_to_grid(zh_raw, gate_lats, gate_lons, TARGET_LATS, TARGET_LONS)
        zdr_grid = interpolate_to_grid(zdr_raw, gate_lats, gate_lons, TARGET_LATS, TARGET_LONS)
        kdp_grid = interpolate_to_grid(kdp_raw, gate_lats, gate_lons, TARGET_LATS, TARGET_LONS)

        # Quality control: default no-echo to standard physical baselines
        zh_grid = np.nan_to_num(zh_grid, nan=-10.0)
        zdr_grid = np.nan_to_num(zdr_grid, nan=0.0)
        kdp_grid = np.nan_to_num(kdp_grid, nan=0.0)

        out_name = f"{station}_{d}_{t}.npz"
        out_path = FIELDS_DIR / out_name

        np.savez_compressed(
            out_path,
            zh=zh_grid.astype(np.float32),
            zdr=zdr_grid.astype(np.float32),
            kdp=kdp_grid.astype(np.float32),
            lats=TARGET_LATS.astype(np.float32),
            lons=TARGET_LONS.astype(np.float32),
            station=station,
            timestamp_utc=timestamp_utc,
        )

        return {
            "station": station,
            "timestamp_utc": timestamp_utc,
            "filename": path.name,
            "processed_file": out_name,
            "size_bytes": out_path.stat().st_size,
            "zh_max": float(np.max(zh_grid)),
            "zdr_max": float(np.max(zdr_grid)),
            "kdp_max": float(np.max(kdp_grid)),
            "status": "SUCCESS",
        }
    except Exception as e:
        return {
            "station": station,
            "timestamp_utc": timestamp_utc,
            "filename": path.name,
            "processed_file": "",
            "size_bytes": 0,
            "zh_max": 0.0,
            "zdr_max": 0.0,
            "kdp_max": 0.0,
            "status": f"ERROR: {e}",
        }


def main():
    FIELDS_DIR.mkdir(parents=True, exist_ok=True)
    radar_files = sorted(list(RADAR_ROOT.glob("*")))
    print(f"Starting NEXRAD preprocessing for {len(radar_files)} volumes...")

    records = []
    for i, path in enumerate(radar_files, 1):
        print(f"[{i}/{len(radar_files)}] Preprocessing {path.name}...", flush=True)
        rec = process_radar_file(path)
        if rec:
            records.append(rec)

    with open(METADATA_CSV, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "station",
            "timestamp_utc",
            "filename",
            "processed_file",
            "size_bytes",
            "zh_max",
            "zdr_max",
            "kdp_max",
            "status",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    success = sum(1 for r in records if r["status"] == "SUCCESS")
    print(f"\nCompleted NEXRAD preprocessing: {success}/{len(records)} files processed successfully.")
    print(f"Metadata catalog written to: {METADATA_CSV}")


if __name__ == "__main__":
    main()

