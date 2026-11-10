"""Preprocess NOAA MRMS Quantitative Precipitation Estimation (QPE) Grids.

Processes:
1. MRMS RadarOnly QPE 15M (Primary nowcasting verification target)
2. MRMS MultiSensor QPE 01H Pass2 (Secondary gauge-corrected reference)

Decodes GRIB2 Section 5 scaling and Section 7 PNG data streams,
extracts the Southern Great Plains (SGP) domain, resamples to the target grid,
and saves standardized verification arrays.

Outputs:
  processed_data/mrms/precipitation_fields/mrms_{prod}_{timestamp}.npz
  processed_data/mrms/mrms_metadata.csv
"""

from pathlib import Path
import csv
import gzip
import struct
import io
import re
from datetime import datetime
import numpy as np
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parents[2]
DATASET_ROOT = PROJECT_ROOT / "dataset"
OUTPUT_DIR = PROJECT_ROOT / "processed_data" / "mrms"
FIELDS_DIR = OUTPUT_DIR / "precipitation_fields"
METADATA_CSV = OUTPUT_DIR / "mrms_metadata.csv"

# Target domain grid dimensions
GRID_NY, GRID_NX = 256, 256

# SGP Bounding Box indices in 7000x3500 CONUS Grid
# CONUS: lat 54.995 to 20.005 (step -0.01), lon -129.995 to -60.005 (step +0.01)
# SGP lat: 38.0 to 32.5 -> row indices ~1699 to 2250
# SGP lon: -100.5 to -94.0 -> col indices ~2950 to 3600
SGP_Y0, SGP_Y1 = 1699, 2250
SGP_X0, SGP_X1 = 2950, 3600


def decode_mrms_grib2(path: Path) -> tuple[np.ndarray, str]:
    """Decompress and decode an MRMS GRIB2.gz file into physical mm values."""
    with gzip.open(path, "rb") as gz:
        raw = gz.read()

    # Parse sections
    offset = 16
    sections = {}
    while offset < len(raw):
        if raw[offset:offset + 4] == b"7777":
            break
        sec_len = int.from_bytes(raw[offset:offset + 4], "big")
        sec_num = raw[offset + 4]
        sections[sec_num] = (offset, sec_len)
        offset += sec_len

    if 5 not in sections or 7 not in sections:
        raise ValueError(f"Missing Section 5 or 7 in {path.name}")

    # Section 5: Data Representation Template (Template 5.41 / PNG)
    s5_off, s5_len = sections[5]
    s5 = raw[s5_off:s5_off + s5_len]
    ref = struct.unpack(">f", s5[11:15])[0]
    E = struct.unpack(">h", s5[15:17])[0]
    D = struct.unpack(">h", s5[17:19])[0]

    # Section 7: PNG Data Stream
    s7_off, s7_len = sections[7]
    png_bytes = raw[s7_off + 5:s7_off + s7_len]

    img = Image.open(io.BytesIO(png_bytes))
    raw_arr = np.array(img, dtype=np.float32)

    # Physical units in mm: Y = (R + X * 2^E) / 10^D
    precip = (ref + raw_arr * (2.0 ** E)) / (10.0 ** D)

    # Missing / no-echo values in MRMS are encoded as negative flags (e.g. -999.0 or -3.0)
    precip = np.clip(precip, 0.0, None)
    return precip


def resample_to_grid(sgp_arr: np.ndarray, target_ny: int, target_nx: int) -> np.ndarray:
    """Resample 551x650 SGP slice to regular 256x256 model grid preserving precipitation volume."""
    img = Image.fromarray(sgp_arr)
    resampled = img.resize((target_nx, target_ny), resample=Image.Resampling.BILINEAR)
    return np.array(resampled, dtype=np.float32)


def process_mrms_folder(folder: Path, prod_name: str) -> list[dict]:
    records = []
    files = sorted(list(folder.glob("*.grib2.gz")))
    print(f"\nProcessing {len(files)} files for {prod_name}...")

    for i, path in enumerate(files, 1):
        m = re.search(r"(\d{8})-(\d{6})", path.name)
        if not m:
            continue
        d, t = m.group(1), m.group(2)
        timestamp_utc = f"{d[:4]}-{d[4:6]}-{d[6:8]}T{t[:2]}:{t[2:4]}:{t[4:6]}Z"

        try:
            full_grid = decode_mrms_grib2(path)
            sgp_slice = full_grid[SGP_Y0:SGP_Y1, SGP_X0:SGP_X1]
            model_grid = resample_to_grid(sgp_slice, GRID_NY, GRID_NX)

            out_name = f"mrms_{prod_name}_{d}_{t}.npz"
            out_path = FIELDS_DIR / out_name

            np.savez_compressed(
                out_path,
                qpe_mm=model_grid,
                prod_name=prod_name,
                timestamp_utc=timestamp_utc,
                grid_shape=(GRID_NY, GRID_NX),
            )

            records.append({
                "product": prod_name,
                "timestamp_utc": timestamp_utc,
                "filename": path.name,
                "processed_file": out_name,
                "size_bytes": out_path.stat().st_size,
                "conus_max_mm": float(np.max(full_grid)),
                "sgp_max_mm": float(np.max(model_grid)),
                "sgp_mean_mm": float(np.mean(model_grid)),
                "status": "SUCCESS",
            })
            if i % 15 == 0 or i == len(files):
                print(f"  [{i}/{len(files)}] {path.name} -> SGP max {np.max(model_grid):.2f} mm", flush=True)

        except Exception as e:
            records.append({
                "product": prod_name,
                "timestamp_utc": timestamp_utc,
                "filename": path.name,
                "processed_file": "",
                "size_bytes": 0,
                "conus_max_mm": 0.0,
                "sgp_max_mm": 0.0,
                "sgp_mean_mm": 0.0,
                "status": f"ERROR: {e}",
            })

    return records


def main():
    FIELDS_DIR.mkdir(parents=True, exist_ok=True)
    all_records = []

    # 1. MRMS RadarOnly QPE 15M
    r15_dir = DATASET_ROOT / "MRMS_RadarOnly_QPE_15M"
    if r15_dir.exists():
        all_records.extend(process_mrms_folder(r15_dir, "RadarOnly_15M"))

    # 2. MRMS MultiSensor QPE 01H Pass2
    m1h_dir = DATASET_ROOT / "MRMS_MultiSensor_QPE_01H_Pass2"
    if m1h_dir.exists():
        all_records.extend(process_mrms_folder(m1h_dir, "MultiSensor_01H"))

    with open(METADATA_CSV, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "product",
            "timestamp_utc",
            "filename",
            "processed_file",
            "size_bytes",
            "conus_max_mm",
            "sgp_max_mm",
            "sgp_mean_mm",
            "status",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(all_records)

    success = sum(1 for r in all_records if r["status"] == "SUCCESS")
    print(f"\nCompleted MRMS preprocessing: {success}/{len(all_records)} files processed successfully.")
    print(f"Metadata catalog written to: {METADATA_CSV}")


if __name__ == "__main__":
    main()

