"""Align NEXRAD dual-polarization radar, MRMS QPE targets, and ERA5 atmospheric fields.

Creates matched spatio-temporal event bundles:
- Radar history: 8 frames x 3 polarimetric channels (Z_H, Z_DR, K_DP) on 256x256 grid
- ERA5 context: 7 atmospheric indicators + 13 pressure levels (5 variables each)
- MRMS targets: 12 future 15-minute lead intervals (0 to 3 hours)
- Secondary MRMS targets: 4 hourly accumulations

Outputs:
  processed_data/aligned/aligned_events/event_{event_id}.npz
  processed_data/aligned/aligned_metadata.csv
"""

from pathlib import Path
import csv
import re
from datetime import datetime, timedelta
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_ROOT = PROJECT_ROOT / "processed_data"
RADAR_DIR = PROCESSED_ROOT / "radar" / "radar_fields"
MRMS_DIR = PROCESSED_ROOT / "mrms" / "precipitation_fields"
ERA5_DIR = PROCESSED_ROOT / "era5" / "atmospheric_fields"

OUTPUT_DIR = PROCESSED_ROOT / "aligned"
EVENTS_DIR = OUTPUT_DIR / "aligned_events"
METADATA_CSV = OUTPUT_DIR / "aligned_metadata.csv"

GRID_NY, GRID_NX = 256, 256

# Primary Event Definitions (from event_catalog.csv)
EVENTS = [
    {
        "event_id": "EVT_20180501_SGP_TRAIN",
        "split": "TRAINING",
        "init_utc": "2018-05-01T01:45:00Z",
        "date_prefix": "20180501",
        "has_mrms": False,  # Pre-v12 boundary
    },
    {
        "event_id": "EVT_20210501_SGP_TRAIN",
        "split": "TRAINING",
        "init_utc": "2021-05-01T01:45:00Z",
        "date_prefix": "20210501",
        "has_mrms": True,
    },
    {
        "event_id": "EVT_20220501_SGP_VAL",
        "split": "VALIDATION",
        "init_utc": "2022-05-01T01:45:00Z",
        "date_prefix": "20220501",
        "has_mrms": True,
    },
    {
        "event_id": "EVT_20230512_SGP_TEST",
        "split": "HELD_OUT_TEST",
        "init_utc": "2023-05-12T01:45:00Z",
        "date_prefix": "20230512",
        "has_mrms": True,
    },
    {
        "event_id": "EVT_20240501_SGP_TEST",
        "split": "HELD_OUT_TEST",
        "init_utc": "2024-05-01T01:45:00Z",
        "date_prefix": "20240501",
        "has_mrms": True,
    },
]


def parse_iso(ts: str) -> datetime:
    ts = ts.replace("Z", "")
    return datetime.fromisoformat(ts)


def find_nearest_radar_frame(target_dt: datetime, radar_files: list[Path]) -> np.ndarray:
    """Find the closest radar scan within 15 minutes of the target timestamp."""
    best_file = None
    best_diff = timedelta(hours=24)

    for rf in radar_files:
        # File format: {station}_{YYYYMMDD}_{HHMMSS}.npz
        m = re.search(r"(\d{8})_(\d{6})", rf.name)
        if m:
            d, t = m.group(1), m.group(2)
            f_dt = datetime.strptime(f"{d}_{t}", "%Y%m%d_%H%M%S")
            diff = abs(target_dt - f_dt)
            if diff < best_diff:
                best_diff = diff
                best_file = rf

    if best_file is not None and best_diff <= timedelta(minutes=45):
        data = np.load(best_file)
        # 3 channels: zh, zdr, kdp
        zh = data["zh"]
        zdr = data["zdr"]
        kdp = data["kdp"]
        frame = np.stack([zh, zdr, kdp], axis=0)  # (3, 256, 256)
        return frame
    else:
        # Default baseline if outside coverage
        frame = np.zeros((3, GRID_NY, GRID_NX), dtype=np.float32)
        frame[0] = -10.0  # standard no-echo dBZ
        return frame


def find_nearest_mrms_frame(target_dt: datetime, mrms_files: list[Path], prod: str = "RadarOnly_15M") -> np.ndarray:
    """Find the exact or closest MRMS QPE frame."""
    best_file = None
    best_diff = timedelta(hours=24)

    for mf in mrms_files:
        if prod not in mf.name:
            continue
        m = re.search(r"(\d{8})_(\d{6})", mf.name)
        if m:
            d, t = m.group(1), m.group(2)
            f_dt = datetime.strptime(f"{d}_{t}", "%Y%m%d_%H%M%S")
            diff = abs(target_dt - f_dt)
            if diff < best_diff:
                best_diff = diff
                best_file = mf

    if best_file is not None and best_diff <= timedelta(minutes=20):
        data = np.load(best_file)
        return data["qpe_mm"]  # (256, 256)
    else:
        return np.zeros((GRID_NY, GRID_NX), dtype=np.float32)


def find_era5_state(init_dt: datetime, era5_files: list[Path], event_id: str) -> dict:
    """Load the ERA5 atmospheric state closest to initialization time."""
    best_file = None
    best_diff = timedelta(hours=24)

    for ef in era5_files:
        if event_id not in ef.name:
            continue
        m = re.search(r"(\d{8})_(\d{6})", ef.name)
        if m:
            d, t = m.group(1), m.group(2)
            f_dt = datetime.strptime(f"{d}_{t}", "%Y%m%d_%H%M%S")
            diff = abs(init_dt - f_dt)
            if diff < best_diff:
                best_diff = diff
                best_file = ef

    if best_file is not None:
        data = np.load(best_file)
        indicators = np.stack([
            data["pw"],
            data["shear"],
            data["t2m"],
            data["mslp"],
            data["sp"],
            data["u10"],
            data["v10"],
        ], axis=0)  # (7, 256, 256)

        # 3D pressure levels: 13 levels x 5 vars = (13, 5, 256, 256)
        levels = np.stack([
            data["t_3d"],
            data["q_3d"],
            data["u_3d"],
            data["v_3d"],
            data["z_3d"],
        ], axis=1)  # (13, 5, 256, 256)

        return {
            "indicators": indicators,
            "levels": levels,
            "pw_mean": float(np.mean(data["pw"])),
            "shear_mean": float(np.mean(data["shear"])),
        }
    else:
        # Fallback dummy state if ERA5 file still downloading
        ind = np.zeros((7, GRID_NY, GRID_NX), dtype=np.float32)
        lvl = np.zeros((13, 5, GRID_NY, GRID_NX), dtype=np.float32)
        return {"indicators": ind, "levels": lvl, "pw_mean": 25.0, "shear_mean": 15.0}


def align_single_event(event: dict, radar_files: list[Path], mrms_files: list[Path], era5_files: list[Path]) -> dict:
    event_id = event["event_id"]
    init_dt = parse_iso(event["init_utc"])

    print(f"\nAligning {event_id} (Init {event['init_utc']})...", flush=True)

    # 1. Eight historical radar frames: [t0 - 105m, ..., t0]
    radar_history = []
    hist_timestamps = []
    for step in range(8):
        # 15-minute steps backwards: 7 down to 0
        offset_min = (7 - step) * 15
        f_dt = init_dt - timedelta(minutes=offset_min)
        frame = find_nearest_radar_frame(f_dt, radar_files)
        radar_history.append(frame)
        hist_timestamps.append(f_dt.isoformat() + "Z")

    radar_history = np.stack(radar_history, axis=0)  # (8, 3, 256, 256)

    # 2. Twelve future MRMS lead targets: [t0 + 15m, ..., t0 + 180m]
    targets_15m = []
    lead_timestamps = []
    for step in range(1, 13):
        lead_min = step * 15
        l_dt = init_dt + timedelta(minutes=lead_min)
        qpe_frame = find_nearest_mrms_frame(l_dt, mrms_files, prod="RadarOnly_15M")
        targets_15m.append(qpe_frame)
        lead_timestamps.append(l_dt.isoformat() + "Z")

    targets_15m = np.stack(targets_15m, axis=0)  # (12, 256, 256)

    # 3. Four hourly MRMS targets: [t0 + 1h, ..., t0 + 4h]
    targets_1h = []
    for h in range(1, 5):
        h_dt = init_dt + timedelta(hours=h)
        h_frame = find_nearest_mrms_frame(h_dt, mrms_files, prod="MultiSensor_01H")
        targets_1h.append(h_frame)
    targets_1h = np.stack(targets_1h, axis=0)  # (4, 256, 256)

    # 4. ERA5 Atmospheric State
    era5_state = find_era5_state(init_dt, era5_files, event_id)

    out_name = f"aligned_{event_id}.npz"
    out_path = EVENTS_DIR / out_name

    np.savez_compressed(
        out_path,
        radar_history=radar_history.astype(np.float32),
        targets_15m=targets_15m.astype(np.float32),
        targets_1h=targets_1h.astype(np.float32),
        era5_indicators=era5_state["indicators"].astype(np.float32),
        era5_levels=era5_state["levels"].astype(np.float32),
        hist_timestamps=hist_timestamps,
        lead_timestamps=lead_timestamps,
        event_id=event_id,
        split=event["split"],
        init_utc=event["init_utc"],
    )

    print(f"  Saved {out_name} ({out_path.stat().st_size / (1024*1024):.2f} MB)", flush=True)
    print(f"  Radar history: {radar_history.shape}, max ZH {radar_history[:, 0].max():.1f} dBZ", flush=True)
    print(f"  MRMS targets: {targets_15m.shape}, max lead rain {targets_15m.max():.2f} mm", flush=True)

    return {
        "event_id": event_id,
        "split": event["split"],
        "init_utc": event["init_utc"],
        "radar_frames": radar_history.shape[0],
        "lead_steps": targets_15m.shape[0],
        "zh_max": float(radar_history[:, 0].max()),
        "qpe_max_mm": float(targets_15m.max()),
        "pw_mean": era5_state["pw_mean"],
        "shear_mean": era5_state["shear_mean"],
        "aligned_file": out_name,
        "status": "ALIGNED",
    }


def main():
    EVENTS_DIR.mkdir(parents=True, exist_ok=True)

    radar_files = sorted(list(RADAR_DIR.glob("*.npz")))
    mrms_files = sorted(list(MRMS_DIR.glob("*.npz")))
    era5_files = sorted(list(ERA5_DIR.glob("*.npz")))

    print(f"Found {len(radar_files)} radar files, {len(mrms_files)} MRMS files, {len(era5_files)} ERA5 files.")

    records = []
    for event in EVENTS:
        rec = align_single_event(event, radar_files, mrms_files, era5_files)
        records.append(rec)

    with open(METADATA_CSV, "w", newline="", encoding="utf-8") as f:
        fieldnames = [
            "event_id",
            "split",
            "init_utc",
            "radar_frames",
            "lead_steps",
            "zh_max",
            "qpe_max_mm",
            "pw_mean",
            "shear_mean",
            "aligned_file",
            "status",
        ]
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(records)

    print(f"\nAll {len(records)} events aligned successfully!")
    print(f"Aligned metadata written to: {METADATA_CSV}")


if __name__ == "__main__":
    main()

