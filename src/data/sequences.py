"""Generate 8-frame historical sequences and 12-step forecast targets.

Formats input and target tensors according to X-ETG specification:
- Historical radar: 8 frames x 3 dual-polarization channels (Z_H, Z_DR, K_DP)
- Atmospheric state: ERA5 indicators & 13 pressure levels
- Forecast targets: 12 lead intervals (0 to 3 hours at 15-min spacing)

Outputs:
  processed_data/sequences/train_sequences/
  processed_data/sequences/validation_sequences/
  processed_data/sequences/test_sequences/
"""

from pathlib import Path
import csv
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_ROOT = PROJECT_ROOT / "processed_data"
ALIGNED_DIR = PROCESSED_ROOT / "aligned" / "aligned_events"
SEQ_ROOT = PROCESSED_ROOT / "sequences"

SPLIT_FOLDERS = {
    "TRAINING": SEQ_ROOT / "train_sequences",
    "VALIDATION": SEQ_ROOT / "validation_sequences",
    "HELD_OUT_TEST": SEQ_ROOT / "test_sequences",
}


def build_sequences_for_event(aligned_path: Path) -> dict:
    data = np.load(aligned_path, allow_pickle=True)
    event_id = str(data["event_id"])
    split = str(data["split"])
    init_utc = str(data["init_utc"])

    target_dir = SPLIT_FOLDERS.get(split, SEQ_ROOT / "train_sequences")
    target_dir.mkdir(parents=True, exist_ok=True)

    radar_hist = data["radar_history"]  # (8, 3, 256, 256)
    targets_15m = data["targets_15m"]   # (12, 256, 256)
    era5_ind = data["era5_indicators"]  # (7, 256, 256)
    era5_lvl = data["era5_levels"]      # (13, 5, 256, 256)

    # Flatten ERA5 levels to (65, 256, 256)
    n_lvls, n_vars, h, w = era5_lvl.shape
    era5_flat = era5_lvl.reshape(n_lvls * n_vars, h, w)

    # Combined atmospheric context: 7 indicators + 65 pressure level variables = 72 channels
    atm_context = np.concatenate([era5_ind, era5_flat], axis=0)  # (72, 256, 256)

    out_name = f"seq_{event_id}.npz"
    out_path = target_dir / out_name

    np.savez_compressed(
        out_path,
        radar_input=radar_hist.astype(np.float32),
        atm_context=atm_context.astype(np.float32),
        precip_target=targets_15m.astype(np.float32),
        event_id=event_id,
        split=split,
        init_utc=init_utc,
    )

    print(f"Created sequence for {event_id} ({split}):", flush=True)
    print(f"  Radar input: {radar_hist.shape}", flush=True)
    print(f"  Atmospheric context: {atm_context.shape}", flush=True)
    print(f"  Precip target: {targets_15m.shape} -> saved to {out_path.name}", flush=True)

    return {
        "event_id": event_id,
        "split": split,
        "init_utc": init_utc,
        "sequence_file": str(out_path.relative_to(PROCESSED_ROOT)),
        "radar_shape": str(radar_hist.shape),
        "atm_shape": str(atm_context.shape),
        "target_shape": str(targets_15m.shape),
        "target_max_mm": float(targets_15m.max()),
    }


def main():
    aligned_files = sorted(list(ALIGNED_DIR.glob("*.npz")))
    if not aligned_files:
        print("No aligned events found. Run align_datasets.py first!")
        return

    print(f"Building sequences from {len(aligned_files)} aligned events...")
    manifest = []
    for f in aligned_files:
        rec = build_sequences_for_event(f)
        manifest.append(rec)

    manifest_csv = SEQ_ROOT / "sequences_manifest.csv"
    with open(manifest_csv, "w", newline="", encoding="utf-8") as fp:
        fieldnames = [
            "event_id",
            "split",
            "init_utc",
            "sequence_file",
            "radar_shape",
            "atm_shape",
            "target_shape",
            "target_max_mm",
        ]
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(manifest)

    print(f"\nSequence generation complete! Manifest saved to {manifest_csv}")


if __name__ == "__main__":
    main()

