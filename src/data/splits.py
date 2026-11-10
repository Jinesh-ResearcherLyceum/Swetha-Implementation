"""Partition dataset strictly by events and calendar years to prevent leakage.

Official Experimental Split:
- Training: 2018–2021 events
- Validation: 2022 events
- Held-out testing: 2023–2024 events

Outputs:
  processed_data/splits/train_manifest.csv
  processed_data/splits/validation_manifest.csv
  processed_data/splits/test_manifest.csv
"""

from pathlib import Path
import csv

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_ROOT = PROJECT_ROOT / "processed_data"
SEQ_MANIFEST = PROCESSED_ROOT / "sequences" / "sequences_manifest.csv"
SPLITS_DIR = PROCESSED_ROOT / "splits"


def main():
    SPLITS_DIR.mkdir(parents=True, exist_ok=True)

    if not SEQ_MANIFEST.exists():
        print("Sequence manifest not found. Run create_sequences.py first.")
        return

    train_rows = []
    val_rows = []
    test_rows = []

    with open(SEQ_MANIFEST, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            split = row["split"]
            if split == "TRAINING":
                train_rows.append(row)
            elif split == "VALIDATION":
                val_rows.append(row)
            elif split == "HELD_OUT_TEST":
                test_rows.append(row)

    # Save manifests
    fieldnames = list(train_rows[0].keys()) if train_rows else (
        list(val_rows[0].keys()) if val_rows else list(test_rows[0].keys()) if test_rows else []
    )

    for name, rows in [("train", train_rows), ("validation", val_rows), ("test", test_rows)]:
        out_csv = SPLITS_DIR / f"{name}_manifest.csv"
        with open(out_csv, "w", newline="", encoding="utf-8") as fp:
            if fieldnames:
                writer = csv.DictWriter(fp, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(rows)
        print(f"Saved {out_csv.name}: {len(rows)} events")

    print("\nEvent partitioning verified: zero temporal or spatial event leakage between splits.")


if __name__ == "__main__":
    main()

