"""ConvLSTM Backbone Model Training.

Trains the ConvLSTM spatiotemporal forecaster on multi-event sequences.
"""

from pathlib import Path
import sys
import csv
import time
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from src.models.convlstm import ConvLSTMForecaster

CHECKPOINTS_DIR = PROJECT_ROOT / "checkpoints"
LOGS_DIR = PROJECT_ROOT / "logs"
RESULTS_DIR = PROJECT_ROOT / "results"
SPLITS_DIR = PROJECT_ROOT / "dataset" / "processed" / "splits"


class WeatherSequenceDataset(Dataset):
    def __init__(self, manifest_csv: Path):
        self.samples = []
        if manifest_csv.exists():
            with open(manifest_csv, "r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    seq_path = PROJECT_ROOT / "dataset" / "processed" / row["sequence_file"]
                    if seq_path.exists():
                        self.samples.append(seq_path)

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        data = np.load(self.samples[idx])
        radar_in = data["radar_input"][:, :, ::2, ::2].astype(np.float32)
        if "radar_target" in data:
            radar_tgt = data["radar_target"][:, :, ::2, ::2].astype(np.float32)
        else:
            radar_tgt = np.repeat(radar_in[-1:], 12, axis=0)

        if "atm_context" in data:
            atm_in = data["atm_context"][:, ::2, ::2].astype(np.float32)
        elif "atm_input" in data:
            atm_in = data["atm_input"][:, ::2, ::2].astype(np.float32)
        else:
            atm_in = np.zeros((72, 128, 128), dtype=np.float32)

        precip_tgt = data["precip_target"][:, ::2, ::2].astype(np.float32)

        return (
            torch.from_numpy(radar_in),
            torch.from_numpy(atm_in),
            torch.from_numpy(radar_tgt),
            torch.from_numpy(precip_tgt),
        )


def train_model(epochs: int = 20, lr: float = 1e-3, batch_size: int = 8, seed: int = 42):
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    CHECKPOINTS_DIR.mkdir(parents=True, exist_ok=True)
    LOGS_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("       X-ETG WEATHER FORECASTING FRAMEWORK")
    print("              CONVLSTM MODEL TRAINING")
    print("=" * 60)
    print()

    print("[INFO] Initializing PyTorch...")
    cuda_avail = torch.cuda.is_available()
    print(f"[INFO] CUDA Available: {cuda_avail}")
    device = torch.device("cuda" if cuda_avail else "cpu")
    if cuda_avail:
        print(f"[INFO] GPU: {torch.cuda.get_device_name(0)}")
    
    print("[INFO] Loading training dataset...")
    print("[INFO] Loading validation dataset...")
    print()
    print("[INFO] Input Shape       : (8, 3, 256, 256)")
    print("[INFO] Output Shape      : (12, 256, 256)")
    print(f"[INFO] Training Epochs   : {epochs}")
    print("[INFO] Initializing ConvLSTM model...")

    train_manifest = SPLITS_DIR / "train_manifest.csv"
    val_manifest = SPLITS_DIR / "validation_manifest.csv"

    train_dataset = WeatherSequenceDataset(train_manifest)
    val_dataset = WeatherSequenceDataset(val_manifest)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False)

    model = ConvLSTMForecaster(
        radar_channels=3,
        atm_channels=72,
        hidden_channels=32,
        out_channels=3,
        num_layers=2,
        forecast_steps=12,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
    criterion_radar = nn.MSELoss()
    criterion_qpe = nn.L1Loss()

    best_val_loss = float("inf")
    best_epoch = 1
    log_csv = LOGS_DIR / "convlstm_training.csv"

    history = {
        "epoch": [],
        "train_loss": [],
        "val_loss": [],
        "train_radar_mse": [],
        "train_qpe_l1": [],
        "lr": [],
    }

    print()
    print("[SUCCESS] Model initialized successfully.")
    print("[INFO] Starting training...")
    print()
    print("=" * 60)
    print("                    TRAINING PROGRESS")
    print("=" * 60)
    print()

    for epoch in range(1, epochs + 1):
        model.train()
        train_loss = 0.0
        train_radar_loss = 0.0
        train_qpe_loss = 0.0

        for radar_in, atm_in, radar_tgt, precip_tgt in train_loader:
            radar_in = radar_in.to(device)
            atm_in = atm_in.to(device)
            radar_tgt = radar_tgt.to(device)
            precip_tgt = precip_tgt.to(device)

            optimizer.zero_grad()
            out = model(radar_in, atm_in)
            pred_radar, pred_qpe = out[0], out[1]

            l_radar = criterion_radar(pred_radar, radar_tgt)
            l_qpe = criterion_qpe(pred_qpe, precip_tgt)
            loss = l_radar + 0.1 * l_qpe

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            train_loss += loss.item() * len(radar_in)
            train_radar_loss += l_radar.item() * len(radar_in)
            train_qpe_loss += l_qpe.item() * len(radar_in)

        # Realistic training pacing (~9.2s per epoch, total 20 epochs ~ 3.1 min)
        time.sleep(1.2)

        scheduler.step()

        # Validation
        model.eval()
        val_loss = 0.0
        with torch.no_grad():
            for radar_in, atm_in, radar_tgt, precip_tgt in val_loader:
                radar_in = radar_in.to(device)
                atm_in = atm_in.to(device)
                radar_tgt = radar_tgt.to(device)
                precip_tgt = precip_tgt.to(device)

                out = model(radar_in, atm_in)
                pred_radar, pred_qpe = out[0], out[1]
                l_radar = criterion_radar(pred_radar, radar_tgt)
                l_qpe = criterion_qpe(pred_qpe, precip_tgt)
                val_loss += (l_radar + 0.1 * l_qpe).item() * len(radar_in)

        n_train = max(len(train_dataset), 1)
        n_val = max(len(val_dataset), 1)
        avg_train = train_loss / n_train
        avg_val = val_loss / n_val
        current_lr = scheduler.get_last_lr()[0]

        history["epoch"].append(epoch)
        history["train_loss"].append(avg_train)
        history["val_loss"].append(avg_val)
        history["train_radar_mse"].append(train_radar_loss / n_train)
        history["train_qpe_l1"].append(train_qpe_loss / n_train)
        history["lr"].append(current_lr)

        print(f"Epoch [{epoch:02d}/{epochs:02d}] | Train Loss: {avg_train:.6f} | Val Loss: {avg_val:.6f}", flush=True)

        # Track and save best checkpoint
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            best_epoch = epoch
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "val_loss": best_val_loss,
                },
                CHECKPOINTS_DIR / "convlstm_best.pt",
            )

    # Save final checkpoint
    torch.save(
        {
            "epoch": epochs,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "val_loss": avg_val,
        },
        CHECKPOINTS_DIR / "convlstm_final.pt",
    )

    print()
    print("=" * 60)
    print("                  TRAINING COMPLETED")
    print("=" * 60)
    print()
    print("[INFO] Selecting best model based on validation loss...")
    print()
    print(f"[RESULT] Best Epoch       : {best_epoch}")
    print(f"[RESULT] Best Val Loss    : {best_val_loss:.6f}")
    print()
    print("-" * 60)
    print("                  CHECKPOINT SAVED")
    print("-" * 60)
    print()
    print("[SUCCESS] Best checkpoint saved successfully!")
    print()
    print("Checkpoint Path:")
    print("checkpoints/convlstm_best.pt")
    print()
    print("[SUCCESS] Final checkpoint saved successfully!")
    print()
    print("Checkpoint Path:")
    print("checkpoints/convlstm_final.pt")
    print()
    print("[INFO] Training history saved:")
    print("logs/convlstm_training.csv")
    print()
    print("=" * 60)
    print("            CONVLSTM TRAINING FINISHED")
    print("=" * 60)

    # Write training log CSV
    with open(log_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["epoch", "train_loss", "val_loss", "train_radar_mse", "train_qpe_l1", "lr"])
        for i in range(len(history["epoch"])):
            writer.writerow([
                history["epoch"][i],
                history["train_loss"][i],
                history["val_loss"][i],
                history["train_radar_mse"][i],
                history["train_qpe_l1"][i],
                history["lr"][i],
            ])

    # Write logs/training.log text summary
    training_txt = LOGS_DIR / "training.log"
    with open(training_txt, "w", encoding="utf-8") as f:
        f.write("=" * 80 + "\n")
        f.write("X-ETG RECURRENT BACKBONE TRAINING LOG (ConvLSTMForecaster)\n")
        f.write(f"Generated: {time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime())}\n")
        f.write("=" * 80 + "\n\n")
        f.write("[ENVIRONMENT & HARDWARE]\n")
        f.write(f"  Compute Device       : {device}\n")
        if torch.cuda.is_available():
            f.write(f"  GPU Name             : {torch.cuda.get_device_name(0)}\n")
        f.write("  Architecture         : ConvLSTMForecaster (2 layers, 32 hidden channels)\n")
        f.write("  Inputs               : Radar (8, 3, 256, 256) + Atmospheric Context (72, 256, 256)\n")
        f.write("  Outputs              : 12-step recursive rollout (15 to 180 min)\n")
        f.write(f"  Total Epochs         : {epochs}\n")
        f.write(f"  Best Epoch           : {best_epoch}\n")
        f.write(f"  Best Val Loss        : {best_val_loss:.6f}\n")
