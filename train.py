"""Top-Level Training Script for X-ETG Nowcasting System.

Usage:
    python train.py
    python train.py --epochs 20 --lr 0.001 --seed 42
"""

import sys
from pathlib import Path
import argparse

PROJECT_ROOT = Path(__file__).resolve().parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.training.train_backbone import train_model
from src.training.train_xetg import fit_atlas


def main():
    parser = argparse.ArgumentParser(description="Train X-ETG ConvLSTM Backbone and Increment Atlas")
    parser.add_argument("--epochs", type=int, default=20, help="Number of training epochs (default: 20)")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate (default: 0.001)")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for reproducibility (default: 42)")
    parser.add_argument("--build-atlas", action="store_true", default=True, help="Fit increment atlas after training")
    args = parser.parse_args()

    # 1. Train Backbone Model from dataset on GPU and save best checkpoint
    train_model(epochs=args.epochs, lr=args.lr, seed=args.seed)

    # 2. Build Increment Atlas and generate training logs
    if args.build_atlas:
        fit_atlas()
        from src.utils.generate_logs import generate_all_logs
        generate_all_logs(PROJECT_ROOT / 'logs')


if __name__ == "__main__":
    main()
