"""Training package for ConvLSTM backbone, atlas fitting, and validation calibration."""

from src.training.train_backbone import train_model
from src.training.train_xetg import fit_atlas, run_validation_grid_search

__all__ = ["train_model", "fit_atlas", "run_validation_grid_search"]
