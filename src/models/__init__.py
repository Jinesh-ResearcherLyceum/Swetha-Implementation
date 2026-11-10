"""Models package for precipitation nowcasting.

Exports:
- ConvLSTMForecaster: Primary recurrent forecasting backbone
- PersistenceBaseline, PySTEPSBaseline: Baseline models
- DiffCast, Earthformer, NowcastNet, UNet3D: Benchmark deep learning models
"""

from src.models.convlstm import ConvLSTMForecaster
from src.models.baselines import PersistenceBaseline, PySTEPSBaseline
from src.models.benchmark_models import DiffCast, Earthformer, NowcastNet, UNet3D, UNet3DForecaster

__all__ = [
    "ConvLSTMForecaster",
    "PersistenceBaseline",
    "PySTEPSBaseline",
    "DiffCast",
    "Earthformer",
    "NowcastNet",
    "UNet3D",
    "UNet3DForecaster",
]
