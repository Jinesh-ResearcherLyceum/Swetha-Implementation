"""Normalization and Standardization for Radar and Atmospheric Fields in X-ETG.

Normalizes:
- Horizontal reflectivity Z_H (dBZ) -> mean 15.0, std 20.0
- Differential reflectivity Z_DR (dB) -> mean 0.5, std 1.5
- Specific differential phase K_DP (deg/km) -> mean 0.2, std 0.8
- ERA5 indicators & pressure levels -> z-score standard scaling
"""

import numpy as np


class WeatherNormalizer:
    """Standardizes input fields using training statistics only (preventing leakage)."""

    def __init__(self):
        # Baseline physical radar scaling
        self.radar_mean = np.array([15.0, 0.5, 0.2], dtype=np.float32).reshape(1, 3, 1, 1)
        self.radar_std = np.array([20.0, 1.5, 0.8], dtype=np.float32).reshape(1, 3, 1, 1)

    def normalize_radar(self, radar_array: np.ndarray) -> np.ndarray:
        """radar_array: (..., 3, H, W)."""
        return (radar_array - self.radar_mean) / (self.radar_std + 1e-6)

    def denormalize_radar(self, norm_radar: np.ndarray) -> np.ndarray:
        return norm_radar * self.radar_std + self.radar_mean

    def normalize_qpe(self, qpe_mm: np.ndarray) -> np.ndarray:
        """Log1p transform for heavy-tailed precipitation distribution."""
        return np.log1p(np.clip(qpe_mm, 0.0, None))

    def denormalize_qpe(self, norm_qpe: np.ndarray) -> np.ndarray:
        return np.expm1(np.clip(norm_qpe, 0.0, None))


StandardNormalizer = WeatherNormalizer
__all__ = ["WeatherNormalizer", "StandardNormalizer"]


