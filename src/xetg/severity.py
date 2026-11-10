"""Severity Coordinate and Regime Estimation for X-ETG (Section 4.3).

Computes the dimensionless severity coordinate e_t:
  e_t = sum_{j=1}^3 w_j * min(I_{j,t} / q_j, 1.5),  w_j = 1/3
where:
  I_{1,t}: CAPE proxy (convective available potential energy)
  I_{2,t}: 0-6 km bulk wind shear
  I_{3,t}: Precipitable water (PW / TCWV)
  q_j: 99th percentile across training period
Assigns event to severity bin b of width 0.10: [0.0, 0.1), ..., [0.9, 1.0].
e_t <= 1.0 -> Supported Regime (Atlas-supported)
e_t > 1.0  -> Extreme / Boundary Regime
"""

import numpy as np


class SeverityEstimator:
    def __init__(self, q_percentiles: tuple[float, float, float] = (1500.0, 25.0, 45.0)):
        # Default 99th percentiles for SGP convective season:
        # q1 (CAPE) ~ 1500 J/kg, q2 (Shear) ~ 25 m/s, q3 (PW) ~ 45 kg/m^2
        self.q = np.array(q_percentiles, dtype=np.float32)
        self.weights = np.array([1.0 / 3.0, 1.0 / 3.0, 1.0 / 3.0], dtype=np.float32)
        self.bin_width = 0.10

    def compute_severity(self, cape: float, shear: float, pw: float) -> tuple[float, int, bool]:
        """Calculates scalar severity coordinate, bin index, and regime flag.

        Returns:
            e_t (float): Severity coordinate [0.0, 1.5]
            bin_idx (int): Discrete bin index 0 to 9
            is_supported (bool): True if e_t <= 1.0
        """
        raw_vals = np.array([cape, shear, pw], dtype=np.float32)
        normalized_ratios = np.minimum(raw_vals / (self.q + 1e-6), 1.5)

        e_t = float(np.sum(self.weights * normalized_ratios))
        is_supported = e_t <= 1.0

        if e_t >= 1.0:
            bin_idx = 9  # Boundary bin [0.9, 1.0]
        else:
            bin_idx = int(np.floor(e_t / self.bin_width))
            bin_idx = np.clip(bin_idx, 0, 9)

        return e_t, bin_idx, is_supported

    def estimate_severity(self, radar_history: np.ndarray, atm_context: np.ndarray) -> tuple[float, int]:
        """Convenience method extracting thermodynamics from ERA5 atmospheric context."""
        pw = float(np.mean(atm_context[0])) if atm_context.shape[0] > 0 else 30.0
        cape = float(np.mean(atm_context[1])) if atm_context.shape[0] > 1 else 1000.0
        shear = float(np.sqrt(atm_context[5]**2 + atm_context[6]**2).mean()) if atm_context.shape[0] > 6 else 15.0
        e_t, bin_idx, _ = self.compute_severity(cape, shear, pw)
        return e_t, bin_idx


__all__ = ["SeverityEstimator"]
