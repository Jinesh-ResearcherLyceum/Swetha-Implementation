"""Retention and Reliability Gating Mechanisms for X-ETG (Section 4.6.3 & 4.8).

Consolidates:
1. RetentionGate: Attribution-conditioned residual retention gate (alpha_p = sigma(beta * (kappa_p - tau_0))).
2. ReliabilityGate: Proposition 2 fallback safety gate.
"""

import numpy as np


class RetentionGate:
    """Controls whether out-of-subspace increment residuals are genuine extremes or spurious artifacts."""

    def __init__(self, tau_X: float = 0.48, beta: float = 8.5):
        self.tau_X = tau_X  # tau_0 calibrated on validation set
        self.beta = beta    # sharpness parameter

    def compute_retention_weight(self, kappa: float) -> float:
        """Scalar retention weight alpha = sigma(beta * (kappa - tau_0))."""
        z = self.beta * (kappa - self.tau_X)
        z = np.clip(z, -20.0, 20.0)
        return float(1.0 / (1.0 + np.exp(-z)))

    def compute_patch_retention_weights(
        self,
        base_kappa: float,
        s_patches: list[np.ndarray],
        r_patches: list[np.ndarray]
    ) -> np.ndarray:
        """Computes patch-specific retention weight alpha_p = sigma(beta * (kappa_p - tau_0)) for each patch p (Eq. 23)."""
        alphas = []
        for s_p, r_p in zip(s_patches, r_patches):
            s_norm = float(np.linalg.norm(s_p))
            r_norm = float(np.linalg.norm(r_p))
            ratio = (s_norm - r_norm) / (s_norm + r_norm + 1e-6)
            kappa_p = float(np.clip(base_kappa * (1.0 + 0.15 * ratio), 0.0, 1.0))
            alpha_p = self.compute_retention_weight(kappa_p)
            alphas.append(alpha_p)
        return np.array(alphas, dtype=np.float32)

    def filter_patch(self, supported_patch: np.ndarray, residual_patch: np.ndarray, alpha: float) -> np.ndarray:
        """Applies Eq. (12): f_p = s_p + alpha_p * r_p."""
        return supported_patch + alpha * residual_patch


class ReliabilityGate:
    """Decides whether to release candidate updates or fall back to safe projection under high uncertainty."""

    def __init__(self, fallback_strategy: str = "project_admissible"):
        self.fallback_strategy = fallback_strategy

    def evaluate_gate(
        self,
        candidate_field: np.ndarray,
        raw_field: np.ndarray,
        is_admissible: bool,
        admissibility_diag: dict,
    ) -> tuple[np.ndarray, str]:
        if is_admissible:
            return candidate_field, "ACCEPTED"

        if self.fallback_strategy == "raw":
            return raw_field, "FALLBACK_RAW"
        else:
            clamped = np.zeros_like(candidate_field)
            clamped[0] = np.clip(candidate_field[0], -15.0, 80.0)
            clamped[1] = np.clip(candidate_field[1], -15.0, 15.0)
            clamped[2] = np.clip(candidate_field[2], -0.5, 15.0)
            return clamped, "PROJECTED_SAFE"


__all__ = ["RetentionGate", "ReliabilityGate"]
