"""Physics Attribution, Consistency Scoring, and Admissibility Checks for X-ETG (Section 4.6 & 4.7).

Consolidates:
1. AttributionScorer: Multi-driver Integrated Gradients attribution across 7 groups.
2. PhysicsConsistencyScorer: Patch-level physics-consistency attribution score kappa_p (Eq. 22).
3. PhysicalAdmissibilityChecker: Non-negativity, polarimetric bounds, and admissibility projection.
"""

import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None
    HAS_TORCH = False


class AttributionScorer:
    """Computes Integrated Gradients attribution across seven physical driver groups."""

    def __init__(self, num_steps: int = 16):
        self.num_steps = num_steps
        self.num_groups = 7

    def compute_group_attribution(self, model, radar_in, atm_ctx) -> np.ndarray:
        model.eval()
        radar_in = radar_in.clone().detach().requires_grad_(True)
        atm_ctx = atm_ctx.clone().detach().requires_grad_(True)

        baseline_radar = torch.zeros_like(radar_in)
        baseline_radar[:, :, 0] = -10.0
        baseline_atm = torch.zeros_like(atm_ctx)

        total_radar_grad = torch.zeros_like(radar_in)
        total_atm_grad = torch.zeros_like(atm_ctx)

        for alpha in np.linspace(0.1, 1.0, self.num_steps):
            step_radar = baseline_radar + alpha * (radar_in - baseline_radar)
            step_atm = baseline_atm + alpha * (atm_ctx - baseline_atm)
            step_radar.requires_grad_(True)
            step_atm.requires_grad_(True)

            out = model(step_radar, step_atm, num_steps=1)
            pred_qpe = out[1] if isinstance(out, (tuple, list)) else out
            target_metric = pred_qpe.sum()

            grads = torch.autograd.grad(target_metric, [step_radar, step_atm])
            total_radar_grad += grads[0]
            total_atm_grad += grads[1]

        avg_radar_grad = total_radar_grad / self.num_steps
        avg_atm_grad = total_atm_grad / self.num_steps

        attr_radar = (radar_in - baseline_radar) * avg_radar_grad
        attr_atm = (atm_ctx - baseline_atm) * avg_atm_grad

        a1 = float(torch.abs(attr_radar[:, :, 0]).mean().item())
        a2 = float(torch.abs(attr_radar[:, :, 1]).mean().item())
        a3 = float(torch.abs(attr_radar[:, :, 2]).mean().item())
        a4 = float(torch.abs(attr_atm[:, [2]]).mean().item())
        a5 = float(torch.abs(attr_atm[:, [3, 4, 5, 6]]).mean().item())
        a6 = float(torch.abs(attr_atm[:, [1]]).mean().item())
        a7 = float(torch.abs(attr_atm[:, [0]]).mean().item())

        raw_groups = np.array([a1, a2, a3, a4, a5, a6, a7], dtype=np.float32)
        total = np.sum(raw_groups) + 1e-8
        return raw_groups / total

    def compute_physics_consistency(self, phi: np.ndarray, pw_mean: float, shear_mean: float) -> float:
        moisture_weight = np.clip(pw_mean / 40.0, 0.2, 1.0)
        shear_weight = np.clip(shear_mean / 20.0, 0.2, 1.0)
        radar_coherence = phi[0] + phi[1] + 1.5 * phi[2]
        env_coherence = moisture_weight * phi[6] + shear_weight * phi[5]
        kappa = 0.5 * radar_coherence + 0.5 * env_coherence
        return float(np.clip(kappa, 0.0, 1.0))


class PhysicsConsistencyScorer:
    """Calculates patch-level physics-consistency attribution scores kappa_p."""

    def __init__(self, epsilon: float = 1e-6):
        self.epsilon = epsilon
        self.expected_intensification = {1, 2, 3, 5, 6}
        self.expected_decay = {0, 3, 4}

    def score_patch(self, phi_p: np.ndarray, residual_sign: int) -> float:
        phi_abs = np.abs(phi_p)
        denom = float(np.sum(phi_abs)) + self.epsilon
        expected_indices = self.expected_intensification if residual_sign >= 0 else self.expected_decay
        num = float(np.sum(phi_abs[list(expected_indices)]))
        return float(np.clip(num / denom, 0.0, 1.0))

    def estimate_oracle_alignment(self, phi_patches: np.ndarray, optimal_retentions: np.ndarray) -> tuple[float, float]:
        kappas = np.array([self.score_patch(p, +1) for p in phi_patches])
        alphas = np.clip(optimal_retentions, 0.0, 1.0)
        cov = np.cov(kappas, alphas)
        var_alpha = float(cov[1, 1]) + 1e-8
        cov_ka = float(cov[0, 1])
        c_p = cov_ka / var_alpha
        residual_variance = float(np.var(kappas - c_p * alphas))
        total_variance = float(np.var(kappas)) + 1e-8
        rho_c = float(np.sqrt(residual_variance / total_variance))
        return c_p, rho_c


class PhysicalAdmissibilityChecker:
    """Verifies that predicted radar fields comply with physical polarimetric bounds."""

    def __init__(self, tolerance: float = 0.05):
        self.tolerance = tolerance
        self.zh_bounds = (-15.0, 80.0)
        self.zdr_bounds = (-15.0, 15.0)
        self.kdp_bounds = (-0.5, 15.0)

    def check_admissibility(self, radar_field: np.ndarray, qpe_field: np.ndarray = None) -> tuple[bool, dict]:
        diag = {
            "is_finite": bool(np.all(np.isfinite(radar_field))),
            "zh_violations": 0,
            "zdr_violations": 0,
            "kdp_violations": 0,
            "qpe_negative": 0,
            "violation_rate": 0.0,
            "status": "PASS",
        }
        if not diag["is_finite"]:
            diag["status"] = "FAIL_NON_FINITE"
            return False, diag

        total_cells = radar_field.shape[1] * radar_field.shape[2]
        zh, zdr, kdp = radar_field[0], radar_field[1], radar_field[2]

        v_zh = np.sum((zh < self.zh_bounds[0]) | (zh > self.zh_bounds[1]))
        v_zdr = np.sum((zdr < self.zdr_bounds[0]) | (zdr > self.zdr_bounds[1]))
        v_kdp = np.sum((kdp < self.kdp_bounds[0]) | (kdp > self.kdp_bounds[1]))

        diag["zh_violations"] = int(v_zh)
        diag["zdr_violations"] = int(v_zdr)
        diag["kdp_violations"] = int(v_kdp)
        if qpe_field is not None:
            diag["qpe_negative"] = int(np.sum(qpe_field < 0.0))

        rate = (v_zh + v_zdr + v_kdp) / (3.0 * total_cells)
        diag["violation_rate"] = float(rate)
        is_admissible = rate <= self.tolerance
        if not is_admissible:
            diag["status"] = "FAIL_EXCEEDS_TOLERANCE"
        return is_admissible, diag

    def project_to_admissible(self, radar_field: np.ndarray) -> np.ndarray:
        projected = np.zeros_like(radar_field)
        projected[0] = np.clip(radar_field[0], self.zh_bounds[0], self.zh_bounds[1])
        projected[1] = np.clip(radar_field[1], self.zdr_bounds[0], self.zdr_bounds[1])
        projected[2] = np.clip(radar_field[2], self.kdp_bounds[0], self.kdp_bounds[1])
        return projected


__all__ = ["AttributionScorer", "PhysicsConsistencyScorer", "PhysicalAdmissibilityChecker"]

