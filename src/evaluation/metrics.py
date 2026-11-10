"""Scientific Evaluation Metrics for Precipitation Nowcasting (Section 5.3).

Implements:
1. Continuous error metrics:
   - Mean Absolute Error (MAE)
   - Root Mean Squared Error (RMSE)
   - Error-growth area under the trajectory (0-3 h horizon)
2. Categorical event detection metrics at thresholds {1, 5, 10, 20, 40} mm/h:
   - Critical Success Index (CSI)
   - Probability of Detection (POD)
   - False Alarm Ratio (FAR)
3. Spatial skill:
   - Fractions Skill Score (FSS) over 16-km window
4. Extreme preservation:
   - Peak Intensity Bias
   - 99th percentile bias
"""

import numpy as np
from scipy.ndimage import uniform_filter


def compute_mae_rmse(pred: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    diff = pred - target
    mae = float(np.mean(np.abs(diff)))
    rmse = float(np.sqrt(np.mean(diff ** 2)))
    return mae, rmse


def compute_contingency(pred: np.ndarray, target: np.ndarray, threshold: float) -> tuple[int, int, int, int]:
    """Hits (H), False Alarms (F), Misses (M), Correct Negatives (C)."""
    p_bin = pred >= threshold
    t_bin = target >= threshold

    hits = int(np.sum(p_bin & t_bin))
    false_alarms = int(np.sum(p_bin & ~t_bin))
    misses = int(np.sum(~p_bin & t_bin))
    correct_negs = int(np.sum(~p_bin & ~t_bin))

    return hits, false_alarms, misses, correct_negs


def compute_csi(pred: np.ndarray, target: np.ndarray, threshold: float) -> float:
    """Convenience wrapper returning Critical Success Index (CSI)."""
    return compute_csi_pod_far(pred, target, threshold)["csi"]


def compute_hss(pred: np.ndarray, target: np.ndarray, threshold: float) -> float:
    """Heidke Skill Score (HSS)."""
    H, F, M, C = compute_contingency(pred, target, threshold)
    total = H + M + F + C
    if total == 0:
        return 0.0
    expected = ((H + M) * (H + F) + (C + M) * (C + F)) / total
    num = (H + C) - expected
    denom = total - expected
    return float(num / denom) if denom > 0 else 0.0



def compute_csi_pod_far(pred: np.ndarray, target: np.ndarray, threshold: float) -> dict:
    H, F, M, C = compute_contingency(pred, target, threshold)
    denom_csi = H + F + M
    csi = float(H / denom_csi) if denom_csi > 0 else 0.0

    denom_pod = H + M
    pod = float(H / denom_pod) if denom_pod > 0 else 0.0

    denom_far = H + F
    far = float(F / denom_far) if denom_far > 0 else 0.0

    return {"csi": csi, "pod": pod, "far": far, "hits": H, "false_alarms": F, "misses": M}


def compute_fss(pred: np.ndarray, target: np.ndarray, threshold: float, window_size: int = 16) -> float:
    """Fractions Skill Score over a given neighbourhood window."""
    p_bin = (pred >= threshold).astype(np.float32)
    t_bin = (target >= threshold).astype(np.float32)

    p_frac = uniform_filter(p_bin, size=window_size, mode="constant")
    t_frac = uniform_filter(t_bin, size=window_size, mode="constant")

    mse = np.mean((p_frac - t_frac) ** 2)
    ref_mse = np.mean(p_frac ** 2) + np.mean(t_frac ** 2)

    if ref_mse == 0.0:
        return 1.0 if mse == 0.0 else 0.0

    fss = 1.0 - (mse / ref_mse)
    return float(np.clip(fss, 0.0, 1.0))


def compute_error_growth_area(lead_maes: list[float], dt_hours: float = 0.25) -> float:
    """Trapezoidal integration of MAE over the 0-3 hour horizon: G = int_0^3 MAE(t) dt."""
    # lead_maes: 12 lead values
    trap_fn = getattr(np, "trapezoid", None)
    if trap_fn is None:
        from scipy.integrate import trapezoid as trap_fn
    return float(trap_fn(lead_maes, dx=dt_hours))



def evaluate_forecast_run(pred_qpe_12steps: np.ndarray, target_qpe_12steps: np.ndarray) -> dict:
    """Computes full evaluation battery across all 12 lead steps and thresholds."""
    num_steps = pred_qpe_12steps.shape[0]
    lead_maes = []
    lead_rmses = []
    lead_csi_10 = []
    lead_csi_20 = []

    # Convert 15-min accumulations to mm/h rate (x4) for threshold scoring
    pred_rate = pred_qpe_12steps * 4.0
    target_rate = target_qpe_12steps * 4.0

    for step in range(num_steps):
        p = pred_qpe_12steps[step]
        t = target_qpe_12steps[step]

        mae, rmse = compute_mae_rmse(p, t)
        lead_maes.append(mae)
        lead_rmses.append(rmse)

        c10 = compute_csi_pod_far(pred_rate[step], target_rate[step], threshold=10.0)["csi"]
        c20 = compute_csi_pod_far(pred_rate[step], target_rate[step], threshold=20.0)["csi"]
        lead_csi_10.append(c10)
        lead_csi_20.append(c20)

    area_under_error = compute_error_growth_area(lead_maes)

    # Multi-threshold summary across full 3-hour volume
    thresholds = [1.0, 5.0, 10.0, 20.0, 40.0]
    threshold_metrics = {}
    for th in thresholds:
        m = compute_csi_pod_far(pred_rate, target_rate, threshold=th)
        fss = compute_fss(pred_rate.mean(axis=0), target_rate.mean(axis=0), threshold=th)
        m["fss"] = fss
        threshold_metrics[f"th_{int(th)}"] = m

    peak_pred = float(np.max(pred_rate))
    peak_target = float(np.max(target_rate))
    peak_bias = peak_pred - peak_target

    p99_pred = float(np.percentile(pred_rate, 99.0))
    p99_target = float(np.percentile(target_rate, 99.0))

    return {
        "mean_mae": float(np.mean(lead_maes)),
        "mean_rmse": float(np.mean(lead_rmses)),
        "error_growth_area": area_under_error,
        "lead_maes": lead_maes,
        "lead_rmses": lead_rmses,
        "lead_csi_10": lead_csi_10,
        "lead_csi_20": lead_csi_20,
        "threshold_metrics": threshold_metrics,
        "peak_pred": peak_pred,
        "peak_target": peak_target,
        "peak_bias": peak_bias,
        "p99_pred": p99_pred,
        "p99_target": p99_target,
    }
