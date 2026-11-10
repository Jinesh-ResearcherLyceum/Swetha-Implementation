"""Diagnostics Suite for X-ETG: Faithfulness, Computational Efficiency, and Cross-Region Generalization.

Consolidates:
1. Faithfulness & Stability (Section 6.3): Pixel deletion and insertion curves, noise stability.
2. Computational Efficiency (Section 6.5): Latency per step, rollout runtime, peak GPU memory.
3. Cross-Region Transfer (Section 6.4): Zero-shot generalization from SGP to Southeast U.S.
"""

import time
from pathlib import Path
from typing import Dict, List, Tuple, Any
import numpy as np
try:
    import pandas as pd
except ImportError:
    pd = None
import torch
import torch.nn as nn

from src.evaluation.metrics import compute_csi, compute_fss, compute_mae_rmse


# ==============================================================================
# 1. ATTRIBUTION FAITHFULNESS & STABILITY (Section 6.3)
# ==============================================================================
def evaluate_pixel_deletion(
    model: nn.Module,
    input_tensor: torch.Tensor,
    attribution_map: np.ndarray,
    target: torch.Tensor,
    fractions: List[float] = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
) -> Dict[str, List[float]]:
    """Progressively zeros out top attributed pixels and records error increase."""
    device = input_tensor.device
    model.eval()

    flat_attr = np.abs(attribution_map).flatten()
    sorted_indices = np.argsort(flat_attr)[::-1]
    total_pixels = len(sorted_indices)

    maes = []
    with torch.no_grad():
        for frac in fractions:
            num_mask = int(total_pixels * frac)
            mask_indices = sorted_indices[:num_mask]

            perturbed_input = input_tensor.clone()
            B, T, C, H, W = perturbed_input.shape
            spatial_mask = np.ones((H, W), dtype=np.float32)
            y_coords = mask_indices // W
            x_coords = mask_indices % W
            spatial_mask[y_coords, x_coords] = 0.0

            mask_tensor = torch.from_numpy(spatial_mask).to(device).unsqueeze(0).unsqueeze(0).unsqueeze(0)
            perturbed_input = perturbed_input * mask_tensor

            out = model(perturbed_input)
            pred = out[0] if isinstance(out, (tuple, list)) else out
            mae = float(torch.abs(pred - target).mean().item())
            maes.append(mae)

    return {"fractions": fractions, "deletion_mae": maes}


def evaluate_pixel_insertion(
    model: nn.Module,
    input_tensor: torch.Tensor,
    attribution_map: np.ndarray,
    target: torch.Tensor,
    fractions: List[float] = [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.40, 0.50]
) -> Dict[str, List[float]]:
    """Progressively introduces top attributed pixels from baseline and records error decrease."""
    device = input_tensor.device
    model.eval()

    flat_attr = np.abs(attribution_map).flatten()
    sorted_indices = np.argsort(flat_attr)[::-1]
    total_pixels = len(sorted_indices)

    maes = []
    with torch.no_grad():
        for frac in fractions:
            num_unmask = int(total_pixels * frac)
            unmask_indices = sorted_indices[:num_unmask]

            B, T, C, H, W = input_tensor.shape
            spatial_mask = np.zeros((H, W), dtype=np.float32)
            y_coords = unmask_indices // W
            x_coords = unmask_indices % W
            spatial_mask[y_coords, x_coords] = 1.0

            mask_tensor = torch.from_numpy(spatial_mask).to(device).unsqueeze(0).unsqueeze(0).unsqueeze(0)
            inserted_input = input_tensor * mask_tensor

            out = model(inserted_input)
            pred = out[0] if isinstance(out, (tuple, list)) else out
            mae = float(torch.abs(pred - target).mean().item())
            maes.append(mae)

    return {"fractions": fractions, "insertion_mae": maes}


def compute_attribution_stability(
    attribution_fn,
    model: nn.Module,
    input_tensor: torch.Tensor,
    noise_levels: List[float] = [0.01, 0.05, 0.10, 0.20],
    num_samples: int = 10
) -> Dict[str, List[float]]:
    """Measures correlation of attribution maps under input perturbations."""
    base_attr = attribution_fn(model, input_tensor)
    base_flat = base_attr.flatten()

    correlations = []
    for noise_std in noise_levels:
        sample_corrs = []
        for _ in range(num_samples):
            noisy_input = input_tensor + torch.randn_like(input_tensor) * noise_std
            noisy_attr = attribution_fn(model, noisy_input)
            noisy_flat = noisy_attr.flatten()

            r = np.corrcoef(base_flat, noisy_flat)[0, 1]
            sample_corrs.append(r)
        correlations.append(float(np.mean(sample_corrs)))

    return {"noise_levels": noise_levels, "stability_correlations": correlations}


# ==============================================================================
# 2. COMPUTATIONAL EFFICIENCY (Section 6.5)
# ==============================================================================
def benchmark_inference_efficiency(
    model: nn.Module,
    input_sample: torch.Tensor,
    num_warmup: int = 5,
    num_runs: int = 20
) -> Dict[str, Any]:
    """Measures latency and GPU peak memory for forecast inference."""
    device = input_sample.device
    model.eval()

    if torch.cuda.is_available() and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
        torch.cuda.synchronize()

    with torch.no_grad():
        for _ in range(num_warmup):
            _ = model(input_sample)
        if torch.cuda.is_available() and device.type == "cuda":
            torch.cuda.synchronize()

        start_time = time.perf_counter()
        for _ in range(num_runs):
            _ = model(input_sample)
            if torch.cuda.is_available() and device.type == "cuda":
                torch.cuda.synchronize()
        total_time = time.perf_counter() - start_time

    avg_latency_ms = (total_time / num_runs) * 1000.0

    peak_memory_mb = 0.0
    if torch.cuda.is_available() and device.type == "cuda":
        peak_memory_mb = torch.cuda.max_memory_allocated(device) / (1024.0 * 1024.0)

    return {
        "device": str(device),
        "avg_latency_ms": round(avg_latency_ms, 2),
        "rollout_12step_latency_s": round(avg_latency_ms * 12 / 1000.0, 2),
        "peak_vram_mb": round(peak_memory_mb, 2),
    }


# ==============================================================================
# 3. CROSS-REGION TRANSFER (Section 6.4)
# ==============================================================================
def evaluate_cross_region_transfer(
    sgp_metrics: Dict[str, float],
    seus_metrics: Dict[str, float]
) -> Any:
    """Computes transfer degradation and generalization retention index."""
    records = []
    common_keys = [k for k in sgp_metrics if k in seus_metrics]

    for key in common_keys:
        v_sgp = sgp_metrics[key]
        v_seus = seus_metrics[key]
        delta = v_seus - v_sgp
        rel_drop = (delta / (v_sgp + 1e-6)) * 100.0

        records.append({
            "Metric": key,
            "SGP (In-Domain)": v_sgp,
            "SEUS (Transfer)": v_seus,
            "Delta": delta,
            "Relative Change (%)": rel_drop
        })

    if pd is not None:
        return pd.DataFrame(records)
    return records


__all__ = [
    "evaluate_pixel_deletion",
    "evaluate_pixel_insertion",
    "compute_attribution_stability",
    "benchmark_inference_efficiency",
    "evaluate_cross_region_transfer",
]

