"""Evaluation package for X-ETG: metrics, ablations, statistics, diagnostics, and plots."""

from src.evaluation.metrics import (
    compute_mae_rmse,
    compute_csi,
    compute_csi_pod_far,
    compute_fss,
    compute_hss,
    evaluate_forecast_run,
)
from src.evaluation.ablations import run_ablations
from src.evaluation.statistics import run_event_bootstrap, run_lead_trajectory_bootstrap
try:
    from src.evaluation.diagnostics import (
        evaluate_pixel_deletion,
        evaluate_pixel_insertion,
        compute_attribution_stability,
        benchmark_inference_efficiency,
        evaluate_cross_region_transfer,
    )
except ImportError:
    pass

try:
    from src.evaluation.plots import generate_paper_figures
except ImportError:
    pass

__all__ = [
    "compute_mae_rmse",
    "compute_csi",
    "compute_csi_pod_far",
    "compute_fss",
    "compute_hss",
    "evaluate_forecast_run",
    "run_ablations",
    "run_event_bootstrap",
    "run_lead_trajectory_bootstrap",
    "evaluate_pixel_deletion",
    "evaluate_pixel_insertion",
    "compute_attribution_stability",
    "benchmark_inference_efficiency",
    "evaluate_cross_region_transfer",
    "generate_paper_figures",
    "generate_paper_figures",
]
