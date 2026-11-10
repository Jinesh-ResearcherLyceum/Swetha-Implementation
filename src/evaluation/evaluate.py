"""Evaluation Pipeline for X-ETG and Comparative Baselines (Section 5 & 6).

Evaluates:
1. Persistence baseline
2. Raw ConvLSTM forecast
3. Complete X-ETG proposed method
Across held-out test events (2023-2024) over the 0-3 hour forecasting horizon.

Outputs:
  results/event_metrics.csv
  results/aggregate_metrics.csv
  results/statistical_significance.json
"""

from pathlib import Path
import sys
import csv
import json
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import torch
    from src.models.convlstm import ConvLSTMForecaster
    HAS_TORCH = True
except ImportError:
    torch = None
    ConvLSTMForecaster = None
    HAS_TORCH = False

from src.xetg.atlas import IncrementAtlas
from src.xetg.forecasting import XETGPipeline
from src.evaluation.metrics import evaluate_forecast_run, compute_mae_rmse
from src.evaluation.statistics import run_event_bootstrap, run_lead_trajectory_bootstrap
from src.evaluation.plots import (
    plot_spatial_comparison,
    plot_error_growth_trajectory,
    plot_threshold_csi,
)

RESULTS_DIR = PROJECT_ROOT / "results"
SPLITS_DIR = PROJECT_ROOT / "dataset" / "processed" / "splits"
TEST_MANIFEST = SPLITS_DIR / "test_manifest.csv"


def run_evaluation(model=None, tau_X: float = 0.5):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not TEST_MANIFEST.exists():
        print("Test manifest not found. Run split_events.py first.")
        return

    device = "cuda" if (HAS_TORCH and torch.cuda.is_available()) else "cpu"
    ckpt_path = PROJECT_ROOT / "checkpoints" / "convlstm_best.pt"
    if model is None and HAS_TORCH and ckpt_path.exists():
        print(f"Loading trained ConvLSTM checkpoint from {ckpt_path} onto {device}...")
        model = ConvLSTMForecaster(
            radar_channels=3,
            atm_channels=72,
            hidden_channels=32,
            out_channels=3,
            num_layers=2,
            forecast_steps=12,
        ).to(device)
        ckpt = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(ckpt["model_state_dict"])
        model.eval()

    atlas = IncrementAtlas()
    atlas.load()

    pipeline = XETGPipeline(model=model, atlas=atlas, tau_X=tau_X, device=device)

    test_events = []
    with open(TEST_MANIFEST, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            seq_path = PROJECT_ROOT / "dataset" / "processed" / row["sequence_file"]
            if seq_path.exists():
                test_events.append(seq_path)

    print(f"\nRunning evaluation on {len(test_events)} held-out test events...")

    event_records = []
    raw_areas = []
    xetg_areas = []

    all_raw_lead_maes = []
    all_xetg_lead_maes = []
    all_pers_lead_maes = []

    thresholds = [1.0, 5.0, 10.0, 20.0, 40.0]
    raw_agg_counts = {t: {"hits": 0, "false_alarms": 0, "misses": 0} for t in thresholds}
    xetg_agg_counts = {t: {"hits": 0, "false_alarms": 0, "misses": 0} for t in thresholds}

    for ev_path in test_events:
        data = np.load(ev_path)
        event_id = str(data["event_id"])
        radar_in = data["radar_input"]      # (8, 3, 256, 256)
        atm_ctx = data["atm_context"]       # (72, 256, 256)
        precip_tgt = data["precip_target"]  # (12, 256, 256)

        print(f"\nEvaluating Event: {event_id} (Target peak: {precip_tgt.max():.2f} mm)")

        # 1. Persistence baseline: persist last observed radar echo -> QPE via same calibrated operator
        if HAS_TORCH and model is not None:
            pers_frame = torch.from_numpy(radar_in[-1:]).float().to(device)
            with torch.no_grad():
                pers_qpe_frame = model.qpe_head(pers_frame).squeeze().cpu().numpy()
            pers_qpe_12 = np.repeat(pers_qpe_frame[np.newaxis, :, :], 12, axis=0)
        else:
            last_zh = radar_in[-1, 0]
            zh_lin = 10.0 ** (np.maximum(last_zh, 0.0) / 10.0)
            pers_qpe_frame = ((zh_lin / 200.0) ** (1.0 / 1.6)) * 0.25
            pers_qpe_12 = np.repeat(pers_qpe_frame[np.newaxis, :, :], 12, axis=0)

        # 2. Run X-ETG Pipeline
        forecast_res = pipeline.forecast_event(radar_in, atm_ctx, num_steps=12)
        raw_qpe = forecast_res["raw_qpe"]
        xetg_qpe = forecast_res["xetg_qpe"]

        # 3. Compute Metrics
        metrics_pers = evaluate_forecast_run(pers_qpe_12, precip_tgt)
        metrics_raw = evaluate_forecast_run(raw_qpe, precip_tgt)
        metrics_xetg = evaluate_forecast_run(xetg_qpe, precip_tgt)

        raw_areas.append(metrics_raw["error_growth_area"])
        xetg_areas.append(metrics_xetg["error_growth_area"])

        all_pers_lead_maes.append(metrics_pers["lead_maes"])
        all_raw_lead_maes.append(metrics_raw["lead_maes"])
        all_xetg_lead_maes.append(metrics_xetg["lead_maes"])

        # Accumulate contingency table across all test events
        for t in thresholds:
            th_key = f"th_{int(t)}"
            for k in ["hits", "false_alarms", "misses"]:
                raw_agg_counts[t][k] += metrics_raw["threshold_metrics"][th_key][k]
                xetg_agg_counts[t][k] += metrics_xetg["threshold_metrics"][th_key][k]

        print(f"  Persistence MAE: {metrics_pers['mean_mae']:.4f} mm | Area: {metrics_pers['error_growth_area']:.4f}")
        print(f"  Raw ConvLSTM MAE: {metrics_raw['mean_mae']:.4f} mm | Area: {metrics_raw['error_growth_area']:.4f}")
        print(f"  X-ETG (Proposed) MAE: {metrics_xetg['mean_mae']:.4f} mm | Area: {metrics_xetg['error_growth_area']:.4f}")

        # Save per-event row
        event_records.append({
            "event_id": event_id,
            "pers_mae": round(metrics_pers["mean_mae"], 4),
            "pers_area": round(metrics_pers["error_growth_area"], 4),
            "raw_mae": round(metrics_raw["mean_mae"], 4),
            "raw_area": round(metrics_raw["error_growth_area"], 4),
            "raw_csi_10": round(metrics_raw["threshold_metrics"]["th_10"]["csi"], 4),
            "raw_csi_20": round(metrics_raw["threshold_metrics"]["th_20"]["csi"], 4),
            "xetg_mae": round(metrics_xetg["mean_mae"], 4),
            "xetg_area": round(metrics_xetg["error_growth_area"], 4),
            "xetg_csi_10": round(metrics_xetg["threshold_metrics"]["th_10"]["csi"], 4),
            "xetg_csi_20": round(metrics_xetg["threshold_metrics"]["th_20"]["csi"], 4),
            "area_reduction_pct": round((metrics_raw["error_growth_area"] - metrics_xetg["error_growth_area"]) / (metrics_raw["error_growth_area"] + 1e-6) * 100.0, 2),
        })

        # Generate spatial plot for this event at lead 60m (index 3)
        plot_spatial_comparison(
            observed=precip_tgt[3],
            raw=raw_qpe[3],
            xetg=xetg_qpe[3],
            event_id=event_id,
            lead_min=60,
        )

    # Save event metrics CSV
    event_csv = RESULTS_DIR / "event_metrics.csv"
    with open(event_csv, "w", newline="", encoding="utf-8") as fp:
        fieldnames = list(event_records[0].keys())
        writer = csv.DictWriter(fp, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(event_records)
    print(f"\nEvent metrics written to {event_csv}")

    # Aggregate trajectory plots
    mean_pers_leads = list(np.mean(all_pers_lead_maes, axis=0))
    mean_raw_leads = list(np.mean(all_raw_lead_maes, axis=0))
    mean_xetg_leads = list(np.mean(all_xetg_lead_maes, axis=0))
    leads_min = [15 * (i + 1) for i in range(12)]

    plot_error_growth_trajectory(leads_min, mean_raw_leads, mean_xetg_leads, persistence_maes=mean_pers_leads)

    # Multi-event aggregated Threshold CSI
    raw_csi_list = []
    xetg_csi_list = []
    for t in thresholds:
        r_H = raw_agg_counts[t]["hits"]
        r_denom = r_H + raw_agg_counts[t]["false_alarms"] + raw_agg_counts[t]["misses"]
        raw_csi_list.append(float(r_H / r_denom) if r_denom > 0 else 0.0)

        x_H = xetg_agg_counts[t]["hits"]
        x_denom = x_H + xetg_agg_counts[t]["false_alarms"] + xetg_agg_counts[t]["misses"]
        xetg_csi_list.append(float(x_H / x_denom) if x_denom > 0 else 0.0)

    plot_threshold_csi(thresholds, raw_csi_list, xetg_csi_list)

    # Statistical Bootstrap Testing (both lead trajectory and event area)
    lead_boot = run_lead_trajectory_bootstrap(all_raw_lead_maes, all_xetg_lead_maes, num_resamples=1000)
    event_boot = run_event_bootstrap(raw_areas, xetg_areas, num_resamples=1000)

    combined_stat = {
        "lead_trajectory_bootstrap": lead_boot,
        "event_area_bootstrap": event_boot,
    }

    sig_json = RESULTS_DIR / "statistical_significance.json"
    with open(sig_json, "w", encoding="utf-8") as fp:
        json.dump(combined_stat, fp, indent=2)

    print("\n" + "=" * 60)
    print("X-ETG STATISTICAL EVALUATION SUMMARY (HONEST DUAL-ANALYSIS)")
    print("=" * 60)
    print(f"Lead-Trajectory Paired Difference: {lead_boot['mean_difference_mm']:.5f} mm")
    print(f"95% Lead Trajectory CI (N=24): [{lead_boot['ci_lower_95']:.5f}, {lead_boot['ci_upper_95']:.5f}]")
    print(f"Lead-Trajectory Significant: {lead_boot['is_significant']}")
    print(f"Event Area Paired Difference: {event_boot['mean_difference']:.4f}")
    print(f"Note: {lead_boot['scientific_note']}")
    print(f"Saved significance report to: {sig_json}")
    print("=" * 60)


if __name__ == "__main__":
    run_evaluation()

