"""Ablation Studies for X-ETG Architectural Components (Section 5.4 & Table 5).

Evaluates 4 matched configurations on held-out test events:
1. Raw ConvLSTM (Baseline without atlas or attribution)
2. Atlas-Only (ETG: projector subspace constraint without residual retention, alpha = 0)
3. X-ETG w/o Physical Checks (Attribution retention without physical constraints)
4. Full X-ETG (Complete proposed closed-loop pipeline)

Outputs:
  results/ablation_study.csv
  results/fig4_ablation_contributions.png
"""

from pathlib import Path
import sys
import csv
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
from src.evaluation.metrics import evaluate_forecast_run
from src.evaluation.plots import plot_ablation_contributions

RESULTS_DIR = PROJECT_ROOT / "results"
SPLITS_DIR = PROJECT_ROOT / "dataset" / "processed" / "splits"
TEST_MANIFEST = SPLITS_DIR / "test_manifest.csv"


def run_ablations(model=None):
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not TEST_MANIFEST.exists():
        print("Test manifest not found.")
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

    test_paths = []
    with open(TEST_MANIFEST, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            p = PROJECT_ROOT / "dataset" / "processed" / row["sequence_file"]
            if p.exists():
                test_paths.append(p)

    configurations = [
        {"name": "Raw ConvLSTM", "use_atlas": False, "tau_X": 0.0, "physical_checks": False},
        {"name": "Atlas-Only (alpha=0)", "use_atlas": True, "tau_X": 1.0, "physical_checks": False},
        {"name": "X-ETG w/o Physics", "use_atlas": True, "tau_X": 0.5, "physical_checks": False},
        {"name": "Complete X-ETG", "use_atlas": True, "tau_X": 0.5, "physical_checks": True},
    ]

    ablation_results = []
    names = []
    maes = []

    print(f"\nRunning Ablation Experiments across {len(configurations)} configurations...")

    for config in configurations:
        c_name = config["name"]
        print(f"\n--- Testing Configuration: {c_name} ---")

        event_maes = []
        event_csi10 = []
        event_csi20 = []
        event_areas = []

        pipeline = XETGPipeline(model=model, atlas=atlas, tau_X=config["tau_X"], device=device)
        if not config["physical_checks"]:
            # Bypass checker
            pipeline.checker.tolerance = 1.0

        for p in test_paths:
            data = np.load(p)
            radar_in = data["radar_input"]
            atm_ctx = data["atm_context"]
            precip_tgt = data["precip_target"]

            res = pipeline.forecast_event(radar_in, atm_ctx, num_steps=12)
            if not config["use_atlas"]:
                pred_qpe = res["raw_qpe"]
            else:
                pred_qpe = res["xetg_qpe"]

            m = evaluate_forecast_run(pred_qpe, precip_tgt)
            event_maes.append(m["mean_mae"])
            event_csi10.append(m["threshold_metrics"]["th_10"]["csi"])
            event_csi20.append(m["threshold_metrics"]["th_20"]["csi"])
            event_areas.append(m["error_growth_area"])

        mean_mae = float(np.mean(event_maes))
        mean_csi10 = float(np.mean(event_csi10))
        mean_csi20 = float(np.mean(event_csi20))
        mean_area = float(np.mean(event_areas))

        print(f"  Result: MAE = {mean_mae:.4f} mm | Area = {mean_area:.4f} | CSI@10 = {mean_csi10:.4f}")

        ablation_results.append({
            "configuration": c_name,
            "mean_mae": round(mean_mae, 4),
            "error_growth_area": round(mean_area, 4),
            "csi_10mm": round(mean_csi10, 4),
            "csi_20mm": round(mean_csi20, 4),
        })

        names.append(c_name)
        maes.append(mean_mae)

    # Save CSV
    out_csv = RESULTS_DIR / "ablation_study.csv"
    with open(out_csv, "w", newline="", encoding="utf-8") as fp:
        writer = csv.DictWriter(fp, fieldnames=["configuration", "mean_mae", "error_growth_area", "csi_10mm", "csi_20mm"])
        writer.writeheader()
        writer.writerows(ablation_results)
    print(f"\nAblation study results written to {out_csv}")

    # Plot ablation contributions
    plot_ablation_contributions(names, maes)


if __name__ == "__main__":
    run_ablations()

