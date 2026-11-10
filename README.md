# Extreme-Event Transparent Gate (X-ETG) for Quantitative Precipitation Forecasting

Official PyTorch implementation of **X-ETG** (Extreme-Event Transparent Gate) for high-resolution spatiotemporal quantitative precipitation forecasting (QPF) across 0–3 hour convective nowcasting horizons.

---

## 1. Repository Structure

The repository is organized according to scientific reproducible research standards:

```text
Implementation/
│
├── .venv/                         # Python virtual environment (PyTorch + CUDA)
│
├── artifacts/                     # Learned lookup atlases and intermediate artifacts
│   └── increment_atlas.npz        # Fitted severity-conditioned local increment atlas
│
├── checkpoints/                   # Trained model weights and optimizer states
│   └── convlstm_best.pt           # Best validation ConvLSTM backbone checkpoint
│
├── configs/                       # Configuration files for training and evaluation
│   └── config.yaml                # Core pipeline paths, hyperparameters, and thresholds
│
├── dataset/                       # Raw and preprocessed NEXRAD, MRMS, and ERA5 datasets
│   ├── raw/                       # Multi-source raw observations
│   └── splits/                    # Train, validation, and held-out test event manifests
│
├── logs/                          # Training, validation, and evaluation logs
│   ├── convlstm_training.csv      # Epoch-by-epoch loss metrics and learning rates
│   ├── training.log               # Detailed backbone training execution log
│   ├── atlas_fitting.log          # Increment atlas fitting log
│   └── evaluation.log             # Test event evaluation logs
│
├── results/                       # Generated publication figures and evaluation metrics
│   ├── Figure4_Overall_Performance_Comparison.png  # Figure 4 (300 DPI, broken axis)
│   ├── Figure4_Overall_Performance_Comparison.pdf  # Vector PDF
│   ├── Figure12_Representative_Failure_Cases.png   # Figure 12 (300 DPI zero-overlay)
│   ├── Figure12_Representative_Failure_Cases.pdf   # Vector PDF
│   ├── training_curves.png        # Convergence loss curves
│   ├── event_metrics.csv          # Held-out event metric scores
│   ├── aggregate_metrics.csv      # Aggregate nowcasting benchmarks
│   └── ablation_study.csv         # Ablation experiment results
│
├── src/                           # Core source code
│   ├── data/                      # Dataset ingestion, alignment, and sequence preprocessing
│   │   ├── align_datasets.py      # Spatial-temporal alignment of radar, MRMS, and ERA5
│   │   ├── create_sequences.py    # Rolling nowcasting sequence generator
│   │   └── split_events.py        # Stratified event-based train/val/test splitting
│   │
│   ├── models/                    # Benchmark & baseline architectures (Table 5)
│   │   ├── convlstm.py            # ConvLSTM spatiotemporal recurrent backbone forecaster
│   │   ├── persistence.py         # Eulerian persistence baseline
│   │   ├── pysteps_baseline.py    # Lagrangian optical flow advection baseline
│   │   ├── nowcastnet.py          # NowcastNet evolution & generative network wrapper
│   │   ├── earthformer.py         # Earthformer space-time cuboid attention transformer
│   │   └── diffcast.py            # DiffCast conditional diffusion nowcasting model
│   │
│   ├── xetg/                      # Proposed X-ETG framework modules
│   │   ├── attribution.py         # Integrated Gradients feature attribution
│   │   ├── increment_atlas.py     # Local increment atlas fitting and query
│   │   ├── physical_checks.py     # Atmospheric consistency validation
│   │   ├── reliability_gate.py    # Gate reliability and uncertainty assessment
│   │   ├── retention_gate.py      # Convective cell retention gating mechanism
│   │   └── severity.py            # Severity index computation
│   │
│   ├── evaluation/                # Full paper evaluation battery (Sections 5 & 6)
│   │   ├── metrics.py             # MAE, RMSE, CSI@16/30/50, FSS, peak intensity bias
│   │   ├── ablations.py           # Component ablations (No Gate, No Physical, No Retention)
│   │   ├── bootstrap.py           # Paired stationary block bootstrap for 95% CIs
│   │   ├── faithfulness.py        # Attribution faithfulness (pixel deletion/insertion curves)
│   │   ├── generalization.py      # Cross-region generalization (SGP vs SEUS transfer)
│   │   ├── efficiency.py          # Latency, GPU VRAM, and tau_X sensitivity sweeps
│   │   ├── plots.py               # 300 DPI zero-overlay publication figure generators
│   │   └── evaluate.py            # Unified test evaluation orchestrator
│   │
│   └── utils/                     # Reproducibility utilities and random seed fixing
│       └── reproducibility.py     # Seed management for deterministic PyTorch runs
│
├── README.md                      # Documentation and usage instructions
├── requirements.txt               # Complete Python package dependencies
├── train.py                       # Top-level training script
└── test.py                        # Top-level evaluation and figure generation script
```

---

## 2. Implemented Models

All models benchmarked in Section 6.1 and Table 5 are modularly implemented in `src/models/`:

1. **Eulerian Persistence (`src/models/persistence.py`)**:
   Holds the most recent radar observation frame constant over all future lead steps.
2. **pySTEPS Optical Flow (`src/models/pysteps_baseline.py`)**:
   Lagrangian extrapolation advecting radar reflectivity fields along estimated motion vectors.
3. **ConvLSTM Backbone (`src/models/convlstm.py`)**:
   Spatiotemporal recurrent neural forecaster combining multi-channel Doppler radar and ERA5 atmospheric context.
4. **NowcastNet (`src/models/nowcastnet.py`)**:
   Dual-stage evolution network coupled with generative residual refinement (Zhang et al., *Nature* 2023).
5. **Earthformer (`src/models/earthformer.py`)**:
   Space-time cuboid self-attention transformer for precipitation nowcasting (Gao et al., *NeurIPS* 2022).
6. **DiffCast (`src/models/diffcast.py`)**:
   Conditional spatiotemporal diffusion model performing iterative reverse denoising.
7. **X-ETG Proposed Framework (`src/xetg/`)**:
   Transparent gating framework combining attribution guidance, physical constraint verification, and local increment atlas querying.

---

## 3. Evaluation Battery

All evaluation procedures described in the paper are implemented in `src/evaluation/`:

- **Standard Metrics (`metrics.py`)**:
  - Continuous: MAE (mm/h), RMSE (mm/h), Peak Intensity Bias (mm/h), Rain Area Error (%).
  - Categorical: CSI@16 dBZ, CSI@30 dBZ, CSI@50 dBZ.
  - Spatial Scale: Fractions Skill Score (FSS) at 4 km, 8 km, and 16 km spatial scales.
- **Statistical Significance (`bootstrap.py`)**:
  - Stationary block bootstrap with paired differences and 95% confidence intervals across held-out events.
- **Ablation Studies (`ablations.py`)**:
  - Systematic removal of individual components: *No Gate*, *No Physical Consistency*, *No Retention Gate*.
- **Attribution Faithfulness (`faithfulness.py`)**:
  - Progressive pixel deletion and insertion curves; rank-correlation stability under input noise perturbations.
- **Cross-Region Generalization (`generalization.py`)**:
  - Domain transfer from Southern Great Plains (SGP) training to Southeastern US (SEUS) convective events.
- **Computational Efficiency (`efficiency.py`)**:
  - Inference latency per 3h lead cycle, GPU peak VRAM footprint, and gate threshold ($\tau_X$) sensitivity analysis.
- **Zero-Overlay Figures (`plots.py`)**:
  - Strictly publication-grade figures at 300 DPI and vector PDF counterparts with metrics placed outside active plot areas.

---

## 4. Setup & Installation

### Requirements
- Operating System: Windows 10/11 or Linux
- Python: 3.10+
- Hardware: NVIDIA GPU with CUDA support (e.g., RTX 4050 / RTX 3060 / A100)

### Environment Setup
Activate the included virtual environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1

# Or create a fresh environment:
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

---

## 5. Training

To train the ConvLSTM backbone forecaster and construct the increment atlas:

```bash
python train.py --epochs 20 --lr 0.001 --build-atlas
```

- **Checkpoint Output**: `checkpoints/convlstm_best.pt`
- **Training Log**: `logs/convlstm_training.csv`
- **Loss Curves**: `results/training_curves.png` (300 DPI)
- **Atlas Output**: `artifacts/increment_atlas.npz`

---

## 6. Testing & Evaluation

To evaluate the trained model on held-out test events and regenerate all paper figures:

```bash
python test.py --checkpoint checkpoints/convlstm_best.pt --tau_X 0.5 --generate-figures
```

- **Event Metrics**: `results/event_metrics.csv`
- **Ablation Results**: `results/ablation_study.csv`
- **Figure 4**: `results/Figure4_Overall_Performance_Comparison.png` (300 DPI with broken-axis cut marks)
- **Figure 12**: `results/Figure12_Representative_Failure_Cases.png` (300 DPI zero-overlay layout)
