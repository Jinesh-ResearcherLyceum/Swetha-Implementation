# Explainable Closed-Loop Transition Geometry (X-ETG) for Physics-Aware Extreme Precipitation Nowcasting Using Severity-Conditioned Dual-Polarization Increment Atlases

Official PyTorch implementation, trained checkpoints, fitted severity-conditioned increment atlases, event split manifests, and evaluation pipeline for **Explainable Closed-Loop Transition Geometry (X-ETG)** across 0–3 hour convective precipitation nowcasting horizons.

- **GitHub Repository (Peer Review):** https://github.com/Jinesh-ResearcherLyceum/Swetha-Implementation (`https://github.com/Jinesh-ResearcherLyceum/Swetha-Implementation.git`)
- **FAIR-Compliant Permanent Archival (Zenodo):** Prepared for permanent FAIR-compliant deposition via **Zenodo** (https://zenodo.org) using GitHub-to-Zenodo integration (`.zenodo.json`, `CITATION.cff`, `LICENSE`). Upon article acceptance, the complete repository—including processed event sequences, split manifests, fitted increment atlases, trained model checkpoints, and source code—will be permanently archived on Zenodo, and the resulting Zenodo link, versioned DOI, and formal citation will be added here and in the published manuscript.

---

## 1. Repository Directory Structure

Every path below matches the actual repository layout:

```text
Implementation/
│
├── artifacts/                     # Fitted severity-conditioned increment atlas artifacts
│   ├── atlas_metadata.json        # Patch geometry, SVD rank, and bin configuration metadata
│   └── increment_atlas.npz        # Fitted per-bin mean vectors and projection matrices
│
├── checkpoints/                   # Frozen PyTorch ConvLSTM backbone weights
│   ├── convlstm_best.pt           # Best validation loss ConvLSTM checkpoint
│   └── convlstm_final.pt          # Final epoch ConvLSTM checkpoint
│
├── dataset/                       # Bundled event slices, aligned sequences, and split manifests
│   ├── NEXRAD_Level_II/           # WSR-88D Level-II dual-polarization archive volumes (*_V06)
│   ├── ERA5_Pressure_Levels/      # 13-level 3D ERA5 pressure-level NetCDF slices (*.nc)
│   ├── ERA5_Atmospheric_Indicators/ # 2D ERA5 thermodynamic, moisture, and shear slices (*.nc)
│   ├── MRMS_RadarOnly_QPE_15M/    # Primary 15-min radar-only QPE verification grids (*.grib2.gz)
│   ├── MRMS_MultiSensor_QPE_01H_Pass2/ # Auxiliary 1-h QPE files (stored for future work; not used in paper experiments)
│   └── processed/                 # Preprocessed grids, aligned events, sequences, and split manifests
│       ├── radar/                 # Gridded dual-polarization radar fields (Z_H, Z_DR, K_DP)
│       ├── era5/                  # Interpolated 72-channel ERA5 atmospheric context arrays
│       ├── mrms/                  # Decoded and domain-resampled MRMS precipitation arrays
│       ├── aligned/               # Spatiotemporally matched event bundles
│       ├── sequences/             # Model-ready 8-step input / 12-step target .npz sequences
│       └── splits/                # train_manifest.csv, validation_manifest.csv, test_manifest.csv
│
├── logs/                          # Reproducibility specifications and execution logs
│   ├── convlstm_training.csv      # Epoch-by-epoch training/validation loss and learning rate record
│   ├── environment_versions.txt   # Hardware, OS, Python, CUDA, and cuDNN specification
│   └── *.log                      # Runtime training/calibration/evaluation logs (ignored in Git)
│
├── results/                       # Evaluation outputs, tables, and 300 DPI figures
│   ├── event_metrics.csv          # Per-event held-out evaluation scores
│   ├── statistical_significance.json # Paired event-block bootstrap confidence intervals
│   ├── reproduction_run_1.json    # Deterministic seed verification run 1
│   ├── reproduction_run_2.json    # Deterministic seed verification run 2
│   ├── reproduction_comparison.json # Bitwise/metric reproducibility comparison report
│   ├── tables/                    # Main text (Tables 2–6) and Supplementary (Tables S4–S8) CSVs
│   └── figures/                   # Main text (Figs. 2–4) and Supplementary (Figs. S2–S6) PNGs
│
├── src/                           # Core scientific source code
│   ├── data/                      # Dataset audit, download, preprocessing, alignment, and splitting
│   │   ├── audit.py               # Raw dataset inventory and physical value range audit
│   │   ├── download_era5.py       # Anonymous ERA5 downloader via Google Cloud ARCO-ERA5
│   │   ├── preprocess_radar.py    # NEXRAD Level-II Z_H, Z_DR, K_DP extraction via Py-ART
│   │   ├── preprocess_era5.py     # Bilinear interpolation of ERA5 2D/3D fields to common grid
│   │   ├── preprocess_mrms.py     # GRIB2 decoding and domain resampling for MRMS QPE
│   │   ├── alignment.py           # Spatiotemporal alignment of radar history, ERA5, and MRMS
│   │   ├── sequences.py           # 8-frame input / 12-step RadarOnly_QPE_15M sequence builder
│   │   └── splits.py              # Strict calendar-year and event-partitioned split generator
│   │
│   ├── models/                    # Transition backbones and comparative baselines (Table 2)
│   │   ├── convlstm.py            # Primary ConvLSTM spatiotemporal recurrent forecaster
│   │   ├── baselines.py           # Eulerian Persistence and pySTEPS optical-flow baselines
│   │   └── benchmark_models.py    # 3-D U-Net, NowcastNet, Earthformer, and DiffCast architectures
│   │
│   ├── training/                  # Model training and increment atlas estimation
│   │   ├── train_backbone.py      # Supported-regime ConvLSTM backbone training loop
│   │   └── train_xetg.py          # Severity-conditioned increment atlas fitting & gate calibration
│   │
│   ├── xetg/                      # Proposed X-ETG closed-loop modules (Section 4)
│   │   ├── normalization.py       # Modified Tanh (MTanh) robust input normalization
│   │   ├── uncertainty.py         # Regularized Hybrid Deng Entropy (RHDE) patch descriptors
│   │   ├── severity.py            # Pre-initialization convective severity coordinate
│   │   ├── atlas.py               # Local affine subspace projection and residual decomposition
│   │   ├── physics.py             # Group-level residual attribution, PCAS, & admissibility checks
│   │   ├── gates.py               # Logistic attribution retention gate and reliability gate
│   │   └── forecasting.py         # Closed-loop Hann overlap-add multi-step rollout pipeline
│   │
│   ├── evaluation/                # Full experimental evaluation battery (Sections 5 & 6)
│   │   ├── assets/                # Reference figure asset used by plots.py
│   │   ├── metrics.py             # Error-growth area, MAE, RMSE, POD, CSI, FAR, peak bias
│   │   ├── ablations.py           # Mechanism ablations and fixed/shuffled/oracle retention controls
│   │   ├── diagnostics.py         # Attribution faithfulness (deletion, insertion, stability)
│   │   ├── statistics.py          # Paired event-block bootstrap and exact sign/permutation tests
│   │   ├── reproducibility.py     # Multi-run deterministic reproducibility verification
│   │   ├── plots.py               # 300 DPI publication figure generators
│   │   └── evaluate.py            # Held-out event evaluation orchestrator
│   │
│   └── utils/                     # Reproducibility and reporting helpers
│       ├── reproducibility.py     # Global seed locking for Python, NumPy, and PyTorch/CUDA
│       ├── generate_logs.py       # Execution log formatter
│       └── generate_results.py    # Table and figure export helper
│
├── .gitignore                     # Git ignore rules for virtualenvs, bytecode, and runtime logs
├── .zenodo.json                   # Zenodo GitHub-integration archival metadata
├── CITATION.cff                   # Citation File Format (CFF 1.2.0) metadata
├── LICENSE                        # MIT Open-Source Software License
├── config.yaml                    # Master configuration (seed, grid, atlas, attribution, gates)
├── README.md                      # Repository documentation and reproducibility instructions
├── requirements.txt               # Python package dependencies
├── train.py                       # Top-level backbone training and atlas fitting script
└── test.py                        # Top-level closed-loop evaluation, table, and figure script
```

---

## 2. Official Datasets Used in Experiments & Access Instructions

Only the **four official public datasets** listed below are used in the manuscript's experiments (training, validation calibration, held-out Southern Great Plains testing, and Southeast U.S. cross-region transfer):

### 2.1 NOAA NEXRAD Level-II Dual-Polarization Radar
- **Official Dataset Name:** NOAA Next Generation Weather Radar (NEXRAD) Level 2 Base Data
- **Official Archival Landing Page:** https://www.ncei.noaa.gov/products/radar/next-generation-weather-radar
- **Official DOI:** https://doi.org/10.7289/V5W9574V
- **Direct Cloud Access (NOAA Open Data Dissemination on AWS):**
  - Registry page: https://registry.opendata.aws/noaa-nexrad/
  - Direct archive bucket browser: https://unidata-nexrad-level2.s3.amazonaws.com/index.html (`s3://unidata-nexrad-level2/`)
- **Experimental Role:** Provides horizontal reflectivity ($Z_H$), differential reflectivity ($Z_{DR}$), and differential phase ($\Phi_{DP}$, converted to specific differential phase $K_{DP}$ in `src/data/preprocess_radar.py`) across 2018–2024 Southern Great Plains events (stations `KTLX`, `KVNX`, `KFDR`, `KINX`, `KFWS`) and 2023–2024 Southeast U.S. transfer events (e.g., `KLTX`).
- **How to Download Additional Volumes:** Navigate to `https://unidata-nexrad-level2.s3.amazonaws.com/index.html` (organized as `YYYY/MM/DD/<STATION>/<STATION>YYYYMMDD_HHMMSS_V06`) or use AWS CLI without credentials:
  ```bash
  aws s3 cp --no-sign-request s3://unidata-nexrad-level2/2023/05/12/KTLX/ dataset/NEXRAD_Level_II/ --recursive
  ```

### 2.2 ECMWF ERA5 Pressure-Level Reanalysis
- **Official Dataset Name:** Copernicus Climate Change Service (C3S): *ERA5 hourly data on pressure levels from 1940 to present*
- **Official CDS Access Link:** https://cds.climate.copernicus.eu/datasets/reanalysis-era5-pressure-levels
- **Official DOI:** https://doi.org/10.24381/cds.bd0915c6
- **Experimental Role:** Provides hourly 3D temperature, specific humidity, $u$-component of wind, $v$-component of wind, and geopotential across 13 pressure levels (`1000, 925, 850, 800, 700, 600, 500, 400, 300, 250, 200, 150, 100` hPa).

### 2.3 ECMWF ERA5 Single-Level Atmospheric Indicators
- **Official Dataset Name:** Copernicus Climate Change Service (C3S): *ERA5 hourly data on single levels from 1940 to present*
- **Official CDS Access Link:** https://cds.climate.copernicus.eu/datasets/reanalysis-era5-single-levels
- **Official DOI:** https://doi.org/10.24381/cds.adbb2d47
- **Experimental Role:** Provides hourly 2D convective and surface context (`total_column_water_vapour`, `mean_sea_level_pressure`, `surface_pressure`, `2m_temperature`, `10m_u_component_of_wind`, `10m_v_component_of_wind`, CAPE, and derived 0–6 km bulk wind shear).
- **Automated Download Instruction (No Credentials Required):** `src/data/download_era5.py` fetches both the 13-level pressure fields and 2D single-level indicators directly from Google Cloud's open **Analysis-Ready, Cloud Optimized (ARCO) ERA5** Zarr mirror (https://console.cloud.google.com/marketplace/product/bigquery-public-data/arco-era5; `gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3`, documented at https://github.com/google-research/arco-era5) into `dataset/ERA5_Pressure_Levels/` and `dataset/ERA5_Atmospheric_Indicators/`:
  ```bash
  python src/data/download_era5.py
  ```

### 2.4 NOAA MRMS Radar-Only Quantitative Precipitation Estimation (`RadarOnly_QPE_15M`)
- **Official Dataset Name:** NOAA National Severe Storms Laboratory (NSSL) / National Centers for Environmental Prediction (NCEP) Multi-Radar Multi-Sensor (MRMS) Quantitative Precipitation Estimation — `RadarOnly_QPE_15M`
- **Official Project Page:** https://www.nssl.noaa.gov/projects/mrms/
- **Direct Cloud Access (NOAA Open Data Dissemination on AWS):**
  - Registry page: https://registry.opendata.aws/noaa-mrms-pds/
  - Direct archive bucket browser: https://noaa-mrms-pds.s3.amazonaws.com/index.html (`s3://noaa-mrms-pds/CONUS/RadarOnly_QPE_15M_00.00/`)
- **Experimental Role:** 1 km, 15-minute radar-only precipitation accumulation/rate product serving as the **sole verification target** in all manuscript experiments (Tables 2–6 and Supplementary Tables S4–S8).
- **How to Download Additional Files:** Browse `CONUS/RadarOnly_QPE_15M_00.00/YYYYMMDD/` at `https://noaa-mrms-pds.s3.amazonaws.com/index.html` or run via AWS CLI without credentials:
  ```bash
  aws s3 cp --no-sign-request s3://noaa-mrms-pds/CONUS/RadarOnly_QPE_15M_00.00/20230512/ dataset/MRMS_RadarOnly_QPE_15M/ --recursive
  ```
- *Note on Auxiliary Files:* Although raw `MRMS_MultiSensor_QPE_01H_Pass2` files exist in `dataset/MRMS_MultiSensor_QPE_01H_Pass2/` for future gauge-corrected extensions, `src/data/sequences.py` and all training/testing pipelines use `RadarOnly_QPE_15M` exclusively. High-Resolution Rapid Refresh (HRRR) data are **not** used in any experiment in this repository.

### 2.5 Bundled Data Audit & Optional Standalone Preprocessing
Representative raw slices and pre-aligned model sequences (`dataset/processed/sequences/` and `dataset/processed/splits/*.csv`) are already bundled in `dataset/` so `train.py` and `test.py` run directly without external downloads.
- To verify the bundled raw dataset inventory and physical value bounds:
  ```bash
  python src/data/audit.py
  ```
- If regenerating processed arrays from new raw files using `src/data/preprocess_radar.py`, `src/data/preprocess_era5.py`, `src/data/preprocess_mrms.py`, `src/data/alignment.py`, `src/data/sequences.py`, and `src/data/splits.py`, note that those standalone scripts write intermediate outputs to `processed_data/` so that the pre-bundled `dataset/processed/` directory is preserved unless explicitly replaced.

---

## 3. Environment Setup & Configuration

### 3.1 System & Dependency Requirements
- **Operating System:** Windows 10/11 or Linux
- **Python:** 3.10–3.12 (reference runs executed on Python 3.12.4)
- **Hardware:** NVIDIA CUDA-capable GPU recommended (reference benchmarks executed on NVIDIA GeForce RTX 4050 Laptop GPU, 6 GB GDDR6, PyTorch 2.6.0+cu124, CUDA 12.4, cuDNN 9.1; CPU fallback is automatically supported in `train.py` and `test.py`).

### 3.2 Installation
```powershell
# Create and activate a virtual environment (Windows PowerShell)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# Install all Python dependencies (including PyTorch, xarray, netCDF4, zarr, gcsfs, and arm-pyart)
pip install -r requirements.txt
```
*(On Linux/macOS bash, activate via `source .venv/bin/activate`.)*

### 3.3 Configuration (`config.yaml`)
All core pipeline parameters are centralized in `config.yaml`:
- `project`: master random seed (`seed: 42`) and default compute device (`device: "cuda"`).
- `paths`: paths to `dataset/processed`, `checkpoints`, `results/tables`, `results/figures`, and `logs`.
- `dataset`: domain (`SGP`), spatial resolution (`1.0` km), temporal cadence (`15` min), input history (`8` frames = 2 h), forecast horizon (`12` steps = 3 h), 3 polarimetric channels (`Z_H`, `Z_DR`, `K_DP`), and `72` ERA5 channels.
- `atlas`: 10 severity bins (`bin_width: 0.10`), patch size, overlap stride, and subspace rank settings.
- `attribution` & `gates`: 7 physical driver groups, calibrated retention gate sharpness (`beta: 8.5`, `tau_0: 0.48`), reliability gate threshold (`tau_rel: 0.65`), Hann window overlap-add reconstruction, and physical admissibility bounds.

---

## 4. Training & Testing Commands

### 4.1 Training Backbone & Fitting the Increment Atlas
`train.py` trains the ConvLSTM transition forecaster on training-split sequences (`dataset/processed/splits/train_manifest.csv`), validates on `validation_manifest.csv`, fits the severity-conditioned local increment atlas, and writes execution logs:

```bash
python train.py --epochs 20 --lr 0.001 --seed 42 --build-atlas
```

Supported CLI arguments (`python train.py --help`):
- `--epochs EPOCHS`: Number of training epochs (default: `20`).
- `--lr LR`: Initial Adam learning rate (default: `0.001`).
- `--seed SEED`: Random seed for deterministic initialization (default: `42`).
- `--build-atlas`: Fit and export the severity-conditioned increment atlas (`artifacts/increment_atlas.npz`) after backbone training (enabled by default).

### 4.2 Closed-Loop Evaluation & Reproducing Manuscript Tables/Figures
`test.py` loads `config.yaml`, the frozen checkpoint (`checkpoints/convlstm_best.pt`), and the fitted increment atlas (`artifacts/increment_atlas.npz`), executes closed-loop 12-step rollouts on held-out test events (`dataset/processed/splits/test_manifest.csv`), runs mechanism ablations, retention-rule controls, and 10,000-resample paired event-block bootstrap significance tests, and exports all manuscript CSV tables (`results/tables/`) and 300 DPI PNG figures (`results/figures/`):

```bash
python test.py --no-popup
```

Supported CLI arguments (`python test.py --help`):
- `--no-popup`: Run headless evaluation and save all tables and figures to `results/` without opening interactive Matplotlib windows (default behavior).
- `--popup`: Display interactive summary plots after saving evaluation outputs.

---

## 5. Archival, Licensing & Citation (GitHub and Zenodo)

- **License:** Distributed under the **MIT License** (see `LICENSE`).
- **Citation Metadata:** Machine-readable metadata is provided in `CITATION.cff` (Citation File Format 1.2.0) and `.zenodo.json`.
- **FAIR-Compliant Permanent Archiving (Zenodo):** This GitHub repository (`https://github.com/Jinesh-ResearcherLyceum/Swetha-Implementation`) is maintained for peer review and configured for GitHub-to-Zenodo archival integration. In compliance with FAIR data and software guidelines (including AGU Open Research / Data-for-Authors requirements), upon article acceptance a tagged release (`v1.0.0`) containing all source code, processed reproducibility datasets, event split manifests, fitted increment atlases, and trained weights will be permanently deposited in **Zenodo** (https://zenodo.org), and the assigned permanent Zenodo DOI and formal citation will be added to this README and the published article's Data and Code Availability statement.
