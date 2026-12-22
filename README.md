# Estimating Long-Term Cardiovascular Risk of Immune Checkpoint Inhibitors from 12-Lead ECGs

This repository contains the training, Platt calibration, and causal evaluation pipeline (propensity-score control matching, Prediction-Powered Inference [PPI], and Gradient Boosted Machine Inverse Probability of Censoring Weighting [GBM IPCW]) for estimating longitudinal cardiovascular risk trajectories following immune checkpoint inhibitor (ICI) therapy from 12-lead electrocardiograms (ECGs).

## Repository Structure

```text
ECG_ICI_CARDIOTOXICITY_PUBLIC/
├── README.md
├── LICENSE
├── requirements.txt
├── .env.example                           # Environment variable template for local data paths
├── .gitignore
├── configs/
│   ├── ecg_resnet1d_improved.yaml         # Primary 1D SE-ResNet survival model config
│   └── ecg_resnet1d_decomposed.yaml       # Decomposed non-negative treatment hazard model config
├── main.py                                # Model training, inference, and validation Platt calibration
├── grid_search.py                         # Hyperparameter and architecture search runner
├── evaluate.py                            # PS matching, GBM IPCW, PPI, and manuscript figures/tables
├── scripts/
│   ├── blocks.py                          # 1D ResNet/SE blocks and cumulative-hazard survival heads
│   ├── losses.py                          # Multi-disease focal BCE, survival NLL, and paired shift losses
│   ├── dataloader.py                      # Longitudinal 12-lead ECG + tabular + treatment dataset
│   └── models/
│       ├── resnet.py                      # ECGResNet1D, ECGResNet1D_Improved, Tabular & Paired ResNets
│       ├── decomposed.py                  # ECGResNet1D_Decomposed_Treatments (non-negative drug hazard)
│       ├── sota.py                        # ECGConvNeXt1D, ECGConformer1D, ECGInceptionNeXt1D
│       ├── transformer.py                 # ECGTransformer_Tabular_Treatments
│       ├── counterfactual.py              # Counterfactual marked point process models
│       └── ecgfm.py                       # ECG-FM foundation model wrapper (optional)
└── utils/
    ├── paths.py                           # Environment-variable-driven data path configuration
    ├── preprocessing.py                   # 12-lead ECG normalization, filtering, and resampling
    ├── main_helpers.py                    # Training/validation/inference loops and config merging
    ├── calibration.py                     # Validation Platt calibration and reliability curves
    └── control_matching.py                # Propensity-score caliper matching & common-support trimming
```

## Installation

Python 3.10+ and PyTorch 2.1+ are recommended.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

## Data Configuration

Patient-level clinical data and 12-lead ECG waveforms are not included in this repository due to privacy restrictions. Configure local paths using environment variables (see `.env.example`):

```bash
export ECG_DATA_DIR=/path/to/your/deidentified_data/
```

Expected files inside `ECG_DATA_DIR` (all filenames can be overridden via environment variables in `utils/paths.py`):

| File / Folder | Description |
|---|---|
| `ecg_waveforms/*.npy` | 12-lead ECG waveforms of shape `(12, 2500)` (10 s at 250 Hz) |
| `ecg_metadata.csv` | Per-ECG metadata (`PAT_ID`, `ECG_PATH`, `ECG_TIME_SINCE`, `ICI_THERAPY`, `CANCER_SITE_NAME`, non-ICI treatment flags) |
| `tabular_features.csv` | Baseline clinical covariates (`ECG_PATH`, `AGE_AT_ECG`, `AGE_AT_DIAGNOSIS`, `SEX`, `RACE_ETHNICITY`, `diabetes`, `hypertension`, lipid/BMI flags) |
| `ici_days_since.csv` | ECG timing relative to first ICI administration (`ECG_PATH`, `DAYS_SINCE_FIRST_ICI`) |
| `labels.csv` | Longitudinal cardiovascular disease diagnosis times relative to each ECG (`PAT_ID`, `ECG_PATH`, `DISEASE`, `YEAR`) |
| `follow_up.csv` | Follow-up duration in years after each ECG (`ECG_PATH`, `YEAR_FU`) |
| `TABULAR_TIME_DATA_W_RADIATION_NO_ICI_NO_CVD.csv` | Longitudinal non-ICI cancer treatment indicators by year suffix (`<DRUG>_<YEAR>`) |

## Usage

### 1. Train and Calibrate a Model

```bash
python main.py \
  --config configs/ecg_resnet1d_improved.yaml \
  --train \
  --save_model
```

This trains the multi-disease cumulative-hazard survival model, saves the best checkpoint to `checkpoints/`, runs factual and counterfactual (`future treatments = 0`) inference across splits, fits per-(disease, year) Platt calibrators on the validation split, and exports `<experiment_name>_latest_PREDS.pt` and `<experiment_name>_latest_CALIBRATED.pt`.

To train the decomposed non-negative treatment-hazard architecture:

```bash
python main.py \
  --config configs/ecg_resnet1d_decomposed.yaml \
  --train \
  --save_model
```

### 2. Run Causal Evaluation & Generate Manuscript Figures and Tables

```bash
python evaluate.py \
  --run ECGResNet1D_Improved_use_Ts_NO_CVD \
  --data_dir "$ECG_DATA_DIR" \
  --match_controls --match_ratio 1 --caliper_sd 0.05 \
  --use_gbm_ipcw \
  --base_att_no_ts \
  --output_dir outputs/manuscript \
  --figure_dir figures/manuscript
```

Key flags:
- `--match_controls --match_ratio 1 --caliper_sd 0.05`: 1:1 nearest-neighbor propensity-score matching on logit-PS without replacement within a `0.05 SD` caliper.
- `--use_gbm_ipcw`: Applies 5-fold cross-fitted Gradient Boosted Machine Inverse Probability of Censoring Weighting (stabilized AIPW weights capped at `10×`) to Post-ICI PPI residuals with patient-level influence-function 95% CIs.
- `--base_att_no_ts`: Uses counterfactual `pred_no_Ts` for predicted ATT while keeping factual calibrated `pred` for PPI label-correction residuals.

### Outputs

`evaluate.py` saves standalone 600 DPI PNGs, vector PDFs, CSV tables, and a compiled `figures/manuscript/manuscript_report.pdf`:

- **ATT & PPI Figures:** `ATT_PPI_publication_figure.{png,pdf}` plus IPCW reliability-filtered versions (`_overlap90`, `_ess30`, `_ess15`) with follow-up sample-size and ESS tables.
- **Disease-Free Survival Curves:** `DFS_predicted_pre_vs_post_by_disease.{png,pdf}` and `DFS_PPI_corrected_pre_vs_post_by_disease.{png,pdf}`.
- **Summary Tables:**
  - `table_predicted_ici_rd_rr_yr1_5_10.{csv,png,pdf}` — Predicted Risk Difference and Risk Ratio (95% CI) at Years 1, 5, and 10.
  - `table_full_ici_actual_outcomes_yr0_1_5_10.{csv,png,pdf}` — Observed cumulative outcome counts anchored at ICI initiation (Years 0, 1, 5, 10) for the full ICI cohort.
  - `table_auroc_test_yr1_10.{csv,png,pdf}` & `table_auroc_ici_yr1_10.{csv,png,pdf}` — Per-disease AUROC across Years 1–10 with per-disease means.
- **Treatment-Effect Heterogeneity Figures:** `manuscript_10yr_individual_effect_predictors.{png,pdf}` (multivariable OLS $\beta$ + stacked $R^2$) and `manuscript_10yr_individual_effect_predictors_signed_r2.{png,pdf}` (univariate signed $R^2$).

## License

This project is released under the MIT License. See [LICENSE](LICENSE) for details.
