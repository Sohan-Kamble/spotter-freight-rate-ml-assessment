# Freight Rate Prediction — Spotter ML Assessment

Solution for the Spotter Machine Learning Engineer Freight Rate Prediction Challenge (`freight-rate-ml-assessment-1-.pdf`).

## Repository Structure

```text
├── train-test.csv                  # Historical labeled loads (Jan–Oct 2025, 48,000 rows, 64 cities)
├── validation.csv                  # Evaluation loads (Nov–Dec 2025, 12,000 rows, 72 cities)
├── validation-predictions-template.csv
├── december-chart-inputs.csv       # Fixed-lane Dec 1–31, 2025 template
├── score.py                        # Submission validator & December chart generator
├── requirements.txt                # Project & scorer dependencies
├── src/
│   ├── __init__.py
│   ├── cleaning.py                 # Weight sign repair, MCAR imputation, EIV market_index split, Huber filter
│   ├── features.py                 # Extrapolating temporal/macro basis + static splines & spatial RBFs
│   ├── models.py                   # ExactLMM, Empirical Bayes lane shrinkage, and 5-family ensemble
│   ├── _gpu_workers.py             # Isolated workers for XGBoost (CUDA/CPU) and PyTorch GAMResNetV2
│   ├── validate.py                 # Rolling temporal + unseen-city holdouts & 8-fold city GroupKFold
│   └── train_predict.py            # 10-fold training & prediction generation
├── validation_predictions.csv      # 12,000 validation predictions
├── december_predictions.csv        # 31-day December fixed-lane predictions
└── scorer_results/
    └── candidate_december.png      # Scorer-generated December chart
```

## Setup

```bash
python -m pip install -r requirements.txt
```

## Usage

1. **Run Validation** (3 rolling temporal + 8 unseen-city holdouts and 8-fold Leave-8-Cities-Out spatial CV):

```bash
# Full 5-family validation (~45 min on CPU, faster on GPU):
python -m src.validate
# Fast CPU-only 4-family validation (skips PyTorch NN, <2 min):
python -m src.validate --skip-nn --no-gpu
```

2. **Train Final 10-Fold Ensemble & Generate Predictions**:

```bash
# Full 5-family training (~3.5 min on CPU, faster on GPU):
python -m src.train_predict
# Fast CPU-only 4-family training (<45s):
python -m src.train_predict --skip-nn --no-gpu
```

3. **Verify Outputs with Official Scorer**:

```bash
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

## Modeling Overview

- **Validation Design**: Uses forward rolling temporal splits (`Jan–Jun -> Jul–Aug`, `Jan–Jul -> Aug–Sep`, `Jan–Aug -> Sep–Oct`) combined with 8 held-out cities (`~26.2%` unseen-city loads vs. `12.06%` across 8 new cities in `validation.csv`), plus an 8-fold Leave-8-Cities-Out spatial benchmark across all 64 training cities.
- **Data Cleaning (`src/cleaning.py`)**:
  - Excludes `quote_signal` (flips sign across months and collapses to noise in Month 8 and Nov–Dec validation).
  - Filters `677` (`1.41%`) corrupted target outliers via a `quote_signal`-free Huber log-RPM fit (`|resid| < 0.25`).
  - Repairs negative weights via `abs(weight)`, median-imputes missing weights with a `weight_isna` flag, and splits `market_index` into daily macro mean (`mi_daily`) and within-day shock (`mi_within`).
- **Modeling (`src/features.py`, `src/models.py`)**:
  - Separates extrapolating temporal/macro terms (`t`, mildly regularized `t^2`, annual harmonic, day-of-week, quarter-end B-splines, `mi_daily`, `mi_within`, and `(mi_daily - 1.08) * (log_distance - 6.8)`) from stationary distance/weight splines and symmetric 2D spatial RBFs (`poly_deg=1` + `7x8` Gaussian grid).
  - Solves fixed effects jointly with Empirical Bayes directed-lane shrinkage (`ExactLMM`, `lane_prior=2.0`) and blends 5 equal-weight families (`GAM_EB`, `LGBM_Smooth_EB`, `XGB_CUDA_EB`, `CatBoost_EB`, `PyTorch_GAMResNet_EB`) with OOF Duan smearing (`$42.16` rolling RMSE, `$40.15` 10-fold OOF RMSE, `~$41.0` re-weighted clean validation estimate).
