# Spotter Freight Rate Prediction — ML Assessment

End-to-end solution for the Spotter Machine Learning Engineer Freight Rate Prediction Challenge.

## Repository Structure

```text
MLAssessment/
├── train-test.csv                  # Historical labeled loads (Jan–Oct 2025, 48,000 rows, 64 cities)
├── validation.csv                  # Target evaluation loads (Nov–Dec 2025, 12,000 rows, 72 cities)
├── validation-predictions-template.csv
├── december-chart-inputs.csv       # Fixed-lane Dec 1–31, 2025 template
├── score.py                        # Spotter submission validator & December chart generator
├── requirements.txt                # Project & scorer dependencies
├── src/
│   ├── __init__.py
│   ├── cleaning.py                 # Weight sign repair, MCAR imputation, EIV market_index split, Huber filter
│   ├── features.py                 # Extrapolating core basis (trend, harmonic, QE surge) + static spatial/splines
│   ├── models.py                   # Empirical Bayes encoder + 5 model families (GAM, LGBM, XGB CUDA, CatBoost, PyTorch GAMResNet)
│   ├── validate.py                 # Rolling temporal + unseen-city holdouts, 8-fold City GroupKFold, 10-fold OOF CV
│   ├── train_predict.py            # 10-fold bagged ensemble training, equal-weight blending, scoring outputs
│   └── generate_report.py          # Generates diagnostic visuals, sensitivity checks, PDF & DOCX reports
├── validation_predictions.csv      # Generated final 12,000-row validation predictions
├── december_predictions.csv        # Generated 31-day December fixed-lane predictions
├── scorer_results/
│   └── candidate_december.png      # Scorer-generated December chart
└── reports/                        # Generated PDF/DOCX assessment reports & figures
```

## Setup

```bash
python -m pip install -r requirements.txt
```

> **GPU Note**: `XGBoost` automatically runs with `tree_method="hist", device="cuda"` in an isolated worker process when a CUDA GPU is detected (with seamless CPU fallback), and the `PyTorch` residual network uses CUDA automatically when VRAM permits.

## How to Run

1. **Run Full Multi-Axis Validation Suite** (Rolling Temporal + Unseen-City Holdouts, 8-Fold Leave-8-Cities-Out):

```bash
# Full 5-family validation (~45 min on CPU, faster on GPU):
python -m src.validate
# Fast CPU-only 4-family path (GAM + LGBM + XGB + CatBoost, skips PyTorch NN, <2 min):
python -m src.validate --skip-nn --no-gpu
# On a 40 GB GPU VM (8-seed narrow/wide CUDA neural bagging + GPU CatBoost + 3-seed GBDTs):
python -m src.validate --profile 40gb_gpu
```

2. **Train Full 10-Fold Equal-Weight Ensemble & Generate Submission Files**:

```bash
# Full 5-family training (~3.5 min on CPU, faster on GPU):
python -m src.train_predict
# Fast CPU-only 4-family path (<45s):
python -m src.train_predict --skip-nn --no-gpu
# Full high-VRAM 40 GB GPU ensemble:
python -m src.train_predict --profile 40gb_gpu
```

This creates `validation_predictions.csv`, `december_predictions.csv`, and prints out-of-fold RMSE metrics and equal blend weights.

3. **Run Official Scorer Verification**:

```bash
python score.py --predictions validation_predictions.csv --december-predictions december_predictions.csv
```

4. **Generate Assessment Report (PDF & DOCX)**:

```bash
python -m src.generate_report
```

## Key Methodology Highlights

- **Strict Temporal + Unseen-City Validation**: Replicates the Jan–Oct → Nov–Dec distribution shift using rolling forward temporal cutoffs combined with deterministic 8-city holdouts (`~26.2%` unseen-city loads vs. `12.06%` in `validation.csv`; re-weighting seen `$40.01` and unseen `$47.67` components yields `~$41.0` expected clean validation RMSE), plus an 8-fold leave-8-cities-out spatial benchmark across all 64 training cities.
- **Forensic Data Remediation**:
  - **Excludes `quote_signal`**: On clean rows, `quote_signal` equals `rate/mile` (`r = +0.996`) in Months `{1,2,3,6,9}` and `4.15 - rpm` (`r = -0.994`) in Months `{4,5,7,10}`, then collapses to pure white noise (`N(2.05, 0.22^2)`) in Month 8 and both validation months (`Nov–Dec`).
  - **Target Outliers (`1.41%`)**: A `quote_signal`-free Huber fit cleanly separates extreme synthetic corruptions (`0.18x–0.43x` and `2.21x–5.10x`), improving OOF CV stability without losing signal.
  - **Negative Weights & MCAR Missingness**: Repairs sign-flipped negative weights via `abs(weight)` and imputes missing weight (`weight_isna` flag) and missing `market_index`.
  - **Errors-in-Variables `market_index` Split**: Separates daily macro regime shifts (`mi_daily`) from within-day noisy load shocks (`mi_within = mi_filled - mi_daily`).
- **Joint Exact Linear Mixed Model (`ExactLMM`) + Equal-Weight 5-Family Ensemble**:
  - Jointly alternates exact Ridge fixed effects with Empirical Bayes directed-lane shrinkage (`lane_prior=2.0`, `city_prior=inf`), preventing spatial RBFs from absorbing random lane effects and reducing 10-fold OOF RMSE from `$40.62` (V2) to **`$40.14`**.
  - Captures the `(mi_daily - 1.08) * (log_distance - 6.8)` elasticity (`r = +0.1157, p = 9.9e-141`), stabilized `t + t^2 + harm1` temporal extrapolation (with December sensitivity verification), and edge-safe `poly_deg=1` + `7x8` Gaussian RBFs (`alpha_geo=0.50`, protecting out-of-hull *Laredo* at lat `25.5` and cutting 8-fold 64-city unseen RMSE from `$47.87` to **`$47.53`**).
  - Leak-free K-fold OOF LMM detrending feeds early-stopped regularized GBDTs (`LightGBM`, `XGBoost`, `CatBoost`) and LMM-anchored `PyTorch GAMResNetV2` fine-tuned on Dollar MSE. All five families agree within `$0.03` (`$42.15–$42.18` rolling, `$40.14–$40.18` OOF), so equal `0.20` weighting achieves **`$42.16`** rolling RMSE (`$40.01` seen / `$47.67` unseen) without simplex weight noise.
