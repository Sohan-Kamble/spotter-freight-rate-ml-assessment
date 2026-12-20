"""Comprehensive multi-axis validation suite matching Spotter evaluation conditions.

Evaluates:
1. Rolling Temporal + Unseen-City Holdouts (Roll1/Roll2/Roll3):
   - Simulates strict forward temporal split AND 8 held-out unseen cities (~26.2% unseen loads,
     exceeding the 12.06% unseen-city share in validation.csv so seen/unseen components can be
     re-weighted cleanly to validation's 87.94% / 12.06% mix).
2. 8-Fold Leave-8-Cities-Out Spatial GroupKFold across all 64 cities (ExactLMM + Duan smearing).
3. Cross-validated OOF evaluation & Huber outlier filter verification.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

from src.cleaning import (
    CovariateCleaner,
    add_calendar_features,
    compute_huber_clean_mask,
    prepare_target_columns,
)
from src.features import SemiParametricBasis
from src.models import (
    DEFAULT_LANE_PRIOR,
    DEFAULT_RIDGE_ALPHA,
    ROLL_PRIOR_WEIGHTS,
    blend_predictions_in_dollars,
    evaluate_predictions,
    fit_predict_all_families,
    optimize_simplex_weights,
    solve_exact_lmm,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT_DIR / "reports"

# Recorded two-stage baseline prior to Joint ExactLMM, log_distance*market_index, and stabilized time upgrades
TWO_STAGE_BASELINE_METRICS = {
    "rolling_all_rmse_ensemble": 42.522,
    "rolling_seen_rmse_ensemble": 40.460,
    "rolling_unseen_rmse_ensemble": 47.849,
    "spatial_8fold_unseen_rmse": 47.874,
    "oof_10fold_ensemble_rmse": 40.617,
}


def compute_naive_tree_rolling_rmse(
    raw_cal: pd.DataFrame,
    eval_clean_mask: np.ndarray,
    seed: int = 42,
) -> float:
    """Measure naive raw-doy LightGBM rolling RMSE to quantify temporal tree clamping."""
    rng = np.random.default_rng(seed)
    all_cities = sorted(raw_cal["pickup"].unique())
    unseen_cities = set(rng.choice(all_cities, size=8, replace=False))
    cleaner = CovariateCleaner.fit(raw_cal)
    cov = cleaner.transform(raw_cal, split_daily_from_self=True)
    cols = [
        "pickup_lat",
        "pickup_lon",
        "delivery_lat",
        "delivery_lon",
        "distance",
        "weight_clean",
        "mi_daily",
        "doy",
        "dow",
        "days_to_qend",
    ]

    def _feat(d: pd.DataFrame) -> pd.DataFrame:
        X = d[cols].copy()
        X["is_fb"] = (d["equipment"] == "Flatbed").astype(float)
        X["is_rf"] = (d["equipment"] == "Reefer").astype(float)
        return X

    rmses = []
    for train_months, val_months in [
        ([1, 2, 3, 4, 5, 6], [7, 8]),
        ([1, 2, 3, 4, 5, 6, 7], [8, 9]),
        ([1, 2, 3, 4, 5, 6, 7, 8], [9, 10]),
    ]:
        tr_sub = cov[
            cov["month"].isin(train_months)
            & eval_clean_mask
            & ~cov["pickup"].isin(unseen_cities)
            & ~cov["delivery"].isin(unseen_cities)
        ]
        va_sub = cov[cov["month"].isin(val_months) & eval_clean_mask]
        model = lgb.LGBMRegressor(
            n_estimators=400,
            learning_rate=0.05,
            num_leaves=31,
            random_state=seed,
            n_jobs=-1,
            verbose=-1,
        )
        model.fit(_feat(tr_sub), tr_sub["posted_rate"].to_numpy(dtype=float))
        preds = model.predict(_feat(va_sub))
        rmses.append(float(np.sqrt(np.mean((preds - va_sub["posted_rate"].to_numpy(dtype=float)) ** 2))))
    return float(np.mean(rmses))


def run_rolling_temporal_spatial_cv(
    raw: pd.DataFrame,
    eval_clean_mask: np.ndarray,
    profile: str = "standard",
    use_gpu: bool = True,
    include_nn: bool = True,
    seed: int = 42,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """Run 3 rolling forward holdouts paired with 8 unseen cities and LORO blend validation."""
    rng = np.random.default_rng(seed)
    all_cities = sorted(raw["pickup"].unique())
    unseen_cities = set(rng.choice(all_cities, size=8, replace=False))

    rolling_specs = [
        ("Roll1_JanJun_to_JulAug", [1, 2, 3, 4, 5, 6], [7, 8]),
        ("Roll2_JanJul_to_AugSep", [1, 2, 3, 4, 5, 6, 7], [8, 9]),
        ("Roll3_JanAug_to_SepOct", [1, 2, 3, 4, 5, 6, 7, 8], [9, 10]),
    ]

    split_cache = []
    for split_name, train_months, val_months in rolling_specs:
        print(f"\n=== {split_name} (8 Unseen Cities Held Out, profile={profile}) ===")
        tr_sub = raw[
            raw["month"].isin(train_months)
            & ~raw["pickup"].isin(unseen_cities)
            & ~raw["delivery"].isin(unseen_cities)
        ].copy()
        va_sub = raw[raw["month"].isin(val_months) & eval_clean_mask].copy().reset_index(drop=True)

        cleaner = CovariateCleaner.fit(tr_sub)
        tr_cov = prepare_target_columns(cleaner.transform(tr_sub, split_daily_from_self=True))
        tr_mask = compute_huber_clean_mask(tr_cov, threshold=0.25)
        tr_clean = tr_cov[tr_mask].copy().reset_index(drop=True)

        va_clean = prepare_target_columns(cleaner.transform(va_sub, split_daily_from_self=True))
        va_is_unseen = (
            va_clean["pickup"].isin(unseen_cities) | va_clean["delivery"].isin(unseen_cities)
        ).to_numpy()

        _, eval_logs, _ = fit_predict_all_families(
            tr_clean,
            [va_clean],
            n_folds=5,
            profile=profile,
            use_gpu=use_gpu,
            include_nn=include_nn,
            seed=seed,
        )

        y_va = va_clean["posted_rate"].to_numpy(dtype=float)
        d_va = va_clean["distance"].to_numpy(dtype=float)
        family_names = list(eval_logs.keys())
        eval_map_va = {k: eval_logs[k][0] for k in family_names}
        rate_mat = np.column_stack([np.exp(eval_map_va[k]) * d_va for k in family_names])

        split_cache.append(
            {
                "split": split_name,
                "family_names": family_names,
                "eval_map": eval_map_va,
                "rate_mat": rate_mat,
                "y_va": y_va,
                "d_va": d_va,
                "va_is_unseen": va_is_unseen,
            }
        )

    # Calibrate out-of-time + unseen-city optimal simplex blend via Leave-One-Roll-Out (LORO)
    family_names = split_cache[0]["family_names"]
    equal_w = {k: 1.0 / len(family_names) for k in family_names}

    # Global Rolling-validated blend weights (min_weight=0.02 preserves multi-family diversity)
    all_rates = np.vstack([c["rate_mat"] for c in split_cache])
    all_y = np.concatenate([c["y_va"] for c in split_cache])
    roll_opt_weights = optimize_simplex_weights(
        all_rates, all_y, family_names, min_weight=0.02, reg_l2_uniform=0.0
    )

    records = []
    for idx, c in enumerate(split_cache):
        other_rates = np.vstack([s["rate_mat"] for j, s in enumerate(split_cache) if j != idx])
        other_y = np.concatenate([s["y_va"] for j, s in enumerate(split_cache) if j != idx])
        loro_w = optimize_simplex_weights(
            other_rates, other_y, family_names, min_weight=0.02, reg_l2_uniform=0.0
        )

        d_va = c["d_va"]
        y_va = c["y_va"]
        va_is_unseen = c["va_is_unseen"]
        eval_map_va = c["eval_map"]

        candidates = {
            **{k: np.exp(eval_map_va[k]) * d_va for k in family_names},
            "Ensemble_Equal": blend_predictions_in_dollars(eval_map_va, equal_w, d_va),
            "Ensemble_RollPrior": blend_predictions_in_dollars(
                eval_map_va, ROLL_PRIOR_WEIGHTS, d_va
            ),
            "Ensemble_LORO": blend_predictions_in_dollars(eval_map_va, loro_w, d_va),
        }

        print(f"\n--- {c['split']} Summary ---")
        for m_name, preds in candidates.items():
            m_all = evaluate_predictions(y_va, preds)
            m_seen = evaluate_predictions(y_va[~va_is_unseen], preds[~va_is_unseen])
            m_unseen = evaluate_predictions(y_va[va_is_unseen], preds[va_is_unseen])
            print(
                f"  {m_name:22s} | ALL={m_all['rmse']:6.2f} | MAE={m_all['mae']:5.2f} "
                f"| Seen={m_seen['rmse']:6.2f} | Unseen={m_unseen['rmse']:6.2f}"
            )
            records.append(
                {
                    "split": c["split"],
                    "model": m_name,
                    "all_rmse": m_all["rmse"],
                    "all_mae": m_all["mae"],
                    "all_log_rmse": m_all["log_rmse"],
                    "seen_rmse": m_seen["rmse"],
                    "unseen_rmse": m_unseen["rmse"],
                    "n_val": len(y_va),
                    "unseen_pct": float(va_is_unseen.mean() * 100.0),
                }
            )

    return pd.DataFrame(records), roll_opt_weights


def run_spatial_group_kfold(clean_df: pd.DataFrame, seed: int = 42) -> float:
    """Evaluate 8-Fold Leave-8-Cities-Out RMSE across all 64 training cities (ExactLMM + smearing)."""
    cities = sorted(clean_df["pickup"].unique())
    rng = np.random.default_rng(seed)
    shuffled = rng.permutation(cities)
    fold_map = {c: i % 8 for i, c in enumerate(shuffled)}

    preds_all, trues_all = [], []
    for f_idx in range(8):
        va_mask = (clean_df["pickup"].map(fold_map) == f_idx) | (
            clean_df["delivery"].map(fold_map) == f_idx
        )
        tr_f = clean_df[~va_mask].copy().reset_index(drop=True)
        va_f = clean_df[va_mask].copy().reset_index(drop=True)

        basis = SemiParametricBasis.fit(tr_f)
        Xc_tr, Xs_tr = basis.transform(tr_f)
        Xc_va, Xs_va = basis.transform(va_f)
        X_tr = np.hstack([np.ones((len(tr_f), 1)) * 20.0, Xc_tr, Xs_tr])
        X_va = np.hstack([np.ones((len(va_f), 1)) * 20.0, Xc_va, Xs_va])
        y_tr = tr_f["log_rpm"].to_numpy(dtype=float)

        beta, u_tr, _ = solve_exact_lmm(
            X_tr,
            y_tr,
            tr_f,
            ridge_alpha=DEFAULT_RIDGE_ALPHA,
            lane_prior=DEFAULT_LANE_PRIOR,
            unpenalized_first_col=True,
            n_iters=15,
        )
        r_tr = y_tr - (X_tr @ beta + u_tr)
        smear = float(np.mean(np.exp(np.clip(r_tr, -0.5, 0.5))))
        pred_log = X_va @ beta
        preds_all.append(np.exp(pred_log) * smear * va_f["distance"].to_numpy(dtype=float))
        trues_all.append(va_f["posted_rate"].to_numpy(dtype=float))

    return float(evaluate_predictions(np.concatenate(trues_all), np.concatenate(preds_all))["rmse"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Run multi-axis temporal + unseen-city validation.")
    parser.add_argument(
        "--profile",
        choices=["standard", "40gb_gpu"],
        default="standard",
        help="Compute profile: 'standard' (local GPU+CPU) or '40gb_gpu' (8-seed CUDA + GPU CatBoost).",
    )
    parser.add_argument("--no-gpu", action="store_true", help="Force CPU execution across all learners.")
    parser.add_argument(
        "--skip-nn",
        action="store_true",
        help="Skip PyTorch GAMResNetV2 for fast CPU-only validation (<2 min).",
    )
    args = parser.parse_args()

    t0 = time.time()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw = add_calendar_features(pd.read_csv(ROOT_DIR / "train-test.csv"))
    cleaner_global = CovariateCleaner.fit(raw)
    raw_cov = prepare_target_columns(cleaner_global.transform(raw, split_daily_from_self=True))
    eval_clean_mask = compute_huber_clean_mask(raw_cov, threshold=0.25)
    n_clean = int(eval_clean_mask.sum())
    n_outliers = int((~eval_clean_mask).sum())
    print(
        f"Dataset loaded: {len(raw):,} rows | Huber clean={n_clean:,} | "
        f"Corrupted outliers={n_outliers} ({n_outliers / len(raw) * 100:.2f}%)"
    )

    rolling_df, roll_opt_weights = run_rolling_temporal_spatial_cv(
        raw,
        eval_clean_mask,
        profile=args.profile,
        use_gpu=not args.no_gpu,
        include_nn=not args.skip_nn,
    )
    summary_rolling = (
        rolling_df.groupby("model")[
            ["all_rmse", "all_mae", "seen_rmse", "unseen_rmse", "all_log_rmse"]
        ]
        .mean()
        .sort_values("all_rmse")
    )
    print("\n=== MEAN PERFORMANCE ACROSS 3 ROLLING TEMPORAL + UNSEEN-CITY SPLITS ===")
    print(summary_rolling.round(3).to_string())

    eq_row = summary_rolling.loc["Ensemble_Equal"]
    reweighted_clean_val_rmse = float(
        np.sqrt(0.8794 * (eq_row["seen_rmse"] ** 2) + 0.1206 * (eq_row["unseen_rmse"] ** 2))
    )
    naive_tree_rmse = compute_naive_tree_rolling_rmse(raw, eval_clean_mask)
    print(
        f"\nRe-weighted expected clean validation RMSE (87.94% Seen @ ${eq_row['seen_rmse']:.2f} "
        f"+ 12.06% Unseen @ ${eq_row['unseen_rmse']:.2f}): ${reweighted_clean_val_rmse:.2f}"
    )
    print(f"Naive raw-doy LightGBM rolling RMSE (temporal clamping baseline): ${naive_tree_rmse:.2f}")

    print("\nRoll-Validated Optimal Simplex Weights (min_weight=0.02):")
    for k, w in roll_opt_weights.items():
        print(f"  {k:22s}: {w:.4f}")

    clean_df = raw_cov[eval_clean_mask].copy().reset_index(drop=True)
    spatial_rmse = run_spatial_group_kfold(clean_df)
    print(
        f"\n=== 8-FOLD LEAVE-8-CITIES-OUT SPATIAL RMSE (ALL 64 CITIES) ===\n"
        f"  Final ExactLMM Spatial Potential: ${spatial_rmse:.3f} "
        f"(Two-Stage Baseline: ${TWO_STAGE_BASELINE_METRICS['spatial_8fold_unseen_rmse']:.3f})"
    )

    rolling_df.to_csv(REPORTS_DIR / "rolling_validation_metrics.csv", index=False)
    summary_rolling.to_csv(REPORTS_DIR / "rolling_validation_summary.csv")
    meta = {
        "profile": args.profile,
        "n_total_train": len(raw),
        "n_clean_train": n_clean,
        "n_corrupted_outliers": n_outliers,
        "rolling_unseen_pct_mean": float(rolling_df["unseen_pct"].mean()),
        "reweighted_clean_val_rmse": reweighted_clean_val_rmse,
        "naive_tree_rolling_rmse": naive_tree_rmse,
        "spatial_8fold_unseen_rmse": spatial_rmse,
        "roll_opt_weights": roll_opt_weights,
        "two_stage_baseline": TWO_STAGE_BASELINE_METRICS,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (REPORTS_DIR / "validation_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"\nSaved validation outputs to {REPORTS_DIR} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
