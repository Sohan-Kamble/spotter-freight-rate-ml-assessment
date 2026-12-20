"""Train 10-fold 5-family semi-parametric V2 ensemble and generate assessment predictions."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src.cleaning import (
    CovariateCleaner,
    compute_huber_clean_mask,
    prepare_target_columns,
)
from src.models import (
    ROLL_PRIOR_WEIGHTS,
    blend_predictions_in_dollars,
    evaluate_predictions,
    fit_predict_all_families,
)


ROOT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT_DIR / "reports"


def main() -> None:
    parser = argparse.ArgumentParser(description="Train full 10-fold ensemble and generate predictions.")
    parser.add_argument(
        "--profile",
        choices=["standard", "40gb_gpu"],
        default="standard",
        help="Compute profile: 'standard' (3-seed bagged NN + CUDA XGB) or '40gb_gpu' (8-seed CUDA + GPU CatBoost).",
    )
    parser.add_argument("--no-gpu", action="store_true", help="Force CPU execution across all learners.")
    parser.add_argument(
        "--skip-nn",
        action="store_true",
        help="Skip PyTorch GAMResNetV2 for fast CPU-only training (<45s).",
    )
    args = parser.parse_args()

    t0 = time.time()
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_train = pd.read_csv(ROOT_DIR / "train-test.csv")
    raw_val = pd.read_csv(ROOT_DIR / "validation.csv")
    raw_dec = pd.read_csv(ROOT_DIR / "december-chart-inputs.csv")
    val_template = pd.read_csv(ROOT_DIR / "validation-predictions-template.csv")

    # Covariate cleaner uses training inputs + validation covariates (no targets)
    # so December chart inputs accurately receive observed Dec daily market_index.
    cleaner = CovariateCleaner.fit(raw_train, reference_mi_dfs=[raw_val])
    train_cov = prepare_target_columns(cleaner.transform(raw_train, split_daily_from_self=True))
    val_clean = cleaner.transform(raw_val, split_daily_from_self=True)
    dec_clean = cleaner.transform(raw_dec, split_daily_from_self=False)

    clean_mask = compute_huber_clean_mask(train_cov, threshold=0.25)
    clean_train = train_cov[clean_mask].copy().reset_index(drop=True)
    print(
        f"Training equal-weight 5-family ensemble (profile={args.profile}, include_nn={not args.skip_nn}) on {len(clean_train):,} clean loads "
        f"(filtered {int((~clean_mask).sum())} corrupted rate outliers)."
    )

    oof_logs, eval_logs, oof_opt_weights = fit_predict_all_families(
        clean_train,
        [val_clean, dec_clean],
        n_folds=10,
        profile=args.profile,
        use_gpu=not args.no_gpu,
        include_nn=not args.skip_nn,
        seed=42,
    )

    # Load Roll-Validated weights from validation_metadata.json for diagnostic comparison
    meta_path = REPORTS_DIR / "validation_metadata.json"
    if meta_path.is_file():
        val_meta = json.loads(meta_path.read_text(encoding="utf-8"))
        roll_weights = val_meta.get("roll_opt_weights", dict(ROLL_PRIOR_WEIGHTS))
    else:
        roll_weights = dict(ROLL_PRIOR_WEIGHTS)

    y_tr = clean_train["posted_rate"].to_numpy(dtype=float)
    d_tr = clean_train["distance"].to_numpy(dtype=float)
    family_names = list(oof_logs.keys())

    # All model families agree within ~$0.03 on both Rolling and OOF CV, so equal weights
    # eliminate unstable simplex optimization noise while preserving 5-family diversity.
    blend_weights = {k: 1.0 / len(family_names) for k in family_names}

    print("\n=== 10-FOLD CLEAN OOF PERFORMANCE (EXACT-LMM + LD*MI + STABILIZED TIME) ===")
    oof_rows = []
    for name in family_names:
        m = evaluate_predictions(y_tr, np.exp(oof_logs[name]) * d_tr)
        print(
            f"  {name:22s} | RMSE=${m['rmse']:.3f} | MAE=${m['mae']:.3f} "
            f"| logRMSE={m['log_rmse']:.5f} | MAPE={m['mape_pct']:.3f}%"
        )
        oof_rows.append({"model": name, "weight": blend_weights[name], **m})

    oof_blend = blend_predictions_in_dollars(oof_logs, blend_weights, d_tr)
    m_blend = evaluate_predictions(y_tr, oof_blend)
    print(
        f"  {'Ensemble_Equal':22s} | RMSE=${m_blend['rmse']:.3f} | MAE=${m_blend['mae']:.3f} "
        f"| logRMSE={m_blend['log_rmse']:.5f} | MAPE={m_blend['mape_pct']:.3f}%"
    )
    oof_rows.append({"model": "Ensemble_Equal", "weight": 1.0, **m_blend})
    pd.DataFrame(oof_rows).to_csv(REPORTS_DIR / "final_oof_metrics.csv", index=False)

    print("\nFinal Equal Blend Weights (vs noisy Roll/OOF simplex):")
    for k, w in blend_weights.items():
        print(f"  {k:22s}: {w:.4f} (roll_opt={roll_weights.get(k, 0.0):.4f}, random_oof_opt={oof_opt_weights[k]:.4f})")

    d_val = val_clean["distance"].to_numpy(dtype=float)
    d_dec = dec_clean["distance"].to_numpy(dtype=float)

    val_map = {k: eval_logs[k][0] for k in family_names}
    dec_map = {k: eval_logs[k][1] for k in family_names}

    val_pred_rates = blend_predictions_in_dollars(val_map, blend_weights, d_val)
    dec_pred_rates = blend_predictions_in_dollars(dec_map, blend_weights, d_dec)

    pred_lookup = dict(zip(raw_val["load_id"].astype(str), val_pred_rates))
    val_out = val_template[["load_id"]].copy()
    val_out["predicted_rate"] = val_out["load_id"].astype(str).map(pred_lookup).astype(float)
    val_out.to_csv(ROOT_DIR / "validation_predictions.csv", index=False)

    dec_out = raw_dec[
        ["pickup", "delivery", "distance", "equipment", "weight", "date", "predicted_rate"]
    ].copy()
    dec_out["predicted_rate"] = dec_pred_rates.astype(float)
    dec_out.to_csv(ROOT_DIR / "december_predictions.csv", index=False)

    np.savez(
        REPORTS_DIR / "oof_diagnostics.npz",
        y_true=y_tr,
        y_pred=oof_blend,
        distance=d_tr,
        month=clean_train["month"].to_numpy(),
        equipment=clean_train["equipment"].to_numpy().astype(str),
        val_pred=val_pred_rates,
        val_dist=d_val,
    )
    summary_meta = {
        "profile": args.profile,
        "n_clean_train": len(clean_train),
        "n_validation": len(val_out),
        "val_pred_min": float(np.min(val_pred_rates)),
        "val_pred_mean": float(np.mean(val_pred_rates)),
        "val_pred_max": float(np.max(val_pred_rates)),
        "dec_pred_min": float(np.min(dec_pred_rates)),
        "dec_pred_mean": float(np.mean(dec_pred_rates)),
        "dec_pred_max": float(np.max(dec_pred_rates)),
        "final_blend_weights": blend_weights,
        "roll_opt_weights": roll_weights,
        "pure_oof_weights": oof_opt_weights,
        "oof_ensemble_rmse": m_blend["rmse"],
        "oof_ensemble_mae": m_blend["mae"],
        "oof_ensemble_log_rmse": m_blend["log_rmse"],
        "oof_ensemble_mape_pct": m_blend["mape_pct"],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    (REPORTS_DIR / "train_predict_summary.json").write_text(
        json.dumps(summary_meta, indent=2), encoding="utf-8"
    )
    print(f"\nWrote validation_predictions.csv and december_predictions.csv in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
