"""Model families, Empirical Bayes city/lane shrinkage, Duan smearing, and 5-family ensemble."""

from __future__ import annotations

import gc
import subprocess
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import lightgbm as lgb
import numpy as np
import pandas as pd
from catboost import CatBoostRegressor
from scipy.optimize import minimize
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, root_mean_squared_error
from sklearn.model_selection import KFold
from sklearn.preprocessing import StandardScaler

from src.features import SemiParametricBasis, make_static_tree_features


DEFAULT_CITY_PRIOR = 100.0
DEFAULT_LANE_PRIOR = 2.0
DEFAULT_RIDGE_ALPHA = 0.75

# Prior weights calibrated for temporal + unseen-city generalization when validate() metadata isn't used
ROLL_PRIOR_WEIGHTS = {
    "GAM_EB": 0.15,
    "LGBM_Smooth_EB": 0.05,
    "XGB_CUDA_EB": 0.10,
    "CatBoost_EB": 0.15,
    "PyTorch_GAMResNet_EB": 0.55,
}


@dataclass
class EmpiricalBayesEncoder:
    """Hierarchical pooled-city plus directed-lane Empirical Bayes shrinkage.

    1. Pools origin + destination residuals per city toward 0 with prior strength `city_prior`.
       Because `SemiParametricBasis` (`sigma=1.0` RBF) already explains >99% of city-level
       spatial variance, `city_prior=100.0` prevents absorbing directed-lane noise into city offsets.
    2. Shrinks residual directed lane bias (`pickup->delivery`) toward 0 with `lane_prior=2.0`.
    Unseen cities and unseen lanes cleanly shrink to `0.0`.
    """

    city_prior: float = DEFAULT_CITY_PRIOR
    lane_prior: float = DEFAULT_LANE_PRIOR
    city_effects: dict[str, float] | None = None
    lane_effects: dict[str, float] | None = None

    def fit(self, df: pd.DataFrame, residuals: np.ndarray) -> "EmpiricalBayesEncoder":
        """Estimate shrunk city and directed-lane effects from training residuals."""
        res_series = pd.Series(np.asarray(residuals, dtype=float))
        pickups = df["pickup"].to_numpy()
        deliveries = df["delivery"].to_numpy()

        city_sum = res_series.groupby(pickups).sum().add(
            res_series.groupby(deliveries).sum(), fill_value=0.0
        )
        city_cnt = df.groupby("pickup").size().add(df.groupby("delivery").size(), fill_value=0)
        ce = city_sum / (city_cnt + self.city_prior)
        self.city_effects = {str(k): float(v) for k, v in ce.items()}

        rem = (
            np.asarray(residuals, dtype=float)
            - df["pickup"].map(self.city_effects).fillna(0.0).to_numpy(dtype=float)
            - df["delivery"].map(self.city_effects).fillna(0.0).to_numpy(dtype=float)
        )
        lanes = (df["pickup"] + "->" + df["delivery"]).to_numpy()
        lane_agg = pd.Series(rem).groupby(lanes).agg(["sum", "count"])
        le = lane_agg["sum"] / (lane_agg["count"] + self.lane_prior)
        self.lane_effects = {str(k): float(v) for k, v in le.items()}
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict additive log_rpm city + directed-lane adjustments."""
        if self.city_effects is None or self.lane_effects is None:
            raise RuntimeError("EmpiricalBayesEncoder must be fit before calling predict.")
        p_eff = df["pickup"].map(self.city_effects).fillna(0.0).to_numpy(dtype=float)
        d_eff = df["delivery"].map(self.city_effects).fillna(0.0).to_numpy(dtype=float)
        lanes = df["pickup"] + "->" + df["delivery"]
        l_eff = lanes.map(self.lane_effects).fillna(0.0).to_numpy(dtype=float)
        return p_eff + d_eff + l_eff


def _oof_and_eval_eb(
    train_df: pd.DataFrame,
    oof_raw_residuals: np.ndarray,
    eval_dfs: Sequence[pd.DataFrame],
    folds: np.ndarray,
    city_prior: float = DEFAULT_CITY_PRIOR,
    lane_prior: float = DEFAULT_LANE_PRIOR,
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Compute leak-free fold-strict OOF EB adjustments and full-train eval EB adjustments."""
    n_folds = int(folds.max()) + 1
    oof_eb = np.zeros(len(train_df), dtype=float)
    for f in range(n_folds):
        tr_idx = folds != f
        va_idx = folds == f
        eb_fold = EmpiricalBayesEncoder(city_prior=city_prior, lane_prior=lane_prior).fit(
            train_df.iloc[tr_idx], oof_raw_residuals[tr_idx]
        )
        oof_eb[va_idx] = eb_fold.predict(train_df.iloc[va_idx])

    eb_full = EmpiricalBayesEncoder(city_prior=city_prior, lane_prior=lane_prior).fit(
        train_df, oof_raw_residuals
    )
    eval_ebs = [eb_full.predict(edf) for edf in eval_dfs]
    return oof_eb, eval_ebs


def _apply_duan_smearing(
    y_log: np.ndarray,
    oof_log: np.ndarray,
    eval_logs: list[np.ndarray],
) -> tuple[np.ndarray, list[np.ndarray]]:
    """Apply strict OOF Duan smearing bias correction E[exp(eps)] to log-space models."""
    smear_shift = float(np.log(np.mean(np.exp(np.clip(y_log - oof_log, -0.5, 0.5)))))
    return oof_log + smear_shift, [el + smear_shift for el in eval_logs]


def optimize_simplex_weights(
    rate_matrix: np.ndarray,
    y_rate: np.ndarray,
    names: list[str],
    min_weight: float = 0.0,
    reg_l2_uniform: float = 0.0,
) -> dict[str, float]:
    """Find non-negative sum-to-1 Dollar-RMSE optimal blend weights."""
    k = len(names)
    u = np.full(k, 1.0 / k)

    def obj(w: np.ndarray) -> float:
        blend = rate_matrix @ w
        mse = float(np.mean((blend - y_rate) ** 2))
        if reg_l2_uniform > 0.0:
            mse += reg_l2_uniform * float(np.sum((w - u) ** 2))
        return mse

    opt = minimize(
        obj,
        x0=u,
        bounds=[(min_weight, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
    )
    w_opt = np.clip(opt.x, min_weight, 1.0)
    w_opt /= np.sum(w_opt)
    return {name: float(w) for name, w in zip(names, w_opt)}


def _probe_catboost_gpu() -> bool:
    """Safely check CatBoost GPU in a subprocess so C++ SIGABRT cannot crash training."""
    probe_code = (
        "import numpy as np; from catboost import CatBoostRegressor; "
        "CatBoostRegressor(iterations=4, task_type='GPU', verbose=0, allow_writing_files=False)"
        ".fit(np.random.randn(64, 4), np.random.randn(64))"
    )
    res = subprocess.run(
        [sys.executable, "-c", probe_code],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
        check=False,
    )
    return res.returncode == 0


def fit_predict_all_families(
    train_df: pd.DataFrame,
    eval_dfs: Sequence[pd.DataFrame],
    n_folds: int = 5,
    profile: str = "standard",
    use_gpu: bool = True,
    seed: int = 42,
    ridge_alpha: float = DEFAULT_RIDGE_ALPHA,
    city_prior: float = DEFAULT_CITY_PRIOR,
    lane_prior: float = DEFAULT_LANE_PRIOR,
) -> tuple[dict[str, np.ndarray], dict[str, list[np.ndarray]], dict[str, float]]:
    """Train all 5 model families with strict K-fold OOF residuals, EB shrinkage, and Duan smearing.

    Profiles
    --------
    standard : Balanced configuration (3-seed bagged PyTorch GAMResNetV2 + RTX/CUDA XGBoost + LGBM/CatBoost).
    40gb_gpu : High-VRAM multi-architecture mode (8-seed CUDA GAMResNetV2 narrow/wide + GPU CatBoost + 3-seed CUDA XGBoost + 3-seed LightGBM).
    """
    high_vram = profile == "40gb_gpu"
    nn_seeds = 8 if high_vram else 3
    gbdt_seeds = 3 if high_vram else 1

    y_log = train_df["log_rpm"].to_numpy(dtype=float)
    y_rate = train_df["posted_rate"].to_numpy(dtype=float)
    dist_tr = train_df["distance"].to_numpy(dtype=float)

    kf = KFold(n_splits=n_folds, shuffle=True, random_state=seed)
    folds = np.zeros(len(train_df), dtype=int)
    for f_idx, (_, va_idx) in enumerate(kf.split(train_df)):
        folds[va_idx] = f_idx

    # Stage 1: Joint Semi-Parametric GAM to isolate smooth extrapolating f_time(X_core)
    basis_full = SemiParametricBasis.fit(train_df)
    Xc_tr, Xs_tr = basis_full.transform(train_df)
    eval_parts = [basis_full.transform(edf) for edf in eval_dfs]
    Xc_evals = [p[0] for p in eval_parts]
    Xs_evals = [p[1] for p in eval_parts]

    X_joint_tr = np.hstack([Xc_tr, Xs_tr])
    reg_joint = Ridge(alpha=ridge_alpha).fit(X_joint_tr, y_log)
    del X_joint_tr
    n_core = Xc_tr.shape[1]
    base_time_tr = Xc_tr @ reg_joint.coef_[:n_core] + reg_joint.intercept_
    base_time_evals = [xc @ reg_joint.coef_[:n_core] + reg_joint.intercept_ for xc in Xc_evals]
    y_det_tr = y_log - base_time_tr

    # Strict K-fold Stage-2 GAM Static on detrended target
    oof_gam_s = np.zeros(len(train_df), dtype=float)
    eval_gam_s = [np.zeros(len(edf), dtype=float) for edf in eval_dfs]
    for f_idx in range(n_folds):
        tr_idx = folds != f_idx
        va_idx = folds == f_idx
        rs = Ridge(alpha=ridge_alpha).fit(Xs_tr[tr_idx], y_det_tr[tr_idx])
        oof_gam_s[va_idx] = rs.predict(Xs_tr[va_idx])
        for i, xs_e in enumerate(Xs_evals):
            eval_gam_s[i] += rs.predict(xs_e) / n_folds

    res_after_gam = y_det_tr - oof_gam_s

    # Stationary residual covariates for tree/MLP learners
    X_tree_tr_df = make_static_tree_features(train_df)
    X_tree_eval_dfs = [make_static_tree_features(edf) for edf in eval_dfs]
    X_tree_tr = X_tree_tr_df.to_numpy(dtype=float)
    X_tree_evals = [df_t.to_numpy(dtype=float) for df_t in X_tree_eval_dfs]

    # 1. GAM + EB + Duan Smearing
    oof_eb_gam, eval_eb_gam = _oof_and_eval_eb(
        train_df, res_after_gam, eval_dfs, folds, city_prior=city_prior, lane_prior=lane_prior
    )
    oof_gam_log, eval_gam_log = _apply_duan_smearing(
        y_log,
        base_time_tr + oof_gam_s + oof_eb_gam,
        [bt + gs + eb for bt, gs, eb in zip(base_time_evals, eval_gam_s, eval_eb_gam)],
    )

    # 2. LightGBM Linear-Tree on OOF static residuals + EB + Duan Smearing
    oof_lgb_res = np.zeros(len(train_df), dtype=float)
    eval_lgb_res = [np.zeros(len(edf), dtype=float) for edf in eval_dfs]
    for s in range(gbdt_seeds):
        for f_idx in range(n_folds):
            tr_idx = folds != f_idx
            va_idx = folds == f_idx
            lgb_model = lgb.LGBMRegressor(
                n_estimators=260,
                learning_rate=0.02,
                max_depth=4,
                num_leaves=15,
                min_child_samples=500,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=2.0,
                reg_lambda=25.0,
                random_state=seed + 100 * s + f_idx,
                n_jobs=-1,
                verbose=-1,
            )
            lgb_model.fit(X_tree_tr_df.iloc[tr_idx], res_after_gam[tr_idx])
            oof_lgb_res[va_idx] += lgb_model.predict(X_tree_tr_df.iloc[va_idx]) / gbdt_seeds
            for i, xt_e in enumerate(X_tree_eval_dfs):
                eval_lgb_res[i] += lgb_model.predict(xt_e) / (n_folds * gbdt_seeds)

    oof_eb_lgb, eval_eb_lgb = _oof_and_eval_eb(
        train_df,
        res_after_gam - oof_lgb_res,
        eval_dfs,
        folds,
        city_prior=city_prior,
        lane_prior=lane_prior,
    )
    oof_lgb_log, eval_lgb_log = _apply_duan_smearing(
        y_log,
        base_time_tr + oof_gam_s + oof_lgb_res + oof_eb_lgb,
        [
            bt + gs + lr + eb
            for bt, gs, lr, eb in zip(base_time_evals, eval_gam_s, eval_lgb_res, eval_eb_lgb)
        ],
    )

    # 3. XGBoost (CUDA isolated subprocess with automatic CPU fallback) + EB + Duan Smearing
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        xgb_in = tmp / "xgb_in.npz"
        xgb_out = tmp / "xgb_out.npz"
        xgb_payload = {
            "X_tr": X_tree_tr,
            "y_tr": res_after_gam,
            "folds": folds,
            "use_gpu": np.array([1 if use_gpu else 0]),
            "high_vram": np.array([1 if high_vram else 0]),
            "n_seeds": np.array([gbdt_seeds]),
            "seed": np.array([seed]),
        }
        for i, xt in enumerate(X_tree_evals):
            xgb_payload[f"X_test_{i}"] = xt
        np.savez(xgb_in, **xgb_payload)
        subprocess.run(
            [sys.executable, "-m", "src._gpu_workers", "xgb", str(xgb_in), str(xgb_out)],
            check=True,
        )
        with np.load(xgb_out) as xd:
            oof_xgb_res = xd["oof"].copy()
            eval_xgb_res = [xd[f"pred_{i}"].copy() for i in range(len(eval_dfs))]

    oof_eb_xgb, eval_eb_xgb = _oof_and_eval_eb(
        train_df,
        res_after_gam - oof_xgb_res,
        eval_dfs,
        folds,
        city_prior=city_prior,
        lane_prior=lane_prior,
    )
    oof_xgb_log, eval_xgb_log = _apply_duan_smearing(
        y_log,
        base_time_tr + oof_gam_s + oof_xgb_res + oof_eb_xgb,
        [
            bt + gs + xr + eb
            for bt, gs, xr, eb in zip(base_time_evals, eval_gam_s, eval_xgb_res, eval_eb_xgb)
        ],
    )

    # 4. CatBoost Oblivious Trees (GPU in 40gb_gpu profile when probe passes, else 32-core CPU)
    oof_cb_res = np.zeros(len(train_df), dtype=float)
    eval_cb_res = [np.zeros(len(edf), dtype=float) for edf in eval_dfs]
    cb_task = "GPU" if (high_vram and use_gpu and _probe_catboost_gpu()) else "CPU"
    for s in range(gbdt_seeds):
        for f_idx in range(n_folds):
            tr_idx = folds != f_idx
            va_idx = folds == f_idx
            cb_kwargs = dict(
                iterations=900 if cb_task == "GPU" else 500,
                learning_rate=0.02 if cb_task == "GPU" else 0.025,
                depth=4,
                l2_leaf_reg=30.0,
                min_data_in_leaf=450,
                random_seed=seed + 100 * s + f_idx,
                allow_writing_files=False,
                verbose=0,
            )
            if cb_task == "GPU":
                cb_kwargs["task_type"] = "GPU"
            else:
                cb_kwargs["thread_count"] = -1

            cb_model = CatBoostRegressor(**cb_kwargs)
            cb_model.fit(X_tree_tr[tr_idx], res_after_gam[tr_idx])

            oof_cb_res[va_idx] += cb_model.predict(X_tree_tr[va_idx]) / gbdt_seeds
            for i, xt in enumerate(X_tree_evals):
                eval_cb_res[i] += cb_model.predict(xt) / (n_folds * gbdt_seeds)

    oof_eb_cb, eval_eb_cb = _oof_and_eval_eb(
        train_df,
        res_after_gam - oof_cb_res,
        eval_dfs,
        folds,
        city_prior=city_prior,
        lane_prior=lane_prior,
    )
    oof_cb_log, eval_cb_log = _apply_duan_smearing(
        y_log,
        base_time_tr + oof_gam_s + oof_cb_res + oof_eb_cb,
        [
            bt + gs + cr + eb
            for bt, gs, cr, eb in zip(base_time_evals, eval_gam_s, eval_cb_res, eval_eb_cb)
        ],
    )

    # 5. PyTorch GAMResNetV2 (Multi-Seed Bagged Dollar-MSE Ensemble) + EB
    gc.collect()
    sc_gam = StandardScaler().fit(Xs_tr)
    sc_mlp = StandardScaler().fit(X_tree_tr)
    with tempfile.TemporaryDirectory() as tmpdir:
        tmp = Path(tmpdir)
        nn_in = tmp / "nn_in.npz"
        nn_out = tmp / "nn_out.npz"
        nn_payload = {
            "X_gam_tr": sc_gam.transform(Xs_tr),
            "X_mlp_tr": sc_mlp.transform(X_tree_tr),
            "y_tr": y_det_tr,
            "base_tr": base_time_tr,
            "dist_tr": dist_tr,
            "y_rate_tr": y_rate,
            "folds": folds,
            "use_gpu": np.array([1 if use_gpu else 0]),
            "high_vram": np.array([1 if high_vram else 0]),
            "n_seeds": np.array([nn_seeds]),
            "init_alpha": np.array([1.0]),
            "seed": np.array([seed]),
        }
        for i, (xs_e, xt_e) in enumerate(zip(Xs_evals, X_tree_evals)):
            nn_payload[f"X_gam_test_{i}"] = sc_gam.transform(xs_e)
            nn_payload[f"X_mlp_test_{i}"] = sc_mlp.transform(xt_e)
        np.savez(nn_in, **nn_payload)
        subprocess.run(
            [sys.executable, "-m", "src._gpu_workers", "nn", str(nn_in), str(nn_out)],
            check=True,
        )
        with np.load(nn_out) as nd:
            oof_nn_det = nd["oof"].copy()
            eval_nn_det = [nd[f"pred_{i}"].copy() for i in range(len(eval_dfs))]

    oof_eb_nn, eval_eb_nn = _oof_and_eval_eb(
        train_df,
        y_det_tr - oof_nn_det,
        eval_dfs,
        folds,
        city_prior=city_prior,
        lane_prior=lane_prior,
    )
    oof_nn_log = base_time_tr + oof_nn_det + oof_eb_nn
    eval_nn_log = [bt + nr + eb for bt, nr, eb in zip(base_time_evals, eval_nn_det, eval_eb_nn)]

    oof_log_preds = {
        "GAM_EB": oof_gam_log,
        "LGBM_Smooth_EB": oof_lgb_log,
        "XGB_CUDA_EB": oof_xgb_log,
        "CatBoost_EB": oof_cb_log,
        "PyTorch_GAMResNet_EB": oof_nn_log,
    }
    eval_log_preds = {
        "GAM_EB": eval_gam_log,
        "LGBM_Smooth_EB": eval_lgb_log,
        "XGB_CUDA_EB": eval_xgb_log,
        "CatBoost_EB": eval_cb_log,
        "PyTorch_GAMResNet_EB": eval_nn_log,
    }

    names = list(oof_log_preds.keys())
    oof_rate_matrix = np.column_stack([np.exp(oof_log_preds[k]) * dist_tr for k in names])
    weights = optimize_simplex_weights(oof_rate_matrix, y_rate, names)
    return oof_log_preds, eval_log_preds, weights


def blend_predictions_in_dollars(
    log_preds_by_model: dict[str, np.ndarray],
    weights: dict[str, float],
    distances: np.ndarray,
) -> np.ndarray:
    """Combine diverse family predictions cleanly in Dollar space."""
    total = np.zeros_like(distances, dtype=float)
    for name, w in weights.items():
        if w > 0.0:
            total += w * (np.exp(log_preds_by_model[name]) * distances)
    return total


def evaluate_predictions(y_true_rate: np.ndarray, pred_rate: np.ndarray) -> dict[str, float]:
    """Compute standard Dollar-rate and log-RPM regression metrics."""
    rmse = float(root_mean_squared_error(y_true_rate, pred_rate))
    mae = float(mean_absolute_error(y_true_rate, pred_rate))
    log_rmse = float(np.sqrt(np.mean((np.log(y_true_rate) - np.log(pred_rate)) ** 2)))
    mape = float(np.mean(np.abs(y_true_rate - pred_rate) / y_true_rate) * 100.0)
    return {"rmse": rmse, "mae": mae, "log_rmse": log_rmse, "mape_pct": mape}
