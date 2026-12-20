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


DEFAULT_CITY_PRIOR = float("inf")
DEFAULT_LANE_PRIOR = 2.0
DEFAULT_RIDGE_ALPHA = 1.0

# Equal weights across all 5 families: models agree within ~$0.03, so equal weighting
# eliminates simplex optimization variance across folds/splits.
ROLL_PRIOR_WEIGHTS = {
    "GAM_EB": 0.20,
    "LGBM_Smooth_EB": 0.20,
    "XGB_CUDA_EB": 0.20,
    "CatBoost_EB": 0.20,
    "PyTorch_GAMResNet_EB": 0.20,
}


@dataclass
class EmpiricalBayesEncoder:
    """Hierarchical Empirical Bayes shrinkage for directed lanes (and optional pooled cities).

    After `SemiParametricBasis` removes the smooth 2D spatial potential, ANOVA confirms zero
    residual city-level variance (`p = 0.88 / 0.99`), so `city_prior=inf` avoids absorbing
    directed-lane noise into city offsets while `lane_prior=2.0` shrinks directed-lane
    effects (`pickup->delivery`) cleanly toward `0.0` for unseen cities and unseen lanes.
    """

    city_prior: float = DEFAULT_CITY_PRIOR
    lane_prior: float = DEFAULT_LANE_PRIOR
    city_effects: dict[str, float] | None = None
    lane_effects: dict[str, float] | None = None

    def fit(self, df: pd.DataFrame, residuals: np.ndarray) -> "EmpiricalBayesEncoder":
        """Estimate shrunk city (if finite prior) and directed-lane effects."""
        res_arr = np.asarray(residuals, dtype=float)
        if np.isfinite(self.city_prior):
            res_series = pd.Series(res_arr)
            pickups = df["pickup"].to_numpy()
            deliveries = df["delivery"].to_numpy()
            city_sum = res_series.groupby(pickups).sum().add(
                res_series.groupby(deliveries).sum(), fill_value=0.0
            )
            city_cnt = df.groupby("pickup").size().add(df.groupby("delivery").size(), fill_value=0)
            ce = city_sum / (city_cnt + self.city_prior)
            self.city_effects = {str(k): float(v) for k, v in ce.items()}
            rem = (
                res_arr
                - df["pickup"].map(self.city_effects).fillna(0.0).to_numpy(dtype=float)
                - df["delivery"].map(self.city_effects).fillna(0.0).to_numpy(dtype=float)
            )
        else:
            self.city_effects = {}
            rem = res_arr

        lanes = (df["pickup"] + "->" + df["delivery"]).to_numpy()
        lane_agg = pd.Series(rem).groupby(lanes).agg(["sum", "count"])
        le = lane_agg["sum"] / (lane_agg["count"] + self.lane_prior)
        self.lane_effects = {str(k): float(v) for k, v in le.items()}
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        """Predict additive log_rpm city + directed-lane adjustments."""
        if self.city_effects is None or self.lane_effects is None:
            raise RuntimeError("EmpiricalBayesEncoder must be fit before calling predict.")
        lanes = df["pickup"] + "->" + df["delivery"]
        l_eff = lanes.map(self.lane_effects).fillna(0.0).to_numpy(dtype=float)
        if not self.city_effects:
            return l_eff
        p_eff = df["pickup"].map(self.city_effects).fillna(0.0).to_numpy(dtype=float)
        d_eff = df["delivery"].map(self.city_effects).fillna(0.0).to_numpy(dtype=float)
        return p_eff + d_eff + l_eff


def solve_exact_lmm(
    X: np.ndarray,
    y: np.ndarray,
    df: pd.DataFrame,
    ridge_alpha: float = DEFAULT_RIDGE_ALPHA,
    city_prior: float = DEFAULT_CITY_PRIOR,
    lane_prior: float = DEFAULT_LANE_PRIOR,
    unpenalized_first_col: bool = False,
    n_iters: int = 15,
) -> tuple[np.ndarray, np.ndarray, EmpiricalBayesEncoder]:
    """Jointly solve fixed-effect Ridge beta and Empirical Bayes lane/city random effects."""
    p = X.shape[1]
    pen = np.full(p, ridge_alpha, dtype=float)
    if unpenalized_first_col:
        pen[0] = 1e-6
    inv = np.linalg.solve(X.T @ X + np.diag(pen), X.T)
    u = np.zeros(len(y), dtype=float)
    eb = EmpiricalBayesEncoder(city_prior=city_prior, lane_prior=lane_prior)
    for _ in range(n_iters):
        beta = inv @ (y - u)
        eb.fit(df, y - X @ beta)
        u = eb.predict(df)
    beta = inv @ (y - u)
    return beta, u, eb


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
    include_nn: bool = True,
    seed: int = 42,
    ridge_alpha: float = DEFAULT_RIDGE_ALPHA,
    city_prior: float = DEFAULT_CITY_PRIOR,
    lane_prior: float = DEFAULT_LANE_PRIOR,
) -> tuple[dict[str, np.ndarray], dict[str, list[np.ndarray]], dict[str, float]]:
    """Train all model families with strict K-fold OOF residuals, EB shrinkage, and Duan smearing.

    Profiles
    --------
    standard : Balanced configuration (3-seed bagged PyTorch GAMResNetV2 + XGBoost + LGBM + CatBoost).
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

    # Stage 1: Joint Exact Linear Mixed Model (LMM) to isolate extrapolating f_time(X_core)
    # clean of random directed-lane variance.
    basis_full = SemiParametricBasis.fit(train_df)
    Xc_tr, Xs_tr = basis_full.transform(train_df)
    eval_parts = [basis_full.transform(edf) for edf in eval_dfs]
    Xc_evals = [p[0] for p in eval_parts]
    Xs_evals = [p[1] for p in eval_parts]

    ones_tr = np.ones((len(train_df), 1), dtype=float) * 20.0
    ones_evals = [np.ones((len(edf), 1), dtype=float) * 20.0 for edf in eval_dfs]
    X_joint_tr = np.hstack([ones_tr, Xc_tr, Xs_tr])
    beta_joint, _, _ = solve_exact_lmm(
        X_joint_tr,
        y_log,
        train_df,
        ridge_alpha=ridge_alpha,
        city_prior=city_prior,
        lane_prior=lane_prior,
        unpenalized_first_col=True,
        n_iters=15,
    )
    del X_joint_tr
    n_core = 1 + Xc_tr.shape[1]
    base_time_tr = np.hstack([ones_tr, Xc_tr]) @ beta_joint[:n_core]
    base_time_evals = [
        np.hstack([oe, xc]) @ beta_joint[:n_core] for oe, xc in zip(ones_evals, Xc_evals)
    ]
    y_det_tr = y_log - base_time_tr

    # Strict K-fold Stage-2 Joint LMM Static + Directed-Lane EB on detrended target
    oof_gam_s = np.zeros(len(train_df), dtype=float)
    oof_eb_lmm = np.zeros(len(train_df), dtype=float)
    eval_gam_s = [np.zeros(len(edf), dtype=float) for edf in eval_dfs]
    w_init_folds = np.zeros((n_folds, Xs_tr.shape[1]), dtype=float)
    for f_idx in range(n_folds):
        tr_idx = folds != f_idx
        va_idx = folds == f_idx
        beta_s, _, eb_fold = solve_exact_lmm(
            Xs_tr[tr_idx],
            y_det_tr[tr_idx],
            train_df.iloc[tr_idx],
            ridge_alpha=ridge_alpha,
            city_prior=city_prior,
            lane_prior=lane_prior,
            unpenalized_first_col=False,
            n_iters=12,
        )
        w_init_folds[f_idx] = beta_s
        oof_gam_s[va_idx] = Xs_tr[va_idx] @ beta_s
        oof_eb_lmm[va_idx] = eb_fold.predict(train_df.iloc[va_idx])
        for i, xs_e in enumerate(Xs_evals):
            eval_gam_s[i] += (xs_e @ beta_s) / n_folds

    eb_full = EmpiricalBayesEncoder(city_prior=city_prior, lane_prior=lane_prior).fit(
        train_df, y_det_tr - oof_gam_s
    )
    eval_eb_lmm = [eb_full.predict(edf) for edf in eval_dfs]

    # Clean LMM-detrended residual for downstream tree learners (zero lane leakage)
    res_after_gam = y_det_tr - oof_gam_s - oof_eb_lmm

    # Stationary residual covariates for tree/MLP learners
    X_tree_tr_df = make_static_tree_features(train_df)
    X_tree_eval_dfs = [make_static_tree_features(edf) for edf in eval_dfs]
    X_tree_tr = X_tree_tr_df.to_numpy(dtype=float)
    X_tree_evals = [df_t.to_numpy(dtype=float) for df_t in X_tree_eval_dfs]

    # 1. ExactLMM GAM + EB + Duan Smearing
    oof_gam_log, eval_gam_log = _apply_duan_smearing(
        y_log,
        base_time_tr + oof_gam_s + oof_eb_lmm,
        [bt + gs + eb for bt, gs, eb in zip(base_time_evals, eval_gam_s, eval_eb_lmm)],
    )

    # 2. LightGBM (early-stopped on internal 15% monitor) on clean LMM residuals + EB + Duan Smearing
    oof_lgb_res = np.zeros(len(train_df), dtype=float)
    eval_lgb_res = [np.zeros(len(edf), dtype=float) for edf in eval_dfs]
    rng_es = np.random.default_rng(seed)
    for s in range(gbdt_seeds):
        for f_idx in range(n_folds):
            tr_idx = np.where(folds != f_idx)[0]
            va_idx = np.where(folds == f_idx)[0]
            perm = rng_es.permutation(len(tr_idx))
            n_es = max(1, int(0.15 * len(tr_idx)))
            es_idx, fit_idx = tr_idx[perm[:n_es]], tr_idx[perm[n_es:]]

            lgb_model = lgb.LGBMRegressor(
                n_estimators=500,
                learning_rate=0.015,
                max_depth=3,
                num_leaves=7,
                min_child_samples=500,
                subsample=0.8,
                subsample_freq=1,
                colsample_bytree=0.8,
                reg_alpha=2.0,
                reg_lambda=50.0,
                random_state=seed + 100 * s + f_idx,
                n_jobs=-1,
                verbose=-1,
            )
            lgb_model.fit(
                X_tree_tr_df.iloc[fit_idx],
                res_after_gam[fit_idx],
                eval_set=[(X_tree_tr_df.iloc[es_idx], res_after_gam[es_idx])],
                callbacks=[lgb.early_stopping(stopping_rounds=25, verbose=False)],
            )
            oof_lgb_res[va_idx] += lgb_model.predict(X_tree_tr_df.iloc[va_idx]) / gbdt_seeds
            for i, xt_e in enumerate(X_tree_eval_dfs):
                eval_lgb_res[i] += lgb_model.predict(xt_e) / (n_folds * gbdt_seeds)

    oof_lgb_log, eval_lgb_log = _apply_duan_smearing(
        y_log,
        base_time_tr + oof_gam_s + oof_lgb_res + oof_eb_lmm,
        [
            bt + gs + lr + eb
            for bt, gs, lr, eb in zip(base_time_evals, eval_gam_s, eval_lgb_res, eval_eb_lmm)
        ],
    )

    # 3. XGBoost (CUDA isolated subprocess with early stopping) + EB + Duan Smearing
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

    oof_xgb_log, eval_xgb_log = _apply_duan_smearing(
        y_log,
        base_time_tr + oof_gam_s + oof_xgb_res + oof_eb_lmm,
        [
            bt + gs + xr + eb
            for bt, gs, xr, eb in zip(base_time_evals, eval_gam_s, eval_xgb_res, eval_eb_lmm)
        ],
    )

    # 4. CatBoost Oblivious Trees (early-stopped on internal 15% monitor) + EB + Duan Smearing
    oof_cb_res = np.zeros(len(train_df), dtype=float)
    eval_cb_res = [np.zeros(len(edf), dtype=float) for edf in eval_dfs]
    cb_task = "GPU" if (high_vram and use_gpu and _probe_catboost_gpu()) else "CPU"
    for s in range(gbdt_seeds):
        for f_idx in range(n_folds):
            tr_idx = np.where(folds != f_idx)[0]
            va_idx = np.where(folds == f_idx)[0]
            perm = rng_es.permutation(len(tr_idx))
            n_es = max(1, int(0.15 * len(tr_idx)))
            es_idx, fit_idx = tr_idx[perm[:n_es]], tr_idx[perm[n_es:]]

            cb_kwargs = dict(
                iterations=800 if cb_task == "GPU" else 500,
                learning_rate=0.015,
                depth=3,
                l2_leaf_reg=50.0,
                min_data_in_leaf=500,
                early_stopping_rounds=25,
                random_seed=seed + 100 * s + f_idx,
                allow_writing_files=False,
                verbose=0,
            )
            if cb_task == "GPU":
                cb_kwargs["task_type"] = "GPU"
            else:
                cb_kwargs["thread_count"] = -1

            cb_model = CatBoostRegressor(**cb_kwargs)
            cb_model.fit(
                X_tree_tr[fit_idx],
                res_after_gam[fit_idx],
                eval_set=(X_tree_tr[es_idx], res_after_gam[es_idx]),
                use_best_model=True,
            )

            oof_cb_res[va_idx] += cb_model.predict(X_tree_tr[va_idx]) / gbdt_seeds
            for i, xt in enumerate(X_tree_evals):
                eval_cb_res[i] += cb_model.predict(xt) / (n_folds * gbdt_seeds)

    oof_cb_log, eval_cb_log = _apply_duan_smearing(
        y_log,
        base_time_tr + oof_gam_s + oof_cb_res + oof_eb_lmm,
        [
            bt + gs + cr + eb
            for bt, gs, cr, eb in zip(base_time_evals, eval_gam_s, eval_cb_res, eval_eb_lmm)
        ],
    )

    oof_log_preds = {
        "GAM_EB": oof_gam_log,
        "LGBM_Smooth_EB": oof_lgb_log,
        "XGB_CUDA_EB": oof_xgb_log,
        "CatBoost_EB": oof_cb_log,
    }
    eval_log_preds = {
        "GAM_EB": eval_gam_log,
        "LGBM_Smooth_EB": eval_lgb_log,
        "XGB_CUDA_EB": eval_xgb_log,
        "CatBoost_EB": eval_cb_log,
    }

    if include_nn:
        # 5. PyTorch GAMResNetV2 anchored on ExactLMM static weights + OOF lane offset
        gc.collect()
        sc_mlp = StandardScaler().fit(X_tree_tr)
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp = Path(tmpdir)
            nn_in = tmp / "nn_in.npz"
            nn_out = tmp / "nn_out.npz"
            nn_payload = {
                "X_gam_tr": Xs_tr,
                "X_mlp_tr": sc_mlp.transform(X_tree_tr),
                "y_tr": y_det_tr - oof_eb_lmm,
                "base_tr": base_time_tr + oof_eb_lmm,
                "dist_tr": dist_tr,
                "y_rate_tr": y_rate,
                "folds": folds,
                "w_init_folds": w_init_folds,
                "use_gpu": np.array([1 if use_gpu else 0]),
                "high_vram": np.array([1 if high_vram else 0]),
                "n_seeds": np.array([nn_seeds]),
                "init_alpha": np.array([ridge_alpha]),
                "seed": np.array([seed]),
            }
            for i, (xs_e, xt_e) in enumerate(zip(Xs_evals, X_tree_evals)):
                nn_payload[f"X_gam_test_{i}"] = xs_e
                nn_payload[f"X_mlp_test_{i}"] = sc_mlp.transform(xt_e)
            np.savez(nn_in, **nn_payload)
            subprocess.run(
                [sys.executable, "-m", "src._gpu_workers", "nn", str(nn_in), str(nn_out)],
                check=True,
            )
            with np.load(nn_out) as nd:
                oof_nn_det = nd["oof"].copy()
                eval_nn_det = [nd[f"pred_{i}"].copy() for i in range(len(eval_dfs))]

        oof_nn_log, eval_nn_log = _apply_duan_smearing(
            y_log,
            base_time_tr + oof_nn_det + oof_eb_lmm,
            [bt + nr + eb for bt, nr, eb in zip(base_time_evals, eval_nn_det, eval_eb_lmm)],
        )
        oof_log_preds["PyTorch_GAMResNet_EB"] = oof_nn_log
        eval_log_preds["PyTorch_GAMResNet_EB"] = eval_nn_log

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
