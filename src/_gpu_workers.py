"""Isolated subprocess workers for CUDA-accelerated XGBoost and PyTorch neural ensembles."""

from __future__ import annotations

import gc
import os
import sys
import time

import numpy as np


def _run_xgb_worker(in_path: str, out_path: str) -> None:
    import xgboost as xgb

    with np.load(in_path) as d:
        X = d["X_tr"].copy()
        y = d["y_tr"].copy()
        test_keys = sorted(
            [k for k in d.files if k.startswith("X_test_")],
            key=lambda k: int(k.split("_")[-1]),
        )
        X_tests = [d[k].copy() for k in test_keys]
        folds = d["folds"].copy()
        use_gpu = bool(int(d["use_gpu"][0])) if "use_gpu" in d.files else True
        seed = int(d["seed"][0]) if "seed" in d.files else 42
        n_seeds = int(d["n_seeds"][0]) if "n_seeds" in d.files else 1
        high_vram = bool(int(d["high_vram"][0])) if "high_vram" in d.files else False

    device = "cpu"
    if use_gpu:
        try:
            import torch
            if torch.cuda.is_available():
                probe = xgb.XGBRegressor(
                    n_estimators=2, max_depth=2, tree_method="hist", device="cuda"
                )
                probe.fit(X[: min(64, len(X))], y[: min(64, len(y))])
                device = "cuda"
        except Exception:
            device = "cpu"

    n_folds = int(folds.max()) + 1
    oof = np.zeros(len(y), dtype=float)
    preds = [np.zeros(len(Xt), dtype=float) for Xt in X_tests]

    n_estimators = 600 if high_vram else 400
    lr = 0.012 if high_vram else 0.015

    t0 = time.time()
    rng = np.random.default_rng(seed)
    for s in range(n_seeds):
        for f in range(n_folds):
            tr_idx = np.where(folds != f)[0]
            va_idx = np.where(folds == f)[0]
            perm = rng.permutation(len(tr_idx))
            n_es = max(1, int(0.15 * len(tr_idx)))
            es_idx = tr_idx[perm[:n_es]]
            fit_idx = tr_idx[perm[n_es:]]

            model = xgb.XGBRegressor(
                n_estimators=n_estimators,
                learning_rate=lr,
                max_depth=3,
                min_child_weight=500,
                subsample=0.8,
                colsample_bytree=0.8,
                reg_alpha=2.0,
                reg_lambda=50.0,
                early_stopping_rounds=25,
                eval_metric="rmse",
                tree_method="hist",
                device=device,
                n_jobs=-1,
                random_state=seed + 100 * s + f,
            )
            model.fit(X[fit_idx], y[fit_idx], eval_set=[(X[es_idx], y[es_idx])], verbose=False)
            if device == "cuda":
                model.set_params(device="cpu")
            oof[va_idx] += model.predict(X[va_idx]) / n_seeds
            for i, Xt in enumerate(X_tests):
                preds[i] += model.predict(Xt) / (n_folds * n_seeds)

    payload = {"oof": oof, "device": np.array([device])}
    for i, p in enumerate(preds):
        payload[f"pred_{i}"] = p
    np.savez(out_path, **payload)
    print(f"  [XGBoost {device.upper()} {n_folds}x{n_seeds}s] done in {time.time() - t0:.1f}s")


def _select_torch_device(prefer_gpu: bool, high_vram: bool = False) -> "torch.device":
    import torch

    if prefer_gpu and torch.cuda.is_available():
        try:
            free_bytes, _ = torch.cuda.mem_get_info()
            min_gb = 6.0 if high_vram else 1.5
            if free_bytes >= min_gb * (1024**3):
                probe = torch.zeros((16, 16), device="cuda") @ torch.zeros((16, 16), device="cuda")
                del probe
                return torch.device("cuda")
        except Exception:
            pass
    return torch.device("cpu")


def _run_nn_worker(in_path: str, out_path: str) -> None:
    import torch
    import torch.nn as nn

    torch.set_num_threads(min(4, os.cpu_count() or 4))
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass

    with np.load(in_path) as d:
        X_gam_tr_np = d["X_gam_tr"].astype(np.float32)
        X_mlp_tr_np = d["X_mlp_tr"].astype(np.float32)
        y_tr_np = d["y_tr"].astype(np.float32)
        base_tr_np = d["base_tr"].astype(np.float32)
        dist_tr_np = d["dist_tr"].astype(np.float32)
        y_rate_tr_np = d["y_rate_tr"].astype(np.float32)
        folds = d["folds"].copy()
        prefer_gpu = bool(int(d["use_gpu"][0])) if "use_gpu" in d.files else True
        high_vram = bool(int(d["high_vram"][0])) if "high_vram" in d.files else False
        seed = int(d["seed"][0]) if "seed" in d.files else 42
        n_seeds = int(d["n_seeds"][0]) if "n_seeds" in d.files else 3
        init_alpha = float(d["init_alpha"][0]) if "init_alpha" in d.files else 1.0
        w_init_folds = d["w_init_folds"].copy() if "w_init_folds" in d.files else None

        test_keys = sorted(
            [k for k in d.files if k.startswith("X_gam_test_")],
            key=lambda k: int(k.split("_")[-1]),
        )
        X_gam_tests = [torch.from_numpy(d[k].astype(np.float32).copy()) for k in test_keys]
        X_mlp_tests = [
            torch.from_numpy(d[k.replace("X_gam_test_", "X_mlp_test_")].astype(np.float32).copy())
            for k in test_keys
        ]

    device = _select_torch_device(prefer_gpu, high_vram=high_vram)
    n_folds = int(folds.max()) + 1
    oof = np.zeros(len(y_tr_np), dtype=float)
    preds = [np.zeros(len(xg), dtype=float) for xg in X_gam_tests]

    class GAMResNetV2(nn.Module):
        def __init__(self, d_gam: int, d_mlp: int, wide: bool = False) -> None:
            super().__init__()
            self.gam_lin = nn.Linear(d_gam, 1)
            h1, h2 = (128, 64) if wide else (64, 32)
            layers: list[nn.Module] = [
                nn.Linear(d_mlp, h1),
                nn.LayerNorm(h1),
                nn.SiLU(),
                nn.Dropout(0.35),
                nn.Linear(h1, h2),
                nn.LayerNorm(h2),
                nn.SiLU(),
                nn.Dropout(0.25),
            ]
            if wide:
                layers.extend([nn.Linear(h2, 32), nn.LayerNorm(32), nn.SiLU(), nn.Dropout(0.20)])
                layers.append(nn.Linear(32, 1))
            else:
                layers.append(nn.Linear(h2, 1))
            self.mlp = nn.Sequential(*layers)
            nn.init.zeros_(self.mlp[-1].weight)
            nn.init.zeros_(self.mlp[-1].bias)

        def forward(self, xg: torch.Tensor, xn: torch.Tensor) -> torch.Tensor:
            return self.gam_lin(xg).squeeze(-1) + self.mlp(xn).squeeze(-1)

    t0 = time.time()
    X_gam_tr_t = torch.from_numpy(X_gam_tr_np)
    X_mlp_tr_t = torch.from_numpy(X_mlp_tr_np)
    y_tr_t = torch.from_numpy(y_tr_np)
    base_tr_t = torch.from_numpy(base_tr_np)
    dist_tr_t = torch.from_numpy(dist_tr_np)
    y_rate_tr_t = torch.from_numpy(y_rate_tr_np)

    batch_size = 512
    epochs = 20 if high_vram else 16

    for s in range(n_seeds):
        use_wide = high_vram and (s % 2 == 1)
        for f in range(n_folds):
            tr_mask = folds != f
            va_mask = folds == f

            if w_init_folds is not None:
                w_init = w_init_folds[f]
            else:
                Xg_fold = X_gam_tr_np[tr_mask].astype(np.float64)
                yg_fold = y_tr_np[tr_mask].astype(np.float64)
                XtX = Xg_fold.T @ Xg_fold + init_alpha * np.eye(Xg_fold.shape[1])
                w_init = np.linalg.solve(XtX, Xg_fold.T @ yg_fold)
                del Xg_fold, yg_fold, XtX

            torch.manual_seed(seed + 100 * s + f)
            model = GAMResNetV2(X_gam_tr_np.shape[1], X_mlp_tr_np.shape[1], wide=use_wide).to(
                device
            )
            with torch.no_grad():
                model.gam_lin.weight.copy_(
                    torch.tensor(w_init, dtype=torch.float32, device=device).unsqueeze(0)
                )
                model.gam_lin.bias.zero_()

            opt = torch.optim.AdamW(
                [
                    {"params": model.gam_lin.parameters(), "lr": 2e-4, "weight_decay": 1e-2},
                    {"params": model.mlp.parameters(), "lr": 5e-4, "weight_decay": 5e-2},
                ]
            )
            sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-5)

            xg_tr_f = X_gam_tr_t[tr_mask].to(device)
            xm_tr_f = X_mlp_tr_t[tr_mask].to(device)
            y_tr_f = y_tr_t[tr_mask].to(device)
            b_tr_f = base_tr_t[tr_mask].to(device)
            d_tr_f = dist_tr_t[tr_mask].to(device)
            yr_tr_f = y_rate_tr_t[tr_mask].to(device)
            n_tr_f = xg_tr_f.shape[0]

            gen = torch.Generator().manual_seed(seed + 1000 * s + f)
            for _ in range(epochs):
                model.train()
                perm = torch.randperm(n_tr_f, generator=gen)
                for start in range(0, n_tr_f, batch_size):
                    idx = perm[start : start + batch_size]
                    opt.zero_grad(set_to_none=True)
                    p_det = model(xg_tr_f[idx], xm_tr_f[idx])
                    p_rate = torch.exp(torch.clamp(b_tr_f[idx] + p_det, -2.0, 4.0)) * d_tr_f[idx]
                    loss = torch.mean(((p_rate - yr_tr_f[idx]) / 1000.0) ** 2) + 0.2 * torch.mean(
                        (p_det - y_tr_f[idx]) ** 2
                    )
                    loss.backward()
                    opt.step()
                sched.step()

            model.eval()
            with torch.no_grad():
                oof[va_mask] += (
                    model(X_gam_tr_t[va_mask].to(device), X_mlp_tr_t[va_mask].to(device))
                    .cpu()
                    .numpy()
                    / n_seeds
                )
                for i, (xg_t, xm_t) in enumerate(zip(X_gam_tests, X_mlp_tests)):
                    preds[i] += (
                        model(xg_t.to(device), xm_t.to(device)).cpu().numpy() / (n_folds * n_seeds)
                    )

            del model, opt, sched, xg_tr_f, xm_tr_f, y_tr_f, b_tr_f, d_tr_f, yr_tr_f
            gc.collect()

    payload = {"oof": oof, "device": np.array([str(device)])}
    for i, p in enumerate(preds):
        payload[f"pred_{i}"] = p
    np.savez(out_path, **payload)
    print(
        f"  [PyTorch GAMResNetV2 {str(device).upper()} {n_folds}x{n_seeds}s] done in {time.time() - t0:.1f}s"
    )


def main() -> None:
    mode = sys.argv[1]
    in_path = sys.argv[2]
    out_path = sys.argv[3]
    os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 4))
    if mode == "xgb":
        _run_xgb_worker(in_path, out_path)
    elif mode == "nn":
        _run_nn_worker(in_path, out_path)
    else:
        raise ValueError(f"Unknown worker mode: {mode}")


if __name__ == "__main__":
    main()
