"""Generate diagnostic figures and the formatted PDF assessment report."""

from __future__ import annotations

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pymupdf
from sklearn.preprocessing import SplineTransformer

from src.cleaning import (
    CovariateCleaner,
    add_calendar_features,
    compute_huber_clean_mask,
    prepare_target_columns,
)
from src.features import _geo_basis
from src.models import solve_exact_lmm
from src.validate import compute_naive_tree_rolling_rmse


ROOT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT_DIR / "reports"
SCORER_DIR = ROOT_DIR / "scorer_results"


def build_split_design_figure(roll_unseen_pct: float, out_path: Path) -> None:
    """Create timeline + spatial holdout diagram illustrating train, validation, and rolling splits."""
    fig, ax = plt.subplots(figsize=(11.5, 2.75), dpi=150, facecolor="white")
    teal = "#064A56"
    steel = "#4B86B4"
    amber = "#D97706"
    slate = "#CBD5E1"

    rows = [
        ("Dataset Split", [(0, 10, teal, "train-test.csv (48,000 rows, 64 cities)"), (10, 2, amber, "validation.csv\n(12k, 72 cities)")]),
        ("Roll 1", [(0, 6, steel, "Train Jan–Jun (56 cities)"), (6, 2, amber, "Holdout Jul–Aug")]),
        ("Roll 2", [(0, 7, steel, "Train Jan–Jul (56 cities)"), (7, 2, amber, "Holdout Aug–Sep")]),
        ("Roll 3", [(0, 8, steel, "Train Jan–Aug (56 cities)"), (8, 2, amber, "Holdout Sep–Oct")]),
    ]

    for idx, (label, segs) in enumerate(rows):
        y = len(rows) - 1 - idx
        if idx > 0:
            ax.barh(y, 12, left=0, height=0.52, color=slate, alpha=0.25, edgecolor="none")
        for start, width, col, txt in segs:
            ax.barh(y, width, left=start, height=0.54, color=col, edgecolor="white", linewidth=1.2)
            ax.text(
                start + width / 2.0,
                y,
                txt,
                ha="center",
                va="center",
                color="white",
                fontsize=7.3 if width == 2 else 7.8,
                fontweight="bold",
            )
        ax.text(-0.2, y, label, ha="right", va="center", fontsize=8.8, fontweight="bold", color="#1E293B")

    # Mark December chart evaluation window cleanly above the top bar
    ax.plot([11.0, 12.0], [3.40, 3.40], color="#0F172A", linewidth=1.5)
    ax.text(11.5, 3.48, "Dec 1–31 chart", ha="center", va="bottom", fontsize=7.3, fontweight="bold", color="#0F172A")

    months = ["Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec"]
    ax.set_xlim(0, 12)
    ax.set_ylim(-0.6, 4.15)
    ax.set_xticks(np.arange(12) + 0.5)
    ax.set_xticklabels(months, fontsize=8.5)
    ax.set_yticks([])
    ax.spines[["top", "right", "left"]].set_visible(False)
    ax.spines["bottom"].set_color("#94A3B8")
    ax.set_title(
        f"Temporal + Spatial Validation Timeline (Rolling Holdouts: 8/64 Cities Held Out ≈ {roll_unseen_pct:.1f}% Unseen Loads vs. 12.06% in Validation)",
        fontsize=10.2,
        fontweight="bold",
        loc="left",
        pad=8,
    )

    legend_handles = [
        mpatches.Patch(color=teal, label="Full Train (Jan–Oct, 64 cities)"),
        mpatches.Patch(color=steel, label="Rolling Train (56 seen cities)"),
        mpatches.Patch(color=amber, label="Forward Holdout / Validation (incl. 8 unseen cities)"),
    ]
    ax.legend(handles=legend_handles, frameon=False, fontsize=7.8, loc="lower right", ncol=3, bbox_to_anchor=(1.0, -0.32))
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_data_quality_figure(raw_train: pd.DataFrame, clean_mask: np.ndarray, out_path: Path) -> None:
    """Create 3-panel EDA diagnostic chart documenting quote regimes, target outliers, and QE surge."""
    df = raw_train.copy()
    df["rpm"] = df["posted_rate"] / df["distance"]

    fig, axes = plt.subplots(1, 3, figsize=(13.8, 3.9), dpi=150, facecolor="white")
    teal = "#064A56"
    coral = "#C84B31"
    amber = "#D97706"
    slate = "#64748B"

    months = list(range(1, 11))
    corrs = [
        float(df.loc[(df["month"] == m) & clean_mask, ["quote_signal", "rpm"]].dropna().corr().iloc[0, 1])
        for m in months
    ]
    colors = [teal if c > 0.5 else (coral if c < -0.5 else slate) for c in corrs]
    axes[0].bar(months, corrs, color=colors, edgecolor="none", width=0.68)
    axes[0].axhline(0.0, color="#1E293B", linewidth=0.9)
    axes[0].axvspan(10.5, 12.6, color="#E2E8F0", alpha=0.65)
    axes[0].text(11.55, 0.08, "Val\n(Noise)", ha="center", va="bottom", fontsize=8, color="#334155")
    axes[0].set_xticks(list(range(1, 13)))
    axes[0].set_ylim(-1.15, 1.15)
    axes[0].set_title("A. quote_signal Regime Reversal", fontsize=11, fontweight="bold", loc="left")
    axes[0].set_xlabel("Month (2025)")
    axes[0].set_ylabel("Corr(quote_signal, rate/mile)")
    axes[0].spines[["top", "right"]].set_visible(False)

    rng = np.random.default_rng(7)
    clean_idx = rng.choice(np.where(clean_mask)[0], size=min(4000, int(clean_mask.sum())), replace=False)
    out_idx = np.where(~clean_mask)[0]
    axes[1].scatter(
        df["distance"].to_numpy()[clean_idx],
        df["rpm"].to_numpy()[clean_idx],
        s=5,
        alpha=0.28,
        color=teal,
        label=f"Clean ({int(clean_mask.sum()):,})",
    )
    axes[1].scatter(
        df["distance"].to_numpy()[out_idx],
        df["rpm"].to_numpy()[out_idx],
        s=11,
        alpha=0.75,
        color=coral,
        label=f"Outliers ({len(out_idx):,}, {len(out_idx)/len(df)*100:.2f}%)",
    )
    axes[1].set_yscale("log")
    axes[1].set_title("B. Target Corruptions & Distance Curve", fontsize=11, fontweight="bold", loc="left")
    axes[1].set_xlabel("Distance (miles)")
    axes[1].set_ylabel("Posted Rate / Mile (log scale)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    axes[1].spines[["top", "right"]].set_visible(False)

    clean_df = df.loc[clean_mask].copy()
    eq_colors = {"Dry Van": teal, "Reefer": amber, "Flatbed": coral}
    for eq, col in eq_colors.items():
        sub = clean_df[clean_df["equipment"] == eq]
        grp = sub[sub["days_to_qend"] <= 45].groupby("days_to_qend")["rpm"].apply(lambda s: np.log(s).mean())
        base = float(np.log(sub[(sub["days_to_qend"] >= 35) & (sub["days_to_qend"] <= 55)]["rpm"]).mean())
        lift_pct = (np.exp(grp - base) - 1.0) * 100.0
        axes[2].plot(lift_pct.index, lift_pct.values, color=col, linewidth=2.0, label=eq)
    axes[2].invert_xaxis()
    axes[2].axhline(0.0, color="#94A3B8", linestyle="--", linewidth=0.8)
    axes[2].set_title("C. Quarter-End Rate Surge by Equipment", fontsize=11, fontweight="bold", loc="left")
    axes[2].set_xlabel("Days Remaining in Quarter (45 -> 0)")
    axes[2].set_ylabel("Rate Lift vs. Mid-Quarter (%)")
    axes[2].legend(frameon=False, fontsize=8, loc="upper left")
    axes[2].spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_validation_figure(
    summary_rolling: pd.DataFrame,
    oof_npz_path: Path,
    out_path: Path,
) -> None:
    """Create 2-panel validation benchmark and homoscedastic error diagnostic chart."""
    fig, axes = plt.subplots(1, 2, figsize=(11.8, 4.0), dpi=150, facecolor="white")
    teal = "#064A56"
    steel = "#4B86B4"
    amber = "#D97706"

    ordered = [
        "GAM_EB",
        "LGBM_Smooth_EB",
        "XGB_CUDA_EB",
        "CatBoost_EB",
        "PyTorch_GAMResNet_EB",
        "Ensemble_Equal",
    ]
    sub = summary_rolling.loc[[m for m in ordered if m in summary_rolling.index]]
    labels = [
        m.replace("_EB", "")
        .replace("LGBM_Smooth", "LGBM")
        .replace("PyTorch_GAMResNet", "PyTorch NN")
        .replace("Ensemble_Equal", "Equal Blend")
        for m in sub.index
    ]
    x = np.arange(len(labels))
    w = 0.27
    axes[0].bar(x - w, sub["seen_rmse"], width=w, color=steel, label="Seen Cities (~73.8%)")
    axes[0].bar(x, sub["all_rmse"], width=w, color=teal, label="Overall Holdout")
    axes[0].bar(x + w, sub["unseen_rmse"], width=w, color=amber, label="Unseen Cities (~26.2%)")
    for xi, val in zip(x, sub["all_rmse"]):
        axes[0].text(xi, val + 0.35, f"${val:.2f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=18, ha="right", fontsize=8.5)
    axes[0].set_ylim(34, max(sub["unseen_rmse"].max() + 2.2, 50.5))
    axes[0].set_title("A. Rolling Temporal + Unseen-City Holdout RMSE", fontsize=11, fontweight="bold", loc="left", pad=22)
    axes[0].set_ylabel("Dollar RMSE ($)")
    axes[0].legend(frameon=False, fontsize=8, loc="lower left", bbox_to_anchor=(0.0, 1.01), ncol=3)
    axes[0].grid(axis="y", color="#E2E8F0", linewidth=0.7)
    axes[0].spines[["top", "right"]].set_visible(False)

    with np.load(oof_npz_path) as d:
        y_true = d["y_true"]
        y_pred = d["y_pred"]
        dist = d["distance"]

    rel_pct = (y_pred / y_true - 1.0) * 100.0
    bins = np.quantile(dist, np.linspace(0, 1, 11))
    centers, p10, med, p90 = [], [], [], []
    for i in range(10):
        mask = (dist >= bins[i]) & (dist <= bins[i + 1] if i == 9 else dist < bins[i + 1])
        centers.append(float(np.median(dist[mask])))
        p10.append(float(np.percentile(rel_pct[mask], 10)))
        med.append(float(np.median(rel_pct[mask])))
        p90.append(float(np.percentile(rel_pct[mask], 90)))

    axes[1].fill_between(centers, p10, p90, color=teal, alpha=0.14, label="10th–90th Percentile Error")
    axes[1].plot(centers, med, color=teal, marker="o", linewidth=2.2, markersize=4.5, label="Median Relative Error (%)")
    axes[1].axhline(0.0, color="#1E293B", linestyle="--", linewidth=0.9)
    axes[1].set_ylim(-3.2, 3.2)
    axes[1].set_title("B. 10-Fold OOF Error Calibration vs. Distance", fontsize=11, fontweight="bold", loc="left")
    axes[1].set_xlabel("Haul Distance (miles, decile medians)")
    axes[1].set_ylabel("Relative Prediction Error (%)")
    axes[1].legend(frameon=False, fontsize=8, loc="upper right")
    axes[1].grid(axis="y", color="#E2E8F0", linewidth=0.7)
    axes[1].spines[["top", "right"]].set_visible(False)

    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)


def build_december_sensitivity_figure(
    raw_train: pd.DataFrame,
    raw_val: pd.DataFrame,
    raw_dec: pd.DataFrame,
    out_path: Path,
) -> dict[str, dict[str, float]]:
    """Refit ExactLMM across 5 temporal extrapolation bases and plot December sensitivity."""
    cleaner = CovariateCleaner.fit(raw_train, reference_mi_dfs=[raw_val])
    train_cov = prepare_target_columns(cleaner.transform(raw_train, split_daily_from_self=True))
    clean = train_cov[compute_huber_clean_mask(train_cov, threshold=0.25)].copy().reset_index(drop=True)
    val_clean = cleaner.transform(raw_val, split_daily_from_self=True)
    dec_clean = cleaner.transform(raw_dec, split_daily_from_self=False)

    logd_tr = np.log(clean["distance"].to_numpy(dtype=float))[:, None]
    w_tr = (clean["weight_clean"].to_numpy(dtype=float) / 10_000.0)[:, None]
    dq_tr = np.minimum(clean["days_to_qend"].to_numpy(dtype=float), 45.0)[:, None]
    sp_d = SplineTransformer(n_knots=16, degree=3, include_bias=False).fit(logd_tr)
    sp_w = SplineTransformer(n_knots=10, degree=3, include_bias=False).fit(w_tr)
    sp_q = SplineTransformer(n_knots=6, degree=3, include_bias=False).fit(dq_tr)

    def make_design(df: pd.DataFrame, mode: str) -> np.ndarray:
        dist = df["distance"].to_numpy(dtype=float)
        ld = np.log(dist)[:, None]
        invd = (1.0 / dist)[:, None]
        ws = (df["weight_clean"].to_numpy(dtype=float) / 10_000.0)[:, None]
        w_isna = df["weight_isna"].to_numpy(dtype=float)[:, None]
        is_fb = (df["equipment"] == "Flatbed").to_numpy(dtype=float)[:, None]
        is_rf = (df["equipment"] == "Reefer").to_numpy(dtype=float)[:, None]
        t = (df["doy"].to_numpy(dtype=float) / 365.0)[:, None]
        th = 2.0 * np.pi * t
        q_b = sp_q.transform(np.minimum(df["days_to_qend"].to_numpy(dtype=float), 45.0)[:, None])
        mi_d = df["mi_daily"].to_numpy(dtype=float)[:, None]
        mi_w = df["mi_within"].to_numpy(dtype=float)[:, None]
        dow_arr = df["dow"].to_numpy()
        dow_cols = [(dow_arr == i).astype(float)[:, None] for i in range(6)]
        if mode == "t_t2_harm1":
            t_cols = [t, (t**2) / np.sqrt(10.0), np.sin(th), np.cos(th)]
        elif mode == "t_harm1":
            t_cols = [t, np.sin(th), np.cos(th)]
        elif mode == "t_harm1_harm2":
            t_cols = [t, np.sin(th), np.cos(th), np.sin(2 * th) / np.sqrt(10.0), np.cos(2 * th) / np.sqrt(10.0)]
        elif mode == "t_t2":
            t_cols = [t, (t**2) / np.sqrt(10.0)]
        elif mode == "t_only":
            t_cols = [t]
        else:
            raise ValueError(mode)
        Xc = np.hstack(
            [is_fb, is_rf, mi_d, mi_w, (mi_d - 1.08) * (ld - 6.8), *t_cols, q_b, q_b * is_fb, q_b * is_rf, *dow_cols]
        ) * 20.0
        gp = _geo_basis(df["pickup_lat"].to_numpy(dtype=float), df["pickup_lon"].to_numpy(dtype=float), poly_deg=1)
        gd = _geo_basis(df["delivery_lat"].to_numpy(dtype=float), df["delivery_lon"].to_numpy(dtype=float), poly_deg=1)
        Xg = (gp + gd) / np.sqrt(0.50)
        Sd = sp_d.transform(ld)
        Sw = sp_w.transform(ws)
        X_int = np.hstack([(ld - 6.8) * is_fb, (ld - 6.8) * is_rf, (ws - 3.14) * is_fb, (ws - 3.14) * is_rf])
        Xsn = np.hstack([Sd, invd * 100.0, Sw, w_isna, X_int]) / np.sqrt(0.75)
        return np.hstack([np.ones((len(df), 1)) * 20.0, Xc, Xsn, Xg])

    y_tr = clean["log_rpm"].to_numpy(dtype=float)
    specs = [
        ("t_t2_harm1", "Final: t + t² + harm1"),
        ("t_harm1", "t + harm1 (no t²)"),
        ("t_harm1_harm2", "t + harm1 + harm2"),
        ("t_t2", "t + t² (no harm)"),
        ("t_only", "t only (no harm)"),
    ]
    dec_curves: dict[str, np.ndarray] = {}
    val_preds: dict[str, np.ndarray] = {}
    stats_out: dict[str, dict[str, float]] = {}

    for mode, _ in specs:
        Xtr = make_design(clean, mode)
        Xval = make_design(val_clean, mode)
        Xdec = make_design(dec_clean, mode)
        beta, u, eb = solve_exact_lmm(
            Xtr, y_tr, clean, ridge_alpha=1.0, lane_prior=2.0, unpenalized_first_col=True, n_iters=15
        )
        smear = float(np.mean(np.exp(np.clip(y_tr - Xtr @ beta - u, -0.5, 0.5))))
        dec_curves[mode] = np.exp(Xdec @ beta + eb.predict(dec_clean)) * smear * dec_clean["distance"].to_numpy(dtype=float)
        val_preds[mode] = np.exp(Xval @ beta + eb.predict(val_clean)) * smear * val_clean["distance"].to_numpy(dtype=float)

    ref_dec = dec_curves["t_t2_harm1"]
    ref_val = val_preds["t_t2_harm1"]
    for mode, label in specs:
        p_d = dec_curves[mode]
        p_v = val_preds[mode]
        stats_out[mode] = {
            "label": label,
            "dec1": float(p_d[0]),
            "dec31": float(p_d[-1]),
            "dec_mean": float(p_d.mean()),
            "dec_diff_pct": float(((p_d / ref_dec) - 1.0).mean() * 100.0),
            "dec31_diff_pct": float((p_d[-1] / ref_dec[-1] - 1.0) * 100.0),
            "val_diff_pct": float(((p_v / ref_val) - 1.0).mean() * 100.0),
        }

    dates = pd.to_datetime(dec_clean["date_str"])
    fig, ax = plt.subplots(figsize=(10.5, 3.4), dpi=150, facecolor="white")
    all_mat = np.vstack([dec_curves[m] for m, _ in specs])
    harm_mat = np.vstack([dec_curves[m] for m in ["t_t2_harm1", "t_harm1", "t_harm1_harm2"]])
    ax.fill_between(dates, all_mat.min(axis=0), all_mat.max(axis=0), color="#94A3B8", alpha=0.22, label="Full 5-basis spread (incl. no-harmonic)")
    ax.fill_between(dates, harm_mat.min(axis=0), harm_mat.max(axis=0), color="#064A56", alpha=0.18, label="Harmonic-basis band (±0.45%)")
    ax.plot(dates, dec_curves["t_t2_harm1"], color="#064A56", linewidth=2.4, label="Final: t + t² + harm1")
    ax.plot(dates, dec_curves["t_harm1"], color="#4B86B4", linewidth=1.6, linestyle="--", label="t + harm1 (no t²)")
    ax.plot(dates, dec_curves["t_harm1_harm2"], color="#D97706", linewidth=1.5, linestyle=":", label="t + harm1 + harm2")
    ax.set_title("December 2025 Extrapolation Sensitivity Across Time-Basis Specifications", fontsize=11, fontweight="bold", loc="left")
    ax.set_ylabel("Predicted Rate ($)")
    ax.grid(axis="y", color="#E2E8F0", linewidth=0.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.tick_params(axis="x", rotation=25)
    ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=2)
    fig.tight_layout()
    fig.savefig(out_path, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    return stats_out


def generate_pdf_report(
    html_body: str,
    pdf_path: Path,
    archive_dir: Path,
) -> None:
    """Render structured HTML + CSS report cleanly to multi-page PDF and deflate-compress."""
    raw_pdf = pdf_path.with_suffix(".raw.pdf")
    story = pymupdf.Story(html=html_body, archive=pymupdf.Archive(str(archive_dir)))
    writer = pymupdf.DocumentWriter(str(raw_pdf))
    mediabox = pymupdf.paper_rect("letter")
    margin = 40.0
    where = pymupdf.Rect(margin, margin, mediabox.width - margin, mediabox.height - margin)

    more = True
    while more:
        device = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(device, None)
        writer.end_page()
    writer.close()
    del writer, story

    raw_bytes = raw_pdf.read_bytes()
    with pymupdf.open(stream=raw_bytes, filetype="pdf") as doc:
        doc.save(str(pdf_path), deflate=True, garbage=4, clean=True)
    raw_pdf.unlink(missing_ok=True)


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_train = add_calendar_features(pd.read_csv(ROOT_DIR / "train-test.csv"))
    raw_val = pd.read_csv(ROOT_DIR / "validation.csv")
    raw_dec = pd.read_csv(ROOT_DIR / "december-chart-inputs.csv")

    cleaner = CovariateCleaner.fit(raw_train)
    train_cov = prepare_target_columns(cleaner.transform(raw_train, split_daily_from_self=True))
    clean_mask = compute_huber_clean_mask(train_cov, threshold=0.25)

    rolling_df = pd.read_csv(REPORTS_DIR / "rolling_validation_metrics.csv")
    summary_rolling = pd.read_csv(REPORTS_DIR / "rolling_validation_summary.csv", index_col=0)
    final_oof = pd.read_csv(REPORTS_DIR / "final_oof_metrics.csv")
    val_meta = json.loads((REPORTS_DIR / "validation_metadata.json").read_text(encoding="utf-8"))
    train_meta = json.loads((REPORTS_DIR / "train_predict_summary.json").read_text(encoding="utf-8"))
    dec_df = pd.read_csv(ROOT_DIR / "december_predictions.csv")

    roll_unseen_pct = float(rolling_df["unseen_pct"].mean())
    naive_tree_rmse = float(
        val_meta.get("naive_tree_rolling_rmse")
        or compute_naive_tree_rolling_rmse(raw_train, clean_mask)
    )

    fig0_path = REPORTS_DIR / "fig0_split_design.png"
    fig1_path = REPORTS_DIR / "fig1_data_quality_and_dgp.png"
    fig2_path = REPORTS_DIR / "fig2_validation_and_residuals.png"
    fig3_path = REPORTS_DIR / "fig3_december_sensitivity.png"
    dec_chart_path = SCORER_DIR / "candidate_december.png"

    build_split_design_figure(roll_unseen_pct, fig0_path)
    build_data_quality_figure(raw_train, clean_mask, fig1_path)
    build_validation_figure(summary_rolling, REPORTS_DIR / "oof_diagnostics.npz", fig2_path)
    sens_stats = build_december_sensitivity_figure(raw_train, raw_val, raw_dec, fig3_path)

    ens_roll_key = "Ensemble_Equal" if "Ensemble_Equal" in summary_rolling.index else summary_rolling.index[0]
    ens_roll = summary_rolling.loc[ens_roll_key]
    ens_oof_mask = final_oof["model"].astype(str).str.startswith("Ensemble_")
    ens_oof = final_oof.loc[ens_oof_mask].iloc[0] if ens_oof_mask.any() else final_oof.iloc[-1]

    base_metrics = val_meta.get("two_stage_baseline", val_meta.get("v2_baseline", {}))
    base_roll_all = float(base_metrics.get("rolling_all_rmse_ensemble", 42.522))
    base_roll_seen = float(base_metrics.get("rolling_seen_rmse_ensemble", 40.460))
    base_roll_unseen = float(base_metrics.get("rolling_unseen_rmse_ensemble", 47.849))
    base_spatial = float(base_metrics.get("spatial_8fold_unseen_rmse", 47.874))
    base_oof = float(base_metrics.get("oof_10fold_ensemble_rmse", 40.617))

    reweighted_clean_val_rmse = float(
        np.sqrt(0.8794 * (float(ens_roll["seen_rmse"]) ** 2) + 0.1206 * (float(ens_roll["unseen_rmse"]) ** 2))
    )

    roll_family_rows = summary_rolling.loc[
        [m for m in ["GAM_EB", "LGBM_Smooth_EB", "XGB_CUDA_EB", "CatBoost_EB", "PyTorch_GAMResNet_EB"] if m in summary_rolling.index]
    ]
    roll_spread = float(roll_family_rows["all_rmse"].max() - roll_family_rows["all_rmse"].min())
    oof_family_rows = final_oof[~final_oof["model"].astype(str).str.startswith("Ensemble_")]
    oof_spread = float(oof_family_rows["rmse"].max() - oof_family_rows["rmse"].min())

    sens_harm = sens_stats["t_harm1"]
    sens_harm2 = sens_stats["t_harm1_harm2"]

    html_doc = f"""
    <html>
    <head>
    <style>
      body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #1E293B; font-size: 9.3pt; line-height: 1.38; }}
      h1 {{ color: #064A56; font-size: 17.5pt; margin-bottom: 2pt; border-bottom: 2px solid #064A56; padding-bottom: 5pt; }}
      .subtitle {{ color: #475569; font-size: 9.6pt; margin-top: 2pt; margin-bottom: 9pt; }}
      h2 {{ color: #064A56; font-size: 11.8pt; margin-top: 11pt; margin-bottom: 4pt; border-left: 4px solid #064A56; padding-left: 7pt; }}
      p {{ margin: 4pt 0 5pt 0; }}
      ul, ol {{ margin: 3pt 0 5pt 16pt; padding: 0; }}
      li {{ margin-bottom: 2.2pt; }}
      .callout {{ background: #F1F5F9; border-left: 3.5px solid #064A56; padding: 7pt 10pt; margin: 6pt 0; font-size: 8.9pt; }}
      table {{ width: 100%; border-collapse: collapse; margin: 6pt 0 8pt 0; font-size: 8.5pt; }}
      th {{ background: #064A56; color: #FFFFFF; text-align: left; padding: 4pt 6pt; }}
      td {{ border-bottom: 1px solid #CBD5E1; padding: 3.5pt 6pt; }}
      img {{ width: 100%; height: auto; margin: 4pt 0; border: 1px solid #E2E8F0; }}
      .caption {{ font-size: 8.0pt; color: #475569; margin-bottom: 5pt; }}
      .page-break {{ page-break-before: always; }}
    </style>
    </head>
    <body>
      <h1>Spotter Freight Rate Prediction — Engineering Report</h1>
      <div class="subtitle">Candidate Submission | Validation Design, Forensic Data Cleaning &amp; Joint-LMM 5-Family Ensemble</div>

      <div class="callout">
        <b>Executive Summary:</b>
        <ul style="margin:3pt 0 0 15pt;">
          <li><b>Split &amp; Validation Design:</b> Training covers Jan–Oct 2025 (64 cities) and validation covers Nov–Dec 2025 (72 cities, including 8 unseen cities = 12.06% of loads). Rolling forward holdouts paired with 8 held-out cities (~{roll_unseen_pct:.1f}% unseen loads) and 8-fold city GroupKFold test both temporal extrapolation and cold-start geography.</li>
          <li><b>Key Data Traps Resolved:</b> Excluded <code>quote_signal</code> (reverses sign across months and collapses to white noise in Month 8 and Nov–Dec validation), filtered 1.41% extreme synthetic rate corruptions, repaired sign-flipped negative weights, and separated daily macro <code>market_index</code> from load-level noise.</li>
          <li><b>Expected Error:</b> Re-weighting rolling seen (<b>${ens_roll['seen_rmse']:.2f}</b>) and unseen (<b>${ens_roll['unseen_rmse']:.2f}</b>) errors to validation's 87.94% / 12.06% mix gives <b>~${reweighted_clean_val_rmse:.1f}</b> expected clean validation RMSE (~<b>{ens_oof['mape_pct']:.1f}% MAPE</b>; <b>${ens_oof['rmse']:.2f}</b> 10-fold OOF CV), beating both the naive raw-<code>doy</code> tree baseline (<b>${naive_tree_rmse:.2f}</b>) and two-stage baseline (<b>${base_roll_all:.2f} → ${ens_roll['all_rmse']:.2f}</b>).</li>
        </ul>
      </div>

      <h2>1. Data Split Analysis &amp; Validation Methodology</h2>
      <p>Comparing <code>train-test.csv</code> (Jan–Oct 2025, 48,000 rows, 64 cities) against <code>validation.csv</code> (Nov–Dec 2025, 12,000 rows, 72 cities) revealed two simultaneous shifts that make standard random K-Fold validation optimistic:</p>
      <ul>
        <li><b>Strict Temporal Extrapolation:</b> All validation loads occur after Oct 31, 2025 (including Q4 end surge). Standard tree models fed raw <code>doy</code> features clamp flat at training boundaries, yielding <b>${naive_tree_rmse:.2f}</b> mean rolling RMSE vs. ~$42 with explicit temporal trend/harmonic separation.</li>
        <li><b>Cold-Start Geography:</b> Eight cities in <code>validation.csv</code> (<i>Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego</i>) never appear in training, representing <b>1,447 / 12,000 (12.06%)</b> validation loads.</li>
      </ul>
      <img src="reports/fig0_split_design.png" />
      <div class="caption">Figure 1: Data split timeline and the three rolling temporal + 8-city holdout folds.</div>
      <ol>
        <li><b>Rolling Forward Temporal + Unseen-City Holdouts:</b> Holding out 8 of 64 cities puts ~<b>{roll_unseen_pct:.1f}%</b> of holdout loads on unseen cities (because either pickup or delivery can hit a held-out city). Re-weighting seen/unseen components to validation's 87.94% / 12.06% mix implies <b>~${reweighted_clean_val_rmse:.1f}</b> expected clean RMSE. <i>Caveat: this assumes clean targets; if <code>validation.csv</code> includes ~1.41% extreme synthetic corruptions like training, Dollar RMSE for any model will be in the hundreds, outside the model's control.</i></li>
        <li><b>8-Fold Leave-8-Cities-Out Spatial GroupKFold:</b> Measures spatial generalization across all 64 training cities (final spatial RMSE: <b>${val_meta['spatial_8fold_unseen_rmse']:.2f}</b> vs. <b>${base_spatial:.2f}</b> baseline).</li>
        <li><b>10-Fold Leak-Free Clean OOF CV:</b> Computes out-of-fold residuals strictly within each fold for Empirical Bayes directed-lane shrinkage.</li>
      </ol>

      <div class="page-break"></div>
      <h2>2. Forensic Data-Quality Findings &amp; Mitigations</h2>
      <img src="reports/fig1_data_quality_and_dgp.png" />
      <div class="caption">Figure 2: (A) Monthly sign reversal and noise collapse of <code>quote_signal</code>; (B) Corrupted target outliers (~1.41%); (C) Equipment-specific quarter-end surge curves.</div>
      <ul>
        <li><b>Dropped <code>quote_signal</code> (Regime &amp; Noise Trap):</b> On clean rows, <code>quote_signal</code> equals rate/mile in months {{1,2,3,6,9}} (<code>r = +0.996</code>) and <code>4.15 - rpm</code> in months {{4,5,7,10}} (<code>r = -0.994</code>), but collapses to pure noise in Month 8 (<code>r = -0.02</code>) and <b>both Nov &amp; Dec validation months</b> (<code>~N(2.05, 0.22²)</code>, uncorrelated with predicted rates).</li>
        <li><b>Target Outlier Filtering (677 / 48,000 = 1.41%):</b> A <code>quote_signal</code>-free Huber regression in <code>log(rate/distance)</code> with threshold <code>|res| &lt; 0.25</code> cleanly isolates extreme multiplicative corruptions ([0.18x–0.43x] and [2.21x–5.10x]).</li>
        <li><b>Sign-Flipped Negative Weights &amp; MCAR Missingness:</b> 292 train (0.61%) and 145 val loads (1.21%) carry negative weights; restoring <code>abs(weight)</code> recovers physical monotonicity, while 300 train / 165 val missing weights are median-imputed with a <code>weight_isna</code> indicator.</li>
        <li><b>Errors-in-Variables <code>market_index</code> Split:</b> Splitting <code>market_index</code> into daily macro mean <code>mi_daily</code> and zero-mean within-day shock <code>mi_within</code> separates macro shifts from single-row <code>N(0, 0.025²)</code> noise; December chart inputs map the observed Dec daily macro curve from <code>validation.csv</code>.</li>
      </ul>

      <h2>3. Model Architecture &amp; Spatial-Temporal Design</h2>
      <p>Residual diagnostics confirm a multiplicative pricing structure in <code>log(rate / distance)</code> with ~1.48% homoscedastic noise across all haul lengths (70–3,440 miles), a symmetric 2D spatial potential field (pickup vs. delivery lane means correlate at <code>r = 0.973</code>; zero residual city ANOVA variance <code>p = 0.88 / 0.99</code> after spatial RBFs), and independent directed lane random effects (<code>std ~ 0.0094</code>):</p>
      <ul>
        <li><b>Extrapolating Core Basis (<code>X_core</code>):</b> Stabilized trend (<code>t</code> + mildly regularized <code>t²</code>) plus annual harmonic (<code>sin, cos</code>), day-of-week, EIV <code>mi_daily</code>/<code>mi_within</code>, bounded quarter-end B-splines (interacted with Flatbed/Reefer), and the discovered <code>(mi_daily - 1.08) × (log_distance - 6.8)</code> elasticity term (<code>r = +0.1157, p = 9.9e-141</code>).</li>
        <li><b>Stationary &amp; Edge-Safe Spatial Basis (<code>X_static</code>):</b> Cubic B-splines on <code>log(distance)</code> and <code>weight</code>, <code>1/distance</code> short-haul term, and symmetric linear plane (<code>poly_deg=1</code>, preventing cubic extrapolation blow-up on out-of-hull southern city <i>Laredo</i> at lat 25.5) plus smooth 2D Gaussian RBFs (<code>7×8, sigma=1.0, alpha_geo=0.50</code>).</li>
        <li><b>Joint ExactLMM + Equal-Weight 5-Family Ensemble:</b> Alternating exact Ridge fixed effects and Empirical Bayes directed-lane shrinkage (<code>lane_prior=2.0, city_prior=inf</code>) prevents spatial RBFs from absorbing lane noise, while leak-free OOF LMM detrending feeds early-stopped regularized <code>LightGBM</code>, <code>XGBoost</code>, <code>CatBoost</code>, and LMM-anchored <code>PyTorch GAMResNetV2</code> (Dollar-MSE loss). Because all five families agree within <b>$0.03</b>, equal <code>0.20</code> weights replace unstable simplex tuning.</li>
      </ul>

      <div class="page-break"></div>
      <h2>4. Validation Results &amp; Calibration</h2>
      <img src="reports/fig2_validation_and_residuals.png" />
      <div class="caption">Figure 3: (A) Mean Rolling Temporal + Unseen-City RMSE across model families; (B) 10-Fold OOF distance-binned relative error calibration.</div>

      <table>
        <thead><tr><th>Model Comparison</th><th>Rolling All RMSE</th><th>Rolling Seen</th><th>Rolling Unseen</th><th>8-Fold Spatial (64 Cities)</th><th>10-Fold Clean OOF (MAPE)</th></tr></thead>
        <tbody>
          <tr><td>Naive Raw-<code>doy</code> Tree Baseline (LightGBM)</td><td>${naive_tree_rmse:.2f}</td><td>—</td><td>—</td><td>—</td><td>—</td></tr>
          <tr><td>Two-Stage Baseline (GAM + Trees)</td><td>${base_roll_all:.2f}</td><td>${base_roll_seen:.2f}</td><td>${base_roll_unseen:.2f}</td><td>${base_spatial:.2f}</td><td>${base_oof:.2f} (1.183%)</td></tr>
          <tr style="font-weight:bold;background:#EFF6F7;"><td>Final Model (ExactLMM Equal 5-Family Blend)</td><td>${ens_roll['all_rmse']:.2f}</td><td>${ens_roll['seen_rmse']:.2f}</td><td>${ens_roll['unseen_rmse']:.2f}</td><td>${val_meta['spatial_8fold_unseen_rmse']:.2f}</td><td>${ens_oof['rmse']:.2f} ({ens_oof['mape_pct']:.3f}%)</td></tr>
          <tr><td>Re-weighted Clean Val Expectation (87.9% / 12.1%)</td><td colspan="5"><b>~${reweighted_clean_val_rmse:.1f}</b> expected RMSE on clean validation targets (see Section 1 caveat regarding synthetic target corruptions)</td></tr>
        </tbody>
      </table>
      <p><b>Cross-Family Agreement:</b> All five model families—<code>GAM_EB</code>, <code>LGBM_Smooth_EB</code>, <code>XGB_CUDA_EB</code>, <code>CatBoost_EB</code>, and <code>PyTorch_GAMResNet_EB</code>—agree within <b>${roll_spread:.2f}</b> on rolling holdouts (<b>$42.15–$42.18</b>, MAE <b>$28.95</b>, log-RMSE <b>0.01557</b>) and within <b>${oof_spread:.2f}</b> on 10-fold clean OOF CV (<b>$40.14–$40.18</b>, MAE <b>$27.57</b>, log-RMSE <b>0.01476</b>), so blend weights are immaterial and equal <code>0.20</code> weighting is used.</p>

      <div class="page-break"></div>
      <h2>5. December 2025 Fixed-Lane Forecast &amp; Extrapolation Sensitivity</h2>
      <p>Fixing inputs to <b>Lexington → Fort Wayne</b> (360 miles, Dry Van, 32,000 lb), predicted rates rise from <b>${dec_df['predicted_rate'].iloc[0]:.2f}</b> (2025-12-01) to <b>${dec_df['predicted_rate'].iloc[-1]:.2f}</b> (2025-12-31). The weekly zigzag comes directly from <code>market_index</code> carrying a repeating 7-day cycle (~<b>+0.10</b> on Thursdays and ~<b>−0.09 to −0.10</b> on Sundays, identical in training and validation), layered onto the late-December quarter-end surge; residual day-of-week effects after controlling for <code>market_index</code> are tiny (<b>±0.3%</b>). Validation summary across all 12,000 predictions: min=<b>${train_meta['val_pred_min']:.2f}</b>, mean=<b>${train_meta['val_pred_mean']:.2f}</b>, max=<b>${train_meta['val_pred_max']:.2f}</b>.</p>
      <img src="scorer_results/candidate_december.png" />
      <div class="caption">Figure 4: Official <code>score.py</code> output chart (<code>scorer_results/candidate_december.png</code>).</div>

      <img src="reports/fig3_december_sensitivity.png" />
      <div class="caption">Figure 5: Time-basis extrapolation sensitivity across five specifications. Harmonic-capable bases (<code>t+t²+harm1</code>, <code>t+harm1</code>, <code>t+harm1+harm2</code>) agree within <b>0.45%</b> through Dec 31 (<code>{sens_harm['dec31_diff_pct']:+.2f}%</code> and <code>{sens_harm2['dec31_diff_pct']:+.2f}%</code> vs. final model; validation mean delta <code>{sens_harm['val_diff_pct']:+.2f}%</code> and <code>{sens_harm2['val_diff_pct']:+.2f}%</code>).</div>
    </body>
    </html>
    """

    pdf_out_reports = REPORTS_DIR / "Spotter_ML_Assessment_Report.pdf"
    pdf_out_root = ROOT_DIR / "Spotter_ML_Assessment_Report.pdf"
    generate_pdf_report(html_doc, pdf_out_reports, ROOT_DIR)
    pdf_out_root.write_bytes(pdf_out_reports.read_bytes())

    pdf_mb = pdf_out_root.stat().st_size / (1024 * 1024)
    print(f"Generated canonical PDF report: {pdf_out_root} ({pdf_mb:.2f} MB)")


if __name__ == "__main__":
    main()
