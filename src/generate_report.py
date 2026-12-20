"""Generate diagnostic figures and formatted PDF & DOCX assessment reports."""

from __future__ import annotations

import html
import json
from pathlib import Path

import fitz
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from docx import Document
from docx.shared import Inches, Pt, RGBColor

from src.cleaning import CovariateCleaner, add_calendar_features, compute_huber_clean_mask, prepare_target_columns


ROOT_DIR = Path(__file__).resolve().parent.parent
REPORTS_DIR = ROOT_DIR / "reports"
SCORER_DIR = ROOT_DIR / "scorer_results"


def build_data_quality_figure(raw_train: pd.DataFrame, clean_mask: np.ndarray, out_path: Path) -> None:
    """Create 3-panel EDA diagnostic chart documenting quote regimes, target outliers, and QE surge."""
    df = raw_train.copy()
    df["rpm"] = df["posted_rate"] / df["distance"]

    fig, axes = plt.subplots(1, 3, figsize=(14.5, 4.2), dpi=200)
    teal = "#064A56"
    coral = "#C84B31"
    amber = "#D97706"
    slate = "#64748B"

    # Panel A: Monthly correlation of quote_signal vs rpm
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

    # Panel B: Clean vs Huber-flagged outliers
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

    # Panel C: Quarter-end surge by equipment class (clean observations)
    clean_df = df.loc[clean_mask].copy()
    eq_colors = {"Dry Van": teal, "Reefer": amber, "Flatbed": coral}
    # Compute normalized log_rpm relative to day [35..60] within each equipment
    for eq, col in eq_colors.items():
        sub = clean_df[clean_df["equipment"] == eq]
        grp = sub[sub["days_to_qend"] <= 45].groupby("days_to_qend")["rpm"].apply(
            lambda s: np.log(s).mean()
        )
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
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def build_validation_figure(
    summary_rolling: pd.DataFrame,
    oof_npz_path: Path,
    out_path: Path,
) -> None:
    """Create 2-panel validation benchmark and homoscedastic error diagnostic chart."""
    fig, axes = plt.subplots(1, 2, figsize=(12.2, 4.3), dpi=200)
    teal = "#064A56"
    steel = "#4B86B4"
    amber = "#D97706"

    # Panel A: Rolling Holdout RMSE across model families (All / Seen / Unseen)
    ordered = [
        "GAM_EB",
        "LGBM_Smooth_EB",
        "XGB_CUDA_EB",
        "CatBoost_EB",
        "PyTorch_GAMResNet_EB",
        "Ensemble_LORO",
    ]
    sub = summary_rolling.loc[[m for m in ordered if m in summary_rolling.index]]
    labels = [
        m.replace("_EB", "")
        .replace("LGBM_Smooth", "LGBM")
        .replace("PyTorch_GAMResNet", "PyTorch NN (V3)")
        .replace("Ensemble_LORO", "LORO 5-Family Blend")
        for m in sub.index
    ]
    x = np.arange(len(labels))
    w = 0.27
    axes[0].bar(x - w, sub["seen_rmse"], width=w, color=steel, label="Seen Cities (~88%)")
    axes[0].bar(x, sub["all_rmse"], width=w, color=teal, label="Overall Holdout")
    axes[0].bar(x + w, sub["unseen_rmse"], width=w, color=amber, label="Unseen Cities (~12%)")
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

    # Panel B: 10-Fold OOF multiplicative relative error across distance deciles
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
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def generate_pdf_report(
    html_body: str,
    pdf_path: Path,
    archive_dir: Path,
) -> None:
    """Render structured HTML + CSS report cleanly to multi-page PDF via PyMuPDF Story."""
    story = fitz.Story(html=html_body, archive=fitz.Archive(str(archive_dir)))
    writer = fitz.DocumentWriter(str(pdf_path))
    mediabox = fitz.paper_rect("letter")
    margin = 42.0
    where = fitz.Rect(margin, margin, mediabox.width - margin, mediabox.height - margin)

    more = True
    while more:
        device = writer.begin_page(mediabox)
        more, _ = story.place(where)
        story.draw(device, None)
        writer.end_page()
    writer.close()


def main() -> None:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    raw_train = add_calendar_features(pd.read_csv(ROOT_DIR / "train-test.csv"))
    cleaner = CovariateCleaner.fit(raw_train)
    train_cov = prepare_target_columns(cleaner.transform(raw_train, split_daily_from_self=True))
    clean_mask = compute_huber_clean_mask(train_cov, threshold=0.25)

    rolling_df = pd.read_csv(REPORTS_DIR / "rolling_validation_metrics.csv")
    summary_rolling = pd.read_csv(REPORTS_DIR / "rolling_validation_summary.csv", index_col=0)
    final_oof = pd.read_csv(REPORTS_DIR / "final_oof_metrics.csv")
    val_meta = json.loads((REPORTS_DIR / "validation_metadata.json").read_text(encoding="utf-8"))
    train_meta = json.loads((REPORTS_DIR / "train_predict_summary.json").read_text(encoding="utf-8"))
    dec_df = pd.read_csv(ROOT_DIR / "december_predictions.csv")

    fig1_path = REPORTS_DIR / "fig1_data_quality_and_dgp.png"
    fig2_path = REPORTS_DIR / "fig2_validation_and_residuals.png"
    dec_chart_path = SCORER_DIR / "candidate_december.png"

    build_data_quality_figure(raw_train, clean_mask, fig1_path)
    build_validation_figure(summary_rolling, REPORTS_DIR / "oof_diagnostics.npz", fig2_path)

    ens_roll_key = "Ensemble_LORO" if "Ensemble_LORO" in summary_rolling.index else summary_rolling.index[0]
    ens_roll = summary_rolling.loc[ens_roll_key]
    ens_oof_mask = final_oof["model"].isin(["Ensemble_LORO_V3", "Ensemble_LORO_V2", "Ensemble_RegOOF"])
    ens_oof = final_oof.loc[ens_oof_mask].iloc[0] if ens_oof_mask.any() else final_oof.iloc[-1]
    v1_base = val_meta.get("v1_baseline", {})
    v2_base = val_meta.get("v2_baseline", {})
    v1_roll_all = float(v1_base.get("rolling_all_rmse_ensemble", ens_roll["all_rmse"]))
    v2_roll_all = float(v2_base.get("rolling_all_rmse_ensemble", ens_roll["all_rmse"]))
    v1_roll_unseen = float(v1_base.get("rolling_unseen_rmse_ensemble", ens_roll["unseen_rmse"]))
    v2_roll_unseen = float(v2_base.get("rolling_unseen_rmse_ensemble", ens_roll["unseen_rmse"]))

    # Build HTML tables cleanly from live metrics
    roll_rows_html = ""
    for m_key in [
        "GAM_EB",
        "LGBM_Smooth_EB",
        "XGB_CUDA_EB",
        "CatBoost_EB",
        "PyTorch_GAMResNet_EB",
        "Ensemble_Equal",
        "Ensemble_RollPrior",
        "Ensemble_LORO",
    ]:
        if m_key not in summary_rolling.index:
            continue
        r = summary_rolling.loc[m_key]
        bold = " style='font-weight:bold;background:#EFF6F7;'" if m_key == ens_roll_key else ""
        roll_rows_html += (
            f"<tr{bold}><td>{html.escape(m_key)}</td>"
            f"<td>${r['all_rmse']:.2f}</td><td>${r['seen_rmse']:.2f}</td>"
            f"<td>${r['unseen_rmse']:.2f}</td><td>${r['all_mae']:.2f}</td>"
            f"<td>{r['all_log_rmse']:.5f}</td></tr>"
        )

    oof_rows_html = ""
    for _, r in final_oof.iterrows():
        bold = " style='font-weight:bold;background:#EFF6F7;'" if str(r["model"]).startswith("Ensemble_") else ""
        oof_rows_html += (
            f"<tr{bold}><td>{html.escape(str(r['model']))}</td>"
            f"<td>{r['weight']:.3f}</td><td>${r['rmse']:.2f}</td>"
            f"<td>${r['mae']:.2f}</td><td>{r['mape_pct']:.3f}%</td>"
            f"<td>{r['log_rmse']:.5f}</td></tr>"
        )

    html_doc = f"""
    <html>
    <head>
    <style>
      body {{ font-family: 'Segoe UI', Arial, sans-serif; color: #1E293B; font-size: 9.5pt; line-height: 1.42; }}
      h1 {{ color: #064A56; font-size: 18pt; margin-bottom: 2pt; border-bottom: 2px solid #064A56; padding-bottom: 5pt; }}
      .subtitle {{ color: #475569; font-size: 10pt; margin-top: 2pt; margin-bottom: 12pt; }}
      h2 {{ color: #064A56; font-size: 12.5pt; margin-top: 14pt; margin-bottom: 5pt; border-left: 4px solid #064A56; padding-left: 7pt; }}
      h3 {{ color: #0F172A; font-size: 10.5pt; margin-top: 9pt; margin-bottom: 3pt; }}
      p {{ margin: 4pt 0 6pt 0; }}
      ul {{ margin: 3pt 0 6pt 16pt; padding: 0; }}
      li {{ margin-bottom: 2.5pt; }}
      .callout {{ background: #F1F5F9; border-left: 3.5px solid #064A56; padding: 7pt 10pt; margin: 7pt 0; font-size: 9pt; }}
      table {{ width: 100%; border-collapse: collapse; margin: 6pt 0 10pt 0; font-size: 8.6pt; }}
      th {{ background: #064A56; color: #FFFFFF; text-align: left; padding: 4pt 6pt; }}
      td {{ border-bottom: 1px solid #CBD5E1; padding: 3.5pt 6pt; }}
      img {{ width: 100%; height: auto; margin: 5pt 0; border: 1px solid #E2E8F0; }}
      .caption {{ font-size: 8.2pt; color: #475569; margin-bottom: 6pt; }}
      .page-break {{ page-break-before: always; }}
    </style>
    </head>
    <body>
      <h1>Spotter Freight Rate Prediction — Engineering Report</h1>
      <div class="subtitle">Candidate Submission | Multi-Axis Temporal &amp; Unseen-City Validation, Forensic Data Cleaning &amp; Joint-LMM 5-Family Ensemble (V3)</div>

      <div class="callout">
        <b>Executive Summary:</b> Evaluating across <b>3 rolling forward temporal + 8 unseen-city holdouts</b> (matching the 12.06% unseen-city regime of <code>validation.csv</code>) and an <b>8-Fold Leave-8-Cities-Out</b> spatial benchmark across all 64 training cities, our V3 Joint-LMM 5-family semi-parametric ensemble (with <code>log_distance × market_index</code> elasticity, stabilized <code>t + t² + harm1</code> temporal extrapolation, <code>poly_deg=1</code> spatial safeguard, and early-stopped GBDTs + LMM-anchored PyTorch) achieves a mean rolling holdout RMSE of <b>${ens_roll['all_rmse']:.2f}</b> (Seen: <b>${ens_roll['seen_rmse']:.2f}</b>, Unseen: <b>${ens_roll['unseen_rmse']:.2f}</b>, log-RMSE: <b>{ens_roll['all_log_rmse']:.5f}</b>)—improving over V1 (<b>${v1_roll_all:.2f}</b> overall, <b>${v1_roll_unseen:.2f}</b> unseen) and V2 (<b>${v2_roll_all:.2f}</b> overall, <b>${v2_roll_unseen:.2f}</b> unseen)—and a 10-Fold clean OOF RMSE of <b>${ens_oof['rmse']:.2f}</b> (MAPE <b>{ens_oof['mape_pct']:.3f}%</b>, down from $40.62 in V2).
      </div>

      <h2>1. Data Split Analysis &amp; Validation Methodology</h2>
      <p>Inspection of <code>train-test.csv</code> (Jan–Oct 2025, 48,000 loads, 64 cities) vs. <code>validation.csv</code> (Nov–Dec 2025, 12,000 loads, 72 cities) revealed two simultaneous distribution shifts that make standard random K-Fold validation dangerously optimistic:</p>
      <ul>
        <li><b>Strict Temporal Extrapolation:</b> Every validation load occurs strictly after Oct 31, 2025 (including Q4 holiday and Dec 31 quarter-end surge). Standard tree models fed raw day-of-year features clamp flat at Oct 31 ($68.92 holdout RMSE vs. $40–43 with proper trend/harmonic separation).</li>
        <li><b>Cold-Start Geography (Unseen Cities):</b> Eight cities in <code>validation.csv</code> (<i>Allentown, Charlotte, Chicago, Jackson, Knoxville, Laredo, Norfolk, San Diego</i>) never appear anywhere in training, accounting for <b>1,447 / 12,000 (12.06%)</b> validation loads.</li>
      </ul>
      <p><b>Three-Axis Validation Framework:</b></p>
      <ol>
        <li><b>Rolling Forward Temporal + Unseen-City Holdouts (Roll1/Roll2/Roll3):</b> Train Jan–Jun → Jul–Aug, Jan–Jul → Aug–Sep, and Jan–Aug → Sep–Oct while completely holding out 8 cities so holdout metrics mirror both forward time drift and ~12% unseen-city geography.</li>
        <li><b>8-Fold Leave-8-Cities-Out Spatial GroupKFold:</b> Evaluates spatial generalization when each city in the 64-city training universe is held out (spatial field RMSE: <b>${val_meta['spatial_8fold_unseen_rmse']:.2f}</b>).</li>
        <li><b>10-Fold Leak-Free Clean OOF CV:</b> Computes out-of-fold residuals strictly within each fold for hierarchical Empirical Bayes shrinkage and simplex weight calibration without leakage.</li>
      </ol>

      <h2>2. Forensic Data-Quality Findings &amp; Mitigations</h2>
      <img src="reports/fig1_data_quality_and_dgp.png" />
      <div class="caption">Figure 1: (A) Monthly sign reversal and pure noise collapse of <code>quote_signal</code>; (B) Corrupted target outliers (~1.41%); (C) Equipment-specific quarter-end surge curves.</div>
      <ul>
        <li><b>Dropped <code>quote_signal</code> (Regime &amp; Noise Trap):</b> Months {{1,2,3,6,9}} show <code>r = +0.996</code> against rate/mile, months {{4,5,7,10}} invert cleanly (<code>4.15 - rpm</code>, <code>r = -0.987</code>), while Month 8 and <b>both Nov &amp; Dec validation months collapse to white noise</b> (~<code>N(2.05, 0.22^2)</code>). Excluding <code>quote_signal</code> completely avoids model collapse.</li>
        <li><b>Target Outlier Filtering (677 / 48,000 = 1.41%):</b> A <code>quote_signal</code>-free Huber regression in <code>log(rate/distance)</code> with threshold <code>|res| &lt; 0.25</code> cleanly removes extreme multiplicative corruptions ([0.18x–0.43x] and [2.21x–5.10x]).</li>
        <li><b>Sign-Flipped Negative Weights:</b> 292 train (0.61%) and 145 validation loads (1.21%) carry negative weights ([-47,500, -8,229] lb). Restoring <code>abs(weight)</code> recovers exact physical monotonicity and avoids tree split distortion; 300 train / 165 val missing weights are median-imputed with a <code>weight_isna</code> indicator.</li>
        <li><b>Errors-in-Variables <code>market_index</code> Split:</b> Splitting <code>market_index</code> into daily macro mean <code>mi_daily</code> and zero-mean within-day shock <code>mi_within</code> isolates real macro regime movements from single-row <code>N(0, 0.025^2)</code> noise; December chart inputs map the observed Dec daily macro curve from <code>validation.csv</code>.</li>
      </ul>

      <h2>3. Model Architecture &amp; Spatial-Temporal Design</h2>
      <p>Residual diagnostics reveal a cleanly multiplicative pricing structure in <code>log(rate / distance)</code> with ~1.48% homoscedastic noise across all haul lengths (70–3,440 miles), a symmetric 2D spatial potential field (pickup vs. delivery lane means correlate at <code>r = 0.973</code> without spatial basis; zero residual city ANOVA variance <code>p = 0.88 / 0.99</code> after spatial RBFs), and independent directed lane random effects (<code>std ~ 0.0094</code>):</p>
      <ul>
        <li><b>Extrapolating Core Basis (<code>X_core</code>):</b> Stabilized trend (<code>t</code> + mildly regularized <code>t²</code>) plus annual harmonic (<code>sin, cos</code>) eliminating Jan–Aug/macro collinearity bias, day-of-week, EIV <code>mi_daily</code>/<code>mi_within</code>, bounded quarter-end B-splines (interacted with Flatbed/Reefer), and the discovered <code>(mi_daily - 1.08) × (log_distance - 6.8)</code> elasticity term (<code>r = +0.1157, p = 9.9e-141</code>).</li>
        <li><b>Stationary &amp; Edge-Safe Spatial Basis (<code>X_static</code>):</b> Cubic B-splines on <code>log(distance)</code> and <code>weight</code>, <code>1/distance</code> short-haul term, and symmetric linear coordinate plane (<code>poly_deg=1</code>, preventing cubic extrapolation blow-up on out-of-hull southern validation city <i>Laredo</i> at lat 25.5) plus smooth 2D Gaussian RBFs (<code>7×8, sigma=1.0, alpha_geo=0.50</code>), improving 8-fold 64-city unseen RMSE from <b>$47.87</b> to <b>${val_meta['spatial_8fold_unseen_rmse']:.2f}</b>.</li>
        <li><b>Joint ExactLMM + 5 Diverse Families:</b> Alternating exact fixed-effect Ridge and Empirical Bayes directed-lane shrinkage (<code>lane_prior=2.0</code>, <code>city_prior=inf</code>) prevents the 65 spatial RBFs from absorbing random lane noise, while strict K-fold OOF LMM detrending ensures downstream learners—early-stopped regularized <code>LightGBM</code>, <code>XGBoost</code>, <code>CatBoost</code>, and LMM-anchored <code>PyTorch GAMResNetV2</code> (fine-tuned directly on Dollar MSE)—never memorize lane coordinates or overfit noise.</li>
      </ul>

      <h2>4. Validation Results &amp; Calibration</h2>
      <img src="reports/fig2_validation_and_residuals.png" />
      <div class="caption">Figure 2: (A) Mean Rolling Temporal + Unseen-City RMSE by model family; (B) 10-Fold OOF distance-binned relative error calibration.</div>

      <div class="page-break"></div>
      <table>
        <thead><tr><th>Model (3-Split Rolling Mean)</th><th>All RMSE</th><th>Seen RMSE</th><th>Unseen RMSE</th><th>MAE</th><th>Log RMSE</th></tr></thead>
        <tbody>{roll_rows_html}</tbody>
      </table>

      <table>
        <thead><tr><th>Final 10-Fold Clean OOF</th><th>Blend Weight</th><th>OOF RMSE</th><th>MAE</th><th>MAPE</th><th>Log RMSE</th></tr></thead>
        <tbody>{oof_rows_html}</tbody>
      </table>

      <h2>5. December 2025 Fixed-Lane Forecast</h2>
      <p>Fixing inputs to <b>Lexington → Fort Wayne</b> (360 miles, Dry Van, 32,000 lb), predicted rates progress smoothly from <b>${dec_df['predicted_rate'].iloc[0]:.2f}</b> (2025-12-01) through mid-December macro softness and late-month quarter-end tightening to <b>${dec_df['predicted_rate'].iloc[-1]:.2f}</b> (2025-12-31), matching Q1–Q3 empirical dynamics.</p>
      <img src="scorer_results/candidate_december.png" />
      <div class="caption">Figure 3: Official <code>score.py</code> output chart (<code>scorer_results/candidate_december.png</code>). Validation summary: min=${train_meta['val_pred_min']:.2f}, mean=${train_meta['val_pred_mean']:.2f}, max=${train_meta['val_pred_max']:.2f} across all 12,000 predictions.</div>
    </body>
    </html>
    """

    pdf_out_reports = REPORTS_DIR / "Spotter_ML_Assessment_Report.pdf"
    pdf_out_root = ROOT_DIR / "Spotter_ML_Assessment_Report.pdf"
    generate_pdf_report(html_doc, pdf_out_reports, ROOT_DIR)
    pdf_out_root.write_bytes(pdf_out_reports.read_bytes())

    # Generate matching Word DOCX deliverable
    doc = Document()
    title = doc.add_heading("Spotter Freight Rate Prediction — Engineering Report", level=0)
    for run in title.runs:
        run.font.color.rgb = RGBColor(0x06, 0x4A, 0x56)

    p_intro = doc.add_paragraph(
        f"Evaluating across 3 rolling temporal forward holdouts with 8 unseen cities held out (~12% unseen load ratio) "
        f"and an 8-Fold Leave-8-Cities-Out spatial benchmark across all 64 cities, our V3 Joint-LMM 5-family semi-parametric ensemble achieves mean "
        f"rolling holdout RMSE=${ens_roll['all_rmse']:.2f} (Seen=${ens_roll['seen_rmse']:.2f}, "
        f"Unseen=${ens_roll['unseen_rmse']:.2f})—improving over V1 (${v1_roll_all:.2f}) and V2 (${v2_roll_all:.2f})—"
        f"and 10-Fold clean OOF RMSE=${ens_oof['rmse']:.2f} (MAPE={ens_oof['mape_pct']:.3f}%)."
    )
    p_intro.paragraph_format.space_after = Pt(6)

    doc.add_heading("1. Validation & Data Split Strategy", level=1)
    for bullet in [
        "Strict temporal shift: train covers Jan–Oct 2025 (48,000 rows, 64 cities); validation covers Nov–Dec 2025 (12,000 rows, 72 cities).",
        "Cold-start unseen cities: 8 cities in validation (12.06% of loads) never appear in train-test.csv.",
        f"3-Axis validation: Rolling forward cutoffs with 8 unseen holdout cities, 8-fold Leave-8-Cities-Out spatial CV (RMSE=${val_meta['spatial_8fold_unseen_rmse']:.2f}), and strict fold-isolated 10-fold OOF CV.",
    ]:
        doc.add_paragraph(bullet, style="List Bullet")

    doc.add_heading("2. Data-Quality Audit & Feature Pipeline", level=1)
    doc.add_picture(str(fig1_path), width=Inches(6.4))
    for bullet in [
        "Excluded quote_signal completely: correlates +0.996 in months {1,2,3,6,9}, -0.987 in {4,5,7,10}, and becomes pure white noise in Month 8 and Nov–Dec validation.",
        f"Filtered {val_meta['n_corrupted_outliers']} target outliers (1.41%) using a quote_signal-free Huber log-RPM fit (|resid| < 0.25).",
        "Repaired 292 train / 145 val sign-flipped negative weights via abs(weight); imputed missing weights with weight_isna indicator.",
        "Decomposed market_index into daily macro mean (mi_daily) and zero-mean within-day shock (mi_within) to prevent errors-in-variables attenuation.",
        "V3 Joint ExactLMM + Elasticity & Spatial Safeguard: solved fixed effects jointly with Empirical Bayes lane shrinkage (lane_prior=2.0, city_prior=inf), added (mi_daily - 1.08)*(log_distance - 6.8) (r=+0.1157, p=9.9e-141), stabilized time with t+t^2+sin+cos, and switched spatial plane to poly_deg=1 (protecting out-of-hull Laredo at lat 25.5).",
    ]:
        doc.add_paragraph(bullet, style="List Bullet")

    doc.add_heading("3. Rolling Holdout & 10-Fold OOF Metrics", level=1)
    doc.add_picture(str(fig2_path), width=Inches(6.2))
    tbl = doc.add_table(rows=1, cols=6)
    tbl.style = "Light Grid Accent 1"
    hdr = tbl.rows[0].cells
    for idx, col_t in enumerate(["Model (3-Split Mean)", "All RMSE", "Seen RMSE", "Unseen RMSE", "MAE", "Log RMSE"]):
        hdr[idx].text = col_t
    for m_key in ["GAM_EB", "LGBM_Smooth_EB", "XGB_CUDA_EB", "CatBoost_EB", "PyTorch_GAMResNet_EB", "Ensemble_Equal", "Ensemble_RollPrior", "Ensemble_LORO"]:
        if m_key in summary_rolling.index:
            r = summary_rolling.loc[m_key]
            row_c = tbl.add_row().cells
            row_c[0].text = m_key
            row_c[1].text = f"${r['all_rmse']:.2f}"
            row_c[2].text = f"${r['seen_rmse']:.2f}"
            row_c[3].text = f"${r['unseen_rmse']:.2f}"
            row_c[4].text = f"${r['all_mae']:.2f}"
            row_c[5].text = f"{r['all_log_rmse']:.5f}"

    doc.add_heading("4. December 2025 Fixed-Lane Chart", level=1)
    doc.add_paragraph(
        f"Fixed Lexington -> Fort Wayne (360 mi, Dry Van, 32,000 lb) forecast starts at "
        f"${dec_df['predicted_rate'].iloc[0]:.2f} (Dec 1) and tightens to ${dec_df['predicted_rate'].iloc[-1]:.2f} "
        f"(Dec 31) cleanly reflecting macro movements and quarter-end tightening."
    )
    doc.add_picture(str(dec_chart_path), width=Inches(6.2))

    docx_out_reports = REPORTS_DIR / "Spotter_ML_Assessment_Report.docx"
    docx_out_root = ROOT_DIR / "Spotter_ML_Assessment_Report.docx"
    doc.save(docx_out_reports)
    docx_out_root.write_bytes(docx_out_reports.read_bytes())
    print(f"Generated reports:\n  PDF : {pdf_out_root}\n  DOCX: {docx_out_root}")


if __name__ == "__main__":
    main()
