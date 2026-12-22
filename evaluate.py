#!/usr/bin/env python3
"""Standardized evaluation pipeline for ICI cardiovascular risk modeling, PPI, and manuscript figures/tables.

Implements:
  1. Calibrated AUROC tables (Heldout Test & ICI cohorts, Years 1-10 + per-disease mean)
  2. Baseline cohort characteristics table (Before-and-After vs. Pre-Only vs. Post-Only with |SMD|)
  3. Optional propensity-score caliper matching of Controls + 5-fold cross-fitted GBM IPCW for Post-ICI PPI
  4. Main publication ATT & PPI figure + IPCW-filtered figures (Overlap >= 90%, ESS >= 30, ESS >= 15)
  5. Disease-Free Survival (DFS) curves: Predicted (no CI) and PPI-Corrected (with 95% CI)
  6. Manuscript tables: Predicted RD & RR (Years 1, 5, 10) and Full-ICI Observed Outcomes (Years 0, 1, 5, 10)
  7. Individual-level 10-year & all-year treatment-effect heterogeneity figures (Multivariable beta & Signed R^2)

Example:
  python evaluate.py \\
    --run ECGResNet1D_Improved_use_Ts_NO_CVD \\
    --match_controls --match_ratio 1 --caliper_sd 0.05 \\
    --use_gbm_ipcw --base_att_no_ts
"""

import argparse
import os
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import statsmodels.api as sm
import torch
from matplotlib.backends.backend_pdf import PdfPages
from scipy.stats import norm, pearsonr, ttest_1samp
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from statsmodels.stats.multitest import multipletests

from utils.control_matching import CVD_DEMO_COVS, TREATMENT_COVS, match_controls_to_ici
from utils.paths import (
    DEIDPATH,
    FOLLOW_UP_CSV,
    ICI_DAYS_SINCE_CSV,
    LABELS_DEFAULT_CSV,
    METADATA_DEFAULT_CSV,
    TABULAR_FULL_CSV,
)

warnings.filterwarnings("ignore", category=UserWarning)

DAYS_SINCE_FIRST_TREATMENT_COL = "DAYS_SINCE_FIRST_ICI"

DISEASE_NAMES = [
    "acute_myocardial_infraction", "afib", "artherosclerosis", "ascvd_ihd",
    "av_block", "bb_and_fbs", "cardiomyopathy", "cardiomyopathy_wo_secondary",
    "conductive_disorder", "critical_electrical_delays", "heart_failure",
    "ischemic_heart_disease", "ischemic_stroke", "myocarditis_simple",
    "other_supraventricular", "peripherial_vascular_disease",
    "severe_venous_throembolism", "valve_disorders", "venous_throembolism",
    "ventricular_critical_arrhythmia", "under_50", "drop_10_from_start",
    "realized_aries", "SEX",
]

DEFAULT_PUB_DISEASES = [
    "acute_myocardial_infraction", "afib", "artherosclerosis", "ascvd_ihd",
    "av_block", "bb_and_fbs", "cardiomyopathy", "cardiomyopathy_wo_secondary",
    "conductive_disorder", "critical_electrical_delays", "heart_failure",
    "ischemic_heart_disease", "ischemic_stroke", "myocarditis_simple",
    "other_supraventricular", "peripherial_vascular_disease",
    "severe_venous_throembolism", "valve_disorders", "venous_throembolism",
    "ventricular_critical_arrhythmia", "SEX",
]

PUB_DISEASE_LABELS = {
    "acute_myocardial_infraction": "Acute Myocardial Infarction",
    "afib": "Atrial Fibrillation",
    "artherosclerosis": "Atherosclerosis",
    "ascvd_ihd": "ASCVD / IHD",
    "av_block": "AV Block",
    "bb_and_fbs": "Bundle Branch / Fascicular Block",
    "cardiomyopathy": "Cardiomyopathy",
    "cardiomyopathy_wo_secondary": "Primary Cardiomyopathy",
    "conductive_disorder": "Conduction Disorder",
    "critical_electrical_delays": "Critical Electrical Delays",
    "heart_failure": "Heart Failure",
    "ischemic_heart_disease": "Ischemic Heart Disease",
    "ischemic_stroke": "Ischemic Stroke",
    "myocarditis_simple": "Myocarditis",
    "other_supraventricular": "Other Supraventricular Arrhythmia",
    "peripherial_vascular_disease": "Peripheral Vascular Disease",
    "severe_venous_throembolism": "Severe Venous Thromboembolism",
    "valve_disorders": "Valvular Heart Disease",
    "venous_throembolism": "Venous Thromboembolism",
    "ventricular_critical_arrhythmia": "Ventricular Arrhythmia",
    "SEX": "Sex (Negative Control)",
}

ALL_YEARS = list(range(1, 16))
EVAL_YEARS = list(range(1, 11))


def to_numpy(x):
    return x.detach().cpu().numpy() if torch.is_tensor(x) else np.asarray(x)


def normalize_ecg_path(series, replace_npy=True):
    s = series.astype(str).str.split("/").str[-1]
    return s.str.replace(".npy", ".csv", regex=False) if replace_npy else s


def compute_auc_table(labels_arr, probs_arr, probs_no_ts_arr, masks_arr):
    labels_np, probs_np, probs_no_ts_np, masks_np = (
        to_numpy(labels_arr), to_numpy(probs_arr), to_numpy(probs_no_ts_arr), to_numpy(masks_arr)
    )
    rows = []
    for d_idx, disease in enumerate(DISEASE_NAMES[: probs_np.shape[1]]):
        for y_idx, year in enumerate(ALL_YEARS[: probs_np.shape[2]]):
            y_t = labels_np[:, d_idx, y_idx]
            p_t = probs_np[:, d_idx, y_idx]
            p_nt = probs_no_ts_np[:, d_idx, y_idx]
            m_t = masks_np[:, d_idx, y_idx]
            valid = np.isfinite(y_t) & np.isfinite(p_t) & np.isfinite(p_nt) & (m_t > 0)
            yv, pv, pntv = y_t[valid], p_t[valid], p_nt[valid]
            n_pos, n_neg = int(np.sum(yv == 1)), int(np.sum(yv == 0))
            auc = float(roc_auc_score(yv, pv)) if (n_pos > 0 and n_neg > 0) else np.nan
            auc_nt = float(roc_auc_score(yv, pntv)) if (n_pos > 0 and n_neg > 0) else np.nan
            rows.append({
                "Disease": disease, "Year": year, "N": len(yv),
                "N_Positive": n_pos, "N_Negative": n_neg,
                "AUC": auc, "AUC_No_Treatments": auc_nt,
            })
    return pd.DataFrame(rows)


def build_ipcw_cov_lookup(ici_pre_df, metadata_unique, data_dir, include_sex=True):
    tab_path = os.path.join(data_dir, TABULAR_FULL_CSV)
    tab_hdr = pd.read_csv(tab_path, nrows=0).columns.tolist()
    demo_c = [c for c in CVD_DEMO_COVS if include_sex or c != "SEX"]
    av_m = [c for c in ["CANCER_SITE_NAME"] + TREATMENT_COVS if c in metadata_unique.columns]
    av_t = [c for c in demo_c if c in tab_hdr and c not in av_m]

    df_c = ici_pre_df[["PAT_ID", "ECG_PATH"]].drop_duplicates("PAT_ID", keep="first").reset_index(drop=True)
    if av_m:
        ms = metadata_unique[["ECG_PATH"] + av_m].drop_duplicates("ECG_PATH", keep="first").copy()
        for tc in av_m:
            if tc in TREATMENT_COVS:
                ms[tc] = ms[tc].fillna(0).astype(int)
        df_c = df_c.merge(ms, on="ECG_PATH", how="left")
    if av_t:
        ts = pd.read_csv(tab_path, usecols=["ECG_PATH"] + av_t)
        ts["ECG_PATH"] = normalize_ecg_path(ts["ECG_PATH"], replace_npy=True)
        ts = ts.drop_duplicates("ECG_PATH", keep="first")
        df_c = df_c.merge(ts, on="ECG_PATH", how="left")

    sel = [c for c in (av_t + av_m) if c in df_c.columns]
    cats = [c for c in sel if c in ("RACE_ETHNICITY", "SEX", "CANCER_SITE_NAME") or not pd.api.types.is_numeric_dtype(df_c[c])]
    nums = [c for c in sel if c not in cats]
    parts = []
    if nums:
        ndf = df_c[nums].apply(pd.to_numeric, errors="coerce")
        mind = ndf.isna().astype(float).add_suffix("_is_na")
        mind = mind.loc[:, mind.sum() > 0]
        parts.append(pd.DataFrame(StandardScaler().fit_transform(ndf.fillna(ndf.median())), index=df_c.index))
        if mind.shape[1] > 0:
            parts.append(mind)
    if cats:
        parts.append(pd.get_dummies(df_c[cats].fillna("Missing").astype(str), drop_first=True, dtype=float))
    mat = pd.concat(parts, axis=1).to_numpy(dtype=float)
    return {pid: mat[i] for i, pid in enumerate(df_c["PAT_ID"].values)}


def crossfit_gbm_ipcw_probs(X_cov, extra_cols, m_uncens, n_splits=5):
    y_bin = m_uncens.astype(int)
    p_base = float(y_bin.mean())
    if int(y_bin.sum()) < n_splits * 2 or int((1 - y_bin).sum()) < n_splits * 2:
        return np.full(len(y_bin), max(p_base, 1e-4))
    X_full = np.hstack([X_cov, StandardScaler().fit_transform(extra_cols)])
    pi_oof = np.zeros(len(y_bin), dtype=float)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=42)
    for tr, va in skf.split(X_full, y_bin):
        clf = HistGradientBoostingClassifier(
            max_depth=3, max_iter=100, learning_rate=0.05, min_samples_leaf=20, random_state=42
        )
        clf.fit(X_full[tr], y_bin[tr])
        pi_oof[va] = clf.predict_proba(X_full[va])[:, 1]
    return np.clip(pi_oof, 1e-4, 0.999)


def run_paired_att_ppi(
    paired_df,
    cal_ici,
    cal_ici_nots,
    labels_ici,
    masks_ici,
    ctrl_df,
    cal_test,
    labels_test,
    masks_test,
    use_no_ts=True,
    use_gbm_ipcw=True,
    cov_map_with_sex=None,
    cov_map_no_sex=None,
):
    """Estimate paired ATT, RR, PPI-corrected ATT (with optional GBM IPCW), and curve-level DFS SEs."""
    rows = []
    ctrl_idx = ctrl_df["_row_idx"].to_numpy(dtype=int)
    n_diseases = min(len(DISEASE_NAMES), cal_ici.shape[1])

    for d_idx in range(n_diseases):
        disease = DISEASE_NAMES[d_idx]
        p_ici_fact = cal_ici[:, d_idx, :]
        p_ici_eval = cal_ici_nots[:, d_idx, :] if use_no_ts else p_ici_fact
        p_ctrl_fact = cal_test[:, d_idx, :]
        y_ici_d, m_ici_d = labels_ici[:, d_idx, :], masks_ici[:, d_idx, :]
        y_ctrl_d, m_ctrl_d = labels_test[:, d_idx, :], masks_test[:, d_idx, :]

        for y in EVAL_YEARS:
            yi = y - 1
            py_all = (y + paired_df["shift"].values) - 1
            vp = (py_all >= 0) & (py_all < p_ici_eval.shape[1])
            ip = paired_df["idx_pre"].values[vp]
            iq = paired_df["idx_post"].values[vp]
            py = py_all[vp]
            pats = paired_df["PAT_ID"].values[vp]
            shifts = paired_df["shift"].values[vp].astype(float)

            pre_vals = p_ici_eval[ip, yi]
            post_vals = p_ici_eval[iq, py]
            post_fact = p_ici_fact[iq, py]
            y_post_all = y_ici_d[iq, py]
            m_post_all = (m_ici_d[iq, py] == 1) & np.isfinite(y_post_all) & np.isfinite(post_fact)

            fin = np.isfinite(pre_vals) & np.isfinite(post_vals) & np.isfinite(post_fact)
            pre_vals, post_vals, post_fact = pre_vals[fin], post_vals[fin], post_fact[fin]
            y_post_all, m_post_all = y_post_all[fin], m_post_all[fin]
            pats, shifts = pats[fin], shifts[fin]
            n_pairs = len(pre_vals)

            pre_mean = float(np.mean(pre_vals)) if n_pairs > 0 else np.nan
            post_mean = float(np.mean(post_vals)) if n_pairs > 0 else np.nan

            if n_pairs >= 2:
                itts = post_vals - pre_vals
                att = float(np.mean(itts))
                se_att = float(np.std(itts, ddof=1) / np.sqrt(n_pairs))
                ci_lo, ci_hi = att - 1.96 * se_att, att + 1.96 * se_att
                _, p_att = ttest_1samp(itts, 0.0)
                if pre_mean > 0 and post_mean > 0:
                    rr = float(post_mean / pre_mean)
                    v_log = (
                        np.var(post_vals, ddof=1) / (post_mean ** 2)
                        + np.var(pre_vals, ddof=1) / (pre_mean ** 2)
                        - 2.0 * np.cov(post_vals, pre_vals, ddof=1)[0, 1] / (post_mean * pre_mean)
                    ) / n_pairs
                    se_log = float(np.sqrt(max(v_log, 0.0)))
                    rr_lo, rr_hi = float(np.exp(np.log(rr) - 1.96 * se_log)), float(np.exp(np.log(rr) + 1.96 * se_log))
                else:
                    rr, rr_lo, rr_hi = np.nan, np.nan, np.nan
            else:
                att = se_att = ci_lo = ci_hi = p_att = rr = rr_lo = rr_hi = np.nan

            # Controls calibration horizon (year + 1, matching paired alignment)
            yc_idx = min(y + 1, p_ctrl_fact.shape[1]) - 1
            f_c = p_ctrl_fact[ctrl_idx, yc_idx]
            y_c = y_ctrl_d[ctrl_idx, yc_idx]
            m_c = (m_ctrl_d[ctrl_idx, yc_idx] == 1) & np.isfinite(y_c) & np.isfinite(f_c)
            n_pre_lab = int(m_c.sum())
            n_post_lab = int(m_post_all.sum())

            corr_pre_terms = y_c[m_c] - f_c[m_c]
            corr_post_terms = y_post_all[m_post_all] - post_fact[m_post_all]
            delta_pre = float(np.mean(corr_pre_terms)) if n_pre_lab > 0 else np.nan
            delta_post_raw = float(np.mean(corr_post_terms)) if n_post_lab > 0 else np.nan

            ess_post = float(n_post_lab)
            cens_sup_pct = np.nan
            top3_wt_pct = np.nan
            att_ppi = se_ppi = ci_lo_ppi = ci_hi_ppi = p_ppi = np.nan
            pre_r_ppi = se_pre_ppi = post_r_ppi = se_post_ppi = np.nan

            if n_pairs >= 2 and n_pre_lab > 1 and n_post_lab > 1:
                pair_term = post_vals - pre_vals
                pre_r_ppi = float(pre_mean + delta_pre)
                se_pre_ppi = float(np.sqrt(max(np.var(pre_vals, ddof=1) / n_pairs + np.var(corr_pre_terms, ddof=1) / n_pre_lab, 0.0)))

                used_ipcw = False
                if use_gbm_ipcw and cov_map_with_sex is not None:
                    cmap = cov_map_no_sex if disease == "SEX" else cov_map_with_sex
                    if n_post_lab >= 10 and (n_pairs - n_post_lab) >= 10 and all(p in cmap for p in pats):
                        X_p = np.vstack([cmap[p] for p in pats])
                        pi_oof = crossfit_gbm_ipcw_probs(X_p, np.column_stack([shifts, pre_vals, post_vals]), m_post_all, n_splits=5)
                        w_aipw = np.where(m_post_all, np.clip(m_post_all.mean() / pi_oof, 0.05, 10.0), 0.0)
                        w_sum = float(np.sum(w_aipw))
                        if w_sum > 0:
                            w_m1 = w_aipw[m_post_all]
                            ess_post = float((w_m1.sum() ** 2) / np.sum(w_m1 ** 2))
                            top3_wt_pct = float(np.sort(w_m1)[-3:].sum() / w_m1.sum() * 100.0)
                            pi_lo, pi_hi = float(np.min(pi_oof[m_post_all])), float(np.max(pi_oof[m_post_all]))
                            cens_sup_pct = float(((pi_oof[~m_post_all] >= pi_lo) & (pi_oof[~m_post_all] <= pi_hi)).mean() * 100.0)

                            res_all = np.where(m_post_all, y_post_all - post_fact, 0.0)
                            delta_post = float(np.sum(w_aipw * res_all) / w_sum)
                            post_r_ppi = float(post_mean + delta_post)
                            phi_post = post_vals + (n_pairs / w_sum) * w_aipw * (res_all - delta_post)
                            se_post_ppi = float(np.sqrt(max(np.var(phi_post, ddof=1) / n_pairs, 0.0)))

                            att_ppi = float(att + delta_post - delta_pre)
                            phi_ici = pair_term + (n_pairs / w_sum) * w_aipw * (res_all - delta_post)
                            var_ppi = float(np.var(phi_ici, ddof=1) / n_pairs + np.var(corr_pre_terms, ddof=1) / n_pre_lab)
                            se_ppi = float(np.sqrt(max(var_ppi, 0.0)))
                            used_ipcw = True

                if not used_ipcw:
                    delta_post = delta_post_raw
                    post_r_ppi = float(post_mean + delta_post)
                    cov_post_c = float(np.cov(post_vals[m_post_all], corr_post_terms, ddof=1)[0, 1])
                    var_post_c = (
                        np.var(post_vals, ddof=1) / n_pairs
                        + np.var(corr_post_terms, ddof=1) / n_post_lab
                        + 2.0 * (n_post_lab / (n_pairs * n_post_lab)) * cov_post_c
                    )
                    se_post_ppi = float(np.sqrt(max(var_post_c, 0.0)))

                    att_ppi = float(att + delta_post - delta_pre)
                    cov_pp = float(np.cov(pair_term[m_post_all], corr_post_terms, ddof=1)[0, 1])
                    var_ppi = (
                        np.var(pair_term, ddof=1) / n_pairs
                        + np.var(corr_pre_terms, ddof=1) / n_pre_lab
                        + np.var(corr_post_terms, ddof=1) / n_post_lab
                        + 2.0 * (n_post_lab / (n_pairs * n_post_lab)) * cov_pp
                    )
                    se_ppi = float(np.sqrt(max(var_ppi, 0.0)))

                if np.isfinite(se_ppi):
                    ci_lo_ppi, ci_hi_ppi = att_ppi - 1.96 * se_ppi, att_ppi + 1.96 * se_ppi
                    p_ppi = float(2 * norm.sf(abs(att_ppi / (se_ppi + 1e-8))))

            rows.append({
                "Disease": disease, "Year": y,
                "N_pairs": n_pairs, "N_pre_labeled": n_pre_lab, "N_post_labeled": n_post_lab,
                "ESS_post": ess_post, "Cens_Support_pct": cens_sup_pct, "Top3_Wt_pct": top3_wt_pct,
                "Delta_PRE": delta_pre, "Delta_POST_raw": delta_post_raw,
                "ATT": att, "SE_ATT": se_att, "ATT_CI_low": ci_lo, "ATT_CI_high": ci_hi, "p_ATT": p_att,
                "RR": rr, "RR_CI_low": rr_lo, "RR_CI_high": rr_hi,
                "ATT_PPI": att_ppi, "SE_ATT_PPI": se_ppi, "ATT_CI_low_PPI": ci_lo_ppi, "ATT_CI_high_PPI": ci_hi_ppi, "p_PPI": p_ppi,
                "Pre_Risk_Pred": pre_mean, "Post_Risk_Pred": post_mean,
                "Pre_Risk_PPI": pre_r_ppi, "Pre_Risk_PPI_SE": se_pre_ppi,
                "Post_Risk_PPI": post_r_ppi, "Post_Risk_PPI_SE": se_post_ppi,
            })

    return pd.DataFrame(rows)


def render_manuscript_table(df_tbl, title, subtitle, output_dir, out_stem, pdf_writer, col_widths=None, fig_w=14.0):
    n_r, _ = df_tbl.shape
    fig_h = max(3.6, 0.34 * (n_r + 1) + 1.55)
    fig, ax = plt.subplots(figsize=(fig_w, fig_h), dpi=300)
    ax.axis("off")

    tbl = ax.table(
        cellText=df_tbl.values.tolist(),
        colLabels=df_tbl.columns.tolist(),
        cellLoc="center",
        loc="center",
        colWidths=col_widths,
        bbox=[0.0, 0.08, 1.0, 0.78],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.3)
    for (ri, cj), cell in tbl.get_celld().items():
        cell.set_edgecolor("none")
        cell.set_linewidth(0.0)
        if ri == 0:
            cell.set_text_props(fontweight="bold", color="#111827")
            cell.set_facecolor("#F3F4F6")
            cell.visible_edges = "TB"
            cell.set_edgecolor("#111827")
            cell.set_linewidth(1.0)
        else:
            is_top_summary = (ri == 1 and str(df_tbl.iloc[0, 0]).startswith("Patients remaining"))
            if is_top_summary:
                cell.set_facecolor("#EFF6FF")
                cell.set_text_props(fontweight="bold", color="#1E3A8A")
                cell.visible_edges = "B"
                cell.set_edgecolor("#93C5FD")
                cell.set_linewidth(0.8)
            else:
                cell.set_facecolor("#FFFFFF" if ri % 2 == 1 else "#F9FAFB")
                if cj == 0:
                    cell.set_text_props(ha="left", fontweight="bold", color="#1F2937")
            if ri == n_r:
                cell.visible_edges = "B"
                cell.set_edgecolor("#111827")
                cell.set_linewidth(1.0)
        if cj == 0 and ri > 0:
            cell.set_text_props(ha="left")

    ax.text(0.0, 0.94, title, fontsize=11.5, fontweight="bold", color="#111827", transform=ax.transAxes, va="bottom")
    ax.text(0.0, 0.01, subtitle, fontsize=8.0, style="italic", color="#4B5563", transform=ax.transAxes, va="bottom")
    fig.savefig(os.path.join(output_dir, f"{out_stem}.png"), dpi=600, bbox_inches="tight")
    fig.savefig(os.path.join(output_dir, f"{out_stem}.pdf"), bbox_inches="tight")
    pdf_writer.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def plot_publication_att_ppi(res_df, pub_diseases, mask_series, title_tag, note_text, output_dir, file_stem, pdf_writer, show_att_ci=False):
    f_df = res_df[res_df["Disease"].isin(pub_diseases)].copy()
    keep_ppi = mask_series.reindex(f_df.index).fillna(False).to_numpy(dtype=bool)
    f_df.loc[~keep_ppi, ["ATT_PPI", "ATT_CI_low_PPI", "ATT_CI_high_PPI"]] = np.nan

    def _fmt_rng(s):
        vals = s.dropna().to_numpy(dtype=float)
        if len(vals) == 0:
            return "—"
        vmin, vmax = int(round(np.min(vals))), int(round(np.max(vals)))
        return f"{vmin:,}" if vmin == vmax else f"{vmin:,}–{vmax:,}"

    has_ess = "ESS_post" in f_df.columns and f_df["ESS_post"].notna().any()
    t_rows = ["Paired ICI cohort (N)", "Post-ICI labeled follow-up (N)"]
    if has_ess:
        t_rows.append("Post-ICI IPCW ESS (included)")
    t_rows.extend(["Pre-label control follow-up (N)", "Diseases meeting criterion"])

    t_cells = [[] for _ in t_rows]
    for yr in EVAL_YEARS:
        yr_all = f_df[f_df["Year"] == yr]
        yr_ok = yr_all[yr_all["ATT_PPI"].notna()]
        ri = 0
        t_cells[ri].append(_fmt_rng(yr_all["N_pairs"])); ri += 1
        t_cells[ri].append(_fmt_rng(yr_ok["N_post_labeled"])); ri += 1
        if has_ess:
            t_cells[ri].append(_fmt_rng(yr_ok["ESS_post"])); ri += 1
        t_cells[ri].append(_fmt_rng(yr_ok["N_pre_labeled"])); ri += 1
        t_cells[ri].append(f"{len(yr_ok)}/{len(pub_diseases)}")

    ncols = 3
    nrows = int(np.ceil(len(pub_diseases) / ncols))
    fig = plt.figure(figsize=(13.5, 2.85 * nrows + 2.75), dpi=300)
    gs = fig.add_gridspec(nrows + 1, ncols, height_ratios=[1.0] * nrows + [0.85], hspace=0.42, wspace=0.24)

    leg_h = []
    for idx, dis in enumerate(pub_diseases):
        r, c = divmod(idx, ncols)
        ax = fig.add_subplot(gs[r, c])
        d = f_df[f_df["Disease"] == dis].sort_values("Year")
        d_att = d.dropna(subset=["ATT"])
        d_ppi = d.dropna(subset=["ATT_PPI", "ATT_CI_low_PPI", "ATT_CI_high_PPI"])

        h_att = h_ppi = None
        if len(d_att) > 0:
            h_att, = ax.plot(d_att["Year"], d_att["ATT"] * 100.0, color="#D97706", marker="o", markersize=4.0, lw=1.9, label="Predicted ATT")
            if show_att_ci:
                ax.fill_between(d_att["Year"], d_att["ATT_CI_low"] * 100.0, d_att["ATT_CI_high"] * 100.0, color="#D97706", alpha=0.16, lw=0)
        if len(d_ppi) > 0:
            h_ppi, = ax.plot(d_ppi["Year"], d_ppi["ATT_PPI"] * 100.0, color="#1D4ED8", marker="s", markersize=4.0, lw=2.1, label="PPI-Corrected ATT (95% CI)")
            ax.fill_between(d_ppi["Year"], d_ppi["ATT_CI_low_PPI"] * 100.0, d_ppi["ATT_CI_high_PPI"] * 100.0, color="#1D4ED8", alpha=0.16, lw=0)
        if not leg_h and h_att is not None and h_ppi is not None:
            leg_h = [h_att, h_ppi]

        ax.axhline(0.0, color="#4B5563", ls="--", lw=0.9, alpha=0.8)
        ax.set_title(PUB_DISEASE_LABELS.get(dis, dis.replace("_", " ").title()), fontsize=10.5, fontweight="bold", pad=6)
        ax.set_xticks(EVAL_YEARS)
        ax.set_xlim(min(EVAL_YEARS) - 0.3, max(EVAL_YEARS) + 0.3)
        ax.grid(axis="y", ls=":", lw=0.6, alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if r == nrows - 1 or idx >= len(pub_diseases) - ncols:
            ax.set_xlabel("Years Since ICI Treatment", fontsize=9.5)
        if c == 0:
            ax.set_ylabel("ATT (Risk Diff., %)", fontsize=9.5)

    ax_t = fig.add_subplot(gs[nrows, :])
    ax_t.axis("off")
    tbl = ax_t.table(
        cellText=t_cells, rowLabels=t_rows, colLabels=[f"Year {yr}" for yr in EVAL_YEARS],
        cellLoc="center", rowLoc="left", loc="center", bbox=[0.20, 0.14, 0.80, 0.72],
    )
    tbl.auto_set_font_size(False)
    tbl.set_fontsize(8.3)
    for (ri, cj), cell in tbl.get_celld().items():
        cell.set_edgecolor("none")
        cell.set_linewidth(0.0)
        if ri == 0:
            cell.set_text_props(fontweight="bold", color="#111827")
            cell.set_facecolor("#F3F4F6")
            cell.visible_edges = "TB"
            cell.set_edgecolor("#111827")
            cell.set_linewidth(0.9)
        else:
            cell.set_facecolor("#FFFFFF" if ri % 2 == 1 else "#F9FAFB")
            if cj == -1:
                cell.set_text_props(fontweight="bold", color="#1F2937")
            if ri == len(t_rows):
                cell.visible_edges = "B"
                cell.set_edgecolor("#111827")
                cell.set_linewidth(0.9)

    ax_t.text(0.0, 0.94, f"Sample Size & Follow-Up Included ({title_tag})", fontsize=10.0, fontweight="bold", color="#111827", transform=ax_t.transAxes, va="bottom")
    ax_t.text(0.0, 0.01, f"Note: {note_text}", fontsize=7.8, style="italic", color="#4B5563", transform=ax_t.transAxes, va="bottom")
    fig.suptitle(f"Estimated Cardiovascular Risk Difference Following ICI Therapy — {title_tag}", fontsize=13.0, fontweight="bold", y=0.995)
    if leg_h:
        fig.legend(handles=leg_h, loc="upper center", bbox_to_anchor=(0.5, 0.968), ncol=2, frameon=False, fontsize=10.0)
    fig.subplots_adjust(top=0.92, bottom=0.03)
    fig.savefig(os.path.join(output_dir, f"{file_stem}.png"), dpi=600, bbox_inches="tight")
    fig.savefig(os.path.join(output_dir, f"{file_stem}.pdf"), bbox_inches="tight")
    pdf_writer.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def plot_dfs_curves(res_df, clinical_diseases, min_ppi_n, output_dir, pdf_writer):
    ncols = 3
    nrows = int(np.ceil(len(clinical_diseases) / ncols))

    # 1. Predicted DFS (NO uncertainty bands)
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.5, 2.9 * nrows + 0.9), dpi=300, sharex=True)
    axes_flat = np.atleast_1d(axes).flatten()
    for idx, dis in enumerate(clinical_diseases):
        ax = axes_flat[idx]
        d = res_df[res_df["Disease"] == dis].sort_values("Year")
        ax.plot(d["Year"], (1.0 - d["Pre_Risk_Pred"]) * 100.0, color="#1D4ED8", marker="o", markersize=4.5, lw=2.0, label="Pre-ICI (Predicted)")
        ax.plot(d["Year"], (1.0 - d["Post_Risk_Pred"]) * 100.0, color="#DC2626", marker="s", markersize=4.5, lw=2.0, label="Post-ICI (Predicted)")
        ax.set_title(PUB_DISEASE_LABELS.get(dis, dis.replace("_", " ").title()), fontsize=10.2, fontweight="bold", pad=5)
        ax.set_xticks(EVAL_YEARS)
        ax.grid(axis="y", ls=":", lw=0.6, alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx >= len(clinical_diseases) - ncols:
            ax.set_xlabel("Years Since ICI Treatment", fontsize=9.2)
        if idx % ncols == 0:
            ax.set_ylabel("Disease-Free Survival (%)", fontsize=9.2)
    for j in range(len(clinical_diseases), len(axes_flat)):
        fig.delaxes(axes_flat[j])
    h, l = axes_flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=2, frameon=False, fontsize=10.0)
    fig.suptitle("Predicted Disease-Free Survival Curves: Pre-ICI vs. Post-ICI", fontsize=13.0, fontweight="bold", y=1.015)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(os.path.join(output_dir, "DFS_predicted_pre_vs_post_by_disease.png"), dpi=600, bbox_inches="tight")
    fig.savefig(os.path.join(output_dir, "DFS_predicted_pre_vs_post_by_disease.pdf"), bbox_inches="tight")
    pdf_writer.savefig(fig, bbox_inches="tight")
    plt.close(fig)

    # 2. PPI-Corrected DFS (WITH valid 95% CIs on each curve)
    fig, axes = plt.subplots(nrows, ncols, figsize=(13.5, 2.9 * nrows + 0.9), dpi=300, sharex=True)
    axes_flat = np.atleast_1d(axes).flatten()
    for idx, dis in enumerate(clinical_diseases):
        ax = axes_flat[idx]
        d = res_df[(res_df["Disease"] == dis) & (res_df["N_post_labeled"] >= min_ppi_n)].sort_values("Year")
        d = d.dropna(subset=["Pre_Risk_PPI", "Post_Risk_PPI", "Pre_Risk_PPI_SE", "Post_Risk_PPI_SE"])
        if len(d) > 0:
            yrs = d["Year"].to_numpy(dtype=float)
            pr, pse = d["Pre_Risk_PPI"].to_numpy(dtype=float), d["Pre_Risk_PPI_SE"].to_numpy(dtype=float)
            qr, qse = d["Post_Risk_PPI"].to_numpy(dtype=float), d["Post_Risk_PPI_SE"].to_numpy(dtype=float)
            ax.plot(yrs, (1.0 - pr) * 100.0, color="#1D4ED8", marker="o", markersize=4.5, lw=2.0, label="Pre-ICI (PPI-Corrected, 95% CI)")
            ax.fill_between(yrs, np.clip((1.0 - (pr + 1.96 * pse)) * 100.0, 0, 100), np.clip((1.0 - (pr - 1.96 * pse)) * 100.0, 0, 100), color="#1D4ED8", alpha=0.16)
            ax.plot(yrs, (1.0 - qr) * 100.0, color="#DC2626", marker="s", markersize=4.5, lw=2.0, label="Post-ICI (PPI-Corrected, 95% CI)")
            ax.fill_between(yrs, np.clip((1.0 - (qr + 1.96 * qse)) * 100.0, 0, 100), np.clip((1.0 - (qr - 1.96 * qse)) * 100.0, 0, 100), color="#DC2626", alpha=0.16)
        ax.set_title(PUB_DISEASE_LABELS.get(dis, dis.replace("_", " ").title()), fontsize=10.2, fontweight="bold", pad=5)
        ax.set_xticks(EVAL_YEARS)
        ax.grid(axis="y", ls=":", lw=0.6, alpha=0.45)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        if idx >= len(clinical_diseases) - ncols:
            ax.set_xlabel("Years Since ICI Treatment", fontsize=9.2)
        if idx % ncols == 0:
            ax.set_ylabel("Disease-Free Survival (%)", fontsize=9.2)
    for j in range(len(clinical_diseases), len(axes_flat)):
        fig.delaxes(axes_flat[j])
    h, l = axes_flat[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", bbox_to_anchor=(0.5, 0.985), ncol=2, frameon=False, fontsize=10.0)
    fig.suptitle(f"PPI-Corrected Disease-Free Survival Curves: Pre-ICI vs. Post-ICI (N_post ≥ {min_ppi_n})", fontsize=13.0, fontweight="bold", y=1.015)
    plt.tight_layout(rect=[0, 0, 1, 0.955])
    fig.savefig(os.path.join(output_dir, "DFS_PPI_corrected_pre_vs_post_by_disease.png"), dpi=600, bbox_inches="tight")
    fig.savefig(os.path.join(output_dir, "DFS_PPI_corrected_pre_vs_post_by_disease.pdf"), bbox_inches="tight")
    pdf_writer.savefig(fig, bbox_inches="tight")
    plt.close(fig)


def run_heterogeneity_analysis(paired_df, cal_ici_nots, clinical_diseases, data_dir, output_dir, pdf_writer):
    """Run multivariable OLS & univariate signed-R^2 analysis of individual-level ICI effects (Years 1-10)."""
    tab_path = os.path.join(data_dir, TABULAR_FULL_CSV)
    tab_hdr = pd.read_csv(tab_path, nrows=0).columns.tolist()
    req_cols = [
        "ECG_PATH", "AGE_AT_ECG", "SEX", "hypertension", "diabetes",
        "BMI_ever_above_30", "LDL_VALUE_ever_above_100",
        "HDL_VALUE_ever_below_40", "TOTAL_CHOL_VALUE_ever_above_200",
    ]
    tab_df = pd.read_csv(tab_path, usecols=[c for c in req_cols if c in tab_hdr])
    tab_df["ECG_PATH_pre"] = normalize_ecg_path(tab_df["ECG_PATH"], replace_npy=True)
    tab_df = tab_df.drop(columns=["ECG_PATH"]).drop_duplicates("ECG_PATH_pre", keep="first")

    base_p = paired_df[["PAT_ID", "ECG_PATH_pre", "idx_pre", "idx_post", "shift"]].merge(tab_df, on="ECG_PATH_pre", how="left")

    pred_specs = []
    if "AGE_AT_ECG" in base_p.columns:
        base_p["age_10yr"] = pd.to_numeric(base_p["AGE_AT_ECG"], errors="coerce") / 10.0
        pred_specs.append(("age_10yr", "Age\n(+10 yrs)"))
    if "SEX" in base_p.columns:
        s = base_p["SEX"]
        base_p["sex_male"] = (s == 1).astype(float) if pd.api.types.is_numeric_dtype(s) else s.astype(str).str.strip().str.upper().isin(["M", "MALE", "1"]).astype(float)
        base_p.loc[s.isna(), "sex_male"] = np.nan
        pred_specs.append(("sex_male", "Male\nSex"))
    for col, lbl in [
        ("hypertension", "Hypertension"), ("diabetes", "Diabetes"),
        ("BMI_ever_above_30", "Obesity\n(BMI≥30)"), ("LDL_VALUE_ever_above_100", "High LDL\n(≥100)"),
        ("HDL_VALUE_ever_below_40", "Low HDL\n(<40)"), ("TOTAL_CHOL_VALUE_ever_above_200", "High Chol\n(≥200)"),
    ]:
        if col in base_p.columns:
            base_p[col] = pd.to_numeric(base_p[col], errors="coerce").fillna(0.0)
            pred_specs.append((col, lbl))
    pred_specs.append(("pre_risk_10pct", "Pre-ICI Risk\n(+10%)"))
    pred_cols = [c for c, _ in pred_specs]
    clin_cols = [c for c in pred_cols if c != "pre_risk_10pct"]
    lbl_map = dict(pred_specs)

    rows = []
    for dis in clinical_diseases:
        if dis not in DISEASE_NAMES:
            continue
        d_idx = DISEASE_NAMES.index(dis)
        for yr in EVAL_YEARS:
            yi = yr - 1
            py = (yr + base_p["shift"].values) - 1
            vp = (py >= 0) & (py < cal_ici_nots.shape[2])
            sub = base_p.loc[vp].copy()
            pre_r = cal_ici_nots[sub["idx_pre"].values, d_idx, yi]
            post_r = cal_ici_nots[sub["idx_post"].values, d_idx, py[vp]]
            sub["ind_eff"] = (post_r - pre_r) * 100.0
            sub["pre_risk_10pct"] = pre_r * 10.0
            sub = sub.dropna(subset=["ind_eff"] + pred_cols)
            if len(sub) < 30:
                continue
            active = [c for c in pred_cols if sub[c].nunique() >= 2]
            active_c = [c for c in clin_cols if c in active]
            yv = sub["ind_eff"].to_numpy(dtype=float)
            try:
                ols_f = sm.OLS(yv, sm.add_constant(sub[active].astype(float), has_constant="add")).fit(cov_type="HC0")
                r2_f = float(ols_f.rsquared)
                r2_c = float(sm.OLS(yv, sm.add_constant(sub[active_c].astype(float), has_constant="add")).fit().rsquared) if active_c else 0.0
            except Exception:
                continue

            for pc in active:
                b, se, p = float(ols_f.params[pc]), float(ols_f.bse[pc]), float(ols_f.pvalues[pc])
                xu = sub[pc].to_numpy(dtype=float)
                if np.std(xu) > 0 and np.std(yv) > 0:
                    pr, up = pearsonr(xu, yv)
                    pr, up, ur2, sr2 = float(pr), float(up), float(pr ** 2), float(np.sign(pr) * (pr ** 2) * 100.0)
                else:
                    pr = up = ur2 = sr2 = np.nan
                rows.append({
                    "disease": dis, "disease_label": PUB_DISEASE_LABELS.get(dis, dis.replace("_", " ").title()),
                    "year": yr, "predictor": pc, "beta": b, "se": se, "p_value": p,
                    "pearson_r": pr, "univar_r2": ur2, "signed_r2_pct": sr2, "univar_p": up,
                    "r2_full": r2_f, "r2_clin_only": r2_c, "r2_added_pre_risk": max(r2_f - r2_c, 0.0), "N": len(sub),
                })

    if not rows:
        return
    reg_df = pd.DataFrame(rows)
    for pcol, qall, q10 in [("p_value", "q_fdr_all", "q_fdr_yr10"), ("univar_p", "univar_q_fdr_all", "univar_q_fdr_yr10")]:
        reg_df[qall] = np.nan
        reg_df[q10] = np.nan
        vp = np.isfinite(reg_df[pcol])
        if vp.sum() > 0:
            reg_df.loc[vp, qall] = multipletests(reg_df.loc[vp, pcol], method="fdr_bh")[1]
        v10 = vp & (reg_df["year"] == 10)
        if v10.sum() > 0:
            reg_df.loc[v10, q10] = multipletests(reg_df.loc[v10, pcol], method="fdr_bh")[1]

    reg_df.to_csv(os.path.join(output_dir, "individual_effect_predictors_by_disease_year.csv"), index=False)

    df10 = reg_df[reg_df["year"] == 10]
    if len(df10) == 0:
        return
    r2_10 = df10.groupby(["disease", "disease_label"], as_index=False).first().sort_values("r2_full", ascending=False).reset_index(drop=True)
    dis_order = r2_10["disease"].tolist()
    dis_labels = r2_10["disease_label"].tolist()

    for val_col, q_col, fmt_fn, cbar_lbl, title_prefix, stem in [
        ("beta", "q_fdr_yr10", lambda v, s: f"{v:+.2f}{s}",
         "Adjusted Change in 10-Year Individual ICI Risk Difference (pp)\nBH-FDR: * q<0.05, ** q<0.01, *** q<0.001",
         "Baseline Predictors of 10-Year Individual-Level ICI Risk Difference", "manuscript_10yr_individual_effect_predictors"),
        ("signed_r2_pct", "univar_q_fdr_yr10", lambda v, s: f"{v:+.1f}%{s}",
         "Univariate Signed $R^2$ = sign($r$) × $r^2$ (%)\nBH-FDR: * q<0.05, ** q<0.01, *** q<0.001",
         "Univariate Signed $R^2$ Correlations with 10-Year Individual-Level ICI Risk Difference", "manuscript_10yr_individual_effect_predictors_signed_r2"),
    ]:
        vpiv = df10.pivot(index="disease", columns="predictor", values=val_col).reindex(index=dis_order, columns=pred_cols)
        qpiv = df10.pivot(index="disease", columns="predictor", values=q_col).reindex(index=dis_order, columns=pred_cols)
        vals = vpiv.to_numpy(dtype=float)
        vmax = max(float(np.nanpercentile(np.abs(vals), 96)) if np.isfinite(vals).any() else 1.0, 0.5)

        fig = plt.figure(figsize=(14.5, max(6.2, 0.44 * len(dis_order) + 2.2)), dpi=300)
        gs = fig.add_gridspec(1, 2, width_ratios=[3.6, 1.35], wspace=0.08)
        ax_hm = fig.add_subplot(gs[0, 0])
        im = ax_hm.imshow(vals, cmap="RdBu_r", vmin=-vmax, vmax=vmax, aspect="auto")
        for ri in range(len(dis_order)):
            for ci in range(len(pred_cols)):
                v, qv = vals[ri, ci], qpiv.iloc[ri, ci]
                if not np.isfinite(v):
                    continue
                st = "***" if qv < 0.001 else ("**" if qv < 0.01 else ("*" if qv < 0.05 else ""))
                tc = "white" if abs(v) > 0.58 * vmax else "#111827"
                ax_hm.text(ci, ri, fmt_fn(v, st), ha="center", va="center", fontsize=7.5, color=tc, fontweight="bold" if st else "normal")
        ax_hm.set_xticks(np.arange(len(pred_cols)))
        ax_hm.set_xticklabels([lbl_map[c] for c in pred_cols], fontsize=8.8, fontweight="bold")
        ax_hm.xaxis.tick_top()
        ax_hm.set_yticks(np.arange(len(dis_order)))
        ax_hm.set_yticklabels(dis_labels, fontsize=9.2)
        cbar = fig.colorbar(im, ax=ax_hm, orientation="horizontal", fraction=0.045, pad=0.05, aspect=35)
        cbar.set_label(cbar_lbl, fontsize=8.5)

        ax_r2 = fig.add_subplot(gs[0, 1], sharey=ax_hm)
        yp = np.arange(len(dis_order))
        rc = r2_10["r2_clin_only"].fillna(0.0).to_numpy(dtype=float) * 100.0
        ra = r2_10["r2_added_pre_risk"].fillna(0.0).to_numpy(dtype=float) * 100.0
        rt = r2_10["r2_full"].fillna(0.0).to_numpy(dtype=float) * 100.0
        ax_r2.barh(yp, rc, height=0.68, color="#3B82F6", alpha=0.88, label="Age, Sex & Baseline CVD")
        ax_r2.barh(yp, ra, left=rc, height=0.68, color="#D97706", alpha=0.90, label="+ Pre-ICI ECG Risk")
        mx = max(float(np.nanmax(rt)) * 1.22, 10.0)
        for ri, tot in enumerate(rt):
            ax_r2.text(tot + 0.015 * mx, ri, f"{tot:.1f}%", va="center", ha="left", fontsize=8.0, fontweight="bold")
        ax_r2.set_xlim(0, mx)
        ax_r2.set_xlabel("Multivariable $R^2$ (%)", fontsize=9.2, fontweight="bold")
        ax_r2.set_title("Model $R^2$", fontsize=10.0, fontweight="bold", pad=12)
        ax_r2.tick_params(axis="y", left=False, labelleft=False)
        ax_r2.spines["top"].set_visible(False)
        ax_r2.spines["right"].set_visible(False)
        ax_r2.legend(loc="lower right", fontsize=8.0)

        fig.suptitle(f"{title_prefix} (N = {int(r2_10['N'].median()):,})", fontsize=12.6, fontweight="bold", y=1.01)
        fig.savefig(os.path.join(output_dir, f"{stem}.png"), dpi=600, bbox_inches="tight")
        fig.savefig(os.path.join(output_dir, f"{stem}.pdf"), bbox_inches="tight")
        pdf_writer.savefig(fig, bbox_inches="tight")
        plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Standardized manuscript evaluation, PS matching, GBM IPCW, PPI, figures & tables.")
    parser.add_argument("--run", required=True, help="Model run prefix (loads <run>_latest_PREDS.pt and <run>_latest_CALIBRATED.pt).")
    parser.add_argument("--data_dir", default=DEIDPATH, help="Directory containing de-identified CSV files.")
    parser.add_argument("--match_controls", action="store_true", help="Match Controls to Pre-ICI on baseline covariates.")
    parser.add_argument("--match_method", choices=["ps_match", "common_support"], default="ps_match")
    parser.add_argument("--match_ratio", type=int, default=1, help="Max matched controls per ICI patient (default: 1).")
    parser.add_argument("--caliper_sd", type=float, default=0.05, help="Caliper width in SDs of logit-PS (default: 0.05).")
    parser.add_argument("--use_gbm_ipcw", action="store_true", help="Apply 5-fold cross-fitted GBM IPCW to Post-ICI PPI residuals.")
    parser.add_argument("--base_att_no_ts", action="store_true", help="Use pred_no_Ts for base ATT while keeping factual pred for PPI residuals.")
    parser.add_argument("--shift_mode", choices=["post_only", "elapsed"], default="post_only")
    parser.add_argument("--min_ppi_n", type=int, default=50, help="Minimum post-ICI labeled N for unfiltered publication figure.")
    parser.add_argument("--output_dir", default="outputs/manuscript", help="Directory for CSVs and standalone figures.")
    parser.add_argument("--figure_dir", default="figures/manuscript", help="Directory for compiled PDF report.")
    args = parser.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    os.makedirs(args.figure_dir, exist_ok=True)

    # 1. Load metadata, timestamps, and calibrated model predictions
    ages = pd.read_csv(os.path.join(args.data_dir, TABULAR_FULL_CSV), usecols=["ECG_PATH", "AGE_AT_ECG"])
    over_18 = ages.loc[ages["AGE_AT_ECG"] >= 18, "ECG_PATH"]
    metadata = pd.read_csv(os.path.join(args.data_dir, METADATA_DEFAULT_CSV))
    metadata = metadata[metadata["ECG_PATH"].isin(over_18)].copy()
    metadata["ECG_PATH"] = normalize_ecg_path(metadata["ECG_PATH"], replace_npy=True)
    metadata_unique = metadata.drop_duplicates("ECG_PATH", keep="first").copy()

    days_since = pd.read_csv(os.path.join(args.data_dir, ICI_DAYS_SINCE_CSV))
    days_since["ECG_PATH"] = normalize_ecg_path(days_since["ECG_PATH"], replace_npy=True)
    days_since = days_since.drop_duplicates("ECG_PATH", keep="first")

    data_preds = torch.load(f"{args.run}_latest_PREDS.pt", weights_only=False)
    data_cal = torch.load(f"{args.run}_latest_CALIBRATED.pt", weights_only=False)

    cal_test = to_numpy(data_cal["calibrated_probs_test_tensor"]).astype(float)
    cal_test_nots = to_numpy(data_cal["calibrated_probs_test_no_Ts_tensor"]).astype(float)
    cal_ici = to_numpy(data_cal["calibrated_probs_ici_tensor"]).astype(float)
    cal_ici_nots = to_numpy(data_cal["calibrated_probs_ici_no_Ts_tensor"]).astype(float)
    labels_test, masks_test = to_numpy(data_preds["labels_test"]).astype(float), to_numpy(data_preds["masks_test"]).astype(float)
    labels_ici, masks_ici = to_numpy(data_preds["labels_ici"]).astype(float), to_numpy(data_preds["masks_ici"]).astype(float)

    ids_test_flat = [normalize_ecg_path(pd.Series([i]), replace_npy=True).iloc[0] for sub in data_preds["ids_test"] for i in sub][:len(cal_test)]
    ids_ici_flat = [normalize_ecg_path(pd.Series([i]), replace_npy=True).iloc[0] for sub in data_preds["ids_ici"] for i in sub][:len(cal_ici)]

    if len(cal_ici_nots) != len(cal_ici) and "ids_ici_no_Ts2" in data_preds:
        ids_nt = [normalize_ecg_path(pd.Series([i]), replace_npy=True).iloc[0] for sub in data_preds["ids_ici_no_Ts2"] for i in sub]
        imap = {p: idx for idx, p in enumerate(ids_nt)}
        aligned = np.full_like(cal_ici, np.nan)
        for idx, p in enumerate(ids_ici_flat):
            if p in imap:
                aligned[idx] = cal_ici_nots[imap[p]]
        cal_ici_nots = aligned

    # 2. Build full ICI cohort and paired Before-and-After ICI cohort
    ici_sub = metadata_unique[metadata_unique["ICI_THERAPY"].fillna(False).astype(bool)].merge(days_since, on="ECG_PATH", how="left")
    ici_sub[DAYS_SINCE_FIRST_TREATMENT_COL] = pd.to_numeric(ici_sub[DAYS_SINCE_FIRST_TREATMENT_COL], errors="coerce")
    valid_t = ici_sub[DAYS_SINCE_FIRST_TREATMENT_COL].notna()
    full_ici_ecgs = ici_sub.loc[valid_t, ["PAT_ID", "ECG_PATH", DAYS_SINCE_FIRST_TREATMENT_COL]].copy()

    pre_ici = ici_sub[valid_t & (ici_sub[DAYS_SINCE_FIRST_TREATMENT_COL] <= 0)]
    post_ici = ici_sub[valid_t & (ici_sub[DAYS_SINCE_FIRST_TREATMENT_COL] > 0) & (ici_sub[DAYS_SINCE_FIRST_TREATMENT_COL] < 365 * 3)]
    closest_pre = pre_ici.loc[pre_ici.groupby("PAT_ID")[DAYS_SINCE_FIRST_TREATMENT_COL].idxmax()]
    latest_post = post_ici.loc[post_ici.groupby("PAT_ID")[DAYS_SINCE_FIRST_TREATMENT_COL].idxmax()]

    ici_idx_map = {p: idx for idx, p in enumerate(ids_ici_flat)}
    paired_df = closest_pre[["PAT_ID", "ECG_PATH", DAYS_SINCE_FIRST_TREATMENT_COL]].merge(
        latest_post[["PAT_ID", "ECG_PATH", DAYS_SINCE_FIRST_TREATMENT_COL]], on="PAT_ID", suffixes=("_pre", "_post")
    )
    paired_df["idx_pre"] = paired_df["ECG_PATH_pre"].map(ici_idx_map)
    paired_df["idx_post"] = paired_df["ECG_PATH_post"].map(ici_idx_map)
    paired_df = paired_df.dropna(subset=["idx_pre", "idx_post"]).reset_index(drop=True)
    paired_df["idx_pre"] = paired_df["idx_pre"].astype(int)
    paired_df["idx_post"] = paired_df["idx_post"].astype(int)
    raw_shift = (
        (paired_df[f"{DAYS_SINCE_FIRST_TREATMENT_COL}_post"] - paired_df[f"{DAYS_SINCE_FIRST_TREATMENT_COL}_pre"]) / 365.0
        if args.shift_mode == "elapsed"
        else paired_df[f"{DAYS_SINCE_FIRST_TREATMENT_COL}_post"] / 365.0
    )
    paired_df["shift"] = raw_shift.round().astype(int)
    patients_both = set(paired_df["PAT_ID"])

    # 3. Build Controls cohort (+ optional PS matching)
    ctrl_df = pd.DataFrame({"ECG_PATH": ids_test_flat, "_row_idx": np.arange(len(ids_test_flat))}).merge(
        metadata_unique[["ECG_PATH", "PAT_ID", "ECG_TIME_SINCE"]], on="ECG_PATH", how="inner"
    )
    ctrl_df = ctrl_df[ctrl_df["ECG_TIME_SINCE"] < 100]
    ctrl_df = ctrl_df.loc[ctrl_df.groupby("PAT_ID")["ECG_TIME_SINCE"].idxmax()].reset_index(drop=True)

    if args.match_controls:
        ici_match_df = pd.concat([
            paired_df[["PAT_ID", "ECG_PATH_pre"]].rename(columns={"ECG_PATH_pre": "ECG_PATH"}).assign(PRE_ICI_STATUS=True, ECG_TO_USE_FOR_ANALYSIS=True),
            paired_df[["PAT_ID", "ECG_PATH_post"]].rename(columns={"ECG_PATH_post": "ECG_PATH"}).assign(PRE_ICI_STATUS=False, ECG_TO_USE_FOR_ANALYSIS=True),
        ], ignore_index=True)
        ctrl_df = match_controls_to_ici(
            ici_subset_merged=ici_match_df,
            test_ecg_df=ctrl_df,
            metadata_unique=metadata_unique,
            deidpath=args.data_dir,
            figure_dir=args.figure_dir,
            output_dir=args.output_dir,
            method=args.match_method,
            match_ratio=args.match_ratio,
            caliper_sd=args.caliper_sd,
        )

    cov_with_sex = cov_no_sex = None
    if args.use_gbm_ipcw:
        pre_cov_df = paired_df[["PAT_ID", "ECG_PATH_pre"]].rename(columns={"ECG_PATH_pre": "ECG_PATH"})
        cov_with_sex = build_ipcw_cov_lookup(pre_cov_df, metadata_unique, args.data_dir, include_sex=True)
        cov_no_sex = build_ipcw_cov_lookup(pre_cov_df, metadata_unique, args.data_dir, include_sex=False)

    # 4. Run Paired ATT + PPI + GBM IPCW
    print(f"Running paired ATT/PPI (N_pairs={len(paired_df):,}, N_controls={len(ctrl_df):,}, GBM_IPCW={args.use_gbm_ipcw}, base_no_Ts={args.base_att_no_ts})...")
    res_df = run_paired_att_ppi(
        paired_df, cal_ici, cal_ici_nots, labels_ici, masks_ici,
        ctrl_df, cal_test, labels_test, masks_test,
        use_no_ts=args.base_att_no_ts, use_gbm_ipcw=args.use_gbm_ipcw,
        cov_map_with_sex=cov_with_sex, cov_map_no_sex=cov_no_sex,
    )
    res_df.to_csv(os.path.join(args.output_dir, "att_ppi_results_by_year.csv"), index=False)

    pub_diseases = [d for d in DEFAULT_PUB_DISEASES if d in set(res_df["Disease"])]
    clinical_diseases = [d for d in pub_diseases if d != "SEX"]

    # 5. Generate all manuscript figures & tables into compiled PDF report
    pdf_path = os.path.join(args.figure_dir, "manuscript_report.pdf")
    with PdfPages(pdf_path) as pdf_writer:
        # 5A. Main Publication ATT/PPI Figure + Filtered Figures (Overlap >= 90%, ESS >= 30, ESS >= 15)
        plot_publication_att_ppi(
            res_df, pub_diseases, res_df["N_post_labeled"] >= args.min_ppi_n,
            title_tag=f"N_post ≥ {args.min_ppi_n}",
            note_text=f"Predicted ATT is shown for all years; PPI-corrected ATT (95% CI) shown where N_post ≥ {args.min_ppi_n}.",
            output_dir=args.output_dir, file_stem="ATT_PPI_publication_figure", pdf_writer=pdf_writer, show_att_ci=False,
        )
        if args.use_gbm_ipcw:
            plot_publication_att_ppi(
                res_df, pub_diseases, (res_df["Cens_Support_pct"] >= 90.0) & (res_df["N_post_labeled"] >= 10),
                title_tag="IPCW Support Overlap ≥ 90%",
                note_text="Predicted ATT shown for all years (no CI); PPI-corrected ATT (95% CI) shown where censored-support overlap ≥ 90%.",
                output_dir=args.output_dir, file_stem="ATT_PPI_publication_figure_overlap90", pdf_writer=pdf_writer,
            )
            for ess_thr, stem in [(30.0, "ATT_PPI_publication_figure_ess30"), (15.0, "ATT_PPI_publication_figure_ess15")]:
                plot_publication_att_ppi(
                    res_df, pub_diseases, res_df["ESS_post"] >= ess_thr,
                    title_tag=f"IPCW ESS ≥ {int(ess_thr)}",
                    note_text=f"Predicted ATT shown for all years (no CI); PPI-corrected ATT (95% CI) shown where Post-ICI IPCW ESS ≥ {int(ess_thr)}.",
                    output_dir=args.output_dir, file_stem=stem, pdf_writer=pdf_writer,
                )

        # 5B. Disease-Free Survival Curves
        plot_dfs_curves(res_df, clinical_diseases, args.min_ppi_n, args.output_dir, pdf_writer)

        # 5C. Table 1: Model-Predicted RD & RR at Years 1, 5, 10
        t1_rows = []
        for dis in clinical_diseases:
            row = {"Disease": PUB_DISEASE_LABELS.get(dis, dis.replace("_", " ").title())}
            for yr in [1, 5, 10]:
                s = res_df[(res_df["Disease"] == dis) & (res_df["Year"] == yr)]
                if len(s) > 0 and pd.notna(s.iloc[0]["ATT"]):
                    r0 = s.iloc[0]
                    row[f"Yr {yr} RD, % (95% CI)"] = f"{r0['ATT']*100:+.2f} ({r0['ATT_CI_low']*100:+.2f}, {r0['ATT_CI_high']*100:+.2f})"
                    row[f"Yr {yr} RR (95% CI)"] = f"{r0['RR']:.2f} ({r0['RR_CI_low']:.2f}, {r0['RR_CI_high']:.2f})" if pd.notna(r0["RR"]) else "—"
                else:
                    row[f"Yr {yr} RD, % (95% CI)"] = "—"
                    row[f"Yr {yr} RR (95% CI)"] = "—"
            t1_rows.append(row)
        t1_df = pd.DataFrame(t1_rows)
        t1_df.to_csv(os.path.join(args.output_dir, "table_predicted_ici_rd_rr_yr1_5_10.csv"), index=False)
        render_manuscript_table(
            t1_df, "Model-Predicted ICI Cardiovascular Risk Change at Years 1, 5, and 10",
            "RD = Risk Difference in percentage points (Post − Pre, paired 95% CI); RR = Risk Ratio (Post / Pre, paired delta-method 95% CI).",
            args.output_dir, "table_predicted_ici_rd_rr_yr1_5_10", pdf_writer,
            col_widths=[0.24, 0.135, 0.118, 0.135, 0.118, 0.135, 0.119], fig_w=14.8,
        )

        # 5D. Table 2: Full-ICI Observed Outcomes at Years 0, 1, 5, 10 (Anchored at ICI Start)
        fu_path = os.path.join(args.data_dir, FOLLOW_UP_CSV)
        lbl_path = os.path.join(args.data_dir, LABELS_DEFAULT_CSV)
        if os.path.exists(fu_path) and os.path.exists(lbl_path):
            anc = full_ici_ecgs.copy()
            anc["_abs"] = anc[DAYS_SINCE_FIRST_TREATMENT_COL].abs()
            anc = anc.loc[anc.groupby("PAT_ID")["_abs"].idxmin()].copy()
            anc["ECG_NORM"] = normalize_ecg_path(anc["ECG_PATH"], replace_npy=True)
            anc["shift_yrs"] = anc[DAYS_SINCE_FIRST_TREATMENT_COL] / 365.0
            fu_df = pd.read_csv(fu_path, usecols=["ECG_PATH", "YEAR_FU"])
            fu_df["ECG_NORM"] = normalize_ecg_path(fu_df["ECG_PATH"], replace_npy=True)
            anc["FU_SINCE_ICI"] = anc["ECG_NORM"].map(fu_df.groupby("ECG_NORM")["YEAR_FU"].min()) + anc["shift_yrs"]
            anc = anc[np.isfinite(anc["FU_SINCE_ICI"]) & (anc["FU_SINCE_ICI"] >= 0)].copy()

            lbl_df = pd.read_csv(lbl_path, usecols=["ECG_PATH", "DISEASE", "YEAR"])
            lbl_df["ECG_NORM"] = normalize_ecg_path(lbl_df["ECG_PATH"], replace_npy=True)
            lbl_first = lbl_df[lbl_df["ECG_NORM"].isin(set(anc["ECG_NORM"])) & lbl_df["DISEASE"].isin(clinical_diseases)].groupby(["ECG_NORM", "DISEASE"], as_index=False)["YEAR"].min()
            lbl_first = lbl_first.merge(anc[["PAT_ID", "ECG_NORM", "shift_yrs"]], on="ECG_NORM", how="inner")
            lbl_first["YEAR_SINCE_ICI"] = lbl_first["YEAR"] + lbl_first["shift_yrs"]

            u_by_h = {h: set(anc.loc[anc["FU_SINCE_ICI"] >= h, "PAT_ID"]) for h in [0, 1, 5, 10]}
            t2_rows = [{"Disease": "Patients remaining uncensored (N)", "Year 0 (Pre-ICI)": f"{len(u_by_h[0]):,}", "Year 1": f"{len(u_by_h[1]):,}", "Year 5": f"{len(u_by_h[5]):,}", "Year 10": f"{len(u_by_h[10]):,}"}]
            for dis in clinical_diseases:
                dev = lbl_first[lbl_first["DISEASE"] == dis]
                r2 = {"Disease": PUB_DISEASE_LABELS.get(dis, dis.replace("_", " ").title())}
                for h, cl in [(0, "Year 0 (Pre-ICI)"), (1, "Year 1"), (5, "Year 5"), (10, "Year 10")]:
                    nu = len(u_by_h[h])
                    nev = int(dev.loc[(dev["PAT_ID"].isin(u_by_h[h])) & (dev["YEAR_SINCE_ICI"] <= h), "PAT_ID"].nunique()) if nu > 0 else 0
                    r2[cl] = f"{nev:,} ({100.0 * nev / nu:.1f}%)" if nu > 0 else "—"
                t2_rows.append(r2)
            t2_df = pd.DataFrame(t2_rows)
            t2_df.to_csv(os.path.join(args.output_dir, "table_full_ici_actual_outcomes_yr0_1_5_10.csv"), index=False)
            render_manuscript_table(
                t2_df, f"Observed Cumulative Cardiovascular Outcomes in Full ICI Cohort Anchored at ICI Start (N = {len(anc):,})",
                "Includes all adult ICI patients with valid timestamp; counts show uncensored patients (follow-up ≥ Year X) with diagnosis by Year X.",
                args.output_dir, "table_full_ici_actual_outcomes_yr0_1_5_10", pdf_writer,
                col_widths=[0.36, 0.16, 0.16, 0.16, 0.16], fig_w=12.5,
            )

        # 5E. Table 3: AUROC Tables (Heldout Test & ICI, Years 1-10 + Per-Disease Mean)
        for auc_src, label_txt, stem in [
            (compute_auc_table(labels_test, cal_test, cal_test_nots, masks_test), "Heldout Test Set", "table_auroc_test_yr1_10"),
            (compute_auc_table(labels_ici, cal_ici, cal_ici_nots, masks_ici), "Heldout ICI Cohort", "table_auroc_ici_yr1_10"),
        ]:
            piv = auc_src[auc_src["Disease"].isin(pub_diseases) & auc_src["Year"].isin(EVAL_YEARS)].pivot(index="Disease", columns="Year", values="AUC").reindex(index=pub_diseases, columns=EVAL_YEARS)
            piv["Mean (Yr 1–10)"] = piv[EVAL_YEARS].mean(axis=1, skipna=True)
            m_row = piv.mean(axis=0, skipna=True)
            piv.index = [PUB_DISEASE_LABELS.get(d, d.replace("_", " ").title()) for d in piv.index]
            piv.loc["Mean Across Diseases"] = m_row
            disp = pd.DataFrame({"Disease": piv.index})
            for yr in EVAL_YEARS:
                disp[f"Yr {yr}"] = [f"{v:.3f}" if pd.notna(v) else "—" for v in piv[yr]]
            disp["Mean (Yr 1–10)"] = [f"{v:.3f}" if pd.notna(v) else "—" for v in piv["Mean (Yr 1–10)"]]
            disp.to_csv(os.path.join(args.output_dir, f"{stem}.csv"), index=False)
            render_manuscript_table(
                disp, f"Model AUROC Across Years 1–10 ({label_txt})",
                "Calibrated factual model AUROC on uncensored labels (mask = 1) with per-disease mean across Years 1–10.",
                args.output_dir, stem, pdf_writer,
                col_widths=[0.24] + [0.066] * len(EVAL_YEARS) + [0.10], fig_w=14.8,
            )

        # 5F. Individual-Level Heterogeneity Figures (Multivariable beta & Signed R^2)
        run_heterogeneity_analysis(paired_df, cal_ici_nots, clinical_diseases, args.data_dir, args.output_dir, pdf_writer)

    print(f"Evaluation complete! Outputs saved to {args.output_dir}/ and {pdf_path}")


if __name__ == "__main__":
    main()
