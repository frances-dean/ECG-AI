"""Propensity-score matching and common-support trimming of control ECGs to the paired ICI cohort."""

import os

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from utils.paths import TABULAR_FULL_CSV

TREATMENT_COVS = [
    "ANY_CANCER_SURGERY", "TARGET_THERAPY",
    "ALKYLATING_AGENTS", "PLATNIUM_AGENTS", "ANTIMETABOLITES",
    "ANTITUMOR_ANTIBIOTICS", "TOPOISOMERASE_INHIB", "ANTHRACYCLINES",
    "VINCA_ALKALOID_TAXANES", "HORMONE_THERAPY", "CAR_T_THERAPY", "ADCs",
    "MONOCLONAL_ANTIBODIES", "BIOSPECIFIC_ANTIBODIES",
    "CYTOKINES_IMMUNOMODULATORS", "OTHER_IMMUNE_CELL", "TRAD_CHEMO",
    "RADIATION",
]

CVD_DEMO_COVS = [
    "AGE_AT_ECG", "AGE_AT_DIAGNOSIS", "RACE_ETHNICITY", "SEX",
    "diabetes", "hypertension",
    "LDL_VALUE_mean", "LDL_VALUE_ever_above_100",
    "HDL_VALUE_mean", "HDL_VALUE_ever_below_40",
    "TOTAL_CHOL_VALUE_mean", "TOTAL_CHOL_VALUE_ever_above_200",
    "BMI_mean", "BMI_ever_above_30",
]


def match_controls_to_ici(
    ici_subset_merged,
    test_ecg_df,
    metadata_unique,
    deidpath,
    figure_dir,
    output_dir,
    method="ps_match",
    match_ratio=1,
    caliper_sd=0.05,
    common_support_quantiles=(0.01, 0.99),
    match_cols=None,
    random_state=42,
):
    """Select controls most similar to the paired pre-ICI cohort on baseline covariates."""
    os.makedirs(figure_dir, exist_ok=True)
    os.makedirs(output_dir, exist_ok=True)

    print("\n" + "=" * 78)
    print(f"CONTROL MATCHING ({method.upper()}) — MATCHING CONTROLS TO PAIRED PRE-ICI COHORT")
    print("=" * 78)

    ici_pre_ecgs = (
        ici_subset_merged[
            (ici_subset_merged["PRE_ICI_STATUS"].astype(bool))
            & (ici_subset_merged["ECG_TO_USE_FOR_ANALYSIS"].astype(bool))
        ][["ECG_PATH", "PAT_ID"]]
        .drop_duplicates(subset=["PAT_ID"], keep="first")
        .copy()
    )
    ici_pre_ecgs["TREATED"] = 1

    ctrl_ecgs = test_ecg_df[["ECG_PATH", "PAT_ID"]].drop_duplicates(subset=["PAT_ID"], keep="first").copy()
    ctrl_ecgs["TREATED"] = 0

    cohort = pd.concat([ici_pre_ecgs, ctrl_ecgs], ignore_index=True)

    tab_path = os.path.join(deidpath, TABULAR_FULL_CSV)
    tab_header = pd.read_csv(tab_path, nrows=0).columns.tolist()

    if match_cols is not None and len(match_cols) > 0:
        requested = [c.strip() for c in match_cols if str(c).strip()]
        avail_meta = [c for c in requested if c in metadata_unique.columns]
        avail_tab = [c for c in requested if c in tab_header and c not in avail_meta]
    else:
        avail_meta = [c for c in ["CANCER_SITE_NAME"] + TREATMENT_COVS if c in metadata_unique.columns]
        avail_tab = [c for c in CVD_DEMO_COVS if c in tab_header and c not in avail_meta]

    if avail_meta:
        meta_sub = metadata_unique[["ECG_PATH"] + avail_meta].drop_duplicates(subset=["ECG_PATH"], keep="first").copy()
        for tcol in avail_meta:
            if tcol in TREATMENT_COVS:
                meta_sub[tcol] = meta_sub[tcol].fillna(0).astype(int)
        cohort = cohort.merge(meta_sub, on="ECG_PATH", how="left")

    if avail_tab:
        tab_sub = pd.read_csv(tab_path, usecols=["ECG_PATH"] + avail_tab)
        tab_sub["ECG_PATH"] = tab_sub["ECG_PATH"].astype(str).str.split("/").str[-1].str.replace(".npy", ".csv", regex=False)
        tab_sub = tab_sub.drop_duplicates(subset=["ECG_PATH"], keep="first")
        cohort = cohort.merge(tab_sub, on="ECG_PATH", how="left")

    selected_covs = [c for c in (avail_tab + avail_meta) if c in cohort.columns]
    cat_cols = [
        c for c in selected_covs
        if c in ("RACE_ETHNICITY", "SEX", "CANCER_SITE_NAME") or not pd.api.types.is_numeric_dtype(cohort[c])
    ]
    num_cols = [c for c in selected_covs if c not in cat_cols]

    X_num = pd.DataFrame(index=cohort.index)
    for col in num_cols:
        vals = pd.to_numeric(cohort[col], errors="coerce").replace([np.inf, -np.inf], np.nan)
        if vals.isna().mean() > 0.50:
            continue
        med = vals.median()
        if pd.notna(med):
            X_num[col] = vals.fillna(med)

    X_cat = (
        pd.get_dummies(cohort[cat_cols].fillna("Unknown").astype(str), drop_first=False, dtype=float)
        if cat_cols
        else pd.DataFrame(index=cohort.index)
    )
    X_raw = pd.concat([X_num, X_cat], axis=1)
    X_raw = X_raw.loc[:, X_raw.nunique(dropna=False) > 1]

    means = X_raw.mean()
    stds = X_raw.std(ddof=0).replace(0, 1.0)
    X_std = ((X_raw - means) / stds).to_numpy(dtype=float)
    t_vec = cohort["TREATED"].to_numpy(dtype=int)

    ps_model = LogisticRegression(C=1.0, max_iter=1000, solver="lbfgs")
    ps_model.fit(X_std, t_vec)
    ps = np.clip(ps_model.predict_proba(X_std)[:, 1], 1e-6, 1.0 - 1e-6)
    logit_ps = np.log(ps / (1.0 - ps))

    ici_mask = t_vec == 1
    ctrl_mask = t_vec == 0
    auc_before = float(roc_auc_score(t_vec, ps))

    if method == "ps_match":
        caliper = float(caliper_sd * np.std(logit_ps, ddof=1))
        ici_indices = np.where(ici_mask)[0]
        ctrl_indices = np.where(ctrl_mask)[0]
        available_ctrl = np.ones(len(ctrl_indices), dtype=bool)
        ctrl_logits = logit_ps[ctrl_indices]

        rng = np.random.default_rng(random_state)
        matched_ctrl_global_idx = []
        matched_ici_count = 0

        for rnd in range(int(match_ratio)):
            order = rng.permutation(ici_indices)
            rnd_matches = 0
            for i_idx in order:
                avail_pos = np.where(available_ctrl)[0]
                if len(avail_pos) == 0:
                    break
                dists = np.abs(ctrl_logits[avail_pos] - logit_ps[i_idx])
                best_local = int(np.argmin(dists))
                if dists[best_local] <= caliper:
                    chosen_pos = avail_pos[best_local]
                    available_ctrl[chosen_pos] = False
                    matched_ctrl_global_idx.append(int(ctrl_indices[chosen_pos]))
                    rnd_matches += 1
                    if rnd == 0:
                        matched_ici_count += 1
            print(f"  Round {rnd + 1}/{match_ratio}: matched {rnd_matches:,} controls (caliper={caliper:.4f})")

        matched_ctrl_mask = np.zeros(len(cohort), dtype=bool)
        matched_ctrl_mask[matched_ctrl_global_idx] = True
        print(
            f"PS Matching complete: {matched_ici_count:,}/{ici_mask.sum():,} ICI patients matched "
            f"to {matched_ctrl_mask.sum():,}/{ctrl_mask.sum():,} unique controls."
        )
    elif method == "common_support":
        ps_ici = ps[ici_mask]
        q_lo = float(np.quantile(ps_ici, common_support_quantiles[0]))
        q_hi = float(np.quantile(ps_ici, common_support_quantiles[1]))
        matched_ctrl_mask = ctrl_mask & (ps >= q_lo) & (ps <= q_hi)
        print(f"Common-support trimming [{q_lo:.4f}, {q_hi:.4f}]: kept {matched_ctrl_mask.sum():,}/{ctrl_mask.sum():,} controls.")
    else:
        raise ValueError(f"Unknown method '{method}'. Use 'ps_match' or 'common_support'.")

    if matched_ctrl_mask.sum() < 20:
        raise RuntimeError(f"Only {matched_ctrl_mask.sum()} controls remained after matching.")

    post_mask = ici_mask | matched_ctrl_mask
    auc_after = float(roc_auc_score(t_vec[post_mask], ps[post_mask]))

    smd_rows = []
    for col in X_raw.columns:
        vals = X_raw[col].to_numpy(dtype=float)
        x_t, x_c_pre, x_c_post = vals[ici_mask], vals[ctrl_mask], vals[matched_ctrl_mask]
        sd_pre = np.sqrt(0.5 * (np.var(x_t, ddof=1) + np.var(x_c_pre, ddof=1)))
        if not np.isfinite(sd_pre) or sd_pre < 1e-10:
            continue
        smd_pre = float((np.mean(x_t) - np.mean(x_c_pre)) / sd_pre)
        smd_post = float((np.mean(x_t) - np.mean(x_c_post)) / sd_pre)
        smd_rows.append({
            "Covariate": col,
            "Mean_ICI": float(np.mean(x_t)),
            "Mean_All_Controls": float(np.mean(x_c_pre)),
            "Mean_Matched_Controls": float(np.mean(x_c_post)),
            "SMD_Before": smd_pre,
            "Abs_SMD_Before": abs(smd_pre),
            "SMD_After": smd_post,
            "Abs_SMD_After": abs(smd_post),
        })

    smd_df = pd.DataFrame(smd_rows).sort_values("Abs_SMD_Before", ascending=False).reset_index(drop=True)
    n_unbal_before = int((smd_df["Abs_SMD_Before"] > 0.10).sum())
    n_unbal_after = int((smd_df["Abs_SMD_After"] > 0.10).sum())
    print(f"Propensity AUC: {auc_before:.4f} -> {auc_after:.4f} | Covariates |SMD| > 0.10: {n_unbal_before} -> {n_unbal_after}")
    smd_df.to_csv(os.path.join(output_dir, "matching_balance_smd.csv"), index=False)

    fig, axes = plt.subplots(1, 2, figsize=(15.0, 5.5))
    bins_ps = np.linspace(0, 1, 36)
    axes[0].hist(ps[ctrl_mask], bins=bins_ps, density=True, alpha=0.35, color="#9CA3AF", label=f"All Controls (N={ctrl_mask.sum():,})")
    axes[0].hist(ps[matched_ctrl_mask], bins=bins_ps, density=True, alpha=0.50, color="#059669", label=f"Matched Controls (N={matched_ctrl_mask.sum():,})")
    axes[0].hist(ps[ici_mask], bins=bins_ps, density=True, histtype="step", linewidth=2.2, color="#1D4ED8", label=f"ICI Pre Cohort (N={ici_mask.sum():,})")
    axes[0].set_xlabel("Estimated Propensity Score P(ICI = 1 | Baseline Covariates)")
    axes[0].set_ylabel("Density")
    axes[0].set_title(f"A. Propensity Overlap (AUC: {auc_before:.3f} -> {auc_after:.3f})", fontweight="bold")
    axes[0].spines["top"].set_visible(False)
    axes[0].spines["right"].set_visible(False)
    axes[0].grid(axis="y", linestyle=":", alpha=0.4)
    axes[0].legend(frameon=False, loc="best", fontsize=8.5)

    top20 = smd_df.head(20).iloc[::-1]
    y_pos = np.arange(len(top20))
    axes[1].scatter(top20["Abs_SMD_Before"], y_pos, color="#DC2626", marker="o", s=40, label=f"Before ({n_unbal_before} > 0.10)")
    axes[1].scatter(top20["Abs_SMD_After"], y_pos, color="#1D4ED8", marker="s", s=40, label=f"After ({n_unbal_after} > 0.10)")
    for y_i, x1, x2 in zip(y_pos, top20["Abs_SMD_Before"], top20["Abs_SMD_After"]):
        axes[1].plot([x1, x2], [y_i, y_i], color="#9CA3AF", linewidth=0.9, alpha=0.7, zorder=1)
    axes[1].axvline(0.10, color="#111827", linestyle="--", linewidth=1.0, label="|SMD| = 0.10")
    axes[1].set_yticks(y_pos)
    axes[1].set_yticklabels(top20["Covariate"], fontsize=7.8)
    axes[1].set_xlabel("Absolute Standardized Mean Difference (|SMD|)")
    axes[1].set_title("B. Covariate Balance Love Plot (Top 20)", fontweight="bold")
    axes[1].spines["top"].set_visible(False)
    axes[1].spines["right"].set_visible(False)
    axes[1].grid(axis="x", linestyle=":", alpha=0.4)
    axes[1].legend(frameon=False, loc="lower right", fontsize=8.5)

    fig.suptitle(f"Control Matching Balance Summary ({method})", fontsize=13, fontweight="bold", y=1.02)
    plt.tight_layout()
    fig.savefig(os.path.join(figure_dir, "matching_balance_before_after.png"), dpi=300, bbox_inches="tight")
    fig.savefig(os.path.join(figure_dir, "matching_balance_before_after.pdf"), bbox_inches="tight")
    plt.close(fig)

    matched_ecgs = set(cohort.loc[matched_ctrl_mask, "ECG_PATH"])
    matched_test_ecg_df = test_ecg_df[test_ecg_df["ECG_PATH"].isin(matched_ecgs)].reset_index(drop=True)
    matched_test_ecg_df.to_csv(os.path.join(output_dir, "matched_control_ecgs.csv"), index=False)
    return matched_test_ecg_df
