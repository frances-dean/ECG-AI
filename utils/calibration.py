"""Inference, Platt calibration, and calibration-curve plotting helpers."""

import os
import re

import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib import gridspec
from matplotlib.backends.backend_pdf import PdfPages
from sklearn.calibration import calibration_curve
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from utils.main_helpers import _get_column_indices_for_PRE_years
from utils.paths import CALIBRATION_PLOTS_SUBDIR, HEADPATH


def _get_column_indices_for_ALL_BUT_ONE_DRUG(datamodule, drug_name):
    """Return column indices for a specific drug across all year suffixes."""
    df = datamodule.dataset.TABULAR_TIME_DATA.drop(columns=["ECG_PATH", "PAT_ID"], errors="ignore")
    drug_mask = df.columns.str.contains(drug_name, case=False, regex=False)
    cols_to_keep = df.columns[drug_mask]
    indices_to_keep = [df.columns.get_loc(col) for col in cols_to_keep]
    years_to_add = list(range(1, 16))
    if datamodule.dataset.historical_features_in_baseline:
        years_to_add = [0] + years_to_add
    return {year: indices_to_keep for year in years_to_add}


def _run_prediction_loop(
    model,
    use_tabular,
    just_use_baseline_tabular,
    data_module,
    dataloader,
    mask_key="censoring_mask",
    tabular_keep_indices=None,
):
    """Shared inference loop supporting optional tabular column masking."""
    all_probs, all_labels, all_masks, all_tabular, all_ids, other_tabular = [], [], [], [], [], []
    device = next(model.parameters()).device
    model.eval()

    with torch.no_grad():
        for batch in dataloader:
            ids = [data_module.dataset.get_ecg_id_for_ecg_idx(int(idx.item())) for idx in batch["ecg_id"]]
            inputs = batch["twelve_lead_ecg"].to(device)
            labels = batch["label"].to(device)
            mask = batch[mask_key].to(device)
            tabular = batch["tabular_data"].to(device)
            tabular_baselines = batch["tabular_baseline_data"].to(device)

            if tabular_keep_indices is not None:
                masked_tabular = torch.zeros_like(tabular)
                masked_tabular[:, tabular_keep_indices] = tabular[:, tabular_keep_indices]
                tabular_for_model = masked_tabular
            else:
                tabular_for_model = tabular

            if model.likelihood_loss:
                if use_tabular:
                    _, survivals = model(inputs, tabular_baselines, tabular_for_model)
                elif just_use_baseline_tabular:
                    _, survivals = model(inputs, tabular_baselines)
                else:
                    _, survivals = model(inputs)
                preds = 1 - survivals
            elif model.counterfactual:
                outcomes = batch["label"].to(device)
                if model.uses_ecg:
                    _, outcome_p, _ = model(inputs, tabular_for_model, outcomes, tabular_baselines)
                else:
                    _, outcome_p, _ = model(tabular_for_model, outcomes, tabular_baselines)
                preds = outcome_p
            else:
                if use_tabular:
                    preds = model(inputs, tabular_baselines, tabular_for_model)
                elif just_use_baseline_tabular:
                    preds = model(inputs, tabular_baselines)
                else:
                    preds = model(inputs)

            all_probs.append(preds)
            all_labels.append(labels)
            all_masks.append(mask)
            all_tabular.append(tabular_for_model)
            all_ids.append(ids)
            other_tabular.append(tabular_baselines)

    return (
        torch.cat(all_probs).cpu(),
        torch.cat(all_labels).cpu(),
        torch.cat(all_masks).cpu(),
        torch.cat(all_tabular).cpu(),
        all_ids,
        torch.cat(other_tabular).cpu(),
    )


def predict(model, use_tabular, just_use_baseline_tabular, data_module, dataloader, max_batches=1):
    return _run_prediction_loop(model, use_tabular, just_use_baseline_tabular, data_module, dataloader, mask_key="censoring_mask")


def predict_zero_out_only_post_treatments(model, use_tabular, just_use_baseline_tabular, datamodule, dataloader, leave_cvd, leave_onc, max_batches=1):
    column_indices_to_keep = _get_column_indices_for_PRE_years(datamodule, leave_cvd, leave_onc)
    col_key = 1 if 1 in column_indices_to_keep else next(iter(column_indices_to_keep))
    return _run_prediction_loop(
        model, use_tabular, just_use_baseline_tabular, datamodule, dataloader,
        mask_key="censoring_test_mask", tabular_keep_indices=column_indices_to_keep[col_key],
    )


def predict_zero_out_ALL_BUT_ONE_post_treatments(model, use_tabular, just_use_baseline_tabular, datamodule, dataloader, drug_name, max_batches=1):
    column_indices_to_keep = _get_column_indices_for_ALL_BUT_ONE_DRUG(datamodule, drug_name)
    col_key = 1 if 1 in column_indices_to_keep else next(iter(column_indices_to_keep))
    return _run_prediction_loop(
        model, use_tabular, just_use_baseline_tabular, datamodule, dataloader,
        mask_key="censoring_mask", tabular_keep_indices=column_indices_to_keep[col_key],
    )


def _to_numpy(arr):
    return arr.detach().cpu().numpy() if torch.is_tensor(arr) else np.asarray(arr)


def _logistic_calibrator_fit(probs, labels):
    eps = 1e-7
    probs = np.clip(_to_numpy(probs).astype(np.float64, copy=False), eps, 1 - eps)
    labels_bin = (_to_numpy(labels) >= 0.5).astype(int)
    logits = np.log(probs / (1 - probs))
    calibrator = LogisticRegression(C=1e6, solver="lbfgs", max_iter=1000)
    calibrator.fit(logits.reshape(-1, 1), labels_bin)
    return calibrator


def _logistic_calibrator_transform(calibrator, probs):
    eps = 1e-7
    probs = np.clip(_to_numpy(probs).astype(np.float64, copy=False), eps, 1 - eps)
    logits = np.log(probs / (1 - probs))
    return calibrator.predict_proba(logits.reshape(-1, 1))[:, 1]


def run_ici_and_or_anth_plots(
    model,
    name,
    use_tabular,
    just_use_baseline_tabular,
    data_module,
    train_dataloader,
    val_dataloader,
    test_dataloader,
    ici_dataloader,
    leave_cvd,
    leave_onc,
    anth_dataloader=None,
    traz_dataloader=None,
    disease_names=None,
    **kwargs,
):
    """Run predictions across splits, fit validation Platt calibrators, and save raw & calibrated tensors."""
    model.eval()
    probs, labels, masks, tabular, ids, other_tabular = predict(model, use_tabular, just_use_baseline_tabular, data_module, train_dataloader)
    probs_test, labels_test, masks_test, tabular_test, ids_test, other_tabular_test = predict(model, use_tabular, just_use_baseline_tabular, data_module, test_dataloader)
    probs_val, labels_val, masks_val, tabular_val, ids_val, other_tabular_val = predict(model, use_tabular, just_use_baseline_tabular, data_module, val_dataloader)

    if ici_dataloader is not None:
        probs_ici, labels_ici, masks_ici, tabular_ici, ids_ici, other_tabular_ici = predict(model, use_tabular, just_use_baseline_tabular, data_module, ici_dataloader)
    else:
        probs_ici = labels_ici = masks_ici = tabular_ici = ids_ici = other_tabular_ici = torch.empty(0)

    if use_tabular:
        probs_test_no_Ts, labels_test_no_Ts, masks_test_no_Ts, tabular_test_no_Ts, ids_test_no_Ts, other_tabular_test_no_Ts = (
            predict_zero_out_only_post_treatments(model, use_tabular, just_use_baseline_tabular, data_module, test_dataloader, leave_cvd, leave_onc)
        )
        if ici_dataloader is not None and len(probs_ici) > 0:
            probs_ici_no_Ts2, labels_ici_no_Ts2, masks_ici_no_Ts2, tabular_ici_no_Ts2, ids_ici_no_Ts2, other_tabular_ici_no_Ts2 = (
                predict_zero_out_only_post_treatments(model, use_tabular, just_use_baseline_tabular, data_module, ici_dataloader, leave_cvd, leave_onc)
            )
        else:
            probs_ici_no_Ts2, labels_ici_no_Ts2, masks_ici_no_Ts2 = probs_ici, labels_ici, masks_ici
            tabular_ici_no_Ts2, ids_ici_no_Ts2, other_tabular_ici_no_Ts2 = tabular_ici, ids_ici, other_tabular_ici
    else:
        probs_test_no_Ts, labels_test_no_Ts, masks_test_no_Ts = probs_test, labels_test, masks_test
        tabular_test_no_Ts, ids_test_no_Ts, other_tabular_test_no_Ts = tabular_test, ids_test, other_tabular_test
        probs_ici_no_Ts2, labels_ici_no_Ts2, masks_ici_no_Ts2 = probs_ici, labels_ici, masks_ici
        tabular_ici_no_Ts2, ids_ici_no_Ts2, other_tabular_ici_no_Ts2 = tabular_ici, ids_ici, other_tabular_ici

    data_to_save = {
        "probs": probs, "labels": labels, "masks": masks, "tabular": tabular, "ids": ids, "other_tabular": other_tabular,
        "probs_val": probs_val, "labels_val": labels_val, "masks_val": masks_val, "tabular_val": tabular_val, "ids_val": ids_val, "other_tabular_val": other_tabular_val,
        "probs_test": probs_test, "labels_test": labels_test, "masks_test": masks_test, "tabular_test": tabular_test, "ids_test": ids_test, "other_tabular_test": other_tabular_test,
        "probs_test_no_Ts": probs_test_no_Ts, "labels_test_no_Ts": labels_test_no_Ts, "masks_test_no_Ts": masks_test_no_Ts, "tabular_test_no_Ts": tabular_test_no_Ts, "ids_test_no_Ts": ids_test_no_Ts, "other_tabular_test_no_Ts": other_tabular_test_no_Ts,
        "probs_ici": probs_ici, "labels_ici": labels_ici, "masks_ici": masks_ici, "tabular_ici": tabular_ici, "ids_ici": ids_ici, "other_tabular_ici": other_tabular_ici,
        "probs_ici_no_Ts2": probs_ici_no_Ts2, "labels_ici_no_Ts2": labels_ici_no_Ts2, "masks_ici_no_Ts2": masks_ici_no_Ts2, "tabular_ici_no_Ts2": tabular_ici_no_Ts2, "ids_ici_no_Ts2": ids_ici_no_Ts2, "other_tabular_ici_no_Ts2": other_tabular_ici_no_Ts2,
    }

    preds_path = f"{name}_latest_PREDS.pt"
    torch.save(data_to_save, preds_path)
    print(f"Saved predictions to {preds_path}")

    calibrated = {
        "calibrated_probs_val_tensor": _to_numpy(probs_val).astype(np.float64, copy=True),
        "calibrated_probs_test_tensor": _to_numpy(probs_test).astype(np.float64, copy=True),
        "calibrated_probs_test_no_Ts_tensor": _to_numpy(probs_test_no_Ts).astype(np.float64, copy=True),
    }
    if len(probs_ici) > 0:
        calibrated["calibrated_probs_ici_tensor"] = _to_numpy(probs_ici).astype(np.float64, copy=True)
        calibrated["calibrated_probs_ici_no_Ts_tensor"] = _to_numpy(probs_ici_no_Ts2).astype(np.float64, copy=True)

    if disease_names is None:
        disease_names = [f"disease_{i}" for i in range(probs_val.shape[1])]
    num_years = probs_val.shape[2]

    labels_val_np = _to_numpy(labels_val)
    probs_val_np = _to_numpy(probs_val)
    masks_val_np = _to_numpy(masks_val)

    skipped_slices = []
    for d_idx, disease in enumerate(disease_names):
        for t in range(num_years):
            y_val_fit = labels_val_np[:, d_idx, t]
            p_val_fit = probs_val_np[:, d_idx, t]
            valid_fit = (masks_val_np[:, d_idx, t] == 1) & np.isfinite(y_val_fit) & np.isfinite(p_val_fit)
            y_fit_bin = (y_val_fit[valid_fit] >= 0.5).astype(int)
            if len(y_fit_bin) == 0 or len(np.unique(y_fit_bin)) < 2:
                skipped_slices.append((disease, t))
                continue

            calibrator = _logistic_calibrator_fit(p_val_fit[valid_fit], y_fit_bin)
            calibrated["calibrated_probs_val_tensor"][:, d_idx, t] = _logistic_calibrator_transform(calibrator, probs_val[:, d_idx, t])
            calibrated["calibrated_probs_test_tensor"][:, d_idx, t] = _logistic_calibrator_transform(calibrator, probs_test[:, d_idx, t])
            calibrated["calibrated_probs_test_no_Ts_tensor"][:, d_idx, t] = _logistic_calibrator_transform(calibrator, probs_test_no_Ts[:, d_idx, t])
            if len(probs_ici) > 0:
                calibrated["calibrated_probs_ici_tensor"][:, d_idx, t] = _logistic_calibrator_transform(calibrator, probs_ici[:, d_idx, t])
                calibrated["calibrated_probs_ici_no_Ts_tensor"][:, d_idx, t] = _logistic_calibrator_transform(calibrator, probs_ici_no_Ts2[:, d_idx, t])

    if skipped_slices:
        print(f"Warning: kept raw probabilities for {len(skipped_slices)} (disease, year) slices with <2 classes in validation.")

    cal_path = f"{name}_latest_CALIBRATED.pt"
    torch.save(calibrated, cal_path)
    print(f"Saved calibrated predictions to {cal_path}")

    pdf_dir = os.path.join(HEADPATH, CALIBRATION_PLOTS_SUBDIR)
    pdf_path = os.path.join(pdf_dir, f"{name}_CALIBRATION_TEST.pdf")
    try:
        os.makedirs(pdf_dir, exist_ok=True)
        labels_test_np = _to_numpy(labels_test)
        masks_test_np = _to_numpy(masks_test)
        with PdfPages(pdf_path) as pdf:
            for d_idx, disease in enumerate(disease_names):
                fig = plt.figure(figsize=(12, 10), constrained_layout=True)
                gs = gridspec.GridSpec(num_years, 2, width_ratios=[2, 1], figure=fig)
                ax_cal = fig.add_subplot(gs[:, 0])
                max_x, max_y = 0.0, 0.0
                colors = plt.cm.Blues(np.linspace(0.4, 1, num_years))
                hist_data = [[] for _ in range(num_years)]

                for t in range(num_years):
                    prob_test = calibrated["calibrated_probs_test_tensor"][:, d_idx, t]
                    y_test = labels_test_np[:, d_idx, t]
                    valid_test = (masks_test_np[:, d_idx, t] == 1) & np.isfinite(y_test) & np.isfinite(prob_test)
                    if valid_test.sum() == 0:
                        continue
                    labels_binary = (y_test[valid_test] >= 0.5).astype(int)
                    if len(np.unique(labels_binary)) < 2:
                        continue
                    auc_text = f"{roc_auc_score(labels_binary, prob_test[valid_test]):.2f}"
                    frac_pos, mean_pred = calibration_curve(labels_binary, prob_test[valid_test], n_bins=10, strategy="uniform")
                    max_x = max(max_x, float(np.max(mean_pred)))
                    max_y = max(max_y, float(np.max(frac_pos)))
                    ax_cal.plot(mean_pred, frac_pos, "s-", color=colors[t], label=f"Y{t + 1} AUC={auc_text}")
                    hist_data[t] = prob_test[valid_test]

                ax_cal.plot([0, 1], [0, 1], "k--", label="Perfect calibration")
                ax_cal.set_xlabel("Mean Predicted Probability")
                ax_cal.set_ylabel("Fraction Positive")
                ax_cal.set_title(f"Test Calibration Curve: {disease}")
                ax_cal.set_xlim(0, max(0.01, max_x))
                ax_cal.set_ylim(0, max(0.01, max_y))
                ax_cal.legend(fontsize=8, ncol=2)

                bins = np.linspace(0, 1, 20)
                for t in range(num_years):
                    ax_hist = fig.add_subplot(gs[t, 1])
                    if len(hist_data[t]) > 0:
                        ax_hist.hist(hist_data[t], bins=bins, density=True, alpha=0.7, color=colors[t])
                    ax_hist.set_yticks([])
                    if t < num_years - 1:
                        ax_hist.set_xticklabels([])
                    ax_hist.set_title(f"Year {t + 1}", fontsize=8)
                pdf.savefig(fig)
                plt.close(fig)
    except Exception as exc:
        print(f"Skipping calibration plot due to error: {exc}")


def run_by_treatment_all_but_one(
    model, name, use_tabular, just_use_baseline_tabular, data_module,
    train_dataloader, val_dataloader, test_dataloader, ici_dataloader,
    anth_dataloader=None, traz_dataloader=None, disease_names=None, **kwargs,
):
    """Evaluate predictions keeping one treatment drug active at a time."""
    if not hasattr(data_module.dataset, "TABULAR_TIME_DATA"):
        return {}
    df = data_module.dataset.TABULAR_TIME_DATA.drop(columns=["ECG_PATH", "PAT_ID"], errors="ignore")
    list_of_treatments = sorted({re.sub(r"_-?\d+$", "", col) for col in df.columns if re.search(r"_-?\d+$", col)})
    loaders = {"test": test_dataloader, "ici": ici_dataloader, "anth": anth_dataloader, "traz": traz_dataloader}
    return {
        treatment: {
            split_name: predict_zero_out_ALL_BUT_ONE_post_treatments(
                model, use_tabular, just_use_baseline_tabular, data_module, loader, treatment
            )
            for split_name, loader in loaders.items()
            if loader is not None
        }
        for treatment in list_of_treatments
    }
