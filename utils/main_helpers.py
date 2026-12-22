"""Training, validation, inference, checkpointing, and YAML config-merging utilities."""

import argparse
import ast
import copy
import inspect
import sys

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.metrics import roc_auc_score
from tqdm import tqdm

from scripts.losses import LikelihoodLoss_Multihead_Counterfactual

torch.multiprocessing.set_sharing_strategy("file_system")


def generate_experiment_name(args):
    """Generate an experiment name from config name plus experiment_name_args."""
    experiment_name = args.experiment_name
    for argument in getattr(args, "experiment_name_args", []) or []:
        value = args
        for key in argument.split("."):
            if isinstance(value, dict):
                value = value.get(key, None)
            elif hasattr(value, key):
                value = getattr(value, key, None)
            else:
                value = None
                break
        if value is not None:
            experiment_name += "_" + str(value)
    return experiment_name


def _get_column_indices_for_PRE_years(datamodule, leave_cvd=False, leave_onc=False):
    """Return column indices to keep when zeroing out future post-ECG treatments."""
    df = datamodule.dataset.TABULAR_TIME_DATA.drop(columns=["ECG_PATH", "PAT_ID"], errors="ignore")
    col_suffixes = pd.to_numeric(df.columns.str.extract(r"_(-?\d+)$")[0], errors="coerce")
    lowercase_mask = np.array([c == c.lower() for c in df.columns])
    uppercase_mask = np.array([(c == c.upper()) and (c != "ECG_PATH") for c in df.columns])
    pre_mask = col_suffixes < 0
    keep_mask = pre_mask | (lowercase_mask & leave_cvd) | (uppercase_mask & leave_onc)
    indices_to_keep = [df.columns.get_loc(col) for col in df.columns[keep_mask]]
    return {year: indices_to_keep for year in [0] + list(range(1, 16))}


def pcgrad_step(losses, model, optimizer):
    """Projected Conflicting Gradients (PCGrad) optimizer step for multi-task heads."""
    optimizer.zero_grad()
    trainable_params = [p for p in model.parameters() if p.requires_grad]
    if not trainable_params or not losses:
        return

    task_grads = []
    num_losses = len(losses)
    for idx, loss in enumerate(losses):
        grads = torch.autograd.grad(
            loss, trainable_params, retain_graph=(idx < num_losses - 1), create_graph=False, allow_unused=True
        )
        flat_grad = torch.cat([(g if g is not None else torch.zeros_like(p)).flatten() for p, g in zip(trainable_params, grads)])
        task_grads.append(flat_grad)

    modified_grads = [g.clone() for g in task_grads]
    for i in range(len(task_grads)):
        for j in range(len(task_grads)):
            if i != j:
                dot_product = torch.dot(modified_grads[i], task_grads[j])
                if dot_product < 0:
                    proj_coeff = dot_product / (torch.norm(task_grads[j]) ** 2 + 1e-8)
                    modified_grads[i] = modified_grads[i] - proj_coeff * task_grads[j]

    final_grad = torch.stack(modified_grads).mean(dim=0)
    grad_idx = 0
    for param in trainable_params:
        n = param.numel()
        param.grad = final_grad[grad_idx : grad_idx + n].view(param.shape)
        grad_idx += n
    optimizer.step()


def calculate_auc_scores(y_true, y_pred, y_mask, num_diseases, num_years):
    """Compute per-year, per-disease AUROC and Brier score on uncensored labels."""
    aucs_by_year_disease, briers_by_year_disease = [], []
    for t in range(num_years):
        aucs_this_year, briers_this_year = [], []
        for d in range(num_diseases):
            valid_idx = y_mask[:, d, t] == 1
            y_valid = y_true[:, d, t][valid_idx]
            p_valid = y_pred[:, d, t][valid_idx]
            if len(y_valid) == 0:
                briers_this_year.append(np.nan)
                aucs_this_year.append(np.nan)
                continue
            briers_this_year.append(float(np.mean((p_valid - y_valid) ** 2)))
            y_bin = (y_valid >= 0.5).astype(int)
            if y_bin.sum() == 0 or y_bin.sum() == len(y_bin):
                aucs_this_year.append(0.5)
            else:
                try:
                    aucs_this_year.append(float(roc_auc_score(y_bin, p_valid)))
                except ValueError:
                    aucs_this_year.append(0.5)
        aucs_by_year_disease.append(aucs_this_year)
        briers_by_year_disease.append(briers_this_year)
    return aucs_by_year_disease, briers_by_year_disease


def prepare_batch(batch, device, use_tabular, just_use_baseline_tabular):
    if use_tabular:
        inputs = batch["twelve_lead_ecg"].to(device)
        baseline_tabular = batch["tabular_baseline_data"].to(device)
        tabular = batch["tabular_data"].to(device)
    elif just_use_baseline_tabular:
        inputs = batch["twelve_lead_ecg"].to(device)
        baseline_tabular = batch["tabular_baseline_data"].to(device)
        tabular = None
    else:
        inputs = batch["twelve_lead_ecg"].to(device)
        baseline_tabular = None
        tabular = None
    return (
        inputs,
        baseline_tabular,
        tabular,
        batch["label"].to(device),
        batch["censoring_test_mask"].to(device),
        batch["pat_id"].to(device),
        batch["days_since"].to(device),
    )


def forward_and_loss(model, inputs, baseline_tabular, tabular, batch, labels, y_mask, criterion, device, use_tabular, just_use_baseline_tabular):
    if model.likelihood_loss:
        times = batch["event_times"].to(device)
        events = batch["event_indicators"].to(device)
        if use_tabular:
            hazards, survivals = model(inputs, baseline_tabular, tabular)
        elif just_use_baseline_tabular:
            hazards, survivals = model(inputs, baseline_tabular)
        else:
            hazards, survivals = model(inputs)
        outputs = 1 - survivals
        loss = criterion(hazards, survivals, times, events)
    elif model.counterfactual:
        treatments = batch["treatments"].to(device)
        outcomes = batch["label"].to(device)
        if model.uses_ecg:
            lambda_, outcome_p, treatment_p = model(inputs, tabular, outcomes, baseline_tabular)
        else:
            lambda_, outcome_p, treatment_p = model(tabular, outcomes, baseline_tabular)
        loss = LikelihoodLoss_Multihead_Counterfactual(model.num_treatment_types)(
            lambda_, outcome_p, treatment_p, outcomes, treatments, y_mask
        )
        outputs = outcome_p
    else:
        if use_tabular:
            outputs = model(inputs, baseline_tabular, tabular)
        elif just_use_baseline_tabular:
            outputs = model(inputs, baseline_tabular)
        else:
            outputs = model(inputs)
        loss = criterion(outputs, labels, y_mask)
    return outputs, loss


def train_epoch(model, dataloader, use_tabular, just_use_baseline_tabular, val_loader, criterion, pair_loss_criterion, optimizer, scheduler, device, num_diseases, num_years):
    model.train()
    total_loss = 0.0
    all_preds, all_labels, all_masks = [], [], []

    for batch in tqdm(dataloader, desc="Training", disable=True):
        inputs, baseline_tabular, tabular, labels, y_mask, _, _ = prepare_batch(batch, device, use_tabular, just_use_baseline_tabular)
        optimizer.zero_grad()
        preds, loss = forward_and_loss(model, inputs, baseline_tabular, tabular, batch, labels, y_mask, criterion, device, use_tabular, just_use_baseline_tabular)
        if model.use_pc_grad and isinstance(loss, (list, tuple)) and len(loss) > 0:
            pcgrad_step(loss, model, optimizer)
            total_loss += sum(l.item() for l in loss) / len(loss)
        else:
            total_loss += loss.item()
            loss.backward()
            optimizer.step()
        all_preds.append(preds.detach().cpu())
        all_labels.append(labels.detach().cpu())
        all_masks.append(y_mask.detach().cpu())

    val_loss, val_auc, val_briers = validate_epoch(model, val_loader, use_tabular, just_use_baseline_tabular, criterion, pair_loss_criterion, device, num_diseases, num_years)
    if scheduler is not None:
        if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
            scheduler.step(val_loss)
        else:
            scheduler.step()
    print(f"Epoch done. LR: {optimizer.param_groups[0]['lr']:.8f}")

    auc_scores, briers = calculate_auc_scores(
        torch.cat(all_labels).numpy(), torch.cat(all_preds).numpy(), torch.cat(all_masks).numpy(), num_diseases, num_years
    )
    return total_loss / max(len(dataloader), 1), auc_scores, val_loss, val_auc, briers, val_briers


def validate_epoch(model, dataloader, use_tabular, just_use_baseline_tabular, criterion, pair_loss_criterion, device, num_diseases, num_years):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels, all_masks = [], [], []

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Validation", disable=True):
            inputs, baseline_tabular, tabular, labels, y_mask, _, _ = prepare_batch(batch, device, use_tabular, just_use_baseline_tabular)
            preds, loss = forward_and_loss(model, inputs, baseline_tabular, tabular, batch, labels, y_mask, criterion, device, use_tabular, just_use_baseline_tabular)
            if model.use_pc_grad and isinstance(loss, (list, tuple)) and len(loss) > 0:
                total_loss += sum(l.item() for l in loss) / len(loss)
            else:
                total_loss += loss.item()
            all_preds.append(preds.detach().cpu())
            all_labels.append(labels.detach().cpu())
            all_masks.append(y_mask.detach().cpu())

    auc_scores, briers = calculate_auc_scores(
        torch.cat(all_labels).numpy(), torch.cat(all_preds).numpy(), torch.cat(all_masks).numpy(), num_diseases, num_years
    )
    return total_loss / max(len(dataloader), 1), auc_scores, briers


def inference_epoch_zero_future_Ts(model, data_module, dataloader, use_tabular, just_use_baseline_tabular, criterion, pair_loss_criterion, device, num_diseases, num_years, leave_cvd=False, leave_onc=False):
    model.eval()
    total_loss = 0.0
    all_preds, all_labels, all_masks, all_ids = [], [], [], []
    column_indices_to_keep = _get_column_indices_for_PRE_years(data_module, leave_cvd, leave_onc)
    col_key = 1 if 1 in column_indices_to_keep else next(iter(column_indices_to_keep))

    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Inference", disable=True):
            baseline_tabular = None
            masked_tabular = None
            if use_tabular:
                inputs = batch["twelve_lead_ecg"].to(device)
                baseline_tabular = batch["tabular_baseline_data"].to(device)
                tabular = batch["tabular_data"].to(device)
                masked_tabular = torch.zeros_like(tabular)
                masked_tabular[:, column_indices_to_keep[col_key]] = tabular[:, column_indices_to_keep[col_key]]
            elif just_use_baseline_tabular:
                inputs = batch["twelve_lead_ecg"].to(device)
                baseline_tabular = batch["tabular_baseline_data"].to(device)
            else:
                inputs = batch["twelve_lead_ecg"].to(device)

            labels = batch["label"].to(device)
            y_mask = batch["censoring_test_mask"].to(device)
            ids = [data_module.dataset.get_ecg_id_for_ecg_idx(int(idx.item())) for idx in batch["ecg_id"]]

            preds, loss = forward_and_loss(model, inputs, baseline_tabular, masked_tabular, batch, labels, y_mask, criterion, device, use_tabular, just_use_baseline_tabular)
            total_loss += (sum(l.item() for l in loss) / len(loss)) if (model.use_pc_grad and isinstance(loss, (list, tuple)) and len(loss) > 0) else loss.item()
            all_preds.append(preds.detach())
            all_labels.append(labels.detach())
            all_masks.append(y_mask.detach())
            all_ids.append(ids)

    preds_np = torch.cat(all_preds).cpu().numpy()
    auc_scores, briers = calculate_auc_scores(torch.cat(all_labels).cpu().numpy(), preds_np, torch.cat(all_masks).cpu().numpy(), num_diseases, num_years)
    return preds_np, all_ids, auc_scores, total_loss / max(len(dataloader), 1), briers


def save_embeddings_function(model, data_module, dataloader, use_tabular, just_use_baseline_tabular, device):
    model.eval()
    embeddings = {}
    all_ecg_ids = []
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Embeddings", disable=True):
            x = batch["twelve_lead_ecg"].to(device)
            if model.n_ecg_channels == 1 and x.ndim == 2:
                x = x.unsqueeze(1)
            all_ecg_ids.extend([data_module.dataset.get_ecg_id_for_ecg_idx(int(idx.item())) for idx in batch["ecg_id"]])
            if hasattr(model, "extract_embeddings"):
                for k, v in model.extract_embeddings(x).items():
                    embeddings.setdefault(k, []).append(v.detach().cpu())
                continue
            x = model.layer3(model.layer2(model.layer1(x)))
            embeddings.setdefault("trunk_layer3", []).append(x.detach().cpu())
            x = model.layer5(model.layer4(x))
            x_head = model.dropout(model.global_avg_pool(x).flatten(1)) if model.pool_pre_heads else model.dropout(
                torch.cat([model.global_pools[0](x).flatten(1), (x * model.attention_pools[0](x)).sum(dim=-1)], dim=1)
            )
            embeddings.setdefault("head0_layer0", []).append(model.heads[0][0](x_head).detach().cpu())

    final_embeddings = {k: torch.cat(v, dim=0) for k, v in embeddings.items()}
    final_embeddings["ecg_id"] = all_ecg_ids
    return final_embeddings


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total:,} | Trainable: {trainable:,}")
    return total, trainable


def save_checkpoint(model, optimizer, epoch, loss, filepath):
    torch.save({"epoch": epoch, "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(), "loss": loss}, filepath)


def tensors_to_label_dataframe(label_tensor, ecg_ids, disease_names, year_bins, event_labels=None):
    if torch.is_tensor(label_tensor):
        label_tensor = label_tensor.cpu().numpy()
    if torch.is_tensor(ecg_ids):
        ecg_ids = ecg_ids.cpu().numpy()
    N, D, Y = label_tensor.shape
    ecg_c, dis_c, yr_c = np.meshgrid(np.arange(N), np.arange(D), np.arange(Y), indexing="ij")
    ecg_ids = np.asarray(ecg_ids)
    return pd.DataFrame({
        "ECG_PATH": ecg_ids[ecg_c.ravel()],
        "DISEASE": np.array(disease_names)[dis_c.ravel()],
        "YEAR_BIN": np.array(year_bins)[yr_c.ravel()],
        "LABEL": label_tensor.ravel(),
    })


def load_yaml_config(yaml_file):
    with open(yaml_file, "r") as f:
        return yaml.safe_load(f)


def _parse_cli_value(val, expected_type=None):
    if not isinstance(val, str):
        return val
    if expected_type is not None:
        return (val.lower() in ("true", "1", "yes")) if expected_type is bool else expected_type(val)
    try:
        return ast.literal_eval(val)
    except (ValueError, SyntaxError):
        return val


def merge_configs(args, yaml_config):
    args_dict = dict(vars(args))
    for key, value in yaml_config.items():
        if args_dict.get(key) is None:
            args_dict[key] = copy.deepcopy(value)

    args_dict.setdefault("data", {})
    args_dict.setdefault("model", {})
    args_dict.setdefault("trainer", {})

    for key, typ in {
        "init_lr": float, "weight_decay": float, "dropout": float,
        "kernel_size": int, "first_kernel_size": int, "stage_kernel_sizes": None, "optimizer": str,
    }.items():
        if args_dict.get(key) is not None:
            args_dict["model"][key] = _parse_cli_value(args_dict[key], typ)

    if args_dict.get("batch_size") is not None:
        args_dict["data"]["batch_size"] = _parse_cli_value(args_dict["batch_size"], int)

    for key, typ in {"max_epochs": int, "patience": int}.items():
        if args_dict.get(key) is not None:
            args_dict["trainer"][key] = _parse_cli_value(args_dict[key], typ)

    for item in (args_dict.get("override") or []):
        if "=" not in item:
            raise ValueError(f"Invalid --override '{item}'. Expected key=value.")
        path, raw_val = item.split("=", 1)
        val = _parse_cli_value(raw_val)
        parts = path.split(".")
        target = args_dict
        for part in parts[:-1]:
            if part not in target or not isinstance(target[part], dict):
                target[part] = {}
            target = target[part]
        target[parts[-1]] = val

    return argparse.Namespace(**args_dict)


__all__ = [name for name, _ in inspect.getmembers(sys.modules[__name__], inspect.isfunction)]
