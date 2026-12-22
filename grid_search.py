"""Hyperparameter and architecture grid search runner for 12-lead ECG survival models."""

import argparse
import copy
import gc
import hashlib
import itertools
import json
import os
import random
import subprocess
import sys
import time
import traceback
from datetime import datetime

import pandas as pd
import torch
import yaml


def set_nested_value(cfg: dict, dotted_key: str, value) -> None:
    parts = dotted_key.split(".")
    target = cfg
    for part in parts[:-1]:
        if part not in target or not isinstance(target[part], dict):
            target[part] = {}
        target = target[part]
    target[parts[-1]] = copy.deepcopy(value)


def _canonical_json(obj) -> str:
    return json.dumps(obj, sort_keys=True, default=str)


def build_trials(base_config: dict, grid_spec: dict, selected_models=None):
    shared_grid = grid_spec.get("shared_grid") or {}
    models_spec = grid_spec.get("models") or {base_config.get("model_name", "ECGResNet1D_Improved"): {}}

    if selected_models:
        missing = [m for m in selected_models if m not in models_spec]
        if missing:
            raise ValueError(f"Requested models {missing} not found in grid spec: {list(models_spec.keys())}")
        models_spec = {m: models_spec[m] for m in selected_models}

    trials = []
    for model_name, model_grid in models_spec.items():
        combined_grid = dict(shared_grid)
        if model_grid:
            combined_grid.update(model_grid)

        keys = list(combined_grid.keys())
        value_lists = [v if isinstance(v, list) else [v] for v in combined_grid.values()]

        for combo in itertools.product(*value_lists):
            trial_cfg = copy.deepcopy(base_config)
            trial_cfg["model_name"] = model_name
            flat_params = {"model_name": model_name}

            for k, val in zip(keys, combo):
                set_nested_value(trial_cfg, k, val)
                flat_params[k] = val

            sig_hash = hashlib.md5(_canonical_json(flat_params).encode("utf-8")).hexdigest()[:8]
            study = grid_spec.get("study_name", "grid_search")
            exp_name = f"{study}_{model_name}_{sig_hash}"
            trial_cfg["experiment_name"] = exp_name
            trial_cfg["experiment_name_args"] = []

            trials.append({
                "trial_id": sig_hash,
                "experiment_name": exp_name,
                "model_name": model_name,
                "params": flat_params,
                "config": trial_cfg,
            })

    return trials


def _data_cache_key(data_cfg: dict) -> str:
    return _canonical_json({k: v for k, v in data_cfg.items() if k != "batch_size"})


def run_trial_in_process(trial: dict, args, datamodule_cache: dict, trial_results_dir: str) -> dict:
    import main as main_mod
    from utils.main_helpers import generate_experiment_name

    cfg = trial["config"]
    data_key = _data_cache_key(cfg.get("data", {}))
    if args.reuse_datamodule and data_key in datamodule_cache:
        datamodule = datamodule_cache[data_key]
    else:
        datamodule = main_mod.NAME_TO_DATASET_CLASS[cfg["dataset_name"]](**cfg["data"])
        datamodule.setup()
        if args.reuse_datamodule:
            datamodule_cache[data_key] = datamodule

    ns_dict = {
        "project_name": args.project_name,
        "config": args.config,
        "monitor_key": args.monitor_key,
        "checkpoint_path": None,
        "train": True,
        "save_model": args.save_models,
        "output_dir": trial_results_dir,
        "predict_on": "val",
        "results_path": trial_results_dir,
        "save_embeddings": False,
        "just_gen_relabels": False,
        "just_get_adjustments": False,
        "init_lr": None,
        "batch_size": None,
        "weight_decay": None,
        "dropout": None,
        "kernel_size": None,
        "first_kernel_size": None,
        "stage_kernel_sizes": None,
        "model_name": None,
        "optimizer": None,
        "max_epochs": None,
        "patience": None,
        "experiment_name": None,
        "override": None,
        "save_ind_no_Ts_for_eval": False,
    }
    ns_dict.update(copy.deepcopy(cfg))
    exp_ns = argparse.Namespace(**ns_dict)

    metrics = main_mod.run_experiment(exp_ns, datamodule=datamodule)
    results_file = os.path.join(trial_results_dir, f"{generate_experiment_name(exp_ns)}_results.csv")
    pd.DataFrame(metrics).to_csv(results_file, index=False)

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "epoch": int(metrics["epoch"][0]),
        "val_average_auc_score": float(metrics["val_average_auc_score"][0]),
        "val_loss": float(metrics["val_loss"][0]),
        "test_average_auc_score": float(metrics["test_average_auc_score"][0]),
        "train_average_auc_score": float(metrics["train_average_auc_score"][0]),
        "results_file": results_file,
    }


def run_trial_subprocess(trial: dict, args, trial_config_path: str, trial_results_dir: str) -> dict:
    with open(trial_config_path, "w") as f:
        yaml.safe_dump(trial["config"], f, sort_keys=False)

    cmd = [
        sys.executable, "main.py",
        "--config", trial_config_path,
        "--train",
        "--monitor_key", args.monitor_key,
        "--results_path", trial_results_dir,
        "--output_dir", trial_results_dir,
    ]
    if args.save_models:
        cmd.append("--save_model")

    subprocess.run(cmd, check=True)
    results_file = os.path.join(trial_results_dir, f"{trial['experiment_name']}_results.csv")
    df = pd.read_csv(results_file)
    return {
        "epoch": int(df["epoch"].iloc[0]),
        "val_average_auc_score": float(df["val_average_auc_score"].iloc[0]),
        "val_loss": float(df["val_loss"].iloc[0]),
        "test_average_auc_score": float(df["test_average_auc_score"].iloc[0]),
        "train_average_auc_score": float(df.get("train_average_auc_score", [float("nan")]).iloc[0]),
        "results_file": results_file,
    }


def main():
    parser = argparse.ArgumentParser(description="Run hyperparameter & model grid search for ECG models.")
    parser.add_argument("--config", default="configs/ecg_resnet1d_improved.yaml", help="Base experiment YAML config")
    parser.add_argument("--grid", required=True, help="Grid search YAML spec")
    parser.add_argument("--models", nargs="+", default=None, help="Subset of model names from grid spec to run")
    parser.add_argument("--output_dir", default="results/grid_search", help="Directory for grid search outputs")
    parser.add_argument("--project_name", default="ECG_ICI_Cardiotoxicity", help="Project name")
    parser.add_argument("--monitor_key", default="auc", help="Early-stopping monitor key (auc or loss)")
    parser.add_argument("--max_epochs", type=int, default=None, help="Override trainer.max_epochs for all trials")
    parser.add_argument("--patience", type=int, default=None, help="Override trainer.patience for all trials")
    parser.add_argument("--sample_propn", type=float, default=None, help="Override data.sample_propn")
    parser.add_argument("--max_trials", type=int, default=None, help="Sample at most N trials from grid")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for trial sampling")
    parser.add_argument("--subprocess", action="store_true", help="Run each trial in an isolated subprocess")
    parser.add_argument("--no_reuse_datamodule", action="store_true", help="Reload datamodule for every trial")
    parser.add_argument("--save_models", action="store_true", help="Save model weights for every trial")
    parser.add_argument("--resume", action="store_true", help="Skip trials already completed in summary CSV")
    parser.add_argument("--dry_run", action="store_true", help="Print planned trials and exit without training")
    args = parser.parse_args()
    args.reuse_datamodule = not args.no_reuse_datamodule

    with open(args.config, "r") as f:
        base_config = yaml.safe_load(f)
    with open(args.grid, "r") as f:
        grid_spec = yaml.safe_load(f)

    if args.max_epochs is not None:
        set_nested_value(base_config, "trainer.max_epochs", args.max_epochs)
    if args.patience is not None:
        set_nested_value(base_config, "trainer.patience", args.patience)
    if args.sample_propn is not None:
        set_nested_value(base_config, "data.sample_propn", args.sample_propn)
        grid_spec.setdefault("shared_grid", {})["data.sample_propn"] = [args.sample_propn]

    trials = build_trials(base_config, grid_spec, selected_models=args.models)
    if args.max_trials is not None and args.max_trials < len(trials):
        trials = random.Random(args.seed).sample(trials, args.max_trials)

    study_name = grid_spec.get("study_name", "grid_search")
    study_dir = os.path.join(args.output_dir, study_name)
    os.makedirs(study_dir, exist_ok=True)
    summary_csv = os.path.join(study_dir, "grid_search_results.csv")
    best_config_yaml = os.path.join(study_dir, "best_config.yaml")

    print(f"Study: {study_name} | Total trials: {len(trials)} | Output: {study_dir}")
    if args.dry_run:
        for idx, t in enumerate(trials, 1):
            print(f"[{idx}/{len(trials)}] {t['experiment_name']} -> {json.dumps(t['params'])}")
        return

    completed_ids = set()
    records = []
    if args.resume and os.path.exists(summary_csv):
        prev_df = pd.read_csv(summary_csv)
        records = prev_df.to_dict(orient="records")
        completed_ids = set(prev_df.loc[prev_df["status"] == "ok", "trial_id"].astype(str))

    metric_name = grid_spec.get("metric", "val_average_auc_score")
    mode = grid_spec.get("mode", "max").lower()
    datamodule_cache = {}
    configs_dir = os.path.join(study_dir, "trial_configs")
    trial_results_dir = os.path.join(study_dir, "trial_results")
    os.makedirs(configs_dir, exist_ok=True)
    os.makedirs(trial_results_dir, exist_ok=True)

    for idx, trial in enumerate(trials, 1):
        if trial["trial_id"] in completed_ids:
            continue
        t0 = time.time()
        trial_cfg_path = os.path.join(configs_dir, f"{trial['experiment_name']}.yaml")
        with open(trial_cfg_path, "w") as f:
            yaml.safe_dump(trial["config"], f, sort_keys=False)

        row = {
            "trial_id": trial["trial_id"],
            "experiment_name": trial["experiment_name"],
            "model_name": trial["model_name"],
            "params_json": json.dumps(trial["params"], sort_keys=True),
            "timestamp": datetime.now().isoformat(timespec="seconds"),
        }
        try:
            res = (
                run_trial_subprocess(trial, args, trial_cfg_path, trial_results_dir)
                if args.subprocess
                else run_trial_in_process(trial, args, datamodule_cache, trial_results_dir)
            )
            row.update(res)
            row["status"] = "ok"
            row["error"] = ""
        except Exception as exc:
            traceback.print_exc()
            row["status"] = "failed"
            row["error"] = str(exc)

        row["duration_sec"] = round(time.time() - t0, 2)
        records.append(row)
        results_df = pd.DataFrame(records)
        results_df.to_csv(summary_csv, index=False)

        ok_df = results_df[results_df["status"] == "ok"]
        if not ok_df.empty and metric_name in ok_df.columns:
            best_idx = ok_df[metric_name].idxmax() if mode == "max" else ok_df[metric_name].idxmin()
            best_row = ok_df.loc[best_idx]
            best_trial = next((t for t in trials if t["trial_id"] == best_row["trial_id"]), None)
            if best_trial is not None:
                with open(best_config_yaml, "w") as f:
                    yaml.safe_dump(best_trial["config"], f, sort_keys=False)
            print(f"Current best ({metric_name}, {mode}): {best_row['experiment_name']} = {best_row[metric_name]:.4f}")

    print(f"\nGrid search finished. Summary saved to {summary_csv}")


if __name__ == "__main__":
    main()
