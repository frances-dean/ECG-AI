"""Main experiment launcher for 12-lead ECG multi-disease survival & counterfactual modeling."""

import argparse
import os
import sys
import tempfile
from datetime import datetime

import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
import torch.optim as optim

from scripts.dataloader import CardioOncModule
from scripts.losses import (
    FocalLoss_NotLogits_Multihead,
    FocalLoss_NotLogits_Multihead_Updated,
    LikelihoodLoss_Multihead,
    Paired_ECG_Shift_Loss,
)
from scripts.models import (
    Counterfactual_NoECG,
    ECG1D_ResNet_Counterfactual,
    ECGConformer1D,
    ECGConvNeXt1D,
    ECGInceptionNeXt1D,
    ECGResNet1D,
    ECGResNet1D_Adaptable_Kernels,
    ECGResNet1D_Decomposed_Treatments,
    ECGResNet1D_Improved,
    ECGResNet1D_Tabular_Treatments,
    ECGResNet1D_Tabular_Treatments_Improved,
    ECGTransformer_Tabular_Treatments,
)
from utils.calibration import run_by_treatment_all_but_one, run_ici_and_or_anth_plots
from utils.main_helpers import (
    count_parameters,
    generate_experiment_name,
    inference_epoch_zero_future_Ts,
    load_yaml_config,
    merge_configs,
    save_checkpoint,
    save_embeddings_function,
    tensors_to_label_dataframe,
    train_epoch,
    validate_epoch,
)
from utils.paths import DEIDPATH

TORCH_TMP = os.path.expanduser("~/torch_tmp")
os.makedirs(TORCH_TMP, exist_ok=True)
os.environ["TMPDIR"] = TORCH_TMP
os.environ["TMP"] = TORCH_TMP
os.environ["TEMP"] = TORCH_TMP
tempfile.tempdir = TORCH_TMP
mp.set_sharing_strategy("file_system")

NAME_TO_MODEL_CLASS = {
    "ECGResNet1D_Tabular_Treatments": ECGResNet1D_Tabular_Treatments,
    "ECGTransformer_Tabular_Treatments": ECGTransformer_Tabular_Treatments,
    "ECGResNet1D": ECGResNet1D,
    "ECGResNet1D_Improved": ECGResNet1D_Improved,
    "ECG1D_ResNet_Counterfactual": ECG1D_ResNet_Counterfactual,
    "Counterfactual_NoECG": Counterfactual_NoECG,
    "ECGResNet1D_Adaptable_Kernels": ECGResNet1D_Adaptable_Kernels,
    "ECGResNet1D_Tabular_Treatments_Improved": ECGResNet1D_Tabular_Treatments_Improved,
    "ECGResNet1D_Decomposed_Treatments": ECGResNet1D_Decomposed_Treatments,
    "ECGConvNeXt1D": ECGConvNeXt1D,
    "ECGConformer1D": ECGConformer1D,
    "ECGInceptionNeXt1D": ECGInceptionNeXt1D,
}

NAME_TO_DATASET_CLASS = {
    "CardioOncModule": CardioOncModule,
}


def _build_optimizer_and_scheduler(model, args):
    lr = float(args.model.get("init_lr", args.trainer.get("learning_rate", 1e-3)))
    weight_decay = float(args.model.get("weight_decay", 0.0))
    optimizer_name = str(args.model.get("optimizer", "Adam")).lower()

    if optimizer_name == "adamw":
        optimizer = optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    elif optimizer_name == "sgd":
        optimizer = optim.SGD(model.parameters(), lr=lr, momentum=0.9, weight_decay=weight_decay)
    else:
        optimizer = optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)

    max_epochs = args.trainer.get("max_epochs", 50)
    scheduler_type = str(args.trainer.get("scheduler", args.model.get("scheduler", "plateau"))).lower()
    if scheduler_type == "cosine":
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=max(max_epochs, 1),
            eta_min=float(args.trainer.get("min_lr", 1e-6)),
        )
    else:
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="min",
            factor=0.1,
            patience=3,
            threshold=1e-3,
            min_lr=1e-7,
        )
    return optimizer, scheduler


def run_experiment(args, datamodule=None):
    """Run training, optional relabeling/embedding export, and final evaluation + Platt calibration."""
    if datamodule is None:
        print("Loading data...")
        datamodule = NAME_TO_DATASET_CLASS[args.dataset_name](**args.data)
        datamodule.setup()
    else:
        print("Reusing pre-loaded datamodule...")
        if hasattr(datamodule, "batch_size") and args.data.get("batch_size") is not None:
            datamodule.batch_size = int(args.data["batch_size"])

    train_loader = datamodule.train_dataloader()
    val_loader = datamodule.val_dataloader()
    test_loader = datamodule.test_dataloader()

    ici_loader = datamodule.ici_dataloader() if args.data.get("ici_holdout", False) else None
    anth_loader = datamodule.anth_dataloader() if args.data.get("anth_holdout", False) else None
    traz_loader = datamodule.traz_dataloader() if args.data.get("trastuzumab_holdout", False) else None

    train2_dataloader = None
    if args.data.get("counterfactual_model_into_relabeled_outcome", False):
        train2_dataloader = datamodule.train2_dataloader()
        if args.data.get("relabeled_step", False):
            train_loader = train2_dataloader

    input_dim = 2500
    n_ecg_channels = 12 if datamodule.twelve_lead else 1

    if datamodule.tabular_columns_to_use:
        sample = datamodule.get_dataset().__getitem__(0)
        baseline_tabular = sample.get("tabular_baseline_data", torch.empty(0))
        num_tabular_baseline_features = baseline_tabular.shape[0]
        just_use_baseline_tabular = not datamodule.time_tabular_features
    else:
        num_tabular_baseline_features = 0
        just_use_baseline_tabular = False

    if datamodule.time_tabular_features:
        dataset = datamodule.get_dataset()
        column_indices = dataset.column_indices_by_year
        args.model["tabular_indices"] = column_indices
        args.model["indices_of_historical"] = dataset.indices_of_historical
        args.model["indices_of_future"] = dataset.indices_of_future
        tabular_input_dim = [len(column_indices[k]) for k in column_indices]
        if args.model_name == "ECGResNet1D_Decomposed_Treatments":
            args.model["tabular_time_columns"] = list(
                dataset.TABULAR_TIME_DATA.drop(columns=["ECG_PATH", "PAT_ID"], errors="ignore").columns
            )
        use_tabular = True
    else:
        tabular_input_dim = 0
        use_tabular = False

    if datamodule.get_dataset().counterfactual_model and not datamodule.get_dataset().relabeled_step:
        args.model["num_treatment_types"] = datamodule.get_dataset().num_treatments_used

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    exp_name = generate_experiment_name(args)
    model_kwargs = dict(
        **args.model,
        input_dim=input_dim,
        num_tabular_baseline_features=num_tabular_baseline_features,
        tabular_input_dim=tabular_input_dim,
        n_ecg_channels=n_ecg_channels,
    )
    model = NAME_TO_MODEL_CLASS[args.model_name](**model_kwargs)

    checkpoint_dir = "checkpoints"
    os.makedirs(checkpoint_dir, exist_ok=True)
    best_checkpoint_path = os.path.join(checkpoint_dir, f"best_model_{exp_name}.pt")

    if args.checkpoint_path is not None:
        checkpoint = torch.load(args.checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
    elif not args.train:
        checkpoint = torch.load(best_checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

    model.to(device)
    count_parameters(model)

    optimizer, scheduler = _build_optimizer_and_scheduler(model, args)
    num_diseases = args.model["num_diseases"]
    num_years = args.model["num_years"]

    if model.likelihood_loss:
        criterion = LikelihoodLoss_Multihead()
    elif model.use_pc_grad:
        criterion = FocalLoss_NotLogits_Multihead_Updated(use_pc_grad=True)
    else:
        criterion = FocalLoss_NotLogits_Multihead()
    pair_loss_criterion = Paired_ECG_Shift_Loss()

    max_epochs = args.trainer.get("max_epochs", 50)
    patience = args.trainer.get("patience", 10)
    monitor_key = args.monitor_key
    leave_cvd = args.trainer.get("leave_cvd", False)
    leave_onc = args.trainer.get("leave_onc", False)

    best_val_loss = float("inf")
    best_val_auc = 0.0
    epochs_without_improvement = 0
    best_epoch = 0
    train_auc = np.array([])
    val_auc = np.array([])
    test_auc = np.array([])

    if args.train:
        print("Training model...")
        for epoch in range(max_epochs):
            sys.stdout.flush()
            print(f"\nEpoch {epoch + 1}/{max_epochs}")
            train_loss, train_auc, val_loss, val_auc, _, _ = train_epoch(
                model,
                train_loader,
                use_tabular,
                just_use_baseline_tabular,
                val_loader,
                criterion,
                pair_loss_criterion,
                optimizer,
                scheduler,
                device,
                num_diseases,
                num_years,
            )

            train_auc = np.array(train_auc)
            val_auc = np.array(val_auc)
            avg_train_auc = float(np.nanmean(train_auc))
            avg_val_auc = float(np.nanmean(val_auc))

            print(f"Train Loss: {train_loss:.4f}, Train AUC (avg): {avg_train_auc:.4f}")
            print(f"Val Loss:   {val_loss:.4f}, Val AUC (avg):   {avg_val_auc:.4f}")

            if "loss" in monitor_key:
                improved = val_loss < best_val_loss
                if improved:
                    best_val_loss = val_loss
            else:
                improved = avg_val_auc > best_val_auc
                if improved:
                    best_val_auc = avg_val_auc

            if improved:
                best_epoch = epoch
                save_checkpoint(model, optimizer, epoch, val_loss, best_checkpoint_path)
                print(f"New best model saved at epoch {epoch + 1}")
                epochs_without_improvement = 0
            else:
                epochs_without_improvement += 1

            if (epoch == 3) or ((epoch > 3) and improved):
                run_ici_and_or_anth_plots(
                    model,
                    exp_name,
                    use_tabular,
                    just_use_baseline_tabular,
                    datamodule,
                    train_loader,
                    val_loader,
                    test_loader,
                    ici_loader,
                    leave_cvd,
                    leave_onc,
                    anth_dataloader=anth_loader,
                    traz_dataloader=traz_loader,
                    disease_names=datamodule.labels,
                )

            if epochs_without_improvement >= patience:
                print(f"Early stopping at epoch {epoch + 1}")
                break

    if args.save_embeddings:
        embedding_sets = []
        if traz_loader is not None:
            try:
                embedding_sets.append(
                    save_embeddings_function(
                        model, datamodule, traz_loader, use_tabular, just_use_baseline_tabular, device
                    )
                )
            except Exception as exc:
                print(f"Failed to extract embeddings: {exc}")

        if embedding_sets:
            all_embeddings = {
                key: torch.cat([emb[key] for emb in embedding_sets], dim=0)
                for key in ("trunk_layer3", "head0_layer0")
                if all(key in emb for emb in embedding_sets)
            }
            all_embeddings["ecg_id"] = sum([emb["ecg_id"] for emb in embedding_sets], [])
            os.makedirs(args.output_dir, exist_ok=True)
            emb_path = os.path.join(args.output_dir, f"ecg_embeddings_{exp_name}.pt")
            torch.save(all_embeddings, emb_path)
            print(f"Saved embeddings to {emb_path}")

    train2_auc = None
    if args.just_gen_relabels or (
        args.data.get("counterfactual_model_into_relabeled_outcome", False)
        and not args.data.get("relabeled_step", False)
    ):
        preds_train, ids_train, train_auc, _, _ = inference_epoch_zero_future_Ts(
            model, datamodule, train_loader, use_tabular, just_use_baseline_tabular,
            criterion, pair_loss_criterion, device, num_diseases, num_years, leave_cvd, leave_onc,
        )
        preds_val, ids_val, val_auc, _, _ = inference_epoch_zero_future_Ts(
            model, datamodule, val_loader, use_tabular, just_use_baseline_tabular,
            criterion, pair_loss_criterion, device, num_diseases, num_years, leave_cvd, leave_onc,
        )
        preds_test, ids_test, test_auc, _, _ = inference_epoch_zero_future_Ts(
            model, datamodule, test_loader, use_tabular, just_use_baseline_tabular,
            criterion, pair_loss_criterion, device, num_diseases, num_years, leave_cvd, leave_onc,
        )

        flat_ids = [i for sublist in ids_train for i in sublist]
        pred_arrays = [preds_train]
        if train2_dataloader is not None:
            preds_train2, ids_train2, train2_auc, _, _ = inference_epoch_zero_future_Ts(
                model, datamodule, train2_dataloader, use_tabular, just_use_baseline_tabular,
                criterion, pair_loss_criterion, device, num_diseases, num_years, leave_cvd, leave_onc,
            )
            flat_ids += [i for sublist in ids_train2 for i in sublist]
            pred_arrays.append(preds_train2)

        flat_ids += [i for sublist in ids_val for i in sublist] + [i for sublist in ids_test for i in sublist]
        pred_arrays.extend([preds_val, preds_test])
        label_df = tensors_to_label_dataframe(
            np.concatenate(pred_arrays, axis=0), flat_ids, args.data["labels"], args.data["years"]
        )
        suffix = f"_leave_cvd_{leave_cvd}_leave_onc_{leave_onc}" if (leave_cvd or leave_onc) else ""
        relabel_path = os.path.join(DEIDPATH, f"{exp_name}_output_as_labels{suffix}.csv")
        label_df.to_csv(relabel_path)
        print(f"Saved adjusted labels to {relabel_path}")

    if args.train and os.path.exists(best_checkpoint_path):
        model = NAME_TO_MODEL_CLASS[args.model_name](**model_kwargs).to(device)
        checkpoint = torch.load(best_checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])
        model.eval()

        run_ici_and_or_anth_plots(
            model,
            exp_name,
            use_tabular,
            just_use_baseline_tabular,
            datamodule,
            train_loader,
            val_loader,
            test_loader,
            ici_loader,
            leave_cvd,
            leave_onc,
            anth_dataloader=anth_loader,
            traz_dataloader=traz_loader,
            disease_names=datamodule.labels,
        )

        _, train_auc, _ = validate_epoch(
            model, train_loader, use_tabular, just_use_baseline_tabular,
            criterion, pair_loss_criterion, device, num_diseases, num_years,
        )
        best_val_loss, val_auc, _ = validate_epoch(
            model, val_loader, use_tabular, just_use_baseline_tabular,
            criterion, pair_loss_criterion, device, num_diseases, num_years,
        )
        _, test_auc, _ = validate_epoch(
            model, test_loader, use_tabular, just_use_baseline_tabular,
            criterion, pair_loss_criterion, device, num_diseases, num_years,
        )
        print(f"Best model | Train AUC: {np.nanmean(train_auc):.4f} | Val AUC: {np.nanmean(val_auc):.4f} | Test AUC: {np.nanmean(test_auc):.4f}")
    elif not args.train:
        model.eval()
        _, train_auc, _ = validate_epoch(
            model, train_loader, use_tabular, just_use_baseline_tabular,
            criterion, pair_loss_criterion, device, num_diseases, num_years,
        )
        best_val_loss, val_auc, _ = validate_epoch(
            model, val_loader, use_tabular, just_use_baseline_tabular,
            criterion, pair_loss_criterion, device, num_diseases, num_years,
        )
        _, test_auc, _ = validate_epoch(
            model, test_loader, use_tabular, just_use_baseline_tabular,
            criterion, pair_loss_criterion, device, num_diseases, num_years,
        )

    best_epoch_metrics = {
        "epoch": [best_epoch],
        "labels": [args.data["labels"]],
        "train_auc_scores": [train_auc],
        "train_average_auc_score": [float(np.nanmean(train_auc)) if np.size(train_auc) > 0 else float("nan")],
        "val_auc_scores": [val_auc],
        "val_average_auc_score": [float(np.nanmean(val_auc)) if np.size(val_auc) > 0 else float("nan")],
        "val_loss": [best_val_loss],
        "test_auc_scores": [test_auc],
        "test_average_auc_score": [float(np.nanmean(test_auc)) if np.size(test_auc) > 0 else float("nan")],
    }

    if args.save_model:
        date_str = datetime.today().strftime("%Y-%m-%d")
        model_path = f"{exp_name}_{date_str}.pth"
        torch.save(model.state_dict(), model_path)
        print(f"Model weights saved to {model_path}")

    if args.save_ind_no_Ts_for_eval:
        run_by_treatment_all_but_one(
            model,
            exp_name,
            use_tabular,
            just_use_baseline_tabular,
            datamodule,
            train_loader,
            val_loader,
            test_loader,
            ici_loader,
            anth_dataloader=anth_loader,
            traz_dataloader=traz_loader,
            disease_names=datamodule.labels,
        )

    print("Done")
    return best_epoch_metrics


def build_arg_parser():
    parser = argparse.ArgumentParser(description="Train or evaluate ECG multi-disease survival models.")
    parser.add_argument("--project_name", default="ECG_ICI_Cardiotoxicity", help="Project name")
    parser.add_argument("--config", default="configs/ecg_resnet1d_improved.yaml", help="Path to YAML config")
    parser.add_argument("--monitor_key", default="auc", help="Validation metric to monitor (auc or loss)")
    parser.add_argument("--checkpoint_path", default=None, help="Optional checkpoint path to load")
    parser.add_argument("--train", default=False, action="store_true", help="Train the model")
    parser.add_argument("--save_model", default=False, action="store_true", help="Save final model weights")
    parser.add_argument("--output_dir", default="outputs/", help="Directory for outputs")
    parser.add_argument("--predict_on", default="val", help="Dataset split to predict on")
    parser.add_argument("--results_path", default="results/", help="Directory to save metrics CSV")
    parser.add_argument("--save_embeddings", default=False, action="store_true", help="Export embeddings")
    parser.add_argument("--just_gen_relabels", default=False, action="store_true", help="Generate counterfactual labels")
    parser.add_argument("--just_get_adjustments", default=False, action="store_true", help="Treatment adjustments flag")
    parser.add_argument("--init_lr", default=None, help="Override model.init_lr")
    parser.add_argument("--batch_size", default=None, help="Override data.batch_size")
    parser.add_argument("--weight_decay", default=None, help="Override model.weight_decay")
    parser.add_argument("--dropout", default=None, help="Override model.dropout")
    parser.add_argument("--kernel_size", default=None, help="Override model.kernel_size")
    parser.add_argument("--first_kernel_size", default=None, help="Override model.first_kernel_size")
    parser.add_argument("--stage_kernel_sizes", default=None, help="Override model.stage_kernel_sizes")
    parser.add_argument("--model_name", default=None, help="Override model_name")
    parser.add_argument("--optimizer", default=None, help="Override model.optimizer (Adam, AdamW, SGD)")
    parser.add_argument("--max_epochs", default=None, help="Override trainer.max_epochs")
    parser.add_argument("--patience", default=None, help="Override trainer.patience")
    parser.add_argument("--experiment_name", default=None, help="Override experiment_name")
    parser.add_argument("--override", nargs="*", default=None, help="Arbitrary nested overrides (key.subkey=value)")
    parser.add_argument("--save_ind_no_Ts_for_eval", default=False, action="store_true", help="Evaluate per-treatment ablations")
    return parser


if __name__ == "__main__":
    args = build_arg_parser().parse_args()
    yaml_config = load_yaml_config(args.config)
    merged_config = merge_configs(args, yaml_config)

    os.makedirs(args.results_path, exist_ok=True)
    best_epoch_metrics = run_experiment(merged_config)

    results_filename = os.path.join(args.results_path, f"{generate_experiment_name(merged_config)}_results.csv")
    pd.DataFrame(best_epoch_metrics).to_csv(results_filename, index=False)
    print(f"Saved metrics to {results_filename}")
