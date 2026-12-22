"""ECG-FM pretrained foundation model wrapper (requires fairseq_signals)."""

import os
import torch
import torch.nn as nn

from scripts.blocks import (
    CumulativeHazard_Incl_Tabular_Single_Disease,
    CumulativeHazard_Single_Disease_NO_Tabular,
)

try:
    from fairseq_signals.models.wav2vec2.wav2vec2_cmsc import Wav2Vec2CMSCModel

    HAS_FAIRSEQ_SIGNALS = True
except ImportError:
    HAS_FAIRSEQ_SIGNALS = False


class ECGFM(nn.Module):
    """ECG-FM wrapper with MLP + multi-disease survival or classification head."""

    def __init__(
        self,
        input_dim,
        tabular_input_dim=0,
        tabular_indices=None,
        num_tabular_baseline_features=0,
        n_ecg_channels=12,
        num_diseases=16,
        num_years=10,
        survival=True,
        checkpoint_path=None,
        historical_features_in_baseline=False,
        freeze_encoder=False,
        mlp_hidden_dims=None,
        mlp_dropout=0.1,
        **kwargs,
    ):
        super().__init__()
        if not HAS_FAIRSEQ_SIGNALS:
            raise ImportError("fairseq_signals is required for ECG-FM model.")
        if not checkpoint_path or not os.path.exists(checkpoint_path):
            raise ValueError(f"Valid ECG-FM checkpoint path is required. Got: {checkpoint_path}")

        self.uses_ecg = True
        self.counterfactual = False
        self.likelihood_loss = False
        self.use_pc_grad = False
        self.n_ecg_channels = n_ecg_channels
        self.survival = survival
        self.num_diseases = num_diseases
        self.num_years = num_years
        self.checkpoint_path = checkpoint_path
        self.tabular_indices = tabular_indices
        self.historical_features_in_baseline = historical_features_in_baseline
        self.freeze_encoder = freeze_encoder

        self.ecg_fm_model = self._load_ecg_fm_model()
        if self.freeze_encoder:
            for param in self.ecg_fm_model.parameters():
                param.requires_grad = False

        self.ecg_fm_feature_dim = self._get_feature_dim()
        hidden_dims = mlp_hidden_dims if mlp_hidden_dims is not None else [512, 256, 128]

        mlp_layers = []
        prev_dim = self.ecg_fm_feature_dim
        for hidden_dim in hidden_dims:
            mlp_layers.extend([nn.Linear(prev_dim, hidden_dim), nn.ReLU(), nn.Dropout(mlp_dropout)])
            prev_dim = hidden_dim

        if self.survival:
            self.mlp = nn.Sequential(*mlp_layers)
            if tabular_indices is not None:
                self.heads = nn.ModuleList([
                    CumulativeHazard_Incl_Tabular_Single_Disease(
                        in_features=prev_dim,
                        num_tabular_baseline_features=num_tabular_baseline_features,
                        tabular_features_shapes=tabular_input_dim,
                        tabular_indices=tabular_indices,
                        max_followup=num_years,
                        use_tabular=True,
                    )
                    for _ in range(num_diseases)
                ])
            else:
                self.heads = nn.ModuleList([
                    CumulativeHazard_Single_Disease_NO_Tabular(
                        in_features=prev_dim,
                        num_tabular_baseline_features=num_tabular_baseline_features,
                        max_followup=num_years,
                    )
                    for _ in range(num_diseases)
                ])
        else:
            mlp_layers.append(nn.Linear(prev_dim, num_diseases * num_years))
            self.mlp = nn.Sequential(*mlp_layers)
            self.heads = None

    def _load_ecg_fm_model(self):
        from omegaconf import OmegaConf

        checkpoint = torch.load(self.checkpoint_path, map_location="cpu")
        cfg = checkpoint["cfg"]
        cfg["model"]["saliency"] = False
        model = Wav2Vec2CMSCModel(OmegaConf.create(cfg["model"]))
        model.load_state_dict(checkpoint["model"], strict=False)
        return model

    def _get_feature_dim(self) -> int:
        dummy_input = torch.randn(2, self.n_ecg_channels, 2500)
        was_training = self.ecg_fm_model.training
        self.ecg_fm_model.eval()
        with torch.no_grad():
            out = self.ecg_fm_model(source=dummy_input, mask=False)
            encoder_out = out.get("encoder_out", out.get("x", next(iter(out.values()))))
            if encoder_out.dim() == 3:
                features = encoder_out.mean(dim=1)
            elif encoder_out.dim() == 2:
                features = encoder_out
            else:
                raise ValueError(f"Unexpected encoder output shape: {encoder_out.shape}")
            feature_dim = features.shape[-1]
        self.ecg_fm_model.train(was_training)
        return feature_dim

    def forward(self, x, tabular_baseline_input=None, tabular_input=None):
        if x.dim() != 3:
            raise ValueError(f"Expected 3D input (batch, leads, samples), got {x.shape}")
        batch_size = x.shape[0]
        out = self.ecg_fm_model(source=x, mask=False, padding_mask=None, features_only=True)
        features = self.ecg_fm_model.get_features(out, aggregate=True)
        enhanced = self.mlp(features)

        if self.survival:
            if self.tabular_indices is not None:
                outs = [h(enhanced, tabular_baseline_input, tabular_input) for h in self.heads]
            else:
                outs = [h(enhanced, tabular_baseline_input) for h in self.heads]
            return torch.cat(outs, dim=1)

        return enhanced.view(batch_size, self.num_diseases, self.num_years)
