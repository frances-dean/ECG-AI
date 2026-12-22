"""Transformer-based 1D ECG models with optional tabular/treatment conditioning."""

import math
import torch
import torch.nn as nn

from scripts.blocks import (
    CumulativeHazard_Incl_Tabular_Single_Disease,
    CumulativeHazard_Incl_Tabular_Single_Disease_For_Likelihood,
    CumulativeHazard_Single_Disease_NO_Tabular,
)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for 1D ECG token sequences."""

    def __init__(self, d_model: int, max_len: int = 10000, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model))
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        self.register_buffer("pe", pe.unsqueeze(0))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.pe[:, : x.size(1), :]
        return self.dropout(x)


class ECGTransformer_Tabular_Treatments(nn.Module):
    """Transformer-based ECG model with attention pooling for multi-disease survival prediction."""

    def __init__(
        self,
        input_dim,
        tabular_input_dim,
        num_tabular_baseline_features,
        tabular_indices=None,
        indices_of_historical=None,
        indices_of_future=None,
        n_ecg_channels=12,
        dropout=0.1,
        num_diseases=2,
        num_years=5,
        d_model=256,
        nhead=8,
        num_encoder_layers=6,
        num_disease_specific_layers=2,
        dim_feedforward=1024,
        patch_size=25,
        architecture_type="shared_then_separate",
        pooling_type="disease_attention",
        head_depths=4,
        survival=True,
        event_disease_pattern=None,
        head_init_dim=128,
        historical_features_in_baseline=False,
        likelihood_loss=False,
        use_pc_grad=False,
        use_forward_tabular=False,
        norm_first=True,
        **kwargs,
    ):
        super().__init__()
        assert d_model % nhead == 0, "d_model must be divisible by nhead"

        self.uses_ecg = True
        self.counterfactual = False
        self.n_ecg_channels = n_ecg_channels
        self.survival = survival
        self.num_years = num_years
        self.num_diseases = num_diseases
        self.event_disease_pattern = list(event_disease_pattern) if event_disease_pattern else []
        self.dropout_rate = dropout
        self.tabular_indices = tabular_indices
        self.historical_features_in_baseline = historical_features_in_baseline
        self.likelihood_loss = likelihood_loss
        self.indices_of_historical = indices_of_historical
        self.indices_of_future = indices_of_future
        self.num_Ts = len(indices_of_historical) if indices_of_historical is not None else 0
        self.d_model = d_model
        self.patch_size = patch_size
        self.architecture_type = architecture_type
        self.pooling_type = pooling_type
        self.use_pc_grad = use_pc_grad

        self.num_patches = input_dim // patch_size
        self.patch_embedding = nn.Linear(n_ecg_channels * patch_size, d_model)
        self.pos_encoder = PositionalEncoding(d_model, max_len=self.num_patches, dropout=dropout)

        if pooling_type == "attention":
            self.attention_pool = nn.Sequential(
                nn.Linear(d_model, d_model), nn.Tanh(), nn.Linear(d_model, 1)
            )
        elif pooling_type == "disease_attention":
            self.disease_attention_pool = nn.ModuleList([
                nn.Sequential(nn.Linear(d_model, d_model), nn.Tanh(), nn.Linear(d_model, 1))
                for _ in range(num_diseases)
            ])
        else:
            raise ValueError(f"Unknown pooling_type: {pooling_type}")

        def _make_encoder(num_layers: int) -> nn.TransformerEncoder:
            layer = nn.TransformerEncoderLayer(
                d_model=d_model,
                nhead=nhead,
                dim_feedforward=dim_feedforward,
                dropout=dropout,
                batch_first=True,
                activation="gelu",
                norm_first=norm_first,
            )
            return nn.TransformerEncoder(layer, num_layers=num_layers)

        if architecture_type == "shared_backbone":
            self.transformer_encoder = _make_encoder(num_encoder_layers)
            self.disease_encoders = None
            effective_head_depths = head_depths
        elif architecture_type == "shared_then_separate":
            num_shared = num_encoder_layers - num_disease_specific_layers
            if num_shared <= 0:
                raise ValueError("num_encoder_layers must exceed num_disease_specific_layers")
            self.transformer_encoder = _make_encoder(num_shared)
            self.disease_encoders = nn.ModuleList([
                _make_encoder(num_disease_specific_layers) for _ in range(num_diseases)
            ])
            effective_head_depths = min(head_depths, 2)
        else:
            raise ValueError(f"Unknown architecture_type: {architecture_type}")

        self.heads = nn.ModuleList()
        for _ in range(num_diseases):
            head_layers = []
            in_features = d_model
            out_features = head_init_dim

            for i in range(effective_head_depths):
                head_layers.extend([
                    nn.Linear(in_features, out_features),
                    nn.LayerNorm(out_features),
                    nn.GELU(),
                    nn.Dropout(dropout),
                ])
                in_features = out_features
                if i % 2 == 0:
                    out_features = max(out_features // 2, 32)

            if self.survival:
                if self.likelihood_loss:
                    final_layer = CumulativeHazard_Incl_Tabular_Single_Disease_For_Likelihood(
                        in_features=in_features,
                        num_tabular_baseline_features=num_tabular_baseline_features,
                        tabular_features_shapes=tabular_input_dim,
                        tabular_indices=self.tabular_indices,
                        max_followup=self.num_years,
                        use_tabular=use_forward_tabular,
                    )
                elif self.num_Ts == 0:
                    final_layer = CumulativeHazard_Single_Disease_NO_Tabular(
                        in_features=in_features,
                        num_tabular_baseline_features=num_tabular_baseline_features,
                        max_followup=self.num_years,
                    )
                else:
                    final_layer = CumulativeHazard_Incl_Tabular_Single_Disease(
                        in_features=in_features,
                        num_tabular_baseline_features=num_tabular_baseline_features,
                        tabular_features_shapes=tabular_input_dim,
                        tabular_indices=self.tabular_indices,
                        max_followup=self.num_years,
                        use_tabular=use_forward_tabular,
                    )
            else:
                final_layer = nn.Linear(in_features, self.num_years)

            head_layers.append(final_layer)
            self.heads.append(nn.Sequential(*head_layers))

    def patchify(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, n_channels, _ = x.shape
        x = x[:, :, : self.num_patches * self.patch_size]
        x = x.reshape(batch_size, n_channels, self.num_patches, self.patch_size)
        return x.permute(0, 2, 1, 3).reshape(batch_size, self.num_patches, -1)

    def pool_transformer_output(self, encoded: torch.Tensor, head_idx: int) -> torch.Tensor:
        if self.pooling_type == "attention":
            scores = self.attention_pool(encoded)
        elif self.pooling_type == "disease_attention":
            scores = self.disease_attention_pool[head_idx](encoded)
        else:
            raise ValueError(f"Unknown pooling_type: {self.pooling_type}")
        weights = torch.softmax(scores, dim=1)
        return torch.sum(weights * encoded, dim=1)

    def forward(self, x, tabular_baseline_input=None, tabular_input=None):
        if self.n_ecg_channels == 1 and x.ndim == 2:
            x = x.unsqueeze(1)

        patches = self.patchify(x)
        x = self.pos_encoder(self.patch_embedding(patches))

        head_outputs, hazard_rates_all, survival_probs_all = [], [], []

        if self.architecture_type == "shared_backbone":
            encoded = self.transformer_encoder(x)
            for head_idx in range(self.num_diseases):
                ecg_embedding = self.pool_transformer_output(encoded, head_idx)
                self._process_head(
                    ecg_embedding,
                    head_idx,
                    tabular_baseline_input,
                    tabular_input,
                    head_outputs,
                    hazard_rates_all,
                    survival_probs_all,
                )
        elif self.architecture_type == "shared_then_separate":
            shared_encoded = self.transformer_encoder(x)
            for head_idx in range(self.num_diseases):
                encoded = self.disease_encoders[head_idx](shared_encoded)
                ecg_embedding = self.pool_transformer_output(encoded, head_idx)
                self._process_head(
                    ecg_embedding,
                    head_idx,
                    tabular_baseline_input,
                    tabular_input,
                    head_outputs,
                    hazard_rates_all,
                    survival_probs_all,
                )

        if self.likelihood_loss:
            return torch.cat(hazard_rates_all, dim=1), torch.cat(survival_probs_all, dim=1)

        multihead_x = torch.cat(head_outputs, dim=1)
        return multihead_x.view(-1, self.num_diseases, self.num_years)

    def _process_head(
        self,
        ecg_embedding,
        head_idx,
        tabular_baseline_input,
        tabular_input,
        head_outputs,
        hazard_rates_all,
        survival_probs_all,
    ):
        head = self.heads[head_idx]
        x_head = ecg_embedding
        for layer in head[:-1]:
            x_head = layer(x_head)

        final_layer = head[-1]
        if self.survival:
            if self.likelihood_loss:
                hazard_rates, survival_probs = final_layer(
                    x_head, tabular_baseline_input, tabular_input
                )
                hazard_rates_all.append(hazard_rates.unsqueeze(1))
                survival_probs_all.append(survival_probs.unsqueeze(1))
            elif self.num_Ts != 0:
                head_outputs.append(final_layer(x_head, tabular_baseline_input, tabular_input))
            else:
                head_outputs.append(final_layer(x_head, tabular_baseline_input))
        else:
            head_outputs.append(final_layer(x_head))

        return x_head
