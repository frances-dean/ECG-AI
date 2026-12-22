"""ECG survival model with decomposed treatment-free baseline hazard and non-negative drug-decay hazard."""

import torch
import torch.nn as nn

from scripts.blocks import CumulativeHazard_Decomposed_NonNeg_Treatments
from scripts.models.resnet import _make_resnet_stage


class ECGResNet1D_Decomposed_Treatments(nn.Module):
    """1D ResNet with SE blocks and decomposed Softplus baseline + non-negative factorized drug-decay heads."""

    def __init__(
        self,
        input_dim,
        num_tabular_baseline_features=0,
        tabular_input_dim=0,
        tabular_indices=None,
        tabular_time_columns=None,
        n_ecg_channels=12,
        dropout=0.2,
        backbone_dropout=0.1,
        num_diseases=24,
        num_years=15,
        head_depths=2,
        pool_pre_heads=True,
        head_init_dim=128,
        temporal_hidden=64,
        first_kernel_size=7,
        kernel_size=3,
        layer_widths=None,
        num_blocks=None,
        use_se_blocks=True,
        patient_specific_beta=False,
        allow_negative_cvd=False,
        no_ecg_ablation=False,
        use_pc_grad=False,
        **kwargs,
    ):
        super().__init__()
        layer_widths = list(layer_widths) if layer_widths is not None else [64, 128, 256, 512, 512]
        num_blocks = list(num_blocks) if num_blocks is not None else [2, 2, 2, 2]

        self.survival = True
        self.likelihood_loss = False
        self.counterfactual = False
        self.use_pc_grad = use_pc_grad
        self.uses_ecg = not no_ecg_ablation
        self.n_ecg_channels = n_ecg_channels
        self.num_diseases = num_diseases
        self.num_years = num_years
        self.pool_pre_heads = pool_pre_heads
        self.dropout_rate = dropout

        self.layer1 = nn.Sequential(
            nn.Conv1d(
                n_ecg_channels,
                layer_widths[0],
                kernel_size=first_kernel_size,
                stride=2,
                padding=first_kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm1d(layer_widths[0]),
            nn.ReLU(),
            nn.Dropout(backbone_dropout),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.layer2 = _make_resnet_stage(layer_widths[0], layer_widths[1], num_blocks[0], kernel_size, 1, use_se_blocks, backbone_dropout)
        self.layer3 = _make_resnet_stage(layer_widths[1], layer_widths[2], num_blocks[1], kernel_size, 1, use_se_blocks, backbone_dropout)
        self.layer4 = _make_resnet_stage(layer_widths[2], layer_widths[3], num_blocks[2], kernel_size, 1, use_se_blocks, backbone_dropout)
        self.layer5 = _make_resnet_stage(layer_widths[3], layer_widths[4], num_blocks[3], kernel_size, 2, use_se_blocks, backbone_dropout)

        self.heads = nn.ModuleList()
        for _ in range(num_diseases):
            head_layers = []
            in_features = layer_widths[4] if pool_pre_heads else layer_widths[4] * 2
            for _ in range(head_depths):
                head_layers.extend([
                    nn.Linear(in_features, head_init_dim),
                    nn.BatchNorm1d(head_init_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ])
                in_features = head_init_dim

            head_layers.append(
                CumulativeHazard_Decomposed_NonNeg_Treatments(
                    in_features=in_features,
                    num_tabular_baseline_features=num_tabular_baseline_features,
                    tabular_time_columns=tabular_time_columns,
                    max_followup=num_years,
                    temporal_hidden=temporal_hidden,
                    patient_specific_beta=patient_specific_beta,
                    allow_negative_cvd=allow_negative_cvd,
                    no_ecg_ablation=no_ecg_ablation,
                )
            )
            self.heads.append(nn.Sequential(*head_layers))

        if not pool_pre_heads:
            self.global_pools = nn.ModuleList([nn.AdaptiveAvgPool1d(1) for _ in range(num_diseases)])
            self.attention_pools = nn.ModuleList([
                nn.Sequential(nn.Conv1d(layer_widths[4], 1, kernel_size=1), nn.Softmax(dim=-1))
                for _ in range(num_diseases)
            ])
        else:
            self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

    def get_treatment_params(self, disease_names=None):
        """Return learned per-disease, per-drug (beta, alpha) parameters."""
        out = {}
        for idx, head in enumerate(self.heads):
            key = disease_names[idx] if disease_names is not None and idx < len(disease_names) else f"disease_{idx}"
            out[key] = head[-1].get_treatment_params()
        return out

    def forward(self, x, tabular_baseline_input=None, tabular_input=None):
        if x.ndim == 2:
            if self.n_ecg_channels != 1:
                raise ValueError(f"Received 2D ECG {tuple(x.shape)} with n_ecg_channels={self.n_ecg_channels}")
            x = x.unsqueeze(1)
        elif x.ndim != 3:
            raise ValueError(f"Expected 2D or 3D ECG tensor, got {tuple(x.shape)}")

        x = self.layer5(self.layer4(self.layer3(self.layer2(self.layer1(x)))))
        if self.pool_pre_heads:
            pooled = nn.functional.dropout(
                self.global_avg_pool(x).flatten(start_dim=1),
                p=self.dropout_rate,
                training=self.training,
            )

        head_outputs = []
        for disease_idx, head in enumerate(self.heads):
            if not self.pool_pre_heads:
                g = self.global_pools[disease_idx](x).squeeze(-1)
                a = (x * self.attention_pools[disease_idx](x)).sum(dim=-1)
                head_input = nn.functional.dropout(
                    torch.cat([g, a], dim=1), p=self.dropout_rate, training=self.training
                )
            else:
                head_input = pooled

            x_head = head_input
            for layer in head[:-1]:
                x_head = layer(x_head)

            head_outputs.append(head[-1](x_head, tabular_baseline_input, tabular_input))

        return torch.cat(head_outputs, dim=1)
