"""Counterfactual marked point process models (with and without ECG backbone)."""

import torch
import torch.nn as nn

from scripts.blocks import (
    BottleneckBlock1D,
    Marked_Point_Process_Module_NonMonotonic,
    ResidualBlock1D,
)


class ECG1D_ResNet_Counterfactual(nn.Module):
    """1D ResNet backbone paired with disease-specific marked point process heads."""

    def __init__(
        self,
        input_dim,
        tabular_input_dim,
        num_tabular_baseline_features,
        tabular_indices,
        num_treatment_types,
        history_out_dimension=64,
        n_ecg_channels=12,
        dropout=0.0,
        num_diseases=33,
        num_years=15,
        head_depths=2,
        pool_pre_heads=False,
        head_init_dim=128,
        kernel_size=3,
        first_kernel_size=7,
        layer_widths=None,
        use_forward_tabular=False,
        use_pc_grad=False,
        use_outcomes_in_history=True,
        no_ecg_ablation=False,
        **kwargs,
    ):
        super().__init__()
        if layer_widths is None:
            layer_widths = [64, 64, 128, 256, 512]

        self.uses_ecg = True
        self.counterfactual = True
        self.likelihood_loss = False
        self.n_ecg_channels = n_ecg_channels
        self.num_years = num_years
        self.num_diseases = num_diseases
        self.dropout_rate = dropout
        self.dropout = nn.Dropout(p=self.dropout_rate)
        self.pool_pre_heads = pool_pre_heads
        self.kernel_size = kernel_size
        self.layer_widths = layer_widths
        self.num_tabular_baseline_features = num_tabular_baseline_features
        self.tabular_treatment_indices = tabular_indices
        self.tabular_treatment_dims = [len(tabular_indices[k]) for k in tabular_indices]
        self.history_out_dimension = history_out_dimension
        self.num_treatment_types = num_treatment_types
        self.use_outcomes_in_history = use_outcomes_in_history
        self.use_pc_grad = use_pc_grad

        self.layer1 = nn.Sequential(
            nn.Conv1d(
                n_ecg_channels,
                self.layer_widths[0],
                kernel_size=first_kernel_size,
                stride=2,
                padding=first_kernel_size // 2,
                bias=False,
            ),
            nn.BatchNorm1d(self.layer_widths[0]),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.layer2 = self._make_resnet_block(self.layer_widths[0], self.layer_widths[1], 2, kernel_size, 1)
        self.layer3 = self._make_resnet_block(self.layer_widths[1], self.layer_widths[2], 2, kernel_size, 1)
        self.layer4 = self._make_resnet_block(self.layer_widths[2], self.layer_widths[3], 2, kernel_size, 1)
        self.layer5 = self._make_resnet_block(self.layer_widths[3], self.layer_widths[4], 2, kernel_size, 2)

        self.heads = nn.ModuleList()
        for _ in range(self.num_diseases):
            head_layers = []
            in_features = self.layer_widths[4] * 2 if not pool_pre_heads else self.layer_widths[4]
            out_features = head_init_dim
            for i in range(head_depths):
                head_layers.extend([
                    nn.Linear(in_features, out_features),
                    nn.BatchNorm1d(out_features),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ])
                in_features = out_features
                if i % 2 == 0:
                    out_features = max(out_features // 2, 32)

            head_layers.append(
                Marked_Point_Process_Module_NonMonotonic(
                    in_features=in_features,
                    num_tabular_baseline_features=self.num_tabular_baseline_features,
                    tabular_treatment_dims=self.tabular_treatment_dims,
                    tabular_treatment_indices=self.tabular_treatment_indices,
                    history_out_dimension=self.history_out_dimension,
                    max_followup=self.num_years,
                    num_treatment_types=num_treatment_types,
                    use_outcomes_in_history=self.use_outcomes_in_history,
                )
            )
            self.heads.append(nn.Sequential(*head_layers))

        if not self.pool_pre_heads:
            self.global_pools = nn.ModuleList([nn.AdaptiveAvgPool1d(1) for _ in range(num_diseases)])
            self.attention_pools = nn.ModuleList([
                nn.Sequential(nn.Conv1d(self.layer_widths[4], 1, 1), nn.Softmax(dim=-1))
                for _ in range(num_diseases)
            ])
        else:
            self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

    def _make_resnet_block(self, in_channels, out_channels, num_blocks, kernel_size, stride):
        layers = [ResidualBlock1D(in_channels, out_channels, kernel_size, stride)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock1D(out_channels, out_channels, kernel_size, stride=1))
        return nn.Sequential(*layers)

    def _make_resnet_bottleneck_block(self, in_channels, out_channels, num_blocks, kernel_size, stride):
        downsample = None
        if stride != 1 or in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )
        layers = [BottleneckBlock1D(in_channels, out_channels, kernel_size, stride, downsample)]
        for _ in range(1, num_blocks):
            layers.append(BottleneckBlock1D(out_channels, out_channels, kernel_size, stride=1))
        return nn.Sequential(*layers)

    def forward(self, x, tabular_treatment_input, outcome_input, tabular_baseline_input):
        if self.n_ecg_channels == 1 and x.ndim == 2:
            x = x.unsqueeze(1)

        x = self.layer5(self.layer4(self.layer3(self.layer2(self.layer1(x)))))
        if self.pool_pre_heads:
            head_input = self.dropout(self.global_avg_pool(x).flatten(start_dim=1))

        lambda_out_final, outcome_out_final, treatment_out_final = [], [], []
        for head_idx in range(self.num_diseases):
            if not self.pool_pre_heads:
                x_global = self.global_pools[head_idx](x).flatten(start_dim=1)
                x_local = (x * self.attention_pools[head_idx](x)).sum(dim=-1)
                head_input = self.dropout(torch.cat([x_global, x_local], dim=1))

            head = self.heads[head_idx]
            x_head = head_input
            for layer in head[:-1]:
                x_head = layer(x_head)

            lambda_out, outcome_out, treatment_out = head[-1](
                x_head,
                tabular_treatment_input,
                outcome_input[:, head_idx, :],
                tabular_baseline_input,
            )
            lambda_out_final.append(lambda_out)
            outcome_out_final.append(outcome_out)
            treatment_out_final.append(treatment_out)

        return (
            torch.cat(lambda_out_final, dim=1),
            torch.cat(outcome_out_final, dim=1),
            torch.stack(treatment_out_final, dim=1),
        )


class Counterfactual_NoECG(nn.Module):
    """Counterfactual marked point process model without an ECG backbone."""

    def __init__(
        self,
        tabular_input_dim,
        num_tabular_baseline_features,
        tabular_indices,
        num_treatment_types,
        history_out_dimension=64,
        dropout=0.3,
        num_diseases=33,
        num_years=15,
        head_depths=2,
        head_init_dim=256,
        use_pc_grad=False,
        use_outcomes_in_history=True,
        use_shared_embedding=True,
        baseline_embedding_dim=24,
        use_batch_norm=True,
        head_hidden_dims=None,
        **kwargs,
    ):
        super().__init__()
        self.uses_ecg = False
        self.counterfactual = True
        self.likelihood_loss = False
        self.num_years = num_years
        self.num_diseases = num_diseases
        self.dropout_rate = dropout
        self.dropout = nn.Dropout(p=self.dropout_rate)
        self.num_tabular_baseline_features = num_tabular_baseline_features
        self.tabular_treatment_indices = tabular_indices
        self.tabular_treatment_dims = [len(tabular_indices[k]) for k in tabular_indices]
        self.history_out_dimension = history_out_dimension
        self.num_treatment_types = num_treatment_types
        self.use_outcomes_in_history = use_outcomes_in_history
        self.use_pc_grad = use_pc_grad
        self.use_baseline_embedding = use_shared_embedding
        self.baseline_embedding_dim = baseline_embedding_dim
        self.use_batch_norm = use_batch_norm

        if self.use_baseline_embedding:
            self.baseline_embedding = nn.Sequential(
                nn.Linear(num_tabular_baseline_features, baseline_embedding_dim),
                nn.BatchNorm1d(baseline_embedding_dim) if use_batch_norm else nn.Identity(),
                nn.ReLU(),
                nn.Dropout(dropout),
            )
            ecg_replacement_dim = baseline_embedding_dim
        else:
            self.baseline_embedding = None
            ecg_replacement_dim = 0

        if head_hidden_dims is None:
            head_hidden_dims = [head_init_dim]
            current_dim = head_init_dim
            for _ in range(1, head_depths):
                current_dim = max(current_dim // 2, 128)
                head_hidden_dims.append(current_dim)

        self.heads = nn.ModuleList()
        for _ in range(self.num_diseases):
            head_layers = []
            in_features = ecg_replacement_dim
            if self.use_baseline_embedding:
                for hidden_dim in head_hidden_dims:
                    head_layers.append(nn.Linear(in_features, hidden_dim))
                    if use_batch_norm:
                        head_layers.append(nn.BatchNorm1d(hidden_dim))
                    head_layers.extend([nn.ReLU(), nn.Dropout(dropout)])
                    in_features = hidden_dim
            else:
                in_features = 0

            head_layers.append(
                Marked_Point_Process_Module_NonMonotonic(
                    in_features=in_features,
                    num_tabular_baseline_features=self.num_tabular_baseline_features,
                    tabular_treatment_dims=self.tabular_treatment_dims,
                    tabular_treatment_indices=self.tabular_treatment_indices,
                    history_out_dimension=self.history_out_dimension,
                    max_followup=self.num_years,
                    num_treatment_types=num_treatment_types,
                    use_outcomes_in_history=self.use_outcomes_in_history,
                    no_ecg_ablation=(not self.use_baseline_embedding),
                )
            )
            self.heads.append(nn.Sequential(*head_layers))

    def forward(self, tabular_treatment_input, outcome_input, tabular_baseline_input):
        if self.use_baseline_embedding:
            baseline_embedded = self.dropout(self.baseline_embedding(tabular_baseline_input))
        else:
            baseline_embedded = None

        lambda_out_final, outcome_out_final, treatment_out_final = [], [], []
        for head_idx in range(self.num_diseases):
            head = self.heads[head_idx]
            if self.use_baseline_embedding:
                x_head = baseline_embedded
                for layer in head[:-1]:
                    x_head = layer(x_head)
            else:
                x_head = None

            lambda_out, outcome_out, treatment_out = head[-1](
                x_head,
                tabular_treatment_input,
                outcome_input[:, head_idx, :],
                tabular_baseline_input,
            )
            lambda_out_final.append(lambda_out)
            outcome_out_final.append(outcome_out)
            treatment_out_final.append(treatment_out)

        return (
            torch.cat(lambda_out_final, dim=1),
            torch.cat(outcome_out_final, dim=1),
            torch.stack(treatment_out_final, dim=1),
        )
