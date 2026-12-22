"""1D ResNet ECG architectures (standard, SE-improved, adaptable-kernel, tabular, and paired)."""

import torch
import torch.nn as nn

from scripts.blocks import (
    BottleneckBlock1D,
    CumulativeHazard_Incl_Tabular_Single_Disease,
    CumulativeHazard_Incl_Tabular_Single_Disease_For_Likelihood,
    CumulativeHazard_Incl_Tabular_Treatments_Single_Disease_For_Likelihood,
    CumulativeHazard_Single_Disease_NO_Tabular,
    CumulativeHazard_Single_Disease_NO_Tabular_ablation_allowed,
    ResidualBlock1D,
    ResidualBlock1D_w_SE,
)


def _make_resnet_stage(in_channels, out_channels, num_blocks, kernel_size, stride, use_se=False, dropout=0.0):
    block_cls = ResidualBlock1D_w_SE if use_se else ResidualBlock1D
    if use_se:
        layers = [block_cls(in_channels, out_channels, kernel_size, stride, dropout=dropout, use_se=True)]
        for _ in range(1, num_blocks):
            layers.append(block_cls(out_channels, out_channels, kernel_size, stride=1, dropout=dropout, use_se=True))
    else:
        layers = [block_cls(in_channels, out_channels, kernel_size, stride)]
        for _ in range(1, num_blocks):
            layers.append(block_cls(out_channels, out_channels, kernel_size, stride=1))
    return nn.Sequential(*layers)


def _make_bottleneck_stage(in_channels, out_channels, num_blocks, kernel_size, stride):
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


class ECGResNet1D_Tabular_Treatments(nn.Module):
    """ECG ResNet with baseline + longitudinal tabular treatment features."""

    def __init__(
        self,
        input_dim,
        tabular_input_dim,
        num_tabular_baseline_features,
        tabular_indices=None,
        indices_of_historical=None,
        indices_of_future=None,
        n_ecg_channels=12,
        dropout=0.0,
        num_diseases=2,
        num_years=5,
        head_depths=4,
        pool_pre_heads=False,
        survival=True,
        event_disease_pattern=None,
        head_init_dim=128,
        kernel_size=3,
        first_kernel_size=7,
        layer_widths=None,
        historical_features_in_baseline=False,
        likelihood_loss=False,
        use_forward_tabular=False,
        use_pc_grad=False,
        no_ecg_ablation=False,
        **kwargs,
    ):
        super().__init__()
        if layer_widths is None:
            layer_widths = [64, 64, 128, 256, 512]

        self.uses_ecg = not no_ecg_ablation
        self.counterfactual = False
        self.n_ecg_channels = n_ecg_channels
        self.survival = survival
        self.num_years = num_years
        self.num_diseases = num_diseases
        self.event_disease_pattern = list(event_disease_pattern) if event_disease_pattern else []
        self.dropout_rate = dropout
        self.dropout = nn.Dropout(p=dropout)
        self.pool_pre_heads = pool_pre_heads
        self.kernel_size = kernel_size
        self.layer_widths = layer_widths
        self.tabular_indices = tabular_indices
        self.num_tabular_baseline_features = num_tabular_baseline_features
        self.tabular_input_dim = tabular_input_dim
        self.historical_features_in_baseline = historical_features_in_baseline
        self.likelihood_loss = likelihood_loss
        self.indices_of_historical = indices_of_historical
        self.indices_of_future = indices_of_future
        self.use_forward_tabular = use_forward_tabular
        self.use_pc_grad = use_pc_grad
        self.num_Ts = len(indices_of_historical) if indices_of_historical is not None else 0

        self.layer1 = nn.Sequential(
            nn.Conv1d(n_ecg_channels, layer_widths[0], kernel_size=first_kernel_size, stride=2, padding=first_kernel_size // 2, bias=False),
            nn.BatchNorm1d(layer_widths[0]),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.layer2 = _make_resnet_stage(layer_widths[0], layer_widths[1], 2, kernel_size, 1)
        self.layer3 = _make_resnet_stage(layer_widths[1], layer_widths[2], 2, kernel_size, 1)
        self.layer4 = _make_resnet_stage(layer_widths[2], layer_widths[3], 2, kernel_size, 1)
        self.layer5 = _make_resnet_stage(layer_widths[3], layer_widths[4], 2, kernel_size, 2)

        head_input_dim = layer_widths[4] if pool_pre_heads else layer_widths[4] * 2
        self.heads = nn.ModuleList()
        for _ in range(num_diseases):
            head_layers = []
            in_features = head_input_dim
            current_dim = head_init_dim
            for i in range(head_depths):
                head_layers.extend([
                    nn.Linear(in_features, current_dim),
                    nn.BatchNorm1d(current_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ])
                in_features = current_dim
                if i % 2 == 0:
                    current_dim = max(current_dim // 2, 32)

            if self.survival:
                if likelihood_loss:
                    final_layer = CumulativeHazard_Incl_Tabular_Treatments_Single_Disease_For_Likelihood(
                        in_features=in_features,
                        tabular_features_shapes=tabular_input_dim,
                        num_tabular_baseline_features=num_tabular_baseline_features,
                        tabular_indices=tabular_indices,
                        indices_of_historical=indices_of_historical,
                        indices_of_future=indices_of_future,
                        max_followup=num_years,
                        num_Ts=self.num_Ts,
                    )
                else:
                    final_layer = CumulativeHazard_Incl_Tabular_Single_Disease(
                        in_features=in_features,
                        num_tabular_baseline_features=num_tabular_baseline_features,
                        tabular_features_shapes=tabular_input_dim,
                        tabular_indices=tabular_indices,
                        max_followup=num_years,
                        use_tabular=use_forward_tabular,
                        no_ecg_ablation=no_ecg_ablation,
                    )
            else:
                final_layer = nn.Linear(in_features, num_years)

            head_layers.append(final_layer)
            self.heads.append(nn.Sequential(*head_layers))

        if not pool_pre_heads:
            self.global_pools = nn.ModuleList([nn.AdaptiveAvgPool1d(1) for _ in range(num_diseases)])
            self.attention_pools = nn.ModuleList([
                nn.Sequential(nn.Conv1d(layer_widths[4], 1, kernel_size=1), nn.Softmax(dim=-1))
                for _ in range(num_diseases)
            ])
        else:
            self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x, tabular_baseline_input=None, tabular_input=None):
        if self.n_ecg_channels == 1 and x.ndim == 2:
            x = x.unsqueeze(1)
        if x.ndim != 3:
            raise ValueError(f"Expected ECG x to have shape (batch, channels, length), got {x.shape}")

        x = self.layer5(self.layer4(self.layer3(self.layer2(self.layer1(x)))))
        if self.pool_pre_heads:
            head_input = self.dropout(self.global_avg_pool(x).flatten(start_dim=1))

        head_outputs, hazard_rates_all, survival_probs_all = [], [], []
        for head_idx, head in enumerate(self.heads):
            if not self.pool_pre_heads:
                x_global = self.global_pools[head_idx](x).flatten(start_dim=1)
                x_local = (x * self.attention_pools[head_idx](x)).sum(dim=-1)
                head_input = self.dropout(torch.cat([x_global, x_local], dim=1))

            x_head = head_input
            for layer in head[:-1]:
                x_head = layer(x_head)

            final_layer = head[-1]
            if self.survival:
                if self.likelihood_loss:
                    h, s = final_layer(x_head, tabular_baseline_input, tabular_input)
                    hazard_rates_all.append(h)
                    survival_probs_all.append(s)
                else:
                    head_outputs.append(final_layer(x_head, tabular_baseline_input, tabular_input))
            else:
                head_outputs.append(final_layer(x_head))

        if self.likelihood_loss:
            return torch.cat(hazard_rates_all, dim=1), torch.cat(survival_probs_all, dim=1)

        out = torch.cat(head_outputs, dim=1)
        if not self.survival:
            out = out.view(-1, self.num_diseases, self.num_years)
        return out


class ECGResNet1D_Tabular_Treatments_Improved(nn.Module):
    """Deeper SE-ResNet-1D with longitudinal treatment and baseline tabular support."""

    def __init__(
        self,
        input_dim,
        tabular_input_dim,
        num_tabular_baseline_features,
        tabular_indices=None,
        indices_of_historical=None,
        indices_of_future=None,
        n_ecg_channels=12,
        dropout=0.3,
        backbone_dropout=0.2,
        num_diseases=2,
        num_years=5,
        head_depths=2,
        head_init_dim=256,
        pool_pre_heads=False,
        survival=True,
        event_disease_pattern=None,
        kernel_size=3,
        first_kernel_size=7,
        layer_widths=None,
        num_blocks=None,
        use_se_blocks=True,
        historical_features_in_baseline=False,
        likelihood_loss=False,
        use_forward_tabular=False,
        use_pc_grad=False,
        no_ecg_ablation=False,
        **kwargs,
    ):
        super().__init__()
        if layer_widths is None:
            layer_widths = [64, 64, 128, 256, 512]
        if num_blocks is None:
            num_blocks = [3, 4, 6, 3]

        self.uses_ecg = not no_ecg_ablation
        self.counterfactual = False
        self.n_ecg_channels = n_ecg_channels
        self.survival = survival
        self.num_years = num_years
        self.num_diseases = num_diseases
        self.event_disease_pattern = list(event_disease_pattern) if event_disease_pattern else []
        self.dropout_rate = dropout
        self.backbone_dropout = backbone_dropout
        self.pool_pre_heads = pool_pre_heads
        self.kernel_size = kernel_size
        self.layer_widths = layer_widths
        self.tabular_indices = tabular_indices
        self.historical_features_in_baseline = historical_features_in_baseline
        self.use_se_blocks = use_se_blocks
        self.likelihood_loss = likelihood_loss
        self.indices_of_historical = indices_of_historical
        self.indices_of_future = indices_of_future
        self.num_Ts = len(indices_of_historical) if indices_of_historical is not None else 0
        self.use_forward_tabular = use_forward_tabular
        self.use_pc_grad = use_pc_grad
        self.no_ecg_ablation = no_ecg_ablation

        self.layer1 = nn.Sequential(
            nn.Conv1d(n_ecg_channels, layer_widths[0], kernel_size=first_kernel_size, stride=2, padding=first_kernel_size // 2, bias=False),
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
            for _ in range(max(head_depths, 1)):
                head_layers.extend([
                    nn.Linear(in_features, head_init_dim),
                    nn.BatchNorm1d(head_init_dim),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ])
                in_features = head_init_dim

            if self.survival:
                if self.likelihood_loss:
                    final_layer = CumulativeHazard_Incl_Tabular_Treatments_Single_Disease_For_Likelihood(
                        in_features=in_features,
                        tabular_features_shapes=tabular_input_dim,
                        num_tabular_baseline_features=num_tabular_baseline_features,
                        tabular_indices=tabular_indices,
                        indices_of_historical=indices_of_historical,
                        indices_of_future=indices_of_future,
                        max_followup=num_years,
                        num_Ts=self.num_Ts,
                    )
                else:
                    final_layer = CumulativeHazard_Incl_Tabular_Single_Disease(
                        in_features=in_features,
                        num_tabular_baseline_features=num_tabular_baseline_features,
                        tabular_features_shapes=tabular_input_dim,
                        tabular_indices=tabular_indices,
                        use_tabular=use_forward_tabular,
                        max_followup=num_years,
                        no_ecg_ablation=no_ecg_ablation,
                    )
            else:
                final_layer = nn.Linear(in_features, num_years)

            head_layers.append(final_layer)
            self.heads.append(nn.Sequential(*head_layers))

        if not pool_pre_heads:
            self.global_pools = nn.ModuleList([nn.AdaptiveAvgPool1d(1) for _ in range(num_diseases)])
            self.attention_pools = nn.ModuleList([
                nn.Sequential(nn.Conv1d(layer_widths[4], 1, kernel_size=1), nn.Softmax(dim=-1))
                for _ in range(num_diseases)
            ])
        else:
            self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x, tabular_baseline_input, tabular_input):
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

        head_outputs, hazard_rates_all, survival_probs_all = [], [], []
        for disease_idx, head in enumerate(self.heads):
            if not self.pool_pre_heads:
                g = self.global_pools[disease_idx](x).squeeze(-1)
                a = (x * self.attention_pools[disease_idx](x)).sum(dim=-1)
                head_input = nn.functional.dropout(torch.cat([g, a], dim=1), p=self.dropout_rate, training=self.training)
            else:
                head_input = pooled

            x_head = head_input
            for layer in head[:-1]:
                x_head = layer(x_head)

            final_layer = head[-1]
            if self.survival:
                if self.likelihood_loss:
                    h, s = final_layer(x_head, tabular_baseline_input, tabular_input)
                    hazard_rates_all.append(h)
                    survival_probs_all.append(s)
                else:
                    head_outputs.append(final_layer(x_head, tabular_baseline_input, tabular_input))
            else:
                head_outputs.append(final_layer(x_head))

        if self.survival and self.likelihood_loss:
            return torch.cat(hazard_rates_all, dim=1), torch.cat(survival_probs_all, dim=1)

        outputs = torch.cat(head_outputs, dim=1)
        if not self.survival:
            outputs = outputs.reshape(outputs.shape[0], self.num_diseases, self.num_years)
        return outputs


class ECGResNet1D(nn.Module):
    """Standard 1D ResNet for ECG-only or ECG + baseline tabular features."""

    def __init__(
        self,
        input_dim,
        num_tabular_baseline_features=0,
        n_ecg_channels=12,
        dropout=0.0,
        num_diseases=2,
        num_years=5,
        head_depths=4,
        pool_pre_heads=False,
        survival=True,
        event_disease_pattern=None,
        head_init_dim=128,
        kernel_size=3,
        first_kernel_size=7,
        layer_widths=None,
        likelihood_loss=False,
        use_pc_grad=False,
        no_ecg_ablation=False,
        **kwargs,
    ):
        super().__init__()
        if layer_widths is None:
            layer_widths = [64, 64, 128, 256, 512]

        self.uses_ecg = True
        self.counterfactual = False
        self.n_ecg_channels = n_ecg_channels
        self.survival = survival
        self.num_years = num_years
        self.num_diseases = num_diseases
        self.num_tabular_baseline_features = num_tabular_baseline_features
        self.event_disease_pattern = list(event_disease_pattern) if event_disease_pattern else []
        self.dropout_rate = dropout
        self.dropout = nn.Dropout(p=dropout)
        self.pool_pre_heads = pool_pre_heads
        self.kernel_size = kernel_size
        self.layer_widths = layer_widths
        self.likelihood_loss = likelihood_loss
        self.use_pc_grad = use_pc_grad
        self.no_ecg_ablation = no_ecg_ablation

        self.layer1 = nn.Sequential(
            nn.Conv1d(n_ecg_channels, layer_widths[0], kernel_size=first_kernel_size, stride=2, padding=first_kernel_size // 2, bias=False),
            nn.BatchNorm1d(layer_widths[0]),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.layer2 = _make_resnet_stage(layer_widths[0], layer_widths[1], 2, kernel_size, 1)
        self.layer3 = _make_resnet_stage(layer_widths[1], layer_widths[2], 2, kernel_size, 1)
        self.layer4 = _make_resnet_stage(layer_widths[2], layer_widths[3], 2, kernel_size, 1)
        self.layer5 = _make_resnet_stage(layer_widths[3], layer_widths[4], 2, kernel_size, 2)

        self.heads = nn.ModuleList()
        for _ in range(num_diseases):
            head_layers = []
            in_features = layer_widths[4] if pool_pre_heads else layer_widths[4] * 2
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

            if self.survival:
                if self.likelihood_loss:
                    final_layer = CumulativeHazard_Incl_Tabular_Single_Disease_For_Likelihood(
                        in_features=in_features,
                        num_tabular_baseline_features=num_tabular_baseline_features,
                        max_followup=num_years,
                    )
                elif self.no_ecg_ablation:
                    final_layer = CumulativeHazard_Single_Disease_NO_Tabular_ablation_allowed(
                        in_features=in_features,
                        num_tabular_baseline_features=num_tabular_baseline_features,
                        max_followup=num_years,
                        no_ecg_ablation=True,
                    )
                else:
                    final_layer = CumulativeHazard_Single_Disease_NO_Tabular(
                        in_features=in_features,
                        num_tabular_baseline_features=num_tabular_baseline_features,
                        max_followup=num_years,
                    )
            else:
                final_layer = nn.Linear(in_features, num_years)

            head_layers.append(final_layer)
            self.heads.append(nn.Sequential(*head_layers))

        if not pool_pre_heads:
            self.global_pools = nn.ModuleList([nn.AdaptiveAvgPool1d(1) for _ in range(num_diseases)])
            self.attention_pools = nn.ModuleList([
                nn.Sequential(nn.Conv1d(layer_widths[4], 1, 1), nn.Softmax(dim=-1))
                for _ in range(num_diseases)
            ])
        else:
            self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x, tabular_baselines=None):
        if self.n_ecg_channels == 1 and x.ndim == 2:
            x = x.unsqueeze(1)
        x = self.layer5(self.layer4(self.layer3(self.layer2(self.layer1(x)))))
        if self.pool_pre_heads:
            head_input = self.dropout(self.global_avg_pool(x).flatten(start_dim=1))

        head_outputs, hazard_rates_all, survival_probs_all = [], [], []
        for head_idx, head in enumerate(self.heads):
            if not self.pool_pre_heads:
                x_global = self.global_pools[head_idx](x).flatten(start_dim=1)
                x_local = (x * self.attention_pools[head_idx](x)).sum(dim=-1)
                head_input = self.dropout(torch.cat([x_global, x_local], dim=1))

            x_head = head_input
            for layer in head[:-1]:
                x_head = layer(x_head)

            final_layer = head[-1]
            if self.survival:
                if self.likelihood_loss:
                    h, s = final_layer(x_head, tabular_baselines) if tabular_baselines is not None else final_layer(x_head)
                    hazard_rates_all.append(h.unsqueeze(1))
                    survival_probs_all.append(s.unsqueeze(1))
                else:
                    out = final_layer(x_head, tabular_baselines) if tabular_baselines is not None else final_layer(x_head)
                    head_outputs.append(out)
            else:
                head_outputs.append(final_layer(x_head))

        if self.likelihood_loss:
            return torch.cat(hazard_rates_all, dim=1), torch.cat(survival_probs_all, dim=1)
        return torch.cat(head_outputs, dim=1).view(-1, self.num_diseases, self.num_years)


class ECGResNet1D_Improved(nn.Module):
    """SE-ResNet-1D with configurable depth, backbone/head dropout, and survival heads."""

    def __init__(
        self,
        input_dim,
        num_tabular_baseline_features=0,
        n_ecg_channels=12,
        dropout=0.3,
        backbone_dropout=0.2,
        num_diseases=2,
        num_years=5,
        head_depths=2,
        pool_pre_heads=False,
        survival=True,
        event_disease_pattern=None,
        head_init_dim=256,
        kernel_size=3,
        first_kernel_size=7,
        layer_widths=None,
        num_blocks=None,
        likelihood_loss=False,
        use_pc_grad=False,
        use_se_blocks=True,
        **kwargs,
    ):
        super().__init__()
        if layer_widths is None:
            layer_widths = [64, 64, 128, 256, 512]
        if num_blocks is None:
            num_blocks = [3, 4, 6, 3]

        self.uses_ecg = True
        self.counterfactual = False
        self.n_ecg_channels = n_ecg_channels
        self.survival = survival
        self.num_years = num_years
        self.num_diseases = num_diseases
        self.num_tabular_baseline_features = num_tabular_baseline_features
        self.event_disease_pattern = list(event_disease_pattern) if event_disease_pattern else []
        self.dropout_rate = dropout
        self.backbone_dropout = backbone_dropout
        self.dropout = nn.Dropout(p=dropout)
        self.pool_pre_heads = pool_pre_heads
        self.kernel_size = kernel_size
        self.layer_widths = layer_widths
        self.likelihood_loss = likelihood_loss
        self.use_pc_grad = use_pc_grad
        self.use_se_blocks = use_se_blocks
        self.num_blocks = num_blocks

        self.layer1 = nn.Sequential(
            nn.Conv1d(n_ecg_channels, layer_widths[0], kernel_size=first_kernel_size, stride=2, padding=first_kernel_size // 2, bias=False),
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
            out_features = head_init_dim
            for _ in range(max(head_depths, 1)):
                head_layers.extend([
                    nn.Linear(in_features, out_features),
                    nn.BatchNorm1d(out_features),
                    nn.ReLU(),
                    nn.Dropout(dropout),
                ])
                in_features = out_features
                out_features = max(out_features // 2, 32)

            if self.survival:
                if self.likelihood_loss:
                    final_layer = CumulativeHazard_Incl_Tabular_Single_Disease_For_Likelihood(
                        in_features=in_features,
                        num_tabular_baseline_features=num_tabular_baseline_features,
                        max_followup=num_years,
                    )
                else:
                    final_layer = CumulativeHazard_Single_Disease_NO_Tabular(
                        in_features=in_features,
                        num_tabular_baseline_features=num_tabular_baseline_features,
                        max_followup=num_years,
                    )
            else:
                final_layer = nn.Linear(in_features, num_years)

            head_layers.append(final_layer)
            self.heads.append(nn.Sequential(*head_layers))

        if not pool_pre_heads:
            self.global_pools = nn.ModuleList([nn.AdaptiveAvgPool1d(1) for _ in range(num_diseases)])
            self.attention_pools = nn.ModuleList([
                nn.Sequential(nn.Conv1d(layer_widths[4], 1, 1), nn.Softmax(dim=-1))
                for _ in range(num_diseases)
            ])
        else:
            self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

    def forward(self, x, tabular_baselines=None):
        if self.n_ecg_channels == 1 and x.ndim == 2:
            x = x.unsqueeze(1)
        x = self.layer5(self.layer4(self.layer3(self.layer2(self.layer1(x)))))
        if self.pool_pre_heads:
            head_input = self.dropout(self.global_avg_pool(x).flatten(start_dim=1))

        head_outputs, hazard_rates_all, survival_probs_all = [], [], []
        for head_idx, head in enumerate(self.heads):
            if not self.pool_pre_heads:
                x_global = self.global_pools[head_idx](x).flatten(start_dim=1)
                x_local = (x * self.attention_pools[head_idx](x)).sum(dim=-1)
                head_input = self.dropout(torch.cat([x_global, x_local], dim=1))

            x_head = head_input
            for layer in head[:-1]:
                x_head = layer(x_head)

            final_layer = head[-1]
            if self.survival:
                if self.likelihood_loss:
                    h, s = final_layer(x_head, tabular_baselines) if tabular_baselines is not None else final_layer(x_head)
                    hazard_rates_all.append(h.unsqueeze(1))
                    survival_probs_all.append(s.unsqueeze(1))
                else:
                    out = final_layer(x_head, tabular_baselines) if tabular_baselines is not None else final_layer(x_head)
                    head_outputs.append(out)
            else:
                head_outputs.append(final_layer(x_head))

        if self.likelihood_loss:
            return torch.cat(hazard_rates_all, dim=1), torch.cat(survival_probs_all, dim=1)
        return torch.cat(head_outputs, dim=1).view(-1, self.num_diseases, self.num_years)


class ECGResNet1D_Adaptable_Kernels(nn.Module):
    """1D SE-ResNet with configurable per-stage kernel sizes, depths, and strides."""

    def __init__(
        self,
        input_dim,
        num_tabular_baseline_features=0,
        n_ecg_channels=12,
        dropout=0.3,
        backbone_dropout=0.2,
        num_diseases=2,
        num_years=5,
        head_depths=2,
        pool_pre_heads=False,
        survival=True,
        event_disease_pattern=None,
        head_init_dim=256,
        first_kernel_size=15,
        stage_kernel_sizes=None,
        layer_widths=None,
        num_blocks=None,
        stage_strides=None,
        likelihood_loss=False,
        use_pc_grad=False,
        use_se_blocks=True,
        **kwargs,
    ):
        super().__init__()
        if layer_widths is None:
            layer_widths = [64, 64, 128, 256, 512]
        if num_blocks is None:
            num_blocks = [3, 4, 6, 3]
        if stage_kernel_sizes is None:
            stage_kernel_sizes = [7, 7, 11, 15]
        if stage_strides is None:
            stage_strides = [1, 2, 2, 2]

        self.uses_ecg = True
        self.counterfactual = False
        self.n_ecg_channels = n_ecg_channels
        self.survival = survival
        self.num_years = num_years
        self.num_diseases = num_diseases
        self.num_tabular_baseline_features = num_tabular_baseline_features
        self.event_disease_pattern = list(event_disease_pattern) if event_disease_pattern else []
        self.dropout_rate = dropout
        self.backbone_dropout = backbone_dropout
        self.pool_pre_heads = pool_pre_heads
        self.layer_widths = layer_widths
        self.likelihood_loss = likelihood_loss
        self.use_pc_grad = use_pc_grad
        self.use_se_blocks = use_se_blocks
        self.num_blocks = num_blocks
        self.stage_kernel_sizes = stage_kernel_sizes
        self.stage_strides = stage_strides
        self.dropout = nn.Dropout(p=dropout)

        self.layer1 = nn.Sequential(
            nn.Conv1d(n_ecg_channels, layer_widths[0], kernel_size=first_kernel_size, stride=2, padding=first_kernel_size // 2, bias=False),
            nn.BatchNorm1d(layer_widths[0]),
            nn.ReLU(inplace=True),
            nn.Dropout(backbone_dropout),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.layer2 = _make_resnet_stage(layer_widths[0], layer_widths[1], num_blocks[0], stage_kernel_sizes[0], stage_strides[0], use_se_blocks, backbone_dropout)
        self.layer3 = _make_resnet_stage(layer_widths[1], layer_widths[2], num_blocks[1], stage_kernel_sizes[1], stage_strides[1], use_se_blocks, backbone_dropout)
        self.layer4 = _make_resnet_stage(layer_widths[2], layer_widths[3], num_blocks[2], stage_kernel_sizes[2], stage_strides[2], use_se_blocks, backbone_dropout)
        self.layer5 = _make_resnet_stage(layer_widths[3], layer_widths[4], num_blocks[3], stage_kernel_sizes[3], stage_strides[3], use_se_blocks, backbone_dropout)

        if not pool_pre_heads:
            self.global_pools = nn.ModuleList([nn.AdaptiveAvgPool1d(1) for _ in range(num_diseases)])
            self.attention_pools = nn.ModuleList([
                nn.Sequential(nn.Conv1d(layer_widths[4], 1, kernel_size=1, bias=True), nn.Softmax(dim=-1))
                for _ in range(num_diseases)
            ])
            head_input_dim = layer_widths[4] * 2
        else:
            self.global_avg_pool = nn.AdaptiveAvgPool1d(1)
            head_input_dim = layer_widths[4]

        self.heads = nn.ModuleList([
            self._build_head(head_input_dim, head_init_dim, head_depths, dropout)
            for _ in range(num_diseases)
        ])

    def _build_head(self, in_features, head_init_dim, head_depths, dropout):
        layers = [nn.Linear(in_features, head_init_dim), nn.BatchNorm1d(head_init_dim), nn.ReLU(inplace=True), nn.Dropout(dropout)]
        current_dim = head_init_dim
        for depth_idx in range(1, head_depths):
            next_dim = max(head_init_dim // (2 ** depth_idx), 32)
            layers.extend([nn.Linear(current_dim, next_dim), nn.BatchNorm1d(next_dim), nn.ReLU(inplace=True), nn.Dropout(dropout)])
            current_dim = next_dim

        if self.survival:
            if self.likelihood_loss:
                layers.append(CumulativeHazard_Incl_Tabular_Single_Disease_For_Likelihood(in_features=current_dim, num_tabular_baseline_features=self.num_tabular_baseline_features, max_followup=self.num_years))
            else:
                layers.append(CumulativeHazard_Single_Disease_NO_Tabular(in_features=current_dim, num_tabular_baseline_features=self.num_tabular_baseline_features, max_followup=self.num_years))
        else:
            layers.append(nn.Linear(current_dim, self.num_years))
        return nn.Sequential(*layers)

    def _get_head_input(self, x, head_idx):
        if self.pool_pre_heads:
            return self.dropout(self.global_avg_pool(x).flatten(start_dim=1))
        x_global = self.global_pools[head_idx](x).flatten(start_dim=1)
        x_local = (x * self.attention_pools[head_idx](x)).sum(dim=-1)
        return self.dropout(torch.cat([x_global, x_local], dim=1))

    def forward(self, x, tabular_baselines=None):
        if self.n_ecg_channels == 1 and x.dim() == 2:
            x = x.unsqueeze(1)
        x = self.layer5(self.layer4(self.layer3(self.layer2(self.layer1(x)))))

        head_outputs, hazard_rates_all, survival_probs_all = [], [], []
        for head_idx, head in enumerate(self.heads):
            x_head = self._get_head_input(x, head_idx)
            for layer in head[:-1]:
                x_head = layer(x_head)
            final_layer = head[-1]
            if self.survival:
                if self.likelihood_loss:
                    h, s = final_layer(x_head, tabular_baselines) if tabular_baselines is not None else final_layer(x_head)
                    hazard_rates_all.append(h.unsqueeze(1))
                    survival_probs_all.append(s.unsqueeze(1))
                else:
                    out = final_layer(x_head, tabular_baselines) if tabular_baselines is not None else final_layer(x_head)
                    head_outputs.append(out)
            else:
                head_outputs.append(final_layer(x_head))

        if self.likelihood_loss:
            return torch.cat(hazard_rates_all, dim=1), torch.cat(survival_probs_all, dim=1)
        return torch.cat(head_outputs, dim=1).view(-1, self.num_diseases, self.num_years)


class ECGResNet1D_for_Pairs(nn.Module):
    """Siamese 1D SE-ResNet for paired (current, previous) ECGs with time-gap embedding."""

    def __init__(
        self,
        input_dim,
        num_tabular_baseline_features=0,
        n_ecg_channels=12,
        dropout=0.3,
        backbone_dropout=0.2,
        num_diseases=2,
        num_years=5,
        head_depths=2,
        pool_pre_heads=False,
        survival=True,
        event_disease_pattern=None,
        head_init_dim=256,
        kernel_size=3,
        first_kernel_size=7,
        layer_widths=None,
        num_blocks=None,
        likelihood_loss=False,
        use_pc_grad=False,
        use_se_blocks=True,
        **kwargs,
    ):
        super().__init__()
        if layer_widths is None:
            layer_widths = [64, 64, 128, 256, 512]
        if num_blocks is None:
            num_blocks = [3, 4, 6, 3]

        self.uses_ecg = True
        self.counterfactual = False
        self.n_ecg_channels = n_ecg_channels
        self.survival = survival
        self.num_years = num_years
        self.num_diseases = num_diseases
        self.num_tabular_baseline_features = num_tabular_baseline_features
        self.dropout_rate = dropout
        self.dropout = nn.Dropout(p=dropout)
        self.pool_pre_heads = pool_pre_heads
        self.likelihood_loss = likelihood_loss
        self.use_pc_grad = use_pc_grad
        self.time_embed_dim = 32

        self.time_between_embed = nn.Sequential(nn.Linear(1, 32), nn.ReLU(), nn.Linear(32, self.time_embed_dim))
        self.layer1 = nn.Sequential(
            nn.Conv1d(n_ecg_channels, layer_widths[0], kernel_size=first_kernel_size, stride=2, padding=first_kernel_size // 2, bias=False),
            nn.BatchNorm1d(layer_widths[0]),
            nn.ReLU(),
            nn.Dropout(backbone_dropout),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )
        self.layer2 = _make_resnet_stage(layer_widths[0], layer_widths[1], num_blocks[0], kernel_size, 1, use_se_blocks, backbone_dropout)
        self.layer3 = _make_resnet_stage(layer_widths[1], layer_widths[2], num_blocks[1], kernel_size, 1, use_se_blocks, backbone_dropout)
        self.layer4 = _make_resnet_stage(layer_widths[2], layer_widths[3], num_blocks[2], kernel_size, 1, use_se_blocks, backbone_dropout)
        self.layer5 = _make_resnet_stage(layer_widths[3], layer_widths[4], num_blocks[3], kernel_size, 2, use_se_blocks, backbone_dropout)

        head_in = (4 * layer_widths[4] if pool_pre_heads else 8 * layer_widths[4]) + self.time_embed_dim
        self.heads = nn.ModuleList()
        for _ in range(num_diseases):
            head_layers = [nn.Linear(head_in, head_init_dim), nn.BatchNorm1d(head_init_dim), nn.ReLU(), nn.Dropout(dropout)]
            if head_depths >= 2:
                out_features = head_init_dim // 2
                head_layers.extend([nn.Linear(head_init_dim, out_features), nn.BatchNorm1d(out_features), nn.ReLU(), nn.Dropout(dropout)])
            else:
                out_features = head_init_dim

            if self.survival:
                if self.likelihood_loss:
                    head_layers.append(CumulativeHazard_Incl_Tabular_Single_Disease_For_Likelihood(in_features=out_features, num_tabular_baseline_features=num_tabular_baseline_features, max_followup=num_years))
                else:
                    head_layers.append(CumulativeHazard_Single_Disease_NO_Tabular(in_features=out_features, num_tabular_baseline_features=num_tabular_baseline_features, max_followup=num_years))
            else:
                head_layers.append(nn.Linear(out_features, num_years))
            self.heads.append(nn.Sequential(*head_layers))

        if not pool_pre_heads:
            self.global_pools = nn.ModuleList([nn.AdaptiveAvgPool1d(1) for _ in range(num_diseases)])
            self.attention_pools = nn.ModuleList([
                nn.Sequential(nn.Conv1d(layer_widths[4], 1, 1), nn.Softmax(dim=-1))
                for _ in range(num_diseases)
            ])
        else:
            self.global_avg_pool = nn.AdaptiveAvgPool1d(1)

    def _encode_ecg(self, x):
        return self.layer5(self.layer4(self.layer3(self.layer2(self.layer1(x)))))

    def forward(self, x, prev, delta_t, tabular_baselines=None):
        if self.n_ecg_channels == 1 and x.ndim == 2:
            x, prev = x.unsqueeze(1), prev.unsqueeze(1)
        delta_emb = self.time_between_embed(torch.log1p(delta_t.float().unsqueeze(1)))
        x, prev = self._encode_ecg(x), self._encode_ecg(prev)
        if self.pool_pre_heads:
            x, prev = self.global_avg_pool(x).flatten(start_dim=1), self.global_avg_pool(prev).flatten(start_dim=1)

        head_outputs, hazard_rates_all, survival_probs_all = [], [], []
        for head_idx, head in enumerate(self.heads):
            if not self.pool_pre_heads:
                x_repr = torch.cat([self.global_pools[head_idx](x).flatten(start_dim=1), (x * self.attention_pools[head_idx](x)).sum(dim=-1)], dim=1)
                prev_repr = torch.cat([self.global_pools[head_idx](prev).flatten(start_dim=1), (prev * self.attention_pools[head_idx](prev)).sum(dim=-1)], dim=1)
            else:
                x_repr, prev_repr = x, prev

            diff = x_repr - prev_repr
            x_head = self.dropout(torch.cat([x_repr, prev_repr, diff, torch.abs(diff), delta_emb], dim=1))
            for layer in head[:-1]:
                x_head = layer(x_head)

            final_layer = head[-1]
            if self.survival:
                if self.likelihood_loss:
                    h, s = final_layer(x_head, tabular_baselines) if tabular_baselines is not None else final_layer(x_head)
                    hazard_rates_all.append(h.unsqueeze(1))
                    survival_probs_all.append(s.unsqueeze(1))
                else:
                    out = final_layer(x_head, tabular_baselines) if tabular_baselines is not None else final_layer(x_head)
                    head_outputs.append(out)
            else:
                head_outputs.append(final_layer(x_head))

        if self.likelihood_loss:
            return torch.cat(hazard_rates_all, dim=1), torch.cat(survival_probs_all, dim=1)
        return torch.cat(head_outputs, dim=1).view(-1, self.num_diseases, self.num_years)
