"""Reusable 1D convolutional, marked point process, and cumulative-hazard survival blocks."""

import re

import torch
import torch.nn as nn
import torch.nn.functional as F


class ResidualBlock1D(nn.Module):
    """Basic 1D residual block with adaptive padding for arbitrary odd kernel sizes."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, groups=1):
        super().__init__()
        padding = (kernel_size - 1) // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride=1, padding=padding, bias=False, groups=groups)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x):
        shortcut = self.shortcut(x)
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.bn2(self.conv2(x))
        return self.relu(x + shortcut)


class BottleneckBlock1D(nn.Module):
    """1D ResNet-50 style 4x bottleneck residual block."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, downsample=None):
        super().__init__()
        self.expansion = 4
        mid_channels = out_channels // self.expansion
        self.conv1 = nn.Conv1d(in_channels, mid_channels, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm1d(mid_channels)
        self.conv2 = nn.Conv1d(mid_channels, mid_channels, kernel_size, stride=stride, padding=kernel_size // 2, bias=False)
        self.bn2 = nn.BatchNorm1d(mid_channels)
        self.conv3 = nn.Conv1d(mid_channels, out_channels, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample

    def forward(self, x):
        identity = self.downsample(x) if self.downsample is not None else x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.relu(self.bn2(self.conv2(out)))
        out = self.bn3(self.conv3(out))
        return self.relu(out + identity)


class SEBlock1D(nn.Module):
    """Squeeze-and-Excitation channel attention block for 1D signals."""

    def __init__(self, channels, reduction=16):
        super().__init__()
        reduced = max(channels // reduction, 1)
        self.squeeze = nn.AdaptiveAvgPool1d(1)
        self.excitation = nn.Sequential(
            nn.Linear(channels, reduced, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(reduced, channels, bias=False),
            nn.Sigmoid(),
        )

    def forward(self, x):
        b, c, _ = x.size()
        y = self.excitation(self.squeeze(x).view(b, c)).view(b, c, 1)
        return x * y.expand_as(x)


class ResidualBlock1D_w_SE(nn.Module):
    """1D residual block with optional Squeeze-and-Excitation attention and dropout."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, dropout=0.2, use_se=True):
        super().__init__()
        self.use_se = use_se
        padding = kernel_size // 2
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, padding=padding, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.dropout1 = nn.Dropout(dropout)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride=1, padding=padding, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.dropout2 = nn.Dropout(dropout)
        self.relu = nn.ReLU(inplace=True)
        self.se = SEBlock1D(out_channels, reduction=16) if use_se else nn.Identity()

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels),
            )

    def forward(self, x):
        identity = self.shortcut(x)
        out = self.dropout1(self.relu(self.bn1(self.conv1(x))))
        out = self.bn2(self.conv2(out))
        out = self.dropout2(self.se(out))
        return self.relu(out + identity)


def make_mlp(input_dim, hidden_dims, output_dim=1, activation=nn.ReLU, final_activation=None, bias=True):
    """Build a feed-forward MLP with optional final activation."""
    layers = []
    prev_dim = input_dim
    for hdim in hidden_dims:
        layers.extend([nn.Linear(prev_dim, hdim, bias=bias), activation()])
        prev_dim = hdim
    layers.append(nn.Linear(prev_dim, output_dim, bias=bias))
    if final_activation is not None:
        layers.append(final_activation())
    return nn.Sequential(*layers)


class Marked_Point_Process_Module(nn.Module):
    """Monotonic marked point process head modeling intensity, outcome, and treatment."""

    def __init__(
        self,
        in_features,
        num_tabular_baseline_features,
        tabular_treatment_dims,
        tabular_treatment_indices,
        history_out_dimension,
        num_treatment_types,
        max_followup=15,
        use_outcomes_in_history=False,
        no_ecg_ablation=False,
    ):
        super().__init__()
        self.max_followup = max_followup
        self.tabular_treatment_indices = tabular_treatment_indices
        self.num_treatment_types = num_treatment_types
        self.use_outcomes_in_history = use_outcomes_in_history
        self.no_ecg_ablation = no_ecg_ablation

        constant_dim = num_tabular_baseline_features + (0 if no_ecg_ablation else in_features)
        self.history_models = nn.ModuleList([
            make_mlp(
                tabular_treatment_dims[k] + constant_dim + (k if (k > 0 and use_outcomes_in_history) else 0),
                [256, 128, 64],
                output_dim=history_out_dimension,
                final_activation=nn.ReLU,
            )
            for k in range(max_followup)
        ])
        self.event_models = nn.ModuleList([make_mlp(history_out_dimension, [128, 64, 32], 1) for _ in range(max_followup)])
        self.outcome_models = nn.ModuleList([make_mlp(history_out_dimension, [128, 64, 32], 1) for _ in range(max_followup)])
        self.treatment_models = nn.ModuleList([
            make_mlp(history_out_dimension + 1, [128, 64, 32], output_dim=num_treatment_types, final_activation=nn.Sigmoid)
            for _ in range(max_followup)
        ])

    def forward(self, ecg_features, treatment_features, outcome_features, tabular_baseline_inputs=None):
        lambda_out, outcome_out, treatment_out = [], [], []
        prev_prob = 0

        for k in range(self.max_followup):
            history_in = [
                None if self.no_ecg_ablation else ecg_features,
                treatment_features[:, self.tabular_treatment_indices[k]],
                tabular_baseline_inputs,
            ]
            history_in = [x for x in history_in if x is not None]
            if k > 0 and self.use_outcomes_in_history:
                history_in.insert(2 if not self.no_ecg_ablation else 1, outcome_features[:, :k])
            history_out = self.history_models[k](torch.cat(history_in, dim=1))

            lambda_k_raw = self.event_models[k](history_out)
            lambda_k = torch.ones_like(lambda_k_raw) if k == 0 else torch.exp(lambda_k_raw)

            y_k = prev_prob + torch.sigmoid(self.outcome_models[k](history_out)) * (1 - prev_prob)
            prev_prob = y_k

            a_k = self.treatment_models[k](torch.cat([history_out, outcome_features[:, k : k + 1]], dim=1))
            lambda_out.append(lambda_k)
            outcome_out.append(y_k)
            treatment_out.append(a_k)

        return (
            torch.stack(lambda_out, dim=1).permute(0, 2, 1),
            torch.stack(outcome_out, dim=1).permute(0, 2, 1),
            torch.stack(treatment_out, dim=1).permute(0, 2, 1),
        )


class Marked_Point_Process_Module_NonMonotonic(Marked_Point_Process_Module):
    """Marked point process head where p(y | t, H) is not constrained to be monotonic."""

    def forward(self, ecg_features, treatment_features, outcome_features, tabular_baseline_inputs=None):
        lambda_out, outcome_out, treatment_out = [], [], []

        for k in range(self.max_followup):
            history_in = [
                None if self.no_ecg_ablation else ecg_features,
                treatment_features[:, self.tabular_treatment_indices[k]],
                tabular_baseline_inputs,
            ]
            history_in = [x for x in history_in if x is not None]
            if k > 0 and self.use_outcomes_in_history:
                history_in.insert(2 if not self.no_ecg_ablation else 1, outcome_features[:, :k])
            history_out = self.history_models[k](torch.cat(history_in, dim=1))

            lambda_k_raw = self.event_models[k](history_out)
            lambda_k = torch.ones_like(lambda_k_raw) if k == 0 else torch.exp(lambda_k_raw)
            y_k = torch.sigmoid(self.outcome_models[k](history_out))
            a_k = self.treatment_models[k](torch.cat([history_out, outcome_features[:, k : k + 1]], dim=1))

            lambda_out.append(lambda_k)
            outcome_out.append(y_k)
            treatment_out.append(a_k)

        return (
            torch.stack(lambda_out, dim=1).permute(0, 2, 1),
            torch.stack(outcome_out, dim=1).permute(0, 2, 1),
            torch.stack(treatment_out, dim=1).permute(0, 2, 1),
        )


class CumulativeHazard_Single_Disease_NO_Tabular(nn.Module):
    """Shared latent temporal MLP predicting monotonic cumulative survival risk."""

    def __init__(self, in_features, num_tabular_baseline_features, max_followup=15, temporal_hidden=64):
        super().__init__()
        input_dim = in_features + num_tabular_baseline_features
        self.max_followup = max_followup
        self.temporal_net = nn.Sequential(
            nn.Linear(input_dim, temporal_hidden),
            nn.LayerNorm(temporal_hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(temporal_hidden, temporal_hidden),
            nn.LayerNorm(temporal_hidden),
            nn.GELU(),
        )
        self.hazard_head = nn.Sequential(nn.Linear(temporal_hidden, max_followup), nn.Softplus())

    def forward(self, ecg_features, tabular_baseline_inputs=None):
        if tabular_baseline_inputs is not None and tabular_baseline_inputs.numel() > 0:
            x = torch.cat([ecg_features, tabular_baseline_inputs], dim=1)
        else:
            x = ecg_features

        hazards = self.hazard_head(self.temporal_net(x)).view(-1, 1, self.max_followup)
        cumulative_hazards = torch.clamp(hazards.cumsum(dim=2), min=0.0, max=30.0)
        return torch.clamp(1.0 - torch.exp(-cumulative_hazards), 1e-7, 1.0 - 1e-7)


class CumulativeHazard_Single_Disease_NO_Tabular_ablation_allowed(nn.Module):
    """Per-year cumulative hazard head supporting optional ECG ablation."""

    def __init__(self, in_features, num_tabular_baseline_features, max_followup=15, no_ecg_ablation=False):
        super().__init__()
        self.max_followup = max_followup
        self.no_ecg_ablation = no_ecg_ablation
        feat_dim = num_tabular_baseline_features if no_ecg_ablation else (in_features + num_tabular_baseline_features)

        self.hazards = nn.ModuleList([
            nn.Sequential(nn.Linear(feat_dim, 1), nn.Softplus()) for _ in range(max_followup)
        ])
        self.baseline_hazards = nn.Sequential(nn.Linear(feat_dim, 1), nn.Softplus())

    def forward(self, ecg_features, tabular_baseline_inputs=None):
        batch_size = ecg_features.size(0)
        if self.no_ecg_ablation:
            x = tabular_baseline_inputs
        elif tabular_baseline_inputs is not None and tabular_baseline_inputs.numel() > 0:
            x = torch.cat([ecg_features, tabular_baseline_inputs], dim=1)
        else:
            x = ecg_features

        hazards = torch.cat([h(x) for h in self.hazards], dim=1).view(batch_size, 1, self.max_followup)
        baseline = self.baseline_hazards(x).view(batch_size, 1, 1)
        cumulative_hazards = torch.clamp(baseline + hazards.cumsum(dim=2), min=0.0, max=30.0)
        return torch.clamp(1.0 - torch.exp(-cumulative_hazards), 1e-7, 1.0 - 1e-7)


class CumulativeHazard_Incl_Tabular_Single_Disease(nn.Module):
    """Single-disease cumulative hazard head with baseline and time-varying tabular inputs."""

    def __init__(
        self,
        in_features,
        num_tabular_baseline_features,
        tabular_features_shapes=None,
        tabular_indices=None,
        max_followup=15,
        use_tabular=False,
        no_ecg_ablation=False,
        debug=False,
    ):
        super().__init__()
        self.max_followup = max_followup
        self.tabular_indices = tabular_indices
        self.use_tabular = use_tabular
        self.no_ecg_ablation = no_ecg_ablation
        self.debug = debug
        self.setup_tabular_features_shapes = tabular_features_shapes

        ecg_dim = 0 if no_ecg_ablation else in_features
        if self.use_tabular:
            offset = 1 if len(tabular_features_shapes) > max_followup else 0
            self.tabular_offset = offset
            self.hazards = nn.ModuleList([
                nn.Sequential(nn.Linear(ecg_dim + tabular_features_shapes[i + offset], 1), nn.ReLU())
                for i in range(max_followup)
            ])
        else:
            self.tabular_offset = None
            self.hazards = nn.ModuleList([
                nn.Sequential(nn.Linear(ecg_dim, 1, bias=False), nn.ReLU())
                for _ in range(max_followup)
            ])

        self.baseline_hazards = nn.Sequential(
            nn.Linear(ecg_dim + num_tabular_baseline_features, 1),
            nn.Softplus(),
        )

    def forward(self, ecg_features, tabular_baseline_features=None, tabular_features=None):
        batch_size = ecg_features.size(0)

        if self.use_tabular:
            if tabular_features is None or self.tabular_indices is None:
                raise ValueError("use_tabular=True requires tabular_features and tabular_indices.")
            keys = list(self.tabular_indices.keys())
            if self.tabular_offset == 1 and len(keys) == len(self.hazards) + 1:
                keys = keys[1:]
            if len(keys) != len(self.hazards):
                raise ValueError(f"Expected {len(self.hazards)} tabular hazard keys, got {len(keys)}.")

            outputs = []
            for k, hazard_block in zip(keys, self.hazards):
                selected = tabular_features[:, self.tabular_indices[k]]
                parts = [] if self.no_ecg_ablation else [ecg_features]
                parts.append(selected)
                outputs.append(hazard_block(torch.cat(parts, dim=1)))
        else:
            outputs = [hazard_block(ecg_features) for hazard_block in self.hazards]

        baseline_parts = []
        if not self.no_ecg_ablation:
            baseline_parts.append(ecg_features)
        if tabular_baseline_features is not None and tabular_baseline_features.numel() > 0:
            baseline_parts.append(tabular_baseline_features)
        baseline_input = torch.cat(baseline_parts, dim=1)

        hazards = torch.cat(outputs, dim=1).view(batch_size, 1, self.max_followup)
        baseline = self.baseline_hazards(baseline_input).view(batch_size, 1, 1)
        cumulative_hazards = torch.clamp(baseline + hazards.cumsum(dim=2), min=0.0, max=30.0)
        return torch.clamp(1.0 - torch.exp(-cumulative_hazards), 1e-7, 1.0 - 1e-7)


class CumulativeHazard_Incl_Tabular_Single_Disease_For_Likelihood(nn.Module):
    """Single-disease cumulative hazard head returning (hazard_rates, survival_probs)."""

    def __init__(
        self,
        in_features,
        num_tabular_baseline_features=0,
        num_Ts=0,
        tabular_features_shapes=None,
        tabular_indices=None,
        use_tabular=False,
        eps=1e-8,
        max_followup=10,
    ):
        super().__init__()
        self.max_followup = max_followup
        self.tabular_indices = tabular_indices
        self.use_tabular = use_tabular
        self.eps = eps

        feat_dim = in_features + num_tabular_baseline_features
        self.hazards = nn.ModuleList([
            nn.Sequential(nn.Linear(feat_dim, 1, bias=False), nn.Softplus()) for _ in range(max_followup)
        ])
        self.baseline_hazards = nn.Sequential(nn.Linear(feat_dim, 1), nn.Softplus())

    def forward(self, ecg_features, baseline_tabular_features=None, tabular_features=None):
        batch_size = ecg_features.size(0)
        if baseline_tabular_features is not None and baseline_tabular_features.numel() > 0:
            x = torch.cat([ecg_features, baseline_tabular_features], dim=1)
        else:
            x = ecg_features

        hazards = torch.cat([h(x) for h in self.hazards], dim=1).view(batch_size, 1, self.max_followup)
        baseline = self.baseline_hazards(x).view(batch_size, 1, 1)
        cumulative_hazards = torch.clamp(baseline + hazards.cumsum(dim=2), min=0.0, max=30.0)

        hazard_rates = torch.zeros_like(cumulative_hazards).squeeze(1)
        hazard_rates[:, 0] = cumulative_hazards[:, 0, 0]
        if self.max_followup > 1:
            hazard_rates[:, 1:] = cumulative_hazards[:, 0, 1:] - cumulative_hazards[:, 0, :-1]
        hazard_rates = torch.clamp(hazard_rates, min=self.eps)

        survival_probs = torch.clamp(torch.exp(-cumulative_hazards).squeeze(1), min=self.eps, max=1.0 - self.eps)
        return hazard_rates, survival_probs


class CumulativeHazard_Incl_Tabular_Treatments_Single_Disease_For_Likelihood(nn.Module):
    """Treatment-decay cumulative hazard head returning (hazard_rates, survival_probs)."""

    def __init__(
        self,
        in_features,
        num_tabular_baseline_features,
        tabular_indices,
        indices_of_historical,
        indices_of_future,
        num_Ts,
        tabular_features_shapes=None,
        eps=1e-8,
        max_followup=10,
    ):
        super().__init__()
        self.max_followup = max_followup
        self.num_Ts = num_Ts
        self.tabular_indices = tabular_indices
        self.indices_of_historical = indices_of_historical
        self.num_tabular_baseline_features = num_tabular_baseline_features
        self.indices_of_future = indices_of_future
        self.use_tabular = tabular_indices is not None
        self.eps = eps

        self.beta = nn.Parameter(torch.zeros(num_Ts))
        self.alpha = nn.Parameter(torch.zeros(num_Ts))
        self.softplus = nn.Softplus()

        feat_dim = in_features + 1 + num_tabular_baseline_features
        self.hazards = nn.ModuleList([
            nn.Sequential(nn.Linear(feat_dim, 1, bias=False), nn.ReLU()) for _ in range(max_followup)
        ])
        self.baseline_hazards = nn.Sequential(nn.Linear(feat_dim, 1), nn.ReLU())

    def forward(self, ecg_features, tabular_baseline_features, tabular_features):
        batch_size = ecg_features.size(0)
        beta = self.softplus(self.beta)
        n_negative = max(len(beta) - 5, 0)
        mask = torch.ones_like(beta)
        mask[:n_negative] = -1
        beta = beta * mask
        alpha = self.softplus(self.alpha)

        if self.use_tabular:
            keys = list(self.tabular_indices.keys())
            outputs = []
            for k, hazard_block in zip(keys, self.hazards):
                tabular_adjusted = tabular_features[:, self.tabular_indices[k]].clone()
                for t_idx in range(self.num_Ts):
                    future = self.indices_of_future[t_idx][k]
                    lst = self.indices_of_historical[t_idx][k]
                    if len(lst) > 0:
                        rev = torch.arange(len(lst), 0, -1, dtype=torch.float32, device=tabular_features.device)
                        decay = torch.exp(-alpha[t_idx] * (rev / rev.max()))
                        tabular_adjusted[:, lst] = tabular_adjusted[:, lst] * decay
                    if len(future) > 0 or len(lst) > 0:
                        tabular_adjusted[:, (future + lst)] = tabular_adjusted[:, (future + lst)] * beta[t_idx]

                combined = torch.cat(
                    [ecg_features, tabular_baseline_features, tabular_adjusted.sum(dim=1, keepdim=True)], dim=1
                )
                outputs.append(hazard_block(combined))
            baseline_input = torch.cat(
                [ecg_features, tabular_baseline_features, tabular_features.sum(dim=1, keepdim=True)], dim=1
            )
        else:
            outputs = [h(ecg_features) for h in self.hazards]
            baseline_input = ecg_features

        hazards = torch.cat(outputs, dim=1).view(batch_size, 1, self.max_followup)
        baseline = self.baseline_hazards(baseline_input).view(batch_size, 1, 1)
        cumulative_hazards = torch.clamp(baseline + hazards.cumsum(dim=2), min=0.0, max=30.0)

        hazard_rates = torch.zeros_like(cumulative_hazards).squeeze(1)
        hazard_rates[:, 0] = cumulative_hazards[:, 0, 0]
        if self.max_followup > 1:
            hazard_rates[:, 1:] = cumulative_hazards[:, 0, 1:] - cumulative_hazards[:, 0, :-1]
        hazard_rates = torch.clamp(hazard_rates, min=self.eps)

        survival_probs = torch.clamp(torch.exp(-cumulative_hazards), min=self.eps, max=1.0 - self.eps)
        return hazard_rates.unsqueeze(1), survival_probs


class CumulativeHazard_Decomposed_NonNeg_Treatments(nn.Module):
    """Decomposed cumulative hazard head: treatment-free Softplus baseline + factorized non-negative drug-decay hazard."""

    def __init__(
        self,
        in_features,
        num_tabular_baseline_features=0,
        tabular_time_columns=None,
        max_followup=15,
        temporal_hidden=64,
        patient_specific_beta=False,
        allow_negative_cvd=False,
        no_ecg_ablation=False,
    ):
        super().__init__()
        self.max_followup = max_followup
        self.patient_specific_beta = patient_specific_beta
        self.allow_negative_cvd = allow_negative_cvd
        self.no_ecg_ablation = no_ecg_ablation

        base_dim = num_tabular_baseline_features + (0 if no_ecg_ablation else in_features)
        self.temporal_net = nn.Sequential(
            nn.Linear(base_dim, temporal_hidden),
            nn.LayerNorm(temporal_hidden),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(temporal_hidden, temporal_hidden),
            nn.LayerNorm(temporal_hidden),
            nn.GELU(),
        )
        self.baseline_hazard_head = nn.Sequential(
            nn.Linear(temporal_hidden, max_followup),
            nn.Softplus(),
        )

        tabular_time_columns = list(tabular_time_columns) if tabular_time_columns is not None else []
        parsed = []
        for col_idx, col_name in enumerate(tabular_time_columns):
            match = re.match(r"^(.*)_(-?\d+)$", str(col_name))
            if match:
                parsed.append((col_idx, match.group(1), int(match.group(2))))

        self.drug_names = sorted({drug for _, drug, _ in parsed})
        self.num_drugs = len(self.drug_names)
        drug_to_idx = {d: i for i, d in enumerate(self.drug_names)}

        self.register_buffer(
            "is_cvd_drug",
            torch.tensor([d == d.lower() for d in self.drug_names], dtype=torch.bool),
        )

        if parsed:
            col_indices = [p[0] for p in parsed]
            drug_indices = [drug_to_idx[p[1]] for p in parsed]
            year_s = torch.tensor([p[2] for p in parsed], dtype=torch.float32).unsqueeze(1)
            outcome_years = torch.arange(1, max_followup + 1, dtype=torch.float32).unsqueeze(0)
            causal_mask = (year_s <= outcome_years).float()
            lag_matrix = torch.clamp(outcome_years - year_s, min=0.0)
        else:
            col_indices = []
            drug_indices = []
            causal_mask = torch.zeros((0, max_followup), dtype=torch.float32)
            lag_matrix = torch.zeros((0, max_followup), dtype=torch.float32)

        self.register_buffer("col_indices", torch.tensor(col_indices, dtype=torch.long))
        self.register_buffer("drug_indices", torch.tensor(drug_indices, dtype=torch.long))
        self.register_buffer("causal_mask", causal_mask)
        self.register_buffer("lag_matrix", lag_matrix)

        if self.num_drugs > 0:
            self.alpha_raw = nn.Parameter(torch.zeros(self.num_drugs))
            if patient_specific_beta:
                self.beta_net = nn.Linear(temporal_hidden, self.num_drugs)
                nn.init.zeros_(self.beta_net.weight)
                nn.init.constant_(self.beta_net.bias, -3.0)
            else:
                self.beta_raw = nn.Parameter(torch.full((self.num_drugs,), -3.0))

    def get_treatment_params(self):
        if self.num_drugs == 0 or self.patient_specific_beta:
            return {}
        with torch.no_grad():
            beta = F.softplus(self.beta_raw)
            if self.allow_negative_cvd and self.is_cvd_drug.any():
                beta = torch.where(self.is_cvd_drug, self.beta_raw, beta)
            alpha = F.softplus(self.alpha_raw)
        return {
            drug: {"beta": float(beta[i].item()), "alpha": float(alpha[i].item())}
            for i, drug in enumerate(self.drug_names)
        }

    def forward(self, ecg_features, tabular_baseline_features=None, tabular_features=None):
        if self.no_ecg_ablation:
            base_in = tabular_baseline_features
        elif tabular_baseline_features is not None and tabular_baseline_features.numel() > 0:
            base_in = torch.cat([ecg_features, tabular_baseline_features], dim=1)
        else:
            base_in = ecg_features

        z = self.temporal_net(base_in)
        h_base = self.baseline_hazard_head(z)

        if tabular_features is not None and self.num_drugs > 0 and self.col_indices.numel() > 0:
            t_sel = torch.clamp(tabular_features[:, self.col_indices], min=0.0)
            alpha = F.softplus(self.alpha_raw)
            decay_kernel = torch.exp(-alpha[self.drug_indices].unsqueeze(1) * self.lag_matrix) * self.causal_mask

            if self.patient_specific_beta:
                beta_raw_x = self.beta_net(z)
                beta_x = F.softplus(beta_raw_x)
                if self.allow_negative_cvd and self.is_cvd_drug.any():
                    beta_x = torch.where(self.is_cvd_drug.unsqueeze(0), beta_raw_x, beta_x)
                h_treat = torch.matmul(t_sel * beta_x[:, self.drug_indices], decay_kernel)
            else:
                beta = F.softplus(self.beta_raw)
                if self.allow_negative_cvd and self.is_cvd_drug.any():
                    beta = torch.where(self.is_cvd_drug, self.beta_raw, beta)
                eff_weights = beta[self.drug_indices].unsqueeze(1) * decay_kernel
                h_treat = torch.matmul(t_sel, eff_weights)

            h_total = torch.clamp(h_base + h_treat, min=1e-7) if self.allow_negative_cvd else (h_base + h_treat)
        else:
            h_total = h_base

        cumulative_hazards = torch.clamp(h_total.unsqueeze(1).cumsum(dim=2), min=0.0, max=30.0)
        return torch.clamp(1.0 - torch.exp(-cumulative_hazards), 1e-7, 1.0 - 1e-7)
