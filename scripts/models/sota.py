"""State-of-the-art 1D ECG architectures (ConvNeXt-1D, Conformer-1D with RoPE, and InceptionNeXt-1D)."""

import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts.blocks import (
    CumulativeHazard_Incl_Tabular_Single_Disease,
    CumulativeHazard_Incl_Tabular_Single_Disease_For_Likelihood,
    CumulativeHazard_Incl_Tabular_Treatments_Single_Disease_For_Likelihood,
    CumulativeHazard_Single_Disease_NO_Tabular,
    CumulativeHazard_Single_Disease_NO_Tabular_ablation_allowed,
    SEBlock1D,
)


class DropPath(nn.Module):
    """Stochastic Depth (per-sample drop path) for residual branches."""

    def __init__(self, drop_prob: float = 0.0):
        super().__init__()
        self.drop_prob = float(drop_prob)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return x
        keep_prob = 1.0 - self.drop_prob
        shape = (x.shape[0],) + (1,) * (x.ndim - 1)
        random_tensor = x.new_empty(shape).bernoulli_(keep_prob)
        return x.div(keep_prob) * random_tensor


class MultiScaleECGStem(nn.Module):
    """Multi-scale 1D convolutional stem capturing QRS spikes and slow ST-T/P morphology."""

    def __init__(self, in_channels: int, out_channels: int, kernel_sizes=(3, 7, 15, 31), stride: int = 2, dropout: float = 0.1):
        super().__init__()
        num_branches = len(kernel_sizes)
        branch_dim = max(out_channels // num_branches, 8)
        self.branches = nn.ModuleList([
            nn.Conv1d(in_channels, branch_dim, kernel_size=k, stride=stride, padding=k // 2, bias=False)
            for k in kernel_sizes
        ])
        concat_dim = branch_dim * num_branches
        self.proj = nn.Sequential(
            nn.BatchNorm1d(concat_dim),
            nn.GELU(),
            nn.Conv1d(concat_dim, out_channels, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_channels),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.MaxPool1d(kernel_size=3, stride=2, padding=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(torch.cat([branch(x) for branch in self.branches], dim=1))


class GatedAttentionPool1D(nn.Module):
    """Gated attention pooling over temporal feature maps."""

    def __init__(self, channels: int, hidden_dim: int = 128):
        super().__init__()
        self.attn_v = nn.Conv1d(channels, hidden_dim, kernel_size=1)
        self.attn_u = nn.Conv1d(channels, hidden_dim, kernel_size=1)
        self.attn_w = nn.Conv1d(hidden_dim, 1, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = torch.tanh(self.attn_v(x)) * torch.sigmoid(self.attn_u(x))
        weights = torch.softmax(self.attn_w(gated), dim=-1)
        return (x * weights).sum(dim=-1)


class _SurvivalHeadMixin(nn.Module):
    """Shared disease-specific MLP + survival/likelihood/classification head builder."""

    def _init_common_flags(
        self,
        n_ecg_channels,
        num_diseases,
        num_years,
        survival,
        likelihood_loss,
        use_pc_grad,
        no_ecg_ablation,
        tabular_indices,
        indices_of_historical,
        indices_of_future,
        historical_features_in_baseline,
        use_forward_tabular,
        num_tabular_baseline_features,
    ):
        self.uses_ecg = not no_ecg_ablation
        self.counterfactual = False
        self.n_ecg_channels = n_ecg_channels
        self.num_diseases = num_diseases
        self.num_years = num_years
        self.survival = survival
        self.likelihood_loss = likelihood_loss
        self.use_pc_grad = use_pc_grad
        self.no_ecg_ablation = no_ecg_ablation
        self.tabular_indices = tabular_indices
        self.indices_of_historical = indices_of_historical
        self.indices_of_future = indices_of_future
        self.historical_features_in_baseline = historical_features_in_baseline
        self.use_forward_tabular = use_forward_tabular
        self.num_tabular_baseline_features = num_tabular_baseline_features
        self.num_Ts = len(indices_of_historical) if indices_of_historical is not None else 0

    def _build_disease_head(self, in_features: int, head_init_dim: int, head_depths: int, dropout: float, tabular_input_dim) -> nn.Sequential:
        layers = []
        curr_dim = in_features
        next_dim = head_init_dim
        for _ in range(max(head_depths, 1)):
            layers.extend([nn.Linear(curr_dim, next_dim), nn.LayerNorm(next_dim), nn.GELU(), nn.Dropout(dropout)])
            curr_dim = next_dim
            next_dim = max(next_dim // 2, 32)

        if self.survival:
            if self.likelihood_loss:
                if self.num_Ts > 0 and self.use_forward_tabular:
                    final_layer = CumulativeHazard_Incl_Tabular_Treatments_Single_Disease_For_Likelihood(
                        in_features=curr_dim,
                        num_tabular_baseline_features=self.num_tabular_baseline_features,
                        tabular_indices=self.tabular_indices,
                        indices_of_historical=self.indices_of_historical,
                        indices_of_future=self.indices_of_future,
                        num_Ts=self.num_Ts,
                        tabular_features_shapes=tabular_input_dim,
                        max_followup=self.num_years,
                    )
                else:
                    final_layer = CumulativeHazard_Incl_Tabular_Single_Disease_For_Likelihood(
                        in_features=curr_dim,
                        num_tabular_baseline_features=self.num_tabular_baseline_features,
                        tabular_features_shapes=tabular_input_dim,
                        tabular_indices=self.tabular_indices,
                        use_tabular=self.use_forward_tabular,
                        max_followup=self.num_years,
                    )
            else:
                if self.num_Ts > 0:
                    final_layer = CumulativeHazard_Incl_Tabular_Single_Disease(
                        in_features=curr_dim,
                        num_tabular_baseline_features=self.num_tabular_baseline_features,
                        tabular_features_shapes=tabular_input_dim,
                        tabular_indices=self.tabular_indices,
                        max_followup=self.num_years,
                        use_tabular=self.use_forward_tabular,
                        no_ecg_ablation=self.no_ecg_ablation,
                    )
                elif self.no_ecg_ablation:
                    final_layer = CumulativeHazard_Single_Disease_NO_Tabular_ablation_allowed(
                        in_features=curr_dim,
                        num_tabular_baseline_features=self.num_tabular_baseline_features,
                        max_followup=self.num_years,
                        no_ecg_ablation=True,
                    )
                else:
                    final_layer = CumulativeHazard_Single_Disease_NO_Tabular(
                        in_features=curr_dim,
                        num_tabular_baseline_features=self.num_tabular_baseline_features,
                        max_followup=self.num_years,
                    )
        else:
            final_layer = nn.Linear(curr_dim, self.num_years)

        layers.append(final_layer)
        return nn.Sequential(*layers)

    def _run_heads(self, per_disease_feats, tabular_baseline_input=None, tabular_input=None):
        head_outputs, hazard_rates_all, survival_probs_all = [], [], []
        for head_idx, head in enumerate(self.heads):
            x_head = per_disease_feats[head_idx]
            for layer in head[:-1]:
                x_head = layer(x_head)
            final_layer = head[-1]

            if self.survival:
                if self.likelihood_loss:
                    h, s = final_layer(x_head, tabular_baseline_input, tabular_input)
                    if isinstance(final_layer, CumulativeHazard_Incl_Tabular_Treatments_Single_Disease_For_Likelihood):
                        hazard_rates_all.append(h)
                        survival_probs_all.append(s)
                    else:
                        hazard_rates_all.append(h.unsqueeze(1))
                        survival_probs_all.append(s.unsqueeze(1))
                else:
                    if isinstance(final_layer, CumulativeHazard_Incl_Tabular_Single_Disease):
                        out = final_layer(x_head, tabular_baseline_input, tabular_input)
                    else:
                        out = final_layer(x_head, tabular_baseline_input)
                    head_outputs.append(out)
            else:
                head_outputs.append(final_layer(x_head))

        if self.survival and self.likelihood_loss:
            return torch.cat(hazard_rates_all, dim=1), torch.cat(survival_probs_all, dim=1)

        out = torch.cat(head_outputs, dim=1)
        if not self.survival:
            out = out.view(-1, self.num_diseases, self.num_years)
        return out


class ConvNeXtBlock1D(nn.Module):
    """1D ConvNeXt block with depthwise large-kernel conv, LayerNorm, GELU, SE, LayerScale, DropPath."""

    def __init__(self, dim: int, kernel_size: int = 15, expansion: int = 4, drop_path: float = 0.0, layer_scale_init: float = 1e-6, use_se: bool = True):
        super().__init__()
        self.dwconv = nn.Conv1d(dim, dim, kernel_size=kernel_size, padding=kernel_size // 2, groups=dim)
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.pwconv1 = nn.Linear(dim, expansion * dim)
        self.act = nn.GELU()
        self.pwconv2 = nn.Linear(expansion * dim, dim)
        self.se = SEBlock1D(dim, reduction=8) if use_se else nn.Identity()
        self.gamma = nn.Parameter(layer_scale_init * torch.ones(dim)) if layer_scale_init > 0 else None
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        residual = x
        x = self.dwconv(x).transpose(1, 2)
        x = self.pwconv2(self.act(self.pwconv1(self.norm(x))))
        if self.gamma is not None:
            x = self.gamma * x
        x = self.se(x.transpose(1, 2))
        return residual + self.drop_path(x)


class ECGConvNeXt1D(_SurvivalHeadMixin):
    """1D ConvNeXt architecture for 12-lead ECG multi-disease survival prediction."""

    def __init__(
        self,
        input_dim,
        num_tabular_baseline_features=0,
        tabular_input_dim=0,
        tabular_indices=None,
        indices_of_historical=None,
        indices_of_future=None,
        n_ecg_channels=12,
        dropout=0.2,
        backbone_dropout=0.1,
        drop_path_rate=0.2,
        num_diseases=24,
        num_years=15,
        dims=None,
        depths=None,
        kernel_size=15,
        head_depths=2,
        head_init_dim=256,
        survival=True,
        likelihood_loss=False,
        use_pc_grad=False,
        historical_features_in_baseline=False,
        use_forward_tabular=False,
        no_ecg_ablation=False,
        use_se_blocks=True,
        **kwargs,
    ):
        super().__init__()
        dims = dims if dims is not None else [64, 128, 256, 512]
        depths = depths if depths is not None else [3, 3, 9, 3]
        self._init_common_flags(
            n_ecg_channels, num_diseases, num_years, survival, likelihood_loss,
            use_pc_grad, no_ecg_ablation, tabular_indices, indices_of_historical,
            indices_of_future, historical_features_in_baseline, use_forward_tabular,
            num_tabular_baseline_features,
        )
        self.dims = dims
        self.depths = depths
        self.dropout = nn.Dropout(dropout)
        self.stem = MultiScaleECGStem(n_ecg_channels, dims[0], stride=2, dropout=backbone_dropout)

        dp_rates = torch.linspace(0, drop_path_rate, sum(depths)).tolist()
        cur = 0
        self.downsample_layers = nn.ModuleList([nn.Identity()])
        for i in range(3):
            self.downsample_layers.append(nn.Sequential(nn.GroupNorm(1, dims[i]), nn.Conv1d(dims[i], dims[i + 1], kernel_size=2, stride=2, bias=False)))

        self.stages = nn.ModuleList()
        for stage_idx in range(4):
            blocks = [ConvNeXtBlock1D(dims[stage_idx], kernel_size=kernel_size, drop_path=dp_rates[cur + j], use_se=use_se_blocks) for j in range(depths[stage_idx])]
            cur += depths[stage_idx]
            self.stages.append(nn.Sequential(*blocks))

        self.norm = nn.GroupNorm(1, dims[-1])
        self.global_avg = nn.AdaptiveAvgPool1d(1)
        self.disease_attn_pools = nn.ModuleList([GatedAttentionPool1D(dims[-1], hidden_dim=max(dims[-1] // 4, 64)) for _ in range(num_diseases)])
        self.heads = nn.ModuleList([self._build_disease_head(dims[-1] * 2, head_init_dim, head_depths, dropout, tabular_input_dim) for _ in range(num_diseases)])

    def _forward_backbone(self, x: torch.Tensor):
        if self.n_ecg_channels == 1 and x.ndim == 2:
            x = x.unsqueeze(1)
        x = self.stem(x)
        stage_feats = []
        for down, stage in zip(self.downsample_layers, self.stages):
            x = stage(down(x))
            stage_feats.append(x)
        return self.norm(x), stage_feats

    def forward(self, x, tabular_baseline_input=None, tabular_input=None):
        feat_map, _ = self._forward_backbone(x)
        x_global = self.global_avg(feat_map).flatten(1)
        per_disease_feats = [self.dropout(torch.cat([x_global, self.disease_attn_pools[d](feat_map)], dim=1)) for d in range(self.num_diseases)]
        return self._run_heads(per_disease_feats, tabular_baseline_input, tabular_input)

    def extract_embeddings(self, x: torch.Tensor):
        feat_map, stage_feats = self._forward_backbone(x)
        x_head = self.dropout(torch.cat([self.global_avg(feat_map).flatten(1), self.disease_attn_pools[0](feat_map)], dim=1))
        return {"trunk_layer3": stage_feats[2], "head0_layer0": self.heads[0][0](x_head)}


class RotaryPositionalEmbedding1D(nn.Module):
    """1D Rotary Position Embedding (RoPE) for relative temporal awareness."""

    def __init__(self, head_dim: int, max_len: int = 4096):
        super().__init__()
        inv_freq = 1.0 / (10000 ** (torch.arange(0, head_dim, 2).float() / head_dim))
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        self._build_cache(max_len)

    def _build_cache(self, seq_len: int):
        t = torch.arange(seq_len, device=self.inv_freq.device, dtype=self.inv_freq.dtype)
        freqs = torch.outer(t, self.inv_freq)
        emb = torch.cat((freqs, freqs), dim=-1)
        self.register_buffer("cos_cached", emb.cos()[None, None, :, :], persistent=False)
        self.register_buffer("sin_cached", emb.sin()[None, None, :, :], persistent=False)

    @staticmethod
    def _rotate_half(x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.chunk(2, dim=-1)
        return torch.cat((-x2, x1), dim=-1)

    def forward(self, q: torch.Tensor, k: torch.Tensor):
        seq_len = q.shape[2]
        if seq_len > self.cos_cached.shape[2]:
            self._build_cache(seq_len)
        cos = self.cos_cached[:, :, :seq_len, :]
        sin = self.sin_cached[:, :, :seq_len, :]
        return (q * cos) + (self._rotate_half(q) * sin), (k * cos) + (self._rotate_half(k) * sin)


class RoPESelfAttention(nn.Module):
    def __init__(self, d_model: int, nhead: int, dropout: float = 0.1):
        super().__init__()
        self.nhead = nhead
        self.head_dim = d_model // nhead
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.out_proj = nn.Linear(d_model, d_model)
        self.rope = RotaryPositionalEmbedding1D(self.head_dim)
        self.dropout = dropout

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, L, D = x.shape
        qkv = self.qkv(x).view(B, L, 3, self.nhead, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q, k = self.rope(q, k)
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=self.dropout if self.training else 0.0)
        return self.out_proj(out.transpose(1, 2).contiguous().view(B, L, D))


class ConformerConvModule(nn.Module):
    def __init__(self, d_model: int, kernel_size: int = 15, dropout: float = 0.1):
        super().__init__()
        self.layer_norm = nn.LayerNorm(d_model)
        self.pointwise1 = nn.Conv1d(d_model, 2 * d_model, kernel_size=1)
        self.glu = nn.GLU(dim=1)
        self.depthwise = nn.Conv1d(d_model, d_model, kernel_size=kernel_size, padding=kernel_size // 2, groups=d_model, bias=False)
        self.norm = nn.BatchNorm1d(d_model)
        self.act = nn.SiLU()
        self.pointwise2 = nn.Conv1d(d_model, d_model, kernel_size=1)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.glu(self.pointwise1(self.layer_norm(x).transpose(1, 2)))
        return self.dropout(self.pointwise2(self.act(self.norm(self.depthwise(x))))).transpose(1, 2)


class ConformerBlock1D(nn.Module):
    def __init__(self, d_model: int, nhead: int, dim_feedforward: int, kernel_size: int = 15, dropout: float = 0.1, drop_path: float = 0.0):
        super().__init__()
        self.ffn1_norm = nn.LayerNorm(d_model)
        self.ffn1 = nn.Sequential(nn.Linear(d_model, dim_feedforward), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_feedforward, d_model), nn.Dropout(dropout))
        self.attn_norm = nn.LayerNorm(d_model)
        self.attn = RoPESelfAttention(d_model, nhead, dropout=dropout)
        self.attn_drop = nn.Dropout(dropout)
        self.conv = ConformerConvModule(d_model, kernel_size=kernel_size, dropout=dropout)
        self.ffn2_norm = nn.LayerNorm(d_model)
        self.ffn2 = nn.Sequential(nn.Linear(d_model, dim_feedforward), nn.GELU(), nn.Dropout(dropout), nn.Linear(dim_feedforward, d_model), nn.Dropout(dropout))
        self.final_norm = nn.LayerNorm(d_model)
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.drop_path(0.5 * self.ffn1(self.ffn1_norm(x)))
        x = x + self.drop_path(self.attn_drop(self.attn(self.attn_norm(x))))
        x = x + self.drop_path(self.conv(x))
        x = x + self.drop_path(0.5 * self.ffn2(self.ffn2_norm(x)))
        return self.final_norm(x)


class ECGConformer1D(_SurvivalHeadMixin):
    """Hybrid CNN-Conformer with RoPE and disease-query cross-attention."""

    def __init__(
        self,
        input_dim,
        num_tabular_baseline_features=0,
        tabular_input_dim=0,
        tabular_indices=None,
        indices_of_historical=None,
        indices_of_future=None,
        n_ecg_channels=12,
        dropout=0.15,
        drop_path_rate=0.15,
        num_diseases=24,
        num_years=15,
        d_model=256,
        nhead=8,
        num_encoder_layers=4,
        dim_feedforward=1024,
        kernel_size=15,
        head_depths=2,
        head_init_dim=256,
        survival=True,
        likelihood_loss=False,
        use_pc_grad=False,
        historical_features_in_baseline=False,
        use_forward_tabular=False,
        no_ecg_ablation=False,
        **kwargs,
    ):
        super().__init__()
        self._init_common_flags(
            n_ecg_channels, num_diseases, num_years, survival, likelihood_loss,
            use_pc_grad, no_ecg_ablation, tabular_indices, indices_of_historical,
            indices_of_future, historical_features_in_baseline, use_forward_tabular,
            num_tabular_baseline_features,
        )
        self.d_model = d_model
        self.dropout = nn.Dropout(dropout)
        stem_dim = max(d_model // 2, 64)
        self.frontend = nn.Sequential(
            MultiScaleECGStem(n_ecg_channels, stem_dim, stride=2, dropout=dropout * 0.5),
            nn.Conv1d(stem_dim, d_model, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
            nn.Conv1d(d_model, d_model, kernel_size=5, stride=2, padding=2, bias=False),
            nn.BatchNorm1d(d_model),
            nn.GELU(),
        )
        dp_rates = torch.linspace(0, drop_path_rate, num_encoder_layers).tolist()
        self.blocks = nn.ModuleList([ConformerBlock1D(d_model, nhead, dim_feedforward, kernel_size, dropout, dp_rates[i]) for i in range(num_encoder_layers)])
        self.disease_queries = nn.Parameter(torch.randn(1, num_diseases, d_model) * 0.02)
        self.query_norm = nn.LayerNorm(d_model)
        self.kv_norm = nn.LayerNorm(d_model)
        self.cross_attn = nn.MultiheadAttention(embed_dim=d_model, num_heads=nhead, dropout=dropout, batch_first=True)
        self.decoder_ffn = nn.Sequential(nn.LayerNorm(d_model), nn.Linear(d_model, d_model * 2), nn.GELU(), nn.Dropout(dropout), nn.Linear(d_model * 2, d_model))
        self.heads = nn.ModuleList([self._build_disease_head(d_model * 2, head_init_dim, head_depths, dropout, tabular_input_dim) for _ in range(num_diseases)])

    def _encode(self, x: torch.Tensor):
        if self.n_ecg_channels == 1 and x.ndim == 2:
            x = x.unsqueeze(1)
        tokens = self.frontend(x).transpose(1, 2)
        mid_feat = None
        mid_idx = max(len(self.blocks) // 2 - 1, 0)
        for idx, block in enumerate(self.blocks):
            tokens = block(tokens)
            if idx == mid_idx:
                mid_feat = tokens.transpose(1, 2)
        return tokens, mid_feat

    def forward(self, x, tabular_baseline_input=None, tabular_input=None):
        tokens, _ = self._encode(x)
        queries = self.disease_queries.expand(tokens.shape[0], -1, -1)
        attn_out, _ = self.cross_attn(self.query_norm(queries), self.kv_norm(tokens), self.kv_norm(tokens))
        disease_repr = queries + attn_out
        disease_repr = disease_repr + self.decoder_ffn(disease_repr)
        global_repr = tokens.mean(dim=1)
        per_disease_feats = [self.dropout(torch.cat([global_repr, disease_repr[:, d, :]], dim=1)) for d in range(self.num_diseases)]
        return self._run_heads(per_disease_feats, tabular_baseline_input, tabular_input)

    def extract_embeddings(self, x: torch.Tensor):
        tokens, mid_feat = self._encode(x)
        queries = self.disease_queries.expand(tokens.shape[0], -1, -1)
        attn_out, _ = self.cross_attn(self.query_norm(queries), self.kv_norm(tokens), self.kv_norm(tokens))
        disease_repr = queries + attn_out
        disease_repr = disease_repr + self.decoder_ffn(disease_repr)
        x_head = self.dropout(torch.cat([tokens.mean(dim=1), disease_repr[:, 0, :]], dim=1))
        return {"trunk_layer3": mid_feat, "head0_layer0": self.heads[0][0](x_head)}


class InceptionNeXtBlock1D(nn.Module):
    """Multi-scale 1D Inception block with bottleneck, SE channel attention, and DropPath."""

    def __init__(self, in_channels: int, out_channels: int, kernel_sizes=(5, 11, 23, 41), stride: int = 1, bottleneck_channels: int = 32, dropout: float = 0.1, drop_path: float = 0.0, use_se: bool = True):
        super().__init__()
        self.bottleneck = nn.Conv1d(in_channels, bottleneck_channels, kernel_size=1, bias=False) if in_channels > 1 else nn.Identity()
        b_in = bottleneck_channels if in_channels > 1 else in_channels
        num_branches = len(kernel_sizes) + 1
        branch_out = max(out_channels // num_branches, 8)
        self.conv_branches = nn.ModuleList([nn.Conv1d(b_in, branch_out, kernel_size=k, stride=stride, padding=k // 2, bias=False) for k in kernel_sizes])
        self.pool_branch = nn.Sequential(nn.MaxPool1d(kernel_size=3, stride=stride, padding=1), nn.Conv1d(in_channels, branch_out, kernel_size=1, bias=False))
        concat_dim = branch_out * num_branches
        self.proj = nn.Sequential(nn.BatchNorm1d(concat_dim), nn.GELU(), nn.Conv1d(concat_dim, out_channels, kernel_size=1, bias=False), nn.BatchNorm1d(out_channels), nn.Dropout(dropout))
        self.se = SEBlock1D(out_channels, reduction=8) if use_se else nn.Identity()
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        self.shortcut = nn.Sequential(nn.Conv1d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False), nn.BatchNorm1d(out_channels)) if (stride != 1 or in_channels != out_channels) else nn.Identity()
        self.out_act = nn.GELU()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b = self.bottleneck(x)
        branches = [conv(b) for conv in self.conv_branches] + [self.pool_branch(x)]
        out = self.se(self.proj(torch.cat(branches, dim=1)))
        return self.out_act(self.shortcut(x) + self.drop_path(out))


class ECGInceptionNeXt1D(_SurvivalHeadMixin):
    """InceptionNeXt-1D for 12-lead ECG survival & classification."""

    def __init__(
        self,
        input_dim,
        num_tabular_baseline_features=0,
        tabular_input_dim=0,
        tabular_indices=None,
        indices_of_historical=None,
        indices_of_future=None,
        n_ecg_channels=12,
        dropout=0.2,
        backbone_dropout=0.1,
        drop_path_rate=0.15,
        num_diseases=24,
        num_years=15,
        stage_widths=None,
        num_blocks=None,
        kernel_sizes=(5, 11, 23, 41),
        head_depths=2,
        head_init_dim=256,
        survival=True,
        likelihood_loss=False,
        use_pc_grad=False,
        historical_features_in_baseline=False,
        use_forward_tabular=False,
        no_ecg_ablation=False,
        use_se_blocks=True,
        **kwargs,
    ):
        super().__init__()
        stage_widths = stage_widths if stage_widths is not None else [64, 128, 256, 512]
        num_blocks = num_blocks if num_blocks is not None else [2, 2, 3, 2]
        self._init_common_flags(
            n_ecg_channels, num_diseases, num_years, survival, likelihood_loss,
            use_pc_grad, no_ecg_ablation, tabular_indices, indices_of_historical,
            indices_of_future, historical_features_in_baseline, use_forward_tabular,
            num_tabular_baseline_features,
        )
        self.dropout = nn.Dropout(dropout)
        self.stem = MultiScaleECGStem(n_ecg_channels, stage_widths[0], stride=2, dropout=backbone_dropout)

        dp_rates = torch.linspace(0, drop_path_rate, sum(num_blocks)).tolist()
        cur = 0
        self.stages = nn.ModuleList()
        in_c = stage_widths[0]
        for s_idx, (out_c, n_blk) in enumerate(zip(stage_widths, num_blocks)):
            blocks = []
            for b_idx in range(n_blk):
                stride = 2 if (s_idx > 0 and b_idx == 0) else 1
                blocks.append(InceptionNeXtBlock1D(in_c, out_c, kernel_sizes, stride, max(out_c // 4, 32), backbone_dropout, dp_rates[cur + b_idx], use_se_blocks))
                in_c = out_c
            cur += n_blk
            self.stages.append(nn.Sequential(*blocks))

        self.global_avg = nn.AdaptiveAvgPool1d(1)
        self.disease_attn_pools = nn.ModuleList([GatedAttentionPool1D(stage_widths[-1], hidden_dim=max(stage_widths[-1] // 4, 64)) for _ in range(num_diseases)])
        self.heads = nn.ModuleList([self._build_disease_head(stage_widths[-1] * 2, head_init_dim, head_depths, dropout, tabular_input_dim) for _ in range(num_diseases)])

    def _forward_backbone(self, x: torch.Tensor):
        if self.n_ecg_channels == 1 and x.ndim == 2:
            x = x.unsqueeze(1)
        x = self.stem(x)
        stage_feats = []
        for stage in self.stages:
            x = stage(x)
            stage_feats.append(x)
        return x, stage_feats

    def forward(self, x, tabular_baseline_input=None, tabular_input=None):
        feat_map, _ = self._forward_backbone(x)
        x_global = self.global_avg(feat_map).flatten(1)
        per_disease_feats = [self.dropout(torch.cat([x_global, self.disease_attn_pools[d](feat_map)], dim=1)) for d in range(self.num_diseases)]
        return self._run_heads(per_disease_feats, tabular_baseline_input, tabular_input)

    def extract_embeddings(self, x: torch.Tensor):
        feat_map, stage_feats = self._forward_backbone(x)
        x_head = self.dropout(torch.cat([self.global_avg(feat_map).flatten(1), self.disease_attn_pools[0](feat_map)], dim=1))
        return {"trunk_layer3": stage_feats[2], "head0_layer0": self.heads[0][0](x_head)}
