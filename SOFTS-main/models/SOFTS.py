import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from layers.Embed import DataEmbedding_inverted
from layers.Transformer_EncDec import Encoder, EncoderLayer


def _mask_topk(logits, topk):
    if topk is None or topk <= 0 or topk >= logits.size(-1):
        return logits
    values, indices = torch.topk(logits, topk, dim=-1)
    masked = torch.full_like(logits, float('-inf'))
    masked.scatter_(-1, indices, values)
    return masked


def _new_diagnostic_state():
    return {
        'sum': 0.0,
        'sumsq': 0.0,
        'count': 0,
        'sat_low': 0,
        'sat_high': 0,
    }


def _update_diagnostic_state(state, values):
    if values is None:
        return
    flat_values = values.detach().reshape(-1)
    if flat_values.numel() == 0:
        return
    state['sum'] += float(flat_values.sum().item())
    state['sumsq'] += float((flat_values * flat_values).sum().item())
    state['count'] += int(flat_values.numel())
    state['sat_low'] += int((flat_values < 0.1).sum().item())
    state['sat_high'] += int((flat_values > 0.9).sum().item())


def _state_to_metrics(state, name):
    if state['count'] <= 0:
        return None
    mean = state['sum'] / state['count']
    variance = max(0.0, state['sumsq'] / state['count'] - mean * mean)
    return {
        'name': name,
        'mean': mean,
        'std': math.sqrt(variance),
        'saturation_low': state['sat_low'] / state['count'],
        'saturation_high': state['sat_high'] / state['count'],
        'count': state['count'],
    }


class MovingAverage(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.kernel_size = max(1, int(kernel_size))
        self.avg = nn.AvgPool1d(kernel_size=self.kernel_size, stride=1)

    def forward(self, x):
        if self.kernel_size == 1:
            return x
        pad_left = (self.kernel_size - 1) // 2
        pad_right = self.kernel_size - 1 - pad_left
        padded = F.pad(x.transpose(1, 2), (pad_left, pad_right), mode='replicate')
        return self.avg(padded).transpose(1, 2)


class SeriesDecomposition(nn.Module):
    def __init__(self, kernel_size):
        super().__init__()
        self.moving_avg = MovingAverage(kernel_size)

    def forward(self, x):
        trend = self.moving_avg(x)
        seasonal = x - trend
        return seasonal, trend


class MultiKernelSeriesDecomposition(nn.Module):
    def __init__(self, kernel_sizes):
        super().__init__()
        kernels = [max(1, int(kernel_size)) for kernel_size in kernel_sizes if int(kernel_size) > 0]
        if not kernels:
            raise ValueError('multi_moving_avg decomposition requires at least one kernel')
        self.kernel_sizes = kernels
        self.moving_averages = nn.ModuleList([MovingAverage(kernel_size) for kernel_size in kernels])
        self.kernel_logits = nn.Parameter(torch.zeros(len(kernels)))

    def forward(self, x):
        trends = torch.stack([moving_avg(x) for moving_avg in self.moving_averages], dim=0)
        weights = F.softmax(self.kernel_logits, dim=0).view(-1, 1, 1, 1)
        trend = torch.sum(trends * weights, dim=0)
        seasonal = x - trend
        return seasonal, trend

    def get_kernel_weights(self):
        weights = F.softmax(self.kernel_logits.detach(), dim=0)
        return [
            {'kernel_size': kernel_size, 'weight': float(weight.item())}
            for kernel_size, weight in zip(self.kernel_sizes, weights)
        ]


class ChannelLinear(nn.Module):
    def __init__(self, num_channels, seq_len, pred_len):
        super().__init__()
        self.num_channels = int(num_channels)
        self.seq_len = int(seq_len)
        self.pred_len = int(pred_len)
        self.weight = nn.Parameter(torch.empty(self.num_channels, self.pred_len, self.seq_len))
        self.bias = nn.Parameter(torch.empty(self.num_channels, self.pred_len))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        fan_in = self.seq_len
        bound = 1 / math.sqrt(fan_in) if fan_in > 0 else 0
        nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x):
        channels = x.size(1)
        if channels > self.num_channels:
            raise ValueError(f'ChannelLinear expected at most {self.num_channels} channels, got {channels}')
        weight = self.weight[:channels]
        bias = self.bias[:channels]
        return torch.einsum('bcl,cpl->bpc', x, weight) + bias.transpose(0, 1).unsqueeze(0)


class STAR(nn.Module):
    def __init__(
            self,
            d_series,
            d_core,
            pooling='stochastic',
            gate_mode='none',
            gate_groups=1,
            num_cores=1,
            core_topk=0,
            hierarchical_groups=1,
            collect_diagnostics=False,
            diagnostic_name=''):
        super(STAR, self).__init__()
        """
        STar Aggregate-Redistribute Module
        """
        if pooling not in {'stochastic', 'mean', 'max', 'weighted', 'expectation'}:
            raise ValueError(f'Unsupported STAR pooling mode: {pooling}')
        if gate_mode not in {'none', 'scalar', 'vector', 'group'}:
            raise ValueError(f'Unsupported gate mode: {gate_mode}')

        self.pooling = pooling
        self.gate_mode = gate_mode
        self.gate_groups = max(1, int(gate_groups))
        self.num_cores = max(1, int(num_cores))
        self.core_topk = max(0, int(core_topk))
        self.hierarchical_groups = max(1, int(hierarchical_groups))
        self.collect_diagnostics = bool(collect_diagnostics)
        self.diagnostic_name = diagnostic_name
        self._diagnostic_state = _new_diagnostic_state()

        self.gen1 = nn.Linear(d_series, d_series)
        self.gen2 = nn.Linear(d_series, d_core)
        self.gen3 = nn.Linear(d_series + d_core, d_series)
        self.gen4 = nn.Linear(d_series, d_series)

        if self.num_cores > 1:
            self.core_assign = nn.Linear(d_series, self.num_cores)
            self.core_dispatch = nn.Linear(d_series, self.num_cores)
        else:
            self.core_assign = None
            self.core_dispatch = None

        if self.hierarchical_groups > 1:
            self.hierarchical_dispatch = nn.Linear(d_series, self.hierarchical_groups + 1)
        else:
            self.hierarchical_dispatch = None

        if self.gate_mode == 'scalar':
            gate_out_dim = 1
        elif self.gate_mode == 'vector':
            gate_out_dim = d_series
        elif self.gate_mode == 'group':
            gate_out_dim = self.gate_groups
        else:
            gate_out_dim = 0

        self.gate_proj = nn.Linear(d_series * 2, gate_out_dim) if gate_out_dim else None

    def set_diagnostic_name(self, name):
        self.diagnostic_name = name

    def reset_diagnostics(self):
        self._diagnostic_state = _new_diagnostic_state()

    def get_diagnostics(self):
        return _state_to_metrics(self._diagnostic_state, self.diagnostic_name or 'star')

    def forward(self, input, *args, **kwargs):
        _, channels, _ = input.shape

        candidate_core = F.gelu(self.gen1(input))
        candidate_core = self.gen2(candidate_core)

        if self.hierarchical_groups > 1:
            core_bank = self._build_hierarchical_core(candidate_core)
            route_logits = self.hierarchical_dispatch(input)
            route_weights = F.softmax(route_logits, dim=-1)
            combined_core = torch.einsum('bck,bkd->bcd', route_weights, core_bank)
        elif self.num_cores > 1:
            core_bank = self._build_multi_core(candidate_core, input)
            route_logits = self.core_dispatch(input)
            route_logits = _mask_topk(route_logits, self.core_topk)
            route_weights = F.softmax(route_logits, dim=-1)
            combined_core = torch.einsum('bck,bkd->bcd', route_weights, core_bank)
        else:
            combined_core = self._pool_candidates(candidate_core).repeat(1, channels, 1)

        combined_mean_cat = torch.cat([input, combined_core], -1)
        combined_mean_cat = F.gelu(self.gen3(combined_mean_cat))
        output = self.gen4(combined_mean_cat)

        if self.gate_proj is not None:
            gate_input = torch.cat([input, output], dim=-1)
            gate = torch.sigmoid(self.gate_proj(gate_input))
            if self.collect_diagnostics:
                _update_diagnostic_state(self._diagnostic_state, gate)
            output = output * self._expand_gate(gate, output)

        return output, None

    def _build_multi_core(self, candidate_core, input):
        assign_logits = self.core_assign(input)
        assign_weights = F.softmax(assign_logits.transpose(1, 2), dim=-1)
        return torch.einsum('bkc,bcd->bkd', assign_weights, candidate_core)

    def _build_hierarchical_core(self, candidate_core):
        groups = min(self.hierarchical_groups, candidate_core.size(1))
        group_size = math.ceil(candidate_core.size(1) / groups)
        local_cores = []
        for group_index in range(groups):
            start = group_index * group_size
            end = min(start + group_size, candidate_core.size(1))
            local_cores.append(self._pool_candidates(candidate_core[:, start:end, :]))
        local_cores = torch.cat(local_cores, dim=1)
        global_core = self._pool_candidates(local_cores)
        return torch.cat([local_cores, global_core], dim=1)

    def _pool_candidates(self, candidate_core):
        if self.pooling == 'mean':
            return candidate_core.mean(dim=1, keepdim=True)
        if self.pooling == 'max':
            return candidate_core.max(dim=1, keepdim=True).values
        if self.pooling in {'weighted', 'expectation'}:
            weight = F.softmax(candidate_core, dim=1)
            return torch.sum(candidate_core * weight, dim=1, keepdim=True)

        if self.training:
            ratio = F.softmax(candidate_core, dim=1)
            ratio = ratio.permute(0, 2, 1).reshape(-1, candidate_core.size(1))
            indices = torch.multinomial(ratio, 1)
            indices = indices.view(candidate_core.size(0), -1, 1).permute(0, 2, 1)
            return torch.gather(candidate_core, 1, indices)

        weight = F.softmax(candidate_core, dim=1)
        return torch.sum(candidate_core * weight, dim=1, keepdim=True)

    def _expand_gate(self, gate, output):
        if self.gate_mode == 'scalar':
            return gate.expand_as(output)
        if self.gate_mode == 'vector':
            return gate
        group_dim = gate.size(-1)
        feature_dim = output.size(-1)
        base = feature_dim // group_dim
        extras = feature_dim % group_dim
        sizes = [base + (1 if index < extras else 0) for index in range(group_dim)]
        return torch.cat(
            [gate[..., index:index + 1].expand(-1, -1, size) for index, size in enumerate(sizes)],
            dim=-1)


class ChannelIndependentInteraction(nn.Module):
    def forward(self, input, *args, **kwargs):
        return torch.zeros_like(input), None


class Model(nn.Module):

    def __init__(self, configs):
        super(Model, self).__init__()
        self.seq_len = configs.seq_len
        self.pred_len = configs.pred_len
        self.use_norm = configs.use_norm
        self.decomposition_mode = getattr(configs, 'decomposition_mode', 'none')
        self.trend_branch_mode = getattr(configs, 'trend_branch_mode', 'star')
        self.branch_fusion = getattr(configs, 'branch_fusion', 'sum')
        self.forecast_fusion_mode = getattr(configs, 'forecast_fusion_mode', 'none')
        self.forecast_fusion_init = float(getattr(configs, 'forecast_fusion_init', -2.0))
        self.collect_diagnostics = bool(getattr(configs, 'collect_diagnostics', False))
        self.patch_sizes = self._parse_patch_sizes(getattr(configs, 'patch_sizes', ''))
        self.embedding_mode = getattr(configs, 'embedding_mode', 'single')
        self.seasonal_embedding_mode = self._resolve_branch_mode(configs, 'seasonal_embedding_mode')
        self.trend_embedding_mode = self._resolve_branch_mode(configs, 'trend_embedding_mode')
        self.freq_topk = getattr(configs, 'freq_topk', 4)
        self.temporal_hidden_dim = getattr(configs, 'temporal_hidden_dim', 32)
        self.temporal_pool_bins = getattr(configs, 'temporal_pool_bins', 8)
        self.moving_avg_kernels = self._parse_kernel_sizes(getattr(configs, 'moving_avg_kernels', '25,49,97'))
        self._diagnostic_modules = []
        self._branch_gate_state = _new_diagnostic_state()
        self._forecast_fusion_state = _new_diagnostic_state()

        main_branch_name = 'seasonal' if self.decomposition_mode != 'none' else 'main'
        self.enc_embedding = self._build_embedding(self.seasonal_embedding_mode, configs)
        self.encoder = self._build_encoder(configs, main_branch_name)
        self.projection = nn.Linear(configs.d_model, configs.pred_len, bias=True)

        if self.decomposition_mode != 'none':
            self.decomposition = self._build_decomposition(configs)
            if self.forecast_fusion_mode == 'static_residual':
                self.base_embedding = self._build_embedding(self.embedding_mode, configs)
                self.base_encoder = self._build_encoder(configs, 'base')
                self.base_projection = nn.Linear(configs.d_model, configs.pred_len, bias=True)
                self.forecast_fusion_gate = nn.Parameter(torch.full((1, configs.pred_len, 1), self.forecast_fusion_init))
            else:
                self.base_embedding = None
                self.base_encoder = None
                self.base_projection = None
                self.forecast_fusion_gate = None
            if self.trend_branch_mode == 'linear':
                self.trend_embedding = None
                self.trend_encoder = None
                self.trend_projection = nn.Linear(configs.seq_len, configs.pred_len, bias=True)
            elif self.trend_branch_mode == 'channel_linear':
                self.trend_embedding = None
                self.trend_encoder = None
                self.trend_projection = ChannelLinear(configs.enc_in, configs.seq_len, configs.pred_len)
            else:
                self.trend_embedding = self._build_embedding(self.trend_embedding_mode, configs)
                self.trend_encoder = self._build_encoder(configs, 'trend')
                self.trend_projection = nn.Linear(configs.d_model, configs.pred_len, bias=True)
            if self.branch_fusion in {'gated', 'seasonal_gated'}:
                self.branch_gate = nn.Sequential(
                    nn.Linear(2, 8),
                    nn.GELU(),
                    nn.Linear(8, 1),
                )
                self.static_branch_gate = None
            elif self.branch_fusion in {'static_gated', 'static_seasonal_gated'}:
                self.branch_gate = None
                self.static_branch_gate = nn.Parameter(torch.zeros(1, configs.pred_len, 1))
            else:
                self.branch_gate = None
                self.static_branch_gate = None
        else:
            self.decomposition = None
            self.base_embedding = None
            self.base_encoder = None
            self.base_projection = None
            self.forecast_fusion_gate = None
            self.trend_embedding = None
            self.trend_encoder = None
            self.trend_projection = None
            self.branch_gate = None
            self.static_branch_gate = None

    @staticmethod
    def _parse_patch_sizes(raw_patch_sizes):
        if isinstance(raw_patch_sizes, str):
            items = [item.strip() for item in raw_patch_sizes.split(',') if item.strip()]
            return [int(item) for item in items]
        if raw_patch_sizes is None:
            return []
        return [int(item) for item in raw_patch_sizes]

    @staticmethod
    def _parse_kernel_sizes(raw_kernel_sizes):
        if isinstance(raw_kernel_sizes, str):
            items = [item.strip() for item in raw_kernel_sizes.split(',') if item.strip()]
            return [int(item) for item in items]
        if raw_kernel_sizes is None:
            return []
        return [int(item) for item in raw_kernel_sizes]

    def _resolve_branch_mode(self, configs, field_name):
        branch_mode = getattr(configs, field_name, '')
        return branch_mode or self.embedding_mode

    def _build_embedding(self, embedding_mode, configs):
        return DataEmbedding_inverted(
            configs.seq_len,
            configs.d_model,
            configs.dropout,
            embedding_mode=embedding_mode,
            patch_sizes=self.patch_sizes,
            freq_topk=self.freq_topk,
            temporal_hidden_dim=self.temporal_hidden_dim,
            temporal_pool_bins=self.temporal_pool_bins,
        )

    def _build_decomposition(self, configs):
        if self.decomposition_mode == 'multi_moving_avg':
            return MultiKernelSeriesDecomposition(self.moving_avg_kernels)
        return SeriesDecomposition(configs.moving_avg)

    def _build_encoder(self, configs, branch_name):
        encoder = Encoder(
            [
                EncoderLayer(
                    self._build_interaction(configs),
                    configs.d_model,
                    configs.d_ff,
                    dropout=configs.dropout,
                    activation=configs.activation,
                ) for _ in range(configs.e_layers)
            ],
            depth_aggregation=getattr(configs, 'depth_aggregation', 'last'),
            d_model=configs.d_model,
        )
        self._register_encoder_diagnostics(encoder, branch_name)
        return encoder

    def _register_encoder_diagnostics(self, encoder, branch_name):
        for layer_index, attn_layer in enumerate(encoder.attn_layers):
            interaction = getattr(attn_layer, 'attention', None)
            if isinstance(interaction, STAR):
                interaction.set_diagnostic_name(f'{branch_name}.layer{layer_index}')
                self._diagnostic_modules.append(interaction)

    def _build_interaction(self, configs):
        if configs.interaction_mode == 'ci':
            return ChannelIndependentInteraction()
        if configs.interaction_mode == 'star':
            return STAR(
                configs.d_model,
                configs.d_core,
                pooling=configs.star_pooling,
                gate_mode=getattr(configs, 'gate_mode', 'none'),
                gate_groups=getattr(configs, 'gate_groups', 1),
                num_cores=getattr(configs, 'num_cores', 1),
                core_topk=getattr(configs, 'core_topk', 0),
                hierarchical_groups=getattr(configs, 'hierarchical_groups', 1),
                collect_diagnostics=self.collect_diagnostics,
            )
        raise ValueError(f'Unsupported interaction mode: {configs.interaction_mode}')

    def reset_diagnostics(self):
        self._branch_gate_state = _new_diagnostic_state()
        self._forecast_fusion_state = _new_diagnostic_state()
        for module in self._diagnostic_modules:
            module.reset_diagnostics()

    def get_diagnostics(self):
        if not self.collect_diagnostics:
            return None
        diagnostics = {}
        gate_stats = [module.get_diagnostics() for module in self._diagnostic_modules]
        gate_stats = [item for item in gate_stats if item is not None]
        if gate_stats:
            diagnostics['star_gates'] = gate_stats
        branch_metrics = _state_to_metrics(self._branch_gate_state, 'branch_fusion')
        if branch_metrics is not None:
            diagnostics['branch_fusion_gate'] = branch_metrics
        forecast_fusion_metrics = _state_to_metrics(self._forecast_fusion_state, 'forecast_fusion')
        if forecast_fusion_metrics is not None:
            diagnostics['forecast_fusion_gate'] = forecast_fusion_metrics
        if isinstance(self.decomposition, MultiKernelSeriesDecomposition):
            diagnostics['decomposition_kernel_weights'] = self.decomposition.get_kernel_weights()
        return diagnostics or None

    def _encode_forecast(self, x_enc, x_mark_enc, embedding, encoder, projection, num_channels):
        enc_out = embedding(x_enc, x_mark_enc)
        enc_out, _ = encoder(enc_out, attn_mask=None)
        return projection(enc_out).permute(0, 2, 1)[:, :, :num_channels]

    def _linear_trend_forecast(self, trend, projection, num_channels):
        if isinstance(projection, ChannelLinear):
            return projection(trend.permute(0, 2, 1))[:, :, :num_channels]
        trend_out = projection(trend.permute(0, 2, 1)).permute(0, 2, 1)
        return trend_out[:, :, :num_channels]

    def _fuse_branches(self, seasonal_out, trend_out):
        if self.branch_fusion == 'sum':
            return seasonal_out + trend_out
        if self.branch_fusion in {'static_gated', 'static_seasonal_gated'}:
            gate = torch.sigmoid(self.static_branch_gate)
            gate = gate.expand_as(seasonal_out)
        else:
            gate_input = torch.stack([seasonal_out, trend_out], dim=-1)
            gate = torch.sigmoid(self.branch_gate(gate_input).squeeze(-1))
        if self.collect_diagnostics:
            _update_diagnostic_state(self._branch_gate_state, gate)
        if self.branch_fusion in {'seasonal_gated', 'static_seasonal_gated'}:
            return trend_out + gate * seasonal_out
        return gate * seasonal_out + (1.0 - gate) * trend_out

    def _fuse_with_base_forecast(self, base_out, decomp_out):
        if self.forecast_fusion_mode == 'none':
            return decomp_out
        gate = torch.sigmoid(self.forecast_fusion_gate).expand_as(decomp_out)
        if self.collect_diagnostics:
            _update_diagnostic_state(self._forecast_fusion_state, gate)
        return base_out + gate * (decomp_out - base_out)

    def forecast(self, x_enc, x_mark_enc, x_dec, x_mark_dec):
        if self.use_norm:
            means = x_enc.mean(1, keepdim=True).detach()
            x_enc = x_enc - means
            stdev = torch.sqrt(torch.var(x_enc, dim=1, keepdim=True, unbiased=False) + 1e-5)
            x_enc /= stdev
        else:
            means = None
            stdev = None

        _, _, num_channels = x_enc.shape
        if self.decomposition is not None:
            base_out = None
            if self.forecast_fusion_mode != 'none':
                base_out = self._encode_forecast(
                    x_enc,
                    x_mark_enc,
                    self.base_embedding,
                    self.base_encoder,
                    self.base_projection,
                    num_channels,
                )
            seasonal, trend = self.decomposition(x_enc)
            seasonal_out = self._encode_forecast(
                seasonal,
                x_mark_enc,
                self.enc_embedding,
                self.encoder,
                self.projection,
                num_channels,
            )
            if self.trend_branch_mode in {'linear', 'channel_linear'}:
                trend_out = self._linear_trend_forecast(trend, self.trend_projection, num_channels)
            else:
                trend_out = self._encode_forecast(
                    trend,
                    x_mark_enc,
                    self.trend_embedding,
                    self.trend_encoder,
                    self.trend_projection,
                    num_channels,
                )
            dec_out = self._fuse_branches(seasonal_out, trend_out)
            if base_out is not None:
                dec_out = self._fuse_with_base_forecast(base_out, dec_out)
        else:
            dec_out = self._encode_forecast(
                x_enc,
                x_mark_enc,
                self.enc_embedding,
                self.encoder,
                self.projection,
                num_channels,
            )

        if self.use_norm:
            dec_out = dec_out * stdev[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
            dec_out = dec_out + means[:, 0, :].unsqueeze(1).repeat(1, self.pred_len, 1)
        return dec_out

    def forward(self, x_enc, x_mark_enc, x_dec, x_mark_dec, mask=None):
        dec_out = self.forecast(x_enc, x_mark_enc, x_dec, x_mark_dec)
        return dec_out[:, -self.pred_len:, :]  # [B, L, D]
