import torch
import torch.nn as nn
import torch.nn.functional as F


class DataEmbedding_inverted(nn.Module):
    def __init__(
            self,
            c_in,
            d_model,
            dropout=0.1,
            embedding_mode='single',
            patch_sizes=None,
            freq_topk=4,
            temporal_hidden_dim=32,
            temporal_pool_bins=8):
        super(DataEmbedding_inverted, self).__init__()
        self.embedding_mode = embedding_mode
        self.patch_sizes = tuple(int(size) for size in (patch_sizes or []) if int(size) > 0)
        self.freq_topk = max(1, int(freq_topk))
        self.temporal_hidden_dim = max(1, int(temporal_hidden_dim))
        self.temporal_pool_bins = max(1, int(temporal_pool_bins))

        self.value_embedding = nn.Linear(c_in, d_model)
        self.covariate_embedding = nn.Linear(c_in, d_model)

        if self.embedding_mode == 'multi_scale_patch':
            if not self.patch_sizes:
                raise ValueError('patch_sizes must be provided for multi_scale_patch embedding')
            patch_dims = self._build_patch_dims(d_model, len(self.patch_sizes))
            self.patch_projections = nn.ModuleList(
                [nn.Linear(patch_size, patch_dim) for patch_size, patch_dim in zip(self.patch_sizes, patch_dims)]
            )
            self.patch_fusion = nn.Linear(sum(patch_dims), d_model)
        elif self.embedding_mode == 'frequency_summary':
            time_dim = max(1, d_model // 2)
            freq_dim = max(1, d_model - time_dim)
            self.time_summary = nn.Linear(c_in, time_dim)
            self.freq_summary = nn.Linear(self.freq_topk, freq_dim)
            self.frequency_fusion = nn.Linear(time_dim + freq_dim, d_model)
        elif self.embedding_mode == 'light_temporal':
            self.temporal_conv = nn.Conv1d(1, self.temporal_hidden_dim, kernel_size=5, padding=2)
            self.temporal_depthwise = nn.Conv1d(
                self.temporal_hidden_dim,
                self.temporal_hidden_dim,
                kernel_size=3,
                padding=1,
                groups=self.temporal_hidden_dim,
            )
            self.temporal_pool = nn.AdaptiveAvgPool1d(self.temporal_pool_bins)
            self.temporal_fusion = nn.Linear(self.temporal_hidden_dim * self.temporal_pool_bins, d_model)

        self.dropout = nn.Dropout(p=dropout)

    def forward(self, x, x_mark):
        x = x.permute(0, 2, 1)
        # x: [Batch Variate Time]
        if self.embedding_mode == 'multi_scale_patch':
            x = self._patch_embed(x)
        elif self.embedding_mode == 'frequency_summary':
            x = self._frequency_summary_embed(x)
        elif self.embedding_mode == 'light_temporal':
            x = self._light_temporal_embed(x)
        else:
            x = self.value_embedding(x)
        if x_mark is not None:
            # the potential to take covariates (e.g. timestamps) as tokens
            x_mark = self.covariate_embedding(x_mark.permute(0, 2, 1))
            x = torch.cat([x, x_mark], 1)
        # x: [Batch Variate d_model]
        return self.dropout(x)

    @staticmethod
    def _build_patch_dims(d_model, num_scales):
        base_dim = d_model // num_scales
        patch_dims = [base_dim] * num_scales
        patch_dims[-1] += d_model - sum(patch_dims)
        return patch_dims

    def _patch_embed(self, x):
        batch_size, channels, seq_len = x.shape
        features = []
        for patch_size, projection in zip(self.patch_sizes, self.patch_projections):
            remainder = seq_len % patch_size
            if remainder:
                pad_length = patch_size - remainder
                padded = F.pad(x, (0, pad_length))
            else:
                padded = x
            num_patches = padded.size(-1) // patch_size
            patches = padded.reshape(batch_size, channels, num_patches, patch_size)
            patch_tokens = projection(patches)
            features.append(patch_tokens.mean(dim=2))
        return self.patch_fusion(torch.cat(features, dim=-1))

    def _frequency_summary_embed(self, x):
        time_features = self.time_summary(x)
        spectrum = torch.fft.rfft(x, dim=-1).abs()
        if spectrum.size(-1) > 1:
            spectrum = spectrum[..., 1:]
            topk = min(self.freq_topk, spectrum.size(-1))
            freq_features = torch.topk(spectrum, topk, dim=-1).values
        else:
            topk = 0
            freq_features = spectrum.new_zeros(*spectrum.shape[:-1], 0)
        if topk < self.freq_topk:
            freq_features = F.pad(freq_features, (0, self.freq_topk - topk))
        freq_features = self.freq_summary(freq_features)
        return self.frequency_fusion(torch.cat([time_features, freq_features], dim=-1))

    def _light_temporal_embed(self, x):
        batch_size, channels, seq_len = x.shape
        temporal_input = x.reshape(batch_size * channels, 1, seq_len)
        temporal_hidden = F.gelu(self.temporal_conv(temporal_input))
        temporal_hidden = F.gelu(self.temporal_depthwise(temporal_hidden))
        pooled = self.temporal_pool(temporal_hidden).reshape(batch_size, channels, -1)
        return self.temporal_fusion(pooled)
