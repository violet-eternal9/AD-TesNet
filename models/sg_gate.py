"""Semantic-guided instance-adaptive detail gating for AD-TesNet."""

import torch
from torch import nn
import torch.nn.functional as F


class EfficientChannelAttention(nn.Module):
    """ECA-style channel attention without dimensionality reduction."""

    def __init__(self, kernel_size=3):
        super().__init__()
        if kernel_size % 2 == 0:
            raise ValueError("kernel_size must be odd")
        self.conv = nn.Conv1d(1, 1, kernel_size, padding=kernel_size // 2, bias=False)

    def forward(self, features):
        pooled = F.adaptive_avg_pool2d(features, 1).squeeze(-1).transpose(1, 2)
        weights = torch.sigmoid(self.conv(pooled)).transpose(1, 2).unsqueeze(-1)
        return features * weights


class SemanticGuidedGate(nn.Module):
    """Modulate final-stage semantics with selective intermediate detail."""

    def __init__(
        self,
        detail_channels=256,
        semantic_channels=512,
        gamma=0.5,
        hidden_channels=64,
        eca_kernel_size=3,
        initial_alpha_ratio=0.0025,
        spatial_temperature=0.5,
        min_spatial_std=0.08,
    ):
        super().__init__()
        if not 0 < initial_alpha_ratio < 1:
            raise ValueError("initial_alpha_ratio must be between zero and one")
        if spatial_temperature <= 0:
            raise ValueError("spatial_temperature must be positive")
        self.gamma = float(gamma)
        self.spatial_temperature = float(spatial_temperature)
        self.min_spatial_std = float(min_spatial_std)
        self.channel_attention = EfficientChannelAttention(eca_kernel_size)
        self.spatial_gate = nn.Conv2d(detail_channels, 1, kernel_size=1)
        hidden_channels = max(8, min(hidden_channels, semantic_channels))
        self.semantic_head = nn.Sequential(
            nn.Linear(semantic_channels, hidden_channels),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_channels, 1),
        )
        self.reset_parameters(initial_alpha_ratio)
        self.spatial_map = None
        self.alpha = None

    def reset_parameters(self, initial_alpha_ratio):
        # Small nonzero spatial weights provide a contrast signal from step one;
        # the near-zero alpha still keeps the whole block close to TesNet.
        nn.init.normal_(self.spatial_gate.weight, mean=0.0, std=1e-3)
        nn.init.zeros_(self.spatial_gate.bias)
        final = self.semantic_head[-1]
        nn.init.zeros_(final.weight)
        bias = torch.logit(torch.tensor(float(initial_alpha_ratio))).item()
        nn.init.constant_(final.bias, bias)

    def forward(self, detail_features, semantic_features):
        attended = self.channel_attention(detail_features)
        spatial_logits = F.interpolate(
            self.spatial_gate(attended),
            size=semantic_features.shape[-2:],
            mode="bilinear",
            align_corners=False,
        )
        # Centering removes a global brightness bias; temperature makes the
        # gate respond to relative spatial structure rather than its mean.
        spatial_logits = spatial_logits - spatial_logits.mean(dim=(2, 3), keepdim=True)
        spatial = torch.sigmoid(spatial_logits / self.spatial_temperature)
        semantic_vector = F.adaptive_avg_pool2d(semantic_features, 1).flatten(1)
        alpha = self.gamma * torch.sigmoid(self.semantic_head(semantic_vector))
        alpha = alpha.view(-1, 1, 1, 1)
        self.spatial_map = spatial
        self.alpha = alpha
        return semantic_features * (1.0 + alpha * spatial)

    def regularization(self):
        if self.alpha is None or self.spatial_map is None:
            raise RuntimeError("regularization requires a forward pass")
        spatial_std = self.spatial_map.flatten(1).std(dim=1, unbiased=False)
        contrast_floor = F.relu(self.min_spatial_std - spatial_std).square().mean()
        return self.alpha.square().mean() + contrast_floor

    def evidence(self):
        if self.spatial_map is None or self.alpha is None:
            raise RuntimeError("evidence requires a forward pass")
        return {"gate_map": self.spatial_map, "alpha": self.alpha}
