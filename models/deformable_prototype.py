"""Multi-point deformable matching against transparent basis concepts."""

import torch
from torch import nn
import torch.nn.functional as F
import math


class DeformablePrototypeMatchingHead(nn.Module):
    """Predict prototype-specific sampling offsets and aggregation weights."""

    def __init__(
        self,
        channels,
        num_prototypes,
        num_points=4,
        hidden_channels=64,
        max_offset=2.0,
        base_offset_radius=0.75,
        min_offset_spread=0.50,
        prototype_chunk_size=32,
    ):
        super().__init__()
        if num_points < 1:
            raise ValueError("num_points must be positive")
        self.channels = int(channels)
        self.num_prototypes = int(num_prototypes)
        self.num_points = int(num_points)
        self.max_offset = float(max_offset)
        self.base_offset_radius = float(base_offset_radius)
        self.min_offset_spread = float(min_offset_spread)
        self.prototype_chunk_size = int(prototype_chunk_size)
        angles = torch.arange(self.num_points, dtype=torch.float32) * (2.0 * math.pi / self.num_points)
        radial = torch.stack((torch.sin(angles), torch.cos(angles)), dim=1)
        initial_base = self.base_offset_radius * radial
        self.base_offsets = nn.Parameter(
            initial_base[None].expand(self.num_prototypes, -1, -1).clone()
        )
        outputs = self.num_prototypes * self.num_points * 3
        self.predictor = nn.Sequential(
            nn.Conv2d(channels, hidden_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(hidden_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(hidden_channels, outputs, 1),
        )
        nn.init.zeros_(self.predictor[-1].weight)
        nn.init.zeros_(self.predictor[-1].bias)
        self.offsets = None
        self.residual_offsets = None
        self.sampling_weights = None
        self.evidence_maps = None

    @staticmethod
    def _base_grid(height, width, device, dtype):
        rows = torch.arange(height, device=device, dtype=dtype)
        cols = torch.arange(width, device=device, dtype=dtype)
        row_grid, col_grid = torch.meshgrid(rows, cols, indexing="ij")
        return torch.stack((row_grid, col_grid), dim=-1)

    def _sample_chunk(self, features, offsets, weights):
        batch, channels, height, width = features.shape
        prototypes = offsets.shape[1]
        points = offsets.shape[2]
        base = self._base_grid(height, width, features.device, features.dtype)
        locations = base[None, None, None] + offsets.permute(0, 1, 2, 4, 5, 3)
        y = 2.0 * (locations[..., 0] + 0.5) / height - 1.0
        x = 2.0 * (locations[..., 1] + 0.5) / width - 1.0
        grid = torch.stack((x, y), dim=-1).permute(0, 1, 3, 4, 2, 5)
        grid = grid.reshape(batch * prototypes, height, width * points, 2)
        expanded = features[:, None].expand(-1, prototypes, -1, -1, -1)
        expanded = expanded.reshape(batch * prototypes, channels, height, width)
        sampled = F.grid_sample(
            expanded, grid, mode="bilinear", padding_mode="border", align_corners=False
        )
        sampled = sampled.view(batch, prototypes, channels, height, width, points)
        weights = weights.permute(0, 1, 3, 4, 2).unsqueeze(2)
        return (sampled * weights).sum(dim=-1)

    def forward(self, features, prototype_vectors):
        batch, channels, height, width = features.shape
        if channels != self.channels:
            raise ValueError(f"expected {self.channels} channels, got {channels}")
        if prototype_vectors.shape[:2] != (self.num_prototypes, self.channels):
            raise ValueError("prototype shape does not match the deformable head")
        parameters = self.predictor(features).view(
            batch, self.num_prototypes, self.num_points, 3, height, width
        )
        residual_offsets = self.max_offset * torch.tanh(parameters[:, :, :, :2])
        # Keep the learnable anchor directions on a bounded ring. This makes
        # max_offset + base_offset_radius a valid physical sampling bound
        # throughout training, while still allowing prototype-specific layouts.
        base_offsets = F.normalize(self.base_offsets, p=2, dim=2) * self.base_offset_radius
        base_offsets = base_offsets[None, :, :, :, None, None]
        offsets = base_offsets + residual_offsets
        weights = torch.softmax(parameters[:, :, :, 2], dim=2)
        prototypes = F.normalize(prototype_vectors.flatten(1), p=2, dim=1)
        evidence_chunks = []
        for start in range(0, self.num_prototypes, self.prototype_chunk_size):
            stop = min(start + self.prototype_chunk_size, self.num_prototypes)
            aggregated = self._sample_chunk(
                features, offsets[:, start:stop], weights[:, start:stop]
            )
            aggregated = F.normalize(aggregated, p=2, dim=2)
            evidence_chunks.append(torch.einsum(
                "bpchw,pc->bphw", aggregated, prototypes[start:stop]
            ))
        evidence = torch.cat(evidence_chunks, dim=1)
        self.offsets = offsets
        self.residual_offsets = residual_offsets
        self.sampling_weights = weights
        self.evidence_maps = evidence
        return evidence

    def regularization(self):
        if self.offsets is None or self.residual_offsets is None:
            raise RuntimeError("regularization requires a forward pass")
        residual_energy = self.residual_offsets.square().sum(dim=3).mean()
        centered = self.offsets - self.offsets.mean(dim=2, keepdim=True)
        spread = centered.square().sum(dim=3).mean(dim=2).sqrt()
        collapse_penalty = F.relu(self.min_offset_spread - spread).square().mean()
        return residual_energy + collapse_penalty

    def evidence(self):
        if self.evidence_maps is None:
            raise RuntimeError("evidence requires a forward pass")
        return {
            "prototype_evidence": self.evidence_maps,
            "offsets": self.offsets,
            "residual_offsets": self.residual_offsets,
            "sampling_weights": self.sampling_weights,
        }
