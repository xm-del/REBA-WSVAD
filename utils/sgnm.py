"""Self-guided normality modeling (SGNM), adapted from DSANet.

Reference: https://github.com/lessiYin/DSANet
Paper: Learning to Tell Apart: Weakly Supervised Video Anomaly Detection
       via Disentangled Semantic Alignment (AAAI 2026).
"""
from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F


class QuickGELU(nn.Module):
    def forward(self, x):
        return x * torch.sigmoid(1.702 * x)


class AggregationAttention(nn.Module):
    """Cross-attention that updates learnable prototypes from selected normal clips."""

    def __init__(self, dim, num_heads=8, qkv_bias=True):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"feature_dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, query, normal_features):
        batch, num_queries, dim = query.shape
        num_normals = normal_features.shape[1]
        q = self.q(query).reshape(batch, num_queries, self.num_heads, self.head_dim).permute(0, 2, 1, 3)
        kv = self.kv(normal_features).reshape(
            batch, num_normals, 2, self.num_heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        key, value = kv[0], kv[1]
        attention = (q @ key.transpose(-2, -1)) * self.scale
        attention = attention.softmax(dim=-1)
        out = (attention @ value).transpose(1, 2).reshape(batch, num_queries, dim)
        return self.proj(out)


class AggregationBlock(nn.Module):
    def __init__(self, dim, num_heads=8, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-8)
        self.attn = AggregationAttention(dim, num_heads=num_heads, qkv_bias=True)
        self.norm2 = nn.LayerNorm(dim, eps=1e-8)
        self.mlp = nn.Sequential(OrderedDict([
            ("fc1", nn.Linear(dim, int(dim * mlp_ratio))),
            ("act", nn.GELU()),
            ("fc2", nn.Linear(int(dim * mlp_ratio), dim)),
        ]))

    def forward(self, prototypes, normal_features):
        prototypes = prototypes + self.attn(self.norm1(prototypes), self.norm1(normal_features))
        prototypes = prototypes + self.mlp(self.norm2(prototypes))
        return prototypes


class PrototypeAttention(nn.Module):
    """Prototype-guided attention used by the feature reconstruction decoder."""

    def __init__(self, dim, num_heads=8, qkv_bias=True):
        super().__init__()
        if dim % num_heads != 0:
            raise ValueError(f"feature_dim ({dim}) must be divisible by num_heads ({num_heads})")
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.learn_scale = nn.Parameter(torch.ones(num_heads, 1, 1))
        self.q = nn.Linear(dim, dim, bias=qkv_bias)
        self.kv = nn.Linear(dim, dim * 2, bias=qkv_bias)
        self.proj = nn.Linear(dim, dim)

    def forward(self, features, prototypes):
        batch, num_frames, dim = features.shape
        num_prototypes = prototypes.shape[1]
        q = self.q(features).reshape(
            batch, num_frames, self.num_heads, self.head_dim
        ).permute(0, 2, 1, 3)
        kv = self.kv(prototypes).reshape(
            batch, num_prototypes, 2, self.num_heads, self.head_dim
        ).permute(2, 0, 3, 1, 4)
        key, value = kv[0], kv[1]
        q = F.normalize(q, dim=-1)
        key = F.normalize(key, dim=-1)
        attention = (q @ key.transpose(-2, -1)) * self.learn_scale
        attention = F.relu(attention)
        out = (attention @ value).transpose(1, 2).reshape(batch, num_frames, dim)
        return self.proj(out)


class PrototypeBlock(nn.Module):
    def __init__(self, dim, num_heads=8, mlp_ratio=4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-8)
        self.attn = PrototypeAttention(dim, num_heads=num_heads, qkv_bias=True)
        self.norm2 = nn.LayerNorm(dim, eps=1e-8)
        self.mlp = nn.Sequential(OrderedDict([
            ("fc1", nn.Linear(dim, int(dim * mlp_ratio))),
            ("act", nn.GELU()),
            ("fc2", nn.Linear(int(dim * mlp_ratio), dim)),
        ]))

    def forward(self, features, prototypes):
        # Match DSANet's prototype decoder: attention output becomes the block state.
        features = self.attn(self.norm1(features), self.norm1(prototypes))
        features = features + self.mlp(self.norm2(features))
        return features


class SGNM(nn.Module):
    """Mine per-video normal prototypes and reconstruct features from those prototypes.

    Normal clip selection is length-aware: padded positions are never candidates.
    """

    def __init__(
        self,
        feature_dim=512,
        num_prototypes=16,
        num_heads=8,
        extractor_depth=1,
        decoder_depth=8,
        normal_selection_ratio=0.8,
    ):
        super().__init__()
        if not 0.0 < normal_selection_ratio <= 1.0:
            raise ValueError("normal_selection_ratio must be in (0, 1]")
        if num_prototypes < 1 or decoder_depth < 1 or extractor_depth < 1:
            raise ValueError("prototype count and SGNM depths must be positive")
        self.normal_selection_ratio = float(normal_selection_ratio)
        self.video_prototypes = nn.Parameter(torch.randn(num_prototypes, feature_dim))
        self.dnp_extractor = nn.ModuleList([
            AggregationBlock(feature_dim, num_heads=num_heads) for _ in range(extractor_depth)
        ])
        self.bottleneck = nn.Sequential(OrderedDict([
            ("fc", nn.Linear(feature_dim, feature_dim * 4)),
            ("gelu", QuickGELU()),
            ("proj", nn.Linear(feature_dim * 4, feature_dim)),
        ]))
        self.decoder = nn.ModuleList([
            PrototypeBlock(feature_dim, num_heads=num_heads) for _ in range(decoder_depth)
        ])

    @staticmethod
    def gather_loss(query, prototypes):
        distances = 1.0 - F.cosine_similarity(
            query.unsqueeze(2), prototypes.unsqueeze(1), dim=-1
        )
        return distances.min(dim=2).values.mean()

    def forward(self, visual_features, anomaly_logits, lengths):
        if visual_features.ndim != 3:
            raise ValueError("visual_features must have shape [B, T, D]")
        batch, num_frames, _ = visual_features.shape
        if anomaly_logits.shape[:2] != (batch, num_frames):
            raise ValueError("anomaly_logits and visual_features must share [B, T]")

        if lengths is None:
            lengths = torch.full((batch,), num_frames, device=visual_features.device, dtype=torch.long)
        else:
            lengths = torch.as_tensor(lengths, device=visual_features.device, dtype=torch.long)
        lengths = lengths.clamp(min=1, max=num_frames)

        # The initial anomaly score is used only to choose candidate normal clips.
        with torch.no_grad():
            anomaly_scores = torch.sigmoid(anomaly_logits.squeeze(-1))

        reconstructions = []
        compactness_losses = []
        for index in range(batch):
            valid_length = int(lengths[index].item())
            num_selected = max(1, int(valid_length * self.normal_selection_ratio))
            normal_indices = torch.topk(
                anomaly_scores[index, :valid_length],
                k=num_selected,
                largest=False,
            ).indices
            selected_normals = visual_features[index:index + 1].index_select(1, normal_indices)

            prototypes = self.video_prototypes.unsqueeze(0)
            for block in self.dnp_extractor:
                prototypes = block(prototypes, selected_normals)
            compactness_losses.append(self.gather_loss(selected_normals, prototypes))

            reconstructed = self.bottleneck(visual_features[index:index + 1])
            for block in self.decoder:
                reconstructed = block(reconstructed, prototypes)
            reconstructions.append(reconstructed)

        reconstructed_features = torch.cat(reconstructions, dim=0)
        gather_loss = torch.stack(compactness_losses).mean()
        return reconstructed_features, gather_loss


def sgnm_consistency_loss(anomaly_logits, original_features, reconstructed_features, lengths):
    """Align anomaly probabilities with prototype-reconstruction errors on valid clips."""
    batch, num_frames = anomaly_logits.shape[:2]
    lengths = torch.as_tensor(lengths, device=anomaly_logits.device, dtype=torch.long)
    valid_mask = torch.arange(num_frames, device=anomaly_logits.device)[None, :] < lengths[:, None]
    reconstruction_error = (
        1.0 - F.cosine_similarity(original_features, reconstructed_features, dim=-1)
    ) / 2.0
    anomaly_probability = torch.sigmoid(anomaly_logits.squeeze(-1))
    if not torch.any(valid_mask):
        return anomaly_logits.sum() * 0.0
    return F.mse_loss(anomaly_probability[valid_mask], reconstruction_error[valid_mask])
