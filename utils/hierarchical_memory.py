"""Lightweight hierarchical local/global prototype memory for REBA.

The three scale-specific experts each own a small learnable local memory.
A shared global memory aggregates the three local banks and valid-frame
summaries, then provides a global context read to all three experts.

Memory slots are optimized end-to-end by the task losses (no external queue,
no momentum encoder, and no dataset-specific state).
"""
import torch
import torch.nn as nn
import torch.nn.functional as F


class LocalPrototypeMemory(nn.Module):
    def __init__(self, feature_dim: int, num_slots: int = 16, temperature: float = 0.07,
                 residual_init: float = 0.05):
        super().__init__()
        self.temperature = float(temperature)
        self.memory = nn.Parameter(torch.empty(num_slots, feature_dim))
        nn.init.normal_(self.memory, std=0.02)
        self.query = nn.Linear(feature_dim, feature_dim, bias=False)
        self.output = nn.Linear(feature_dim, feature_dim, bias=False)
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_init)))

    def forward(self, features: torch.Tensor, lengths: torch.Tensor):
        # features: [B,T,D], memory: [M,D]
        query = F.normalize(self.query(features).float(), dim=-1)
        keys = F.normalize(self.memory.float(), dim=-1)
        attention = torch.matmul(query, keys.t()) / self.temperature
        attention = attention.softmax(dim=-1)
        retrieved = torch.matmul(attention, self.memory.float()).to(features.dtype)
        update = self.output(retrieved)

        valid = (torch.arange(features.size(1), device=features.device)[None, :]
                 < lengths.to(features.device).long()[:, None]).unsqueeze(-1)
        enhanced = features + self.residual_scale.to(features.dtype) * update * valid
        return enhanced


class GlobalMemoryAggregator(nn.Module):
    """Global slots attend to the three local banks and branch summaries."""

    def __init__(self, feature_dim: int, num_slots: int = 32, num_heads: int = 8):
        super().__init__()
        if feature_dim % num_heads != 0:
            raise ValueError("feature_dim must be divisible by memory num_heads")
        self.num_heads = num_heads
        self.head_dim = feature_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.slots = nn.Parameter(torch.empty(num_slots, feature_dim))
        nn.init.normal_(self.slots, std=0.02)
        self.query = nn.Linear(feature_dim, feature_dim, bias=False)
        self.key = nn.Linear(feature_dim, feature_dim, bias=False)
        self.value = nn.Linear(feature_dim, feature_dim, bias=False)
        self.output = nn.Linear(feature_dim, feature_dim, bias=False)
        self.norm = nn.LayerNorm(feature_dim)

    def forward(self, local_tokens: torch.Tensor):
        batch = local_tokens.size(0)
        num_global = self.slots.size(0)
        query = self.query(self.slots.unsqueeze(0).expand(batch, -1, -1))
        key = self.key(local_tokens)
        value = self.value(local_tokens)

        query = query.reshape(batch, num_global, self.num_heads, self.head_dim).transpose(1, 2)
        key = key.reshape(batch, local_tokens.size(1), self.num_heads, self.head_dim).transpose(1, 2)
        value = value.reshape(batch, local_tokens.size(1), self.num_heads, self.head_dim).transpose(1, 2)

        attention = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        attention = attention.softmax(dim=-1)
        context = torch.matmul(attention, value).transpose(1, 2).reshape(
            batch, num_global, self.num_heads * self.head_dim
        )
        return self.norm(self.slots.unsqueeze(0) + self.output(context))


class GlobalPrototypeRead(nn.Module):
    def __init__(self, feature_dim: int, temperature: float = 0.07, residual_init: float = 0.05):
        super().__init__()
        self.temperature = float(temperature)
        self.query = nn.Linear(feature_dim, feature_dim, bias=False)
        self.output = nn.Linear(feature_dim, feature_dim, bias=False)
        self.residual_scale = nn.Parameter(torch.tensor(float(residual_init)))

    def forward(self, features: torch.Tensor, global_memory: torch.Tensor, lengths: torch.Tensor):
        query = F.normalize(self.query(features).float(), dim=-1)
        keys = F.normalize(global_memory.float(), dim=-1)
        attention = torch.matmul(query, keys.transpose(1, 2)) / self.temperature
        attention = attention.softmax(dim=-1)
        retrieved = torch.matmul(attention, global_memory.float()).to(features.dtype)
        update = self.output(retrieved)

        valid = (torch.arange(features.size(1), device=features.device)[None, :]
                 < lengths.to(features.device).long()[:, None]).unsqueeze(-1)
        return features + self.residual_scale.to(features.dtype) * update * valid


class HierarchicalMemoryBank(nn.Module):
    """Three local expert memories + one per-video aggregated global memory."""

    def __init__(self, feature_dim: int = 512, local_slots: int = 16,
                 global_slots: int = 32, num_heads: int = 8,
                 residual_init: float = 0.05):
        super().__init__()
        self.local_s1 = LocalPrototypeMemory(feature_dim, local_slots, residual_init=residual_init)
        self.local_s2 = LocalPrototypeMemory(feature_dim, local_slots, residual_init=residual_init)
        self.local_s3 = LocalPrototypeMemory(feature_dim, local_slots, residual_init=residual_init)
        self.scale_embeddings = nn.Parameter(torch.zeros(3, feature_dim))
        nn.init.normal_(self.scale_embeddings, std=0.01)

        self.global_memory = GlobalMemoryAggregator(feature_dim, global_slots, num_heads)
        self.global_reader = GlobalPrototypeRead(
            feature_dim, residual_init=residual_init
        )

    @staticmethod
    def _masked_mean(features: torch.Tensor, lengths: torch.Tensor):
        valid = (torch.arange(features.size(1), device=features.device)[None, :]
                 < lengths.to(features.device).long()[:, None]).unsqueeze(-1)
        summed = (features * valid).sum(dim=1)
        denom = lengths.to(features.device).clamp(min=1).to(features.dtype).unsqueeze(-1)
        return summed / denom

    def forward(self, x1, x2, x3, len1, len2, len3):
        # First, each scale reads its own private memory.
        z1 = self.local_s1(x1, len1)
        z2 = self.local_s2(x2, len2)
        z3 = self.local_s3(x3, len3)

        # Build compact, per-video summaries; no padded timestep enters the global bank.
        summaries = [
            self._masked_mean(z1, len1),
            self._masked_mean(z2, len2),
            self._masked_mean(z3, len3),
        ]
        local_tokens = torch.cat([
            self.local_s1.memory.unsqueeze(0).expand(x1.size(0), -1, -1)
                + self.scale_embeddings[0],
            self.local_s2.memory.unsqueeze(0).expand(x1.size(0), -1, -1)
                + self.scale_embeddings[1],
            self.local_s3.memory.unsqueeze(0).expand(x1.size(0), -1, -1)
                + self.scale_embeddings[2],
            summaries[0].unsqueeze(1) + self.scale_embeddings[0],
            summaries[1].unsqueeze(1) + self.scale_embeddings[1],
            summaries[2].unsqueeze(1) + self.scale_embeddings[2],
        ], dim=1)

        # The global slots aggregate all three local scales for this video.
        global_context = self.global_memory(local_tokens)

        # Broadcast the shared global context back to each scale.
        z1 = self.global_reader(z1, global_context, len1)
        z2 = self.global_reader(z2, global_context, len2)
        z3 = self.global_reader(z3, global_context, len3)
        return z1, z2, z3
