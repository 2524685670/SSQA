from __future__ import annotations

import math
from typing import Dict, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F

Modality = Union[int, str, torch.Tensor]


def modality_ids(modality: Modality, batch_size: int, device: torch.device) -> torch.Tensor:
    if isinstance(modality, str):
        if modality not in {"image", "text"}:
            raise ValueError("modality must be 'image' or 'text'")
        return torch.full((batch_size,), int(modality == "text"), device=device, dtype=torch.long)
    if isinstance(modality, int):
        if modality not in {0, 1}:
            raise ValueError("modality id must be 0 or 1")
        return torch.full((batch_size,), modality, device=device, dtype=torch.long)
    result = modality.to(device=device, dtype=torch.long).reshape(-1)
    if result.numel() != batch_size or bool(((result < 0) | (result > 1)).any()):
        raise ValueError("tensor modality must contain one id in {0,1} per sample")
    return result


class StageImportancePredictor(nn.Module):
    """Permutation-equivariant task-utility predictor used before quantization."""

    def __init__(
        self,
        hidden_dim: int,
        num_stages: int,
        model_dim: int = 256,
        num_heads: int = 8,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if model_dim % num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        self.hidden_dim = hidden_dim
        self.num_stages = num_stages
        self.model_dim = model_dim

        self.unit_projection = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, model_dim))
        self.global_projection = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, model_dim))
        self.modality_embedding = nn.Embedding(2, model_dim)
        layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=4 * model_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.context = nn.TransformerEncoder(layer, num_layers=num_layers, norm=nn.LayerNorm(model_dim))
        self.stage_embedding = nn.Parameter(torch.randn(num_stages, model_dim) / math.sqrt(model_dim))
        self.stage_head = nn.Sequential(
            nn.LayerNorm(4 * model_dim),
            nn.Linear(4 * model_dim, 2 * model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * model_dim, 1),
        )

    def forward(
        self,
        units: torch.Tensor,
        global_feature: torch.Tensor,
        modality: Modality,
    ) -> Dict[str, torch.Tensor]:
        if units.ndim != 3 or units.shape[-1] != self.hidden_dim:
            raise ValueError(f"units must be [batch, units, {self.hidden_dim}]")
        if global_feature.shape != (units.shape[0], self.hidden_dim):
            raise ValueError("global_feature must be [batch, hidden_dim]")

        ids = modality_ids(modality, units.shape[0], units.device)
        local = self.unit_projection(units)
        global_context = self.global_projection(global_feature).unsqueeze(1)
        encoded = self.context(local + global_context + self.modality_embedding(ids).unsqueeze(1))
        pooled = encoded.mean(dim=1, keepdim=True)

        unit_context = torch.cat(
            [encoded, local, global_context.expand_as(encoded), encoded - pooled], dim=-1
        )
        stage_context = unit_context.unsqueeze(2).expand(-1, -1, self.num_stages, -1)
        stage = self.stage_embedding.view(1, 1, self.num_stages, self.model_dim)
        stage_context = stage_context.clone()
        stage_context[..., : self.model_dim] = stage_context[..., : self.model_dim] + stage
        logits = self.stage_head(stage_context).squeeze(-1)
        utility = F.softplus(logits)
        normalized = utility / utility.flatten(1).sum(dim=1, keepdim=True).clamp_min(1e-8).view(-1, 1, 1)
        return {
            "stage_logits": logits,
            "stage_utility": utility,
            "normalized_stage_utility": normalized,
            "unit_importance": utility.sum(dim=-1),
        }


def risk_priority(
    task_utility: torch.Tensor,
    error_probability: Union[float, torch.Tensor],
    recovery_probability: Union[float, torch.Tensor] = 0.0,
) -> torch.Tensor:
    error = torch.as_tensor(error_probability, dtype=task_utility.dtype, device=task_utility.device)
    recovery = torch.as_tensor(recovery_probability, dtype=task_utility.dtype, device=task_utility.device)
    if bool(((error < 0) | (error > 1)).any()) or bool(((recovery < 0) | (recovery > 1)).any()):
        raise ValueError("probabilities must be in [0,1]")
    return task_utility.clamp_min(0.0) * error * (1.0 - recovery)


def resolve_packet_budget(
    num_units: int,
    num_stages: int,
    budget_ratio: float,
    min_stages: int = 1,
) -> int:
    if not 0 <= min_stages <= num_stages:
        raise ValueError("min_stages must be in [0, num_stages]")
    if not 0 < budget_ratio <= 1:
        raise ValueError("budget_ratio must be in (0,1]")
    requested = round(num_units * num_stages * budget_ratio)
    return max(num_units * min_stages, min(num_units * num_stages, requested))


def counts_to_prefix_mask(counts: torch.Tensor, num_stages: int) -> torch.Tensor:
    stages = torch.arange(num_stages, device=counts.device).view(1, 1, -1)
    return stages < counts.unsqueeze(-1)


def allocate_prefix_budget(
    marginal_utility: torch.Tensor,
    budget_ratio: float,
    min_stages: int = 1,
) -> torch.Tensor:
    """Greedy precedence-constrained allocation with an exact packet budget."""
    if marginal_utility.ndim != 3:
        raise ValueError("marginal_utility must be [batch, units, stages]")
    batch, units, stages = marginal_utility.shape
    budget = resolve_packet_budget(units, stages, budget_ratio, min_stages)
    counts = torch.full((batch, units), min_stages, dtype=torch.long, device=marginal_utility.device)

    for _ in range(budget - units * min_stages):
        next_stage = counts.clamp(max=stages - 1)
        candidates = marginal_utility.gather(2, next_stage.unsqueeze(-1)).squeeze(-1)
        candidates = candidates.masked_fill(counts >= stages, -torch.inf)
        selected = candidates.argmax(dim=1, keepdim=True)
        counts.scatter_add_(1, selected, torch.ones_like(selected))
    return counts_to_prefix_mask(counts, stages)


def allocate_uniform_budget(
    batch_size: int,
    num_units: int,
    num_stages: int,
    budget_ratio: float,
    min_stages: int,
    device: torch.device,
) -> torch.Tensor:
    budget = resolve_packet_budget(num_units, num_stages, budget_ratio, min_stages)
    base, remainder = divmod(budget, num_units)
    counts = torch.full((batch_size, num_units), base, dtype=torch.long, device=device)
    if remainder:
        offset = torch.arange(batch_size, device=device).unsqueeze(1)
        unit = torch.arange(num_units, device=device).unsqueeze(0)
        counts += (((unit - offset) % num_units) < remainder).to(torch.long)
    return counts_to_prefix_mask(counts.clamp_max(num_stages), num_stages)


def allocate_random_budget(
    batch_size: int,
    num_units: int,
    num_stages: int,
    budget_ratio: float,
    min_stages: int,
    device: torch.device,
    generator: Optional[torch.Generator] = None,
) -> torch.Tensor:
    random_utility = torch.rand(
        batch_size, num_units, num_stages, device=device, generator=generator
    )
    return allocate_prefix_budget(random_utility, budget_ratio, min_stages)


def average_bits(mask: torch.Tensor, codebook_size: int) -> torch.Tensor:
    return mask.to(torch.float32).sum(dim=(1, 2)).mean() * math.log2(codebook_size)