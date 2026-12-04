import math
from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

# Recorded in checkpoints; v0 (before this marker) trained the basis as well.
CODEBOOK_PARAMETERIZATION = "simvq_frozen_basis_v1"


class SimVQCodebook(nn.Module):
    """SimVQ codebook: frozen basis B, learnable linear map W, codes = W(B).

    Following SimVQ (Zhu et al., ICCV 2025), the basis is a buffer and never
    receives gradients; optimizing W moves every code jointly instead of only
    the nearest selected codes. The basis may be data-initialized (k-means)
    before training and is then held fixed.
    """

    def __init__(
        self,
        codebook_size: int,
        hidden_dim: int,
        assignment_temperature: float = 0.1,
    ):
        super().__init__()
        self.codebook_size = codebook_size
        self.hidden_dim = hidden_dim
        self.assignment_temperature = assignment_temperature

        # Buffer keeps the "codebook" state_dict key while excluding it from
        # parameters(), so no optimizer can update the basis.
        self.register_buffer(
            "codebook", torch.randn(codebook_size, hidden_dim) / math.sqrt(hidden_dim)
        )
        self.reparam = nn.Linear(hidden_dim, hidden_dim, bias=False)
        nn.init.eye_(self.reparam.weight)

    def effective_codebook(self) -> torch.Tensor:
        return self.reparam(self.codebook)

    def forward(self, residual: torch.Tensor) -> Dict[str, torch.Tensor]:
        original_shape = residual.shape
        flat = residual.reshape(-1, original_shape[-1])
        codebook = self.effective_codebook()

        distances = (
            flat.pow(2).sum(dim=1, keepdim=True)
            + codebook.pow(2).sum(dim=1).unsqueeze(0)
            - 2.0 * flat @ codebook.t()
        )
        distances = distances.clamp_min(0.0)

        indices = distances.argmin(dim=1)
        quantized = F.embedding(indices, codebook).reshape(original_shape)

        soft_assign = F.softmax(-distances / max(self.assignment_temperature, 1e-6), dim=1)
        usage = soft_assign.mean(dim=0)
        entropy = -(usage * (usage + 1e-8).log()).sum()
        usage_loss = 1.0 - entropy / math.log(self.codebook_size)
        perplexity = torch.exp(entropy)

        codebook_loss = F.mse_loss(quantized, residual.detach())
        commitment_loss = F.mse_loss(residual, quantized.detach())

        return {
            "quantized": quantized,
            "indices": indices.reshape(original_shape[:-1]),
            "codebook_loss": codebook_loss,
            "commitment_loss": commitment_loss,
            "usage_loss": usage_loss,
            "perplexity": perplexity.detach(),
            "hard_usage": indices.detach(),
        }


class RVQSimVQ(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        num_stages: int = 4,
        codebook_size: int = 256,
        assignment_temperature: float = 0.1,
    ):
        super().__init__()
        if num_stages <= 0:
            raise ValueError("num_stages must be positive")
        if codebook_size <= 1:
            raise ValueError("codebook_size must be greater than 1")

        self.hidden_dim = hidden_dim
        self.num_stages = num_stages
        self.codebook_size = codebook_size

        self.stages = nn.ModuleList([
            SimVQCodebook(
                codebook_size=codebook_size,
                hidden_dim=hidden_dim,
                assignment_temperature=assignment_temperature,
            )
            for _ in range(num_stages)
        ])

    @property
    def bits_per_unit(self) -> float:
        return self.num_stages * math.log2(self.codebook_size)

    def forward(
        self,
        units: torch.Tensor,
        max_stages: Optional[int] = None,
    ) -> Dict[str, torch.Tensor]:
        if units.size(-1) != self.hidden_dim:
            raise ValueError(f"Expected last dim={self.hidden_dim}, got {units.size(-1)}")

        active_stages = self._resolve_active_stages(max_stages)
        residual = units
        quantized_sum = torch.zeros_like(units)

        all_indices = []
        all_stage_quantized = []
        stage_quantized_st = []
        codebook_losses = []
        commitment_losses = []
        usage_losses = []
        perplexities = []

        for stage in self.stages[:active_stages]:
            stage_out = stage(residual)
            stage_quantized = stage_out["quantized"]
            stage_quantized_for_loss = residual + (stage_quantized - residual).detach()

            quantized_sum = quantized_sum + stage_quantized
            residual = residual - stage_quantized.detach()

            all_indices.append(stage_out["indices"])
            all_stage_quantized.append(stage_quantized)
            stage_quantized_st.append(stage_quantized_for_loss)
            codebook_losses.append(stage_out["codebook_loss"])
            commitment_losses.append(stage_out["commitment_loss"])
            usage_losses.append(stage_out["usage_loss"])
            perplexities.append(stage_out["perplexity"])

        quantized_st = torch.stack(stage_quantized_st, dim=0).sum(dim=0)

        return {
            "quantized": quantized_sum,
            "quantized_st": quantized_st,
            "indices": torch.stack(all_indices, dim=-1),
            "stage_quantized": torch.stack(all_stage_quantized, dim=-2),
            "residual": residual,
            "losses": {
                "codebook": torch.stack(codebook_losses).mean(),
                "commitment": torch.stack(commitment_losses).mean(),
                "usage": torch.stack(usage_losses).mean(),
                "quantization": F.mse_loss(quantized_sum, units.detach()),
            },
            "stats": {
                "perplexity": torch.stack(perplexities).mean(),
                "bits_per_unit": torch.tensor(active_stages * math.log2(self.codebook_size), device=units.device),
                "active_stages": torch.tensor(active_stages, device=units.device),
            },
        }

    @torch.no_grad()
    def encode(self, units: torch.Tensor, max_stages: Optional[int] = None) -> torch.Tensor:
        return self.forward(units, max_stages=max_stages)["indices"]

    def decode_indices(
        self,
        indices: torch.Tensor,
        stage_mask: Optional[torch.Tensor] = None,
        max_stages: Optional[int] = None,
    ) -> torch.Tensor:
        active_stages = self._resolve_active_stages(max_stages)
        if indices.size(-1) < active_stages:
            raise ValueError(f"indices only has {indices.size(-1)} stages, need {active_stages}")

        decoded = None
        for stage_id in range(active_stages):
            stage_indices = indices[..., stage_id]
            codebook = self.stages[stage_id].effective_codebook()
            stage_quantized = F.embedding(stage_indices, codebook)

            if stage_mask is not None:
                mask = stage_mask[..., stage_id].to(stage_quantized.dtype).unsqueeze(-1)
                stage_quantized = stage_quantized * mask

            decoded = stage_quantized if decoded is None else decoded + stage_quantized

        return decoded

    def _resolve_active_stages(self, max_stages: Optional[int]) -> int:
        if max_stages is None:
            return self.num_stages
        if max_stages <= 0 or max_stages > self.num_stages:
            raise ValueError(f"max_stages must be in [1, {self.num_stages}]")
        return max_stages