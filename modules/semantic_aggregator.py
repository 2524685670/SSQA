from typing import Optional, Tuple

import torch
import torch.nn as nn


class ContentDrivenSemanticSetAggregator(nn.Module):
    """从当前样本 token 中构造固定容量、无持久单元身份的语义集合。"""

    def __init__(
        self,
        hidden_dim: int,
        num_units: int = 8,
        num_heads: int = 8,
        dropout: float = 0.1,
        num_layers: int = 1,
        use_ffn: bool = True,
        assignment_temperature: float = 0.7,
    ):
        super().__init__()
        if hidden_dim % num_heads != 0:
            raise ValueError("hidden_dim must be divisible by num_heads")
        if num_units <= 0:
            raise ValueError("num_units must be positive")
        if num_layers <= 0:
            raise ValueError("num_layers must be positive")
        if assignment_temperature <= 0.0:
            raise ValueError("assignment_temperature must be positive")

        self.hidden_dim = hidden_dim
        self.num_units = num_units
        self.num_layers = num_layers

        # 该投影只定义内容距离，不保存任何按单元编号区分的参数。
        self.seed_norm = nn.LayerNorm(hidden_dim)
        self.seed_proj = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.layers = nn.ModuleList([
            ContentDrivenSetAggregationLayer(
                hidden_dim=hidden_dim,
                num_heads=num_heads,
                dropout=dropout,
                use_ffn=use_ffn,
                assignment_temperature=assignment_temperature,
            )
            for _ in range(num_layers)
        ])
        self.final_ln = nn.LayerNorm(hidden_dim)

    def _content_seeds(
        self,
        tokens: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor],
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        batch_size, token_count, _ = tokens.shape

        if key_padding_mask is None:
            valid = torch.ones(
                batch_size,
                token_count,
                dtype=torch.bool,
                device=tokens.device,
            )
        else:
            if key_padding_mask.shape != (batch_size, token_count):
                raise ValueError("key_padding_mask must be [batch, tokens]")
            valid = ~key_padding_mask

        valid_counts = valid.sum(dim=-1)
        if torch.any(valid_counts < 1):
            raise ValueError("every sample needs at least one valid token")

        candidates = self.seed_proj(self.seed_norm(tokens))
        normalized = torch.nn.functional.normalize(candidates, dim=-1).detach()

        # 中心选择是离散路由；梯度从后续 gather 和聚合流向被选 token，
        # 不为 argmax/FPS 保留无意义的连续计算图。
        salience = candidates.detach().square().mean(dim=-1).masked_fill(
            ~valid, -torch.inf
        )
        first_index = salience.argmax(dim=-1)
        selected_indices = [first_index]
        batch_indices = torch.arange(batch_size, device=tokens.device)
        first_center = normalized[batch_indices, first_index]
        min_distance = 1.0 - torch.einsum("btd,bd->bt", normalized, first_center)
        min_distance = min_distance.masked_fill(~valid, -torch.inf)
        min_distance.scatter_(1, first_index.unsqueeze(1), -torch.inf)

        for _ in range(1, self.num_units):
            next_index = min_distance.argmax(dim=-1)
            selected_indices.append(next_index)
            next_center = normalized[batch_indices, next_index]
            next_distance = 1.0 - torch.einsum(
                "btd,bd->bt", normalized, next_center
            )
            min_distance = torch.minimum(min_distance, next_distance)
            min_distance = min_distance.masked_fill(~valid, -torch.inf)
            selected = torch.stack(selected_indices, dim=-1)
            min_distance.scatter_(1, selected, -torch.inf)

        seed_indices = torch.stack(selected_indices, dim=-1)
        # Short-text rule: a sample with fewer valid tokens than num_units
        # reuses its FPS seeds cyclically. The repeated units are exact
        # duplicates at inference; duplicate_mask marks them so unit-pair
        # regularizers can ignore those samples. Seeds picked after the
        # valid tokens ran out are never used.
        steps = torch.arange(self.num_units, device=tokens.device)
        source = steps.unsqueeze(0) % valid_counts.unsqueeze(1)
        seed_indices = torch.gather(seed_indices, dim=1, index=source)
        duplicate_mask = steps.unsqueeze(0) >= valid_counts.unsqueeze(1)
        gather_index = seed_indices.unsqueeze(-1).expand(-1, -1, self.hidden_dim)
        seeds = torch.gather(candidates, dim=1, index=gather_index)
        return seeds, seed_indices, duplicate_mask

    def forward(
        self,
        tokens: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        return_details: bool = False,
    ):
        units, seed_indices, duplicate_mask = self._content_seeds(tokens, key_padding_mask)
        assignments = []

        for layer in self.layers:
            units, assignment = layer(
                units=units,
                tokens=tokens,
                key_padding_mask=key_padding_mask,
            )
            assignments.append(assignment)

        units = self.final_ln(units)
        if not return_details:
            return units

        return units, {
            "assignment": assignments[-1],
            "layer_assignments": torch.stack(assignments, dim=1),
            "seed_indices": seed_indices,
            "duplicate_unit_mask": duplicate_mask,
        }


class ContentDrivenSetAggregationLayer(nn.Module):
    """对单元排列等变的竞争聚合层。"""

    def __init__(
        self,
        hidden_dim: int,
        num_heads: int,
        dropout: float = 0.1,
        use_ffn: bool = True,
        ffn_mult: int = 4,
        assignment_temperature: float = 0.7,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.assignment_temperature = assignment_temperature

        self.ln_q = nn.LayerNorm(hidden_dim)
        self.ln_tok = nn.LayerNorm(hidden_dim)
        self.q_proj = nn.Linear(hidden_dim, hidden_dim)
        self.k_proj = nn.Linear(hidden_dim, hidden_dim)
        self.v_proj = nn.Linear(hidden_dim, hidden_dim)
        self.out_proj = nn.Linear(hidden_dim, hidden_dim)
        self.dropout = nn.Dropout(dropout)

        self.use_ffn = use_ffn
        if use_ffn:
            self.ffn = nn.Sequential(
                nn.LayerNorm(hidden_dim),
                nn.Linear(hidden_dim, hidden_dim * ffn_mult),
                nn.GELU(),
                nn.Dropout(dropout),
                nn.Linear(hidden_dim * ffn_mult, hidden_dim),
                nn.Dropout(dropout),
            )

    def _split_heads(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, length, _ = x.shape
        return x.view(batch_size, length, self.num_heads, self.head_dim).transpose(1, 2)

    def forward(
        self,
        units: torch.Tensor,
        tokens: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        q = self._split_heads(self.q_proj(self.ln_q(units)))
        normalized_tokens = self.ln_tok(tokens)
        k = self._split_heads(self.k_proj(normalized_tokens))
        v = self._split_heads(self.v_proj(normalized_tokens))

        logits = torch.einsum("bhud,bhtd->bhut", q, k)
        logits = logits * self.scale / self.assignment_temperature

        # 每个 token 在当前样本产生的所有单元之间竞争。
        assignment = torch.softmax(logits, dim=-2)
        if key_padding_mask is not None:
            valid_tokens = (~key_padding_mask).to(assignment.dtype).view(
                assignment.size(0), 1, 1, assignment.size(-1)
            )
            assignment = assignment * valid_tokens

        unit_mass = assignment.sum(dim=-1, keepdim=True).clamp_min(1e-6)
        pooling_weights = assignment / unit_mass
        pooled = torch.einsum("bhut,bhtd->bhud", pooling_weights, v)
        pooled = pooled.transpose(1, 2).contiguous().view(
            units.size(0), units.size(1), -1
        )

        updated = units + self.dropout(self.out_proj(pooled))
        if self.use_ffn:
            updated = updated + self.ffn(updated)

        return updated, assignment
