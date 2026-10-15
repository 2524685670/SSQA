"""Counterfactual, cross-modal semantic-importance prediction.

This module implements the importance definition in ``26-7-9.md`` without
assuming that a semantic-unit slot has a persistent meaning.  A score is the
predicted *marginal task utility of the next legal RVQ stage*, not an attention
weight.  The task score is combined with calibrated channel and recovery
probabilities only when making a protection decision.
"""

from __future__ import annotations

from typing import Dict, Optional, Union

import torch
import torch.nn as nn
import torch.nn.functional as F


Modality = Union[int, str, torch.Tensor]


def modality_ids(modality: Modality, batch_size: int, device: torch.device) -> torch.Tensor:
    """Return one image/text id per batch item (image=0, text=1)."""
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
        raise ValueError("tensor modality must contain one id in {0, 1} per sample")
    return result


def cross_modal_recovery_proxy(
    units: torch.Tensor,
    partner_units: torch.Tensor,
    temperature: float = 0.15,
) -> torch.Tensor:
    """A bounded matching proxy for ``P_rec`` before decoder calibration.

    It is deliberately exposed as a proxy: production experiments should
    replace it with the empirical recovery-success calibration produced by the
    cross-modal correction module.  It uses the best aligned partner rather
    than mean similarity, matching the plan's mutual-nearest-anchor idea.
    """
    if units.ndim != 3 or partner_units.ndim != 3:
        raise ValueError("units and partner_units must be [batch, units, dim]")
    if units.shape[0] != partner_units.shape[0] or units.shape[-1] != partner_units.shape[-1]:
        raise ValueError("unit sets must share batch size and hidden dimension")
    if temperature <= 0:
        raise ValueError("temperature must be positive")
    similarity = F.normalize(units, dim=-1) @ F.normalize(partner_units, dim=-1).transpose(1, 2)
    # Soft maximum is stable when several anchors support the same unit.
    anchor_score = temperature * torch.logsumexp(similarity / temperature, dim=-1)
    return ((anchor_score.clamp(-1.0, 1.0) + 1.0) * 0.5).clamp(0.0, 1.0)


def _probability(
    value: Union[float, torch.Tensor], reference: torch.Tensor, name: str
) -> torch.Tensor:
    result = torch.as_tensor(value, dtype=reference.dtype, device=reference.device)
    try:
        result = torch.broadcast_to(result, reference.shape)
    except RuntimeError as error:
        raise ValueError(f"{name} must be scalar or broadcastable to [batch, units]") from error
    if not bool(torch.isfinite(result).all()) or bool(((result < 0) | (result > 1)).any()):
        raise ValueError(f"{name} must be finite and in [0, 1]")
    return result


def masked_huber_loss(
    prediction: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor, delta: float = 0.1
) -> torch.Tensor:
    """Regression loss for normalized counterfactual stage-utility labels."""
    valid = valid_mask.to(device=prediction.device, dtype=torch.bool)
    if prediction.shape != target.shape or valid.shape != prediction.shape:
        raise ValueError("prediction, target, and valid_mask must have identical shapes")
    return F.huber_loss(prediction[valid], target[valid], delta=delta) if bool(valid.any()) else prediction.sum() * 0.0


def listwise_kl_loss(
    logits: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor, temperature: float = 0.2
) -> torch.Tensor:
    """Match the teacher's within-sample stage ranking distribution."""
    if logits.shape != target.shape or valid_mask.shape != logits.shape:
        raise ValueError("logits, target, and valid_mask must have identical shapes")
    mask = valid_mask.to(device=logits.device, dtype=torch.bool).flatten(1)
    rows = mask.any(dim=1)
    if not bool(rows.any()):
        return logits.sum() * 0.0
    predicted, teacher, row_mask = logits.flatten(1)[rows], target.flatten(1)[rows], mask[rows]
    floor = torch.finfo(logits.dtype).min
    predicted_log_prob = F.log_softmax(predicted.masked_fill(~row_mask, floor) / max(temperature, 1e-6), dim=-1)
    teacher_prob = F.softmax(teacher.masked_fill(~row_mask, floor) / max(temperature, 1e-6), dim=-1)
    return F.kl_div(predicted_log_prob, teacher_prob, reduction="none").masked_fill(~row_mask, 0.0).sum(dim=-1).mean()


def pairwise_ranking_loss(
    logits: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor, min_delta: float = 1e-4
) -> torch.Tensor:
    """Ignore ties while enforcing the teacher's stage ordering."""
    if logits.shape != target.shape or valid_mask.shape != logits.shape:
        raise ValueError("logits, target, and valid_mask must have identical shapes")
    predicted, teacher = logits.flatten(1), target.flatten(1)
    valid = valid_mask.to(device=logits.device, dtype=torch.bool).flatten(1)
    teacher_delta = teacher.unsqueeze(2) - teacher.unsqueeze(1)
    pairs = valid.unsqueeze(2) & valid.unsqueeze(1) & (teacher_delta.abs() > min_delta)
    if not bool(pairs.any()):
        return logits.sum() * 0.0
    predicted_delta = predicted.unsqueeze(2) - predicted.unsqueeze(1)
    return F.softplus(-teacher_delta.sign()[pairs] * predicted_delta[pairs]).mean()


def ranking_metrics(
    prediction: torch.Tensor, target: torch.Tensor, valid_mask: torch.Tensor, top_k: int = 4
) -> Dict[str, torch.Tensor]:
    """Per-sample rank agreement, including truncated NDCG@K and Top-K overlap."""
    if prediction.shape != target.shape or valid_mask.shape != prediction.shape:
        raise ValueError("prediction, target, and valid_mask must have identical shapes")
    values = []
    for predicted, teacher, valid in zip(prediction.flatten(1), target.flatten(1), valid_mask.flatten(1).bool()):
        if not bool(valid.any()):
            continue
        predicted, teacher = predicted[valid], teacher[valid]
        predicted_rank, teacher_rank = predicted.argsort().argsort().float(), teacher.argsort().argsort().float()
        centered_predicted, centered_teacher = predicted_rank - predicted_rank.mean(), teacher_rank - teacher_rank.mean()
        spearman = F.cosine_similarity(centered_predicted[None], centered_teacher[None]).squeeze(0)
        relevance = (teacher - teacher.min()) / (teacher.max() - teacher.min()).clamp_min(1e-8)
        k = min(max(1, top_k), predicted.numel())
        order = predicted.argsort(descending=True)[:k]
        gain = relevance[order]
        discount = torch.log2(torch.arange(2, k + 2, device=gain.device, dtype=gain.dtype))
        dcg = ((2.0 ** gain - 1.0) / discount).sum()
        ideal = relevance.sort(descending=True).values[:k]
        ndcg = dcg / ((2.0 ** ideal - 1.0).div(discount).sum().clamp_min(1e-8))
        overlap = len(set(predicted.topk(k).indices.tolist()) & set(teacher.topk(k).indices.tolist())) / k
        values.append(torch.stack((spearman, ndcg, prediction.new_tensor(overlap))))
    if not values:
        zero = prediction.new_tensor(0.0)
        return {"spearman": zero, "ndcg": zero, "topk_overlap": zero, "valid_rate": zero}
    result = torch.stack(values)
    return {
        "spearman": result[:, 0].mean(),
        "ndcg": result[:, 1].mean(),
        "topk_overlap": result[:, 2].mean(),
        "valid_rate": prediction.new_tensor(len(values) / prediction.shape[0]),
    }


class CounterfactualStageImportance(nn.Module):
    """Cross-modal, prefix-conditioned predictor of next-stage task gain.

    There are no unit-index embeddings.  Reordering ``units`` therefore only
    reorders the returned per-unit scores; reordering the partner set leaves
    scores unchanged.  This is essential for the project's content-driven
    semantic set aggregator.
    """

    def __init__(
        self,
        hidden_dim: int,
        num_stages: int,
        model_dim: int = 192,
        num_heads: int = 6,
        num_layers: int = 2,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        if hidden_dim <= 0 or num_stages <= 1 or model_dim <= 0:
            raise ValueError("hidden_dim/model_dim must be positive and num_stages must exceed one")
        if model_dim % num_heads != 0 or num_layers <= 0:
            raise ValueError("model_dim must divide num_heads and num_layers must be positive")
        self.hidden_dim = hidden_dim
        self.num_stages = num_stages
        self.model_dim = model_dim

        self.unit_projection = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, model_dim))
        self.current_projection = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, model_dim))
        self.candidate_projection = nn.Sequential(nn.LayerNorm(hidden_dim), nn.Linear(hidden_dim, model_dim))
        self.global_projection = nn.Sequential(nn.LayerNorm(4 * hidden_dim), nn.Linear(4 * hidden_dim, model_dim))
        self.modality_embedding = nn.Embedding(2, model_dim)
        self.prefix_embedding = nn.Embedding(num_stages + 1, model_dim)
        self.channel_projection = nn.Sequential(
            nn.Linear(4, model_dim), nn.GELU(), nn.Linear(model_dim, model_dim)
        )
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=4 * model_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.own_set_encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=num_layers, norm=nn.LayerNorm(model_dim)
        )
        partner_layer = nn.TransformerEncoderLayer(
            d_model=model_dim,
            nhead=num_heads,
            dim_feedforward=4 * model_dim,
            dropout=dropout,
            activation="gelu",
            batch_first=True,
            norm_first=True,
        )
        self.partner_set_encoder = nn.TransformerEncoder(
            partner_layer, num_layers=num_layers, norm=nn.LayerNorm(model_dim)
        )
        self.cross_attention = nn.MultiheadAttention(
            model_dim, num_heads, dropout=dropout, batch_first=True
        )
        self.cross_norm = nn.LayerNorm(model_dim)
        self.stage_head = nn.Sequential(
            nn.LayerNorm(7 * model_dim),
            nn.Linear(7 * model_dim, 2 * model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * model_dim, 1),
        )
        self.drop_head = nn.Sequential(
            nn.LayerNorm(7 * model_dim),
            nn.Linear(7 * model_dim, 2 * model_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(2 * model_dim, 1),
        )

    def forward(
        self,
        units: torch.Tensor,
        partner_units: torch.Tensor,
        global_feature: torch.Tensor,
        partner_global: torch.Tensor,
        modality: Modality,
        stage_counts: torch.Tensor,
        partner_stage_counts: Optional[torch.Tensor] = None,
        remaining_packets: Optional[torch.Tensor] = None,
        budget_ratio: Optional[torch.Tensor] = None,
        error_probability: Union[float, torch.Tensor] = 0.0,
        recovery_probability: Optional[Union[float, torch.Tensor]] = None,
        current_units: Optional[torch.Tensor] = None,
        next_stage_vectors: Optional[torch.Tensor] = None,
        partner_current_units: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if units.ndim != 3 or partner_units.ndim != 3 or units.shape[-1] != self.hidden_dim:
            raise ValueError(f"units must be [batch, units, {self.hidden_dim}]")
        if partner_units.shape[0] != units.shape[0] or partner_units.shape[-1] != self.hidden_dim:
            raise ValueError("partner_units must match batch size and hidden dimension")
        batch, unit_count, _ = units.shape
        if global_feature.shape != (batch, self.hidden_dim) or partner_global.shape != (batch, self.hidden_dim):
            raise ValueError("global_feature and partner_global must be [batch, hidden_dim]")
        if stage_counts.shape != (batch, unit_count) or stage_counts.is_floating_point():
            raise ValueError("stage_counts must be integer [batch, units]")
        if bool(((stage_counts < 0) | (stage_counts > self.num_stages)).any()):
            raise ValueError("stage_counts must lie in [0, num_stages]")
        if current_units is None:
            current_units = torch.zeros_like(units)
        if next_stage_vectors is None:
            next_stage_vectors = torch.zeros_like(units)
        if current_units.shape != units.shape or next_stage_vectors.shape != units.shape:
            raise ValueError("current_units and next_stage_vectors must match units")
        if partner_current_units is None:
            partner_current_units = torch.zeros_like(partner_units)
        if partner_current_units.shape != partner_units.shape:
            raise ValueError("partner_current_units must match partner_units")
        if partner_stage_counts is None:
            partner_stage_counts = torch.zeros(
                partner_units.shape[:2], dtype=torch.long, device=units.device
            )
        if partner_stage_counts.shape != partner_units.shape[:2] or partner_stage_counts.is_floating_point():
            raise ValueError("partner_stage_counts must be integer [batch, partner_units]")
        if bool(((partner_stage_counts < 0) | (partner_stage_counts > self.num_stages)).any()):
            raise ValueError("partner_stage_counts must lie in [0, num_stages]")
        ids = modality_ids(modality, batch, units.device)
        error = _probability(error_probability, units[..., 0], "error_probability")
        recovery = (
            cross_modal_recovery_proxy(units, partner_units)
            if recovery_probability is None
            else _probability(recovery_probability, units[..., 0], "recovery_probability")
        )
        if remaining_packets is None:
            remaining = (unit_count * self.num_stages - stage_counts.sum(dim=1)).to(units.dtype)
        else:
            remaining = remaining_packets.to(units.device, units.dtype).reshape(-1)
            if remaining.numel() != batch or bool((remaining < 0).any()):
                raise ValueError("remaining_packets must be a non-negative [batch] vector")
        if budget_ratio is None:
            ratio = remaining.new_ones(batch)
        else:
            ratio = budget_ratio.to(units.device, units.dtype).reshape(-1)
            if ratio.numel() != batch or bool(((ratio <= 0) | (ratio > 1)).any()):
                raise ValueError("budget_ratio must be a [batch] vector in (0, 1]")

        own_base = self.unit_projection(units)
        current_base = self.current_projection(current_units)
        candidate_base = self.candidate_projection(next_stage_vectors)
        partner_base = self.unit_projection(partner_units)
        partner_current_base = self.current_projection(partner_current_units)
        pair_global = torch.cat(
            (global_feature, partner_global, global_feature * partner_global, global_feature - partner_global), dim=-1
        )
        global_context = self.global_projection(pair_global).unsqueeze(1)
        capacity = float(unit_count * self.num_stages)
        channel_context = self.channel_projection(
            torch.stack((error, recovery, remaining[:, None].expand_as(error) / capacity, ratio[:, None].expand_as(error)), dim=-1)
        )
        own_encoded = self.own_set_encoder(
            own_base + current_base + candidate_base + global_context + self.modality_embedding(ids).unsqueeze(1)
            + self.prefix_embedding(stage_counts) + channel_context
        )
        partner_encoded = self.partner_set_encoder(
            partner_base + partner_current_base + global_context + self.prefix_embedding(partner_stage_counts)
        )
        attended, _ = self.cross_attention(own_encoded, partner_encoded, partner_encoded, need_weights=False)
        encoded = self.cross_norm(own_encoded + attended)
        partner_summary = partner_encoded.mean(dim=1, keepdim=True).expand(-1, unit_count, -1)
        own_summary = encoded.mean(dim=1, keepdim=True).expand(-1, unit_count, -1)
        head_input = torch.cat(
            (
                encoded,
                own_base,
                current_base,
                candidate_base,
                global_context.expand_as(encoded),
                partner_summary,
                encoded - own_summary,
            ),
            dim=-1,
        )
        logits = self.stage_head(head_input).squeeze(-1)
        drop_logits = self.drop_head(head_input).squeeze(-1)
        task_gain = F.softplus(logits)
        drop_importance = F.softplus(drop_logits)
        # A clean-channel task score is kept so low-error operating points do
        # not collapse to arbitrary tie-breaking.  The other term is exactly
        # the plan's expected unrecovered task loss, pi = DeltaL*Perr*(1-Prec).
        residual_risk = task_gain * error * (1.0 - recovery)
        decision_score = logits + 0.1 * drop_importance * error * (1.0 - recovery)
        legal_mask = stage_counts < self.num_stages
        return {
            "stage_logits": logits,
            "drop_logits": drop_logits,
            "task_gain": task_gain,
            "drop_importance": drop_importance,
            "recovery_probability": recovery,
            "error_probability": error,
            "residual_risk": residual_risk,
            "decision_score": decision_score,
            "legal_mask": legal_mask,
        }


@torch.no_grad()
def allocate_prefix_budget(
    predictor: CounterfactualStageImportance,
    units: torch.Tensor,
    partner_units: torch.Tensor,
    global_feature: torch.Tensor,
    partner_global: torch.Tensor,
    modality: Modality,
    budget_ratio: float,
    min_stages: int = 1,
    error_probability: Union[float, torch.Tensor] = 0.0,
    recovery_probability: Optional[Union[float, torch.Tensor]] = None,
    stage_vectors: Optional[torch.Tensor] = None,
    partner_stage_vectors: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    """Greedily allocate an exact, prefix-valid RVQ packet budget.

    Scores are recomputed after every selected stage, so diminishing RVQ
    returns are conditioned on the prefix currently allocated to that unit.
    """
    if not 0 <= min_stages <= predictor.num_stages or not 0 < budget_ratio <= 1:
        raise ValueError("invalid minimum prefix or budget ratio")
    batch, unit_count, _ = units.shape
    total = round(unit_count * predictor.num_stages * budget_ratio)
    total = max(unit_count * min_stages, min(unit_count * predictor.num_stages, total))
    counts = torch.full((batch, unit_count), min_stages, dtype=torch.long, device=units.device)
    last = None
    while bool((counts.sum(dim=1) < total).any()):
        remaining = total - counts.sum(dim=1)
        current = decode_prefix_vectors(stage_vectors, counts) if stage_vectors is not None else None
        next_vectors = gather_next_stage_vectors(stage_vectors, counts) if stage_vectors is not None else None
        partner_counts = torch.full(
            partner_units.shape[:2], min_stages, dtype=torch.long, device=units.device
        )
        partner_current = (
            decode_prefix_vectors(partner_stage_vectors, partner_counts)
            if partner_stage_vectors is not None else None
        )
        result = predictor(
            units, partner_units, global_feature, partner_global, modality, counts,
            partner_stage_counts=partner_counts,
            remaining_packets=remaining.to(units.dtype),
            budget_ratio=units.new_full((batch,), budget_ratio),
            error_probability=error_probability,
            recovery_probability=recovery_probability,
            current_units=current,
            next_stage_vectors=next_vectors,
            partner_current_units=partner_current,
        )
        score = result["decision_score"].masked_fill(~result["legal_mask"], -torch.inf)
        active = remaining > 0
        action = score.argmax(dim=1)
        if not bool(torch.isfinite(score[active].gather(1, action[active, None])).all()):
            raise RuntimeError("no legal RVQ stage remains for active allocation")
        counts[active, action[active]] += 1
        last = result
    stages = torch.arange(predictor.num_stages, device=units.device).view(1, 1, -1)
    allocation = stages < counts.unsqueeze(-1)
    return {"stage_counts": counts, "allocation": allocation, "last_prediction": last}


def decode_prefix_vectors(stage_vectors: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Decode independently allocated RVQ prefixes."""
    if stage_vectors.ndim != 4 or counts.shape != stage_vectors.shape[:2]:
        raise ValueError("stage_vectors must be [batch, units, stages, dim]")
    stages = torch.arange(stage_vectors.size(2), device=stage_vectors.device).view(1, 1, -1)
    mask = stages < counts.unsqueeze(-1)
    return (stage_vectors * mask.unsqueeze(-1)).sum(dim=2)


def gather_next_stage_vectors(stage_vectors: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Return the next legal RVQ contribution for every unit, or zero if complete."""
    if stage_vectors.ndim != 4 or counts.shape != stage_vectors.shape[:2]:
        raise ValueError("stage_vectors must be [batch, units, stages, dim]")
    stages = stage_vectors.size(2)
    index = counts.clamp_max(stages - 1)[..., None, None].expand(-1, -1, 1, stage_vectors.size(-1))
    result = stage_vectors.gather(2, index).squeeze(2)
    return result * (counts < stages).unsqueeze(-1)


@torch.no_grad()
def allocate_joint_prefix_budget(
    predictor: CounterfactualStageImportance,
    image_units: torch.Tensor,
    text_units: torch.Tensor,
    image_global: torch.Tensor,
    text_global: torch.Tensor,
    image_stage_vectors: torch.Tensor,
    text_stage_vectors: torch.Tensor,
    budget_ratio: float,
    min_stages: int = 1,
    error_probability: Union[float, torch.Tensor] = 0.0,
) -> Dict[str, torch.Tensor]:
    """Allocate one shared packet budget over image and text next-stage actions."""
    if image_units.shape[:2] != text_units.shape[:2]:
        raise ValueError("joint allocation requires equal image/text unit counts")
    if not 0 <= min_stages <= predictor.num_stages or not 0 < budget_ratio <= 1:
        raise ValueError("invalid minimum prefix or budget ratio")
    batch, units = image_units.shape[:2]
    capacity = 2 * units * predictor.num_stages
    total = max(2 * units * min_stages, min(capacity, round(capacity * budget_ratio)))
    image_counts = torch.full((batch, units), min_stages, dtype=torch.long, device=image_units.device)
    text_counts = torch.full_like(image_counts, min_stages)
    last = None
    while bool((image_counts.sum(1) + text_counts.sum(1) < total).any()):
        remaining = total - image_counts.sum(1) - text_counts.sum(1)
        image_current = decode_prefix_vectors(image_stage_vectors, image_counts)
        text_current = decode_prefix_vectors(text_stage_vectors, text_counts)
        common = {
            "remaining_packets": remaining.to(image_units.dtype),
            "budget_ratio": image_units.new_full((batch,), budget_ratio),
            "error_probability": error_probability,
        }
        image_out = predictor(
            image_units, text_units, image_global, text_global, "image", image_counts,
            partner_stage_counts=text_counts,
            current_units=image_current,
            next_stage_vectors=gather_next_stage_vectors(image_stage_vectors, image_counts),
            partner_current_units=text_current,
            **common,
        )
        text_out = predictor(
            text_units, image_units, text_global, image_global, "text", text_counts,
            partner_stage_counts=image_counts,
            current_units=text_current,
            next_stage_vectors=gather_next_stage_vectors(text_stage_vectors, text_counts),
            partner_current_units=image_current,
            **common,
        )
        scores = torch.cat((image_out["decision_score"], text_out["decision_score"]), dim=1)
        legal = torch.cat((image_out["legal_mask"], text_out["legal_mask"]), dim=1)
        scores = scores.masked_fill(~legal, -torch.inf)
        action = scores.argmax(1)
        active = remaining > 0
        rows = torch.arange(batch, device=image_units.device)[active]
        chosen = action[active]
        image_action = chosen < units
        image_counts[rows[image_action], chosen[image_action]] += 1
        text_counts[rows[~image_action], chosen[~image_action] - units] += 1
        last = {"image": image_out, "text": text_out}
    stages = torch.arange(predictor.num_stages, device=image_units.device).view(1, 1, -1)
    return {
        "image_stage_counts": image_counts,
        "text_stage_counts": text_counts,
        "image_allocation": stages < image_counts.unsqueeze(-1),
        "text_allocation": stages < text_counts.unsqueeze(-1),
        "last_prediction": last,
    }
