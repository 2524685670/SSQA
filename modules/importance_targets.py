from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn.functional as F


def build_receiver_features(
    semantic_features: Dict[str, torch.Tensor],
    image_units: torch.Tensor,
    text_units: torch.Tensor,
) -> Dict[str, torch.Tensor]:
    return {
        "image_global": semantic_features["image_global"],
        "text_global": semantic_features["text_global"],
        "image_units": image_units,
        "text_units": text_units,
    }


def validate_positive_mask(logits: torch.Tensor, positive_mask: Optional[torch.Tensor]) -> torch.Tensor:
    if logits.ndim != 2 or logits.shape[0] != logits.shape[1]:
        raise ValueError("logits must be a square [batch, batch] matrix")
    if positive_mask is None:
        return torch.eye(logits.shape[0], dtype=torch.bool, device=logits.device)
    mask = positive_mask.to(device=logits.device, dtype=torch.bool)
    if mask.shape != logits.shape:
        raise ValueError("positive_mask must have the same shape as logits")
    if not bool(mask.any(dim=1).all()) or not bool(mask.any(dim=0).all()):
        raise ValueError("every row and column must contain a positive")
    return mask


def pair_retrieval_utility(
    logits: torch.Tensor,
    positive_mask: Optional[torch.Tensor] = None,
    negative_temperature: float = 1.0,
) -> torch.Tensor:
    """Per-pair bidirectional positive-vs-negative margin.

    The value is directly tied to the retrieval decision. Larger is better.
    Multiple captions of the same image are treated as positives rather than
    accidental negatives.
    """
    mask = validate_positive_mask(logits, positive_mask)
    if logits.shape[0] == 1:
        return logits.new_zeros(1)

    temperature = max(float(negative_temperature), 1e-6)

    def directional(scores: torch.Tensor, positives: torch.Tensor) -> torch.Tensor:
        positive_score = torch.logsumexp(
            scores.masked_fill(~positives, torch.finfo(scores.dtype).min), dim=-1
        ) - positives.sum(dim=-1).to(scores.dtype).log()
        negatives = ~positives
        negative_score = temperature * torch.logsumexp(
            (scores / temperature).masked_fill(~negatives, torch.finfo(scores.dtype).min),
            dim=-1,
        )
        return positive_score - negative_score

    return 0.5 * (
        directional(logits, mask) + directional(logits.t(), mask.t())
    )


def multi_positive_contrastive_loss(
    logits: torch.Tensor,
    positive_mask: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    mask = validate_positive_mask(logits, positive_mask)

    def directional(scores: torch.Tensor, positives: torch.Tensor) -> torch.Tensor:
        positive_lse = torch.logsumexp(
            scores.masked_fill(~positives, torch.finfo(scores.dtype).min), dim=-1
        )
        return -(positive_lse - torch.logsumexp(scores, dim=-1)).mean()

    return 0.5 * (
        directional(logits, mask) + directional(logits.t(), mask.t())
    )


def prefix_decode(stage_quantized: torch.Tensor, stage_counts: torch.Tensor) -> torch.Tensor:
    if stage_quantized.ndim != 4:
        raise ValueError("stage_quantized must be [batch, units, stages, dim]")
    if stage_counts.shape != stage_quantized.shape[:2]:
        raise ValueError("stage_counts must be [batch, units]")
    stages = torch.arange(
        stage_quantized.shape[2], device=stage_quantized.device
    ).view(1, 1, -1)
    mask = stages < stage_counts.unsqueeze(-1)
    return (stage_quantized * mask.unsqueeze(-1)).sum(dim=2)


def normalize_utility_targets(
    utility: torch.Tensor,
    eps: float = 1e-8,
) -> Tuple[torch.Tensor, torch.Tensor]:
    if utility.ndim != 3:
        raise ValueError("utility must be [batch, units, stages]")
    nonnegative = utility.clamp_min(0.0)
    flat = nonnegative.flatten(1)
    low = flat.min(dim=1, keepdim=True).values
    high = flat.max(dim=1, keepdim=True).values
    spread = high - low
    normalized = ((flat - low) / spread.clamp_min(eps)).reshape_as(utility)
    valid_samples = spread.squeeze(1) > eps
    valid_mask = valid_samples[:, None, None].expand_as(utility)
    return normalized, valid_mask


@torch.inference_mode()
def estimate_stage_marginal_utility(
    receiver: torch.nn.Module,
    semantic_features: Dict[str, torch.Tensor],
    image_stage_quantized: torch.Tensor,
    text_stage_quantized: torch.Tensor,
    positive_mask: Optional[torch.Tensor] = None,
    negative_temperature: float = 1.0,
) -> Dict[str, torch.Tensor]:
    """Measure the task gain of each next RVQ stage.

    For one modality, all non-probed units stay at their full reconstruction and
    the opposite modality remains full. The probed unit is changed from prefix
    ``s`` to prefix ``s + 1``. This isolates stage-level task utility while
    preserving the real retrieval head and its batch negatives.
    """
    if image_stage_quantized.shape != text_stage_quantized.shape:
        raise ValueError("image/text stage tensors must have identical shapes")
    if image_stage_quantized.ndim != 4:
        raise ValueError("stage tensors must be [batch, units, stages, dim]")

    batch, num_units, num_stages, _ = image_stage_quantized.shape
    full_counts = torch.full(
        (batch, num_units), num_stages, dtype=torch.long, device=image_stage_quantized.device
    )
    full_image = prefix_decode(image_stage_quantized, full_counts)
    full_text = prefix_decode(text_stage_quantized, full_counts)
    mask = validate_positive_mask(
        receiver(build_receiver_features(semantic_features, full_image, full_text))["logits"],
        positive_mask,
    )

    image_gains = image_stage_quantized.new_zeros(batch, num_units, num_stages)
    text_gains = text_stage_quantized.new_zeros(batch, num_units, num_stages)

    for unit_id in range(num_units):
        previous_image_utility = None
        previous_text_utility = None
        for stage_id in range(num_stages + 1):
            counts = full_counts.clone()
            counts[:, unit_id] = stage_id
            candidate_image = prefix_decode(image_stage_quantized, counts)
            candidate_text = prefix_decode(text_stage_quantized, counts)

            image_utility = pair_retrieval_utility(
                receiver(
                    build_receiver_features(semantic_features, candidate_image, full_text)
                )["logits"],
                mask,
                negative_temperature,
            )
            text_utility = pair_retrieval_utility(
                receiver(
                    build_receiver_features(semantic_features, full_image, candidate_text)
                )["logits"],
                mask,
                negative_temperature,
            )
            if stage_id > 0:
                image_gains[:, unit_id, stage_id - 1] = (
                    image_utility - previous_image_utility
                ).clamp_min(0.0)
                text_gains[:, unit_id, stage_id - 1] = (
                    text_utility - previous_text_utility
                ).clamp_min(0.0)
            previous_image_utility = image_utility
            previous_text_utility = text_utility

    image_targets, image_valid = normalize_utility_targets(image_gains)
    text_targets, text_valid = normalize_utility_targets(text_gains)
    return {
        "image_stage_utility": image_gains,
        "text_stage_utility": text_gains,
        "image_targets": image_targets,
        "text_targets": text_targets,
        "image_valid_mask": image_valid,
        "text_valid_mask": text_valid,
        "image_unit_utility": image_gains.sum(dim=-1),
        "text_unit_utility": text_gains.sum(dim=-1),
    }


def masked_huber_loss(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    delta: float = 0.1,
) -> torch.Tensor:
    valid = valid_mask.to(torch.bool)
    if not bool(valid.any()):
        return prediction.sum() * 0.0
    return F.huber_loss(prediction[valid], target[valid], delta=delta)


def listwise_kl_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    temperature: float = 0.2,
) -> torch.Tensor:
    valid_samples = valid_mask.flatten(1).any(dim=1)
    if not bool(valid_samples.any()):
        return logits.sum() * 0.0
    pred = logits[valid_samples].flatten(1)
    truth = target[valid_samples].flatten(1)
    temperature = max(float(temperature), 1e-6)
    return F.kl_div(
        F.log_softmax(pred / temperature, dim=-1),
        F.softmax(truth / temperature, dim=-1),
        reduction="batchmean",
    )


def pairwise_ranking_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    min_delta: float = 1e-4,
) -> torch.Tensor:
    valid_samples = valid_mask.flatten(1).any(dim=1)
    if not bool(valid_samples.any()):
        return logits.sum() * 0.0
    pred = logits[valid_samples].flatten(1)
    truth = target[valid_samples].flatten(1)
    truth_delta = truth.unsqueeze(2) - truth.unsqueeze(1)
    pairs = truth_delta.abs() > min_delta
    if not bool(pairs.any()):
        return logits.sum() * 0.0
    pred_delta = pred.unsqueeze(2) - pred.unsqueeze(1)
    return F.softplus(-truth_delta.sign()[pairs] * pred_delta[pairs]).mean()


def ranking_metrics(
    prediction: torch.Tensor,
    target: torch.Tensor,
    valid_mask: torch.Tensor,
    top_k: int = 4,
) -> Dict[str, torch.Tensor]:
    valid_samples = valid_mask.flatten(1).any(dim=1)
    if not bool(valid_samples.any()):
        zero = prediction.new_tensor(0.0)
        return {"spearman": zero, "ndcg": zero, "topk_overlap": zero, "valid_rate": zero}

    pred = prediction[valid_samples].flatten(1)
    truth = target[valid_samples].flatten(1)
    pred_rank = pred.argsort(dim=1).argsort(dim=1).to(torch.float32)
    truth_rank = truth.argsort(dim=1).argsort(dim=1).to(torch.float32)
    spearman = F.cosine_similarity(
        pred_rank - pred_rank.mean(dim=1, keepdim=True),
        truth_rank - truth_rank.mean(dim=1, keepdim=True),
        dim=1,
    ).mean()

    order = pred.argsort(dim=1, descending=True)
    gains = torch.gather(truth, 1, order)
    discount = torch.log2(
        torch.arange(2, gains.shape[1] + 2, device=gains.device, dtype=gains.dtype)
    )
    dcg = ((2.0**gains - 1.0) / discount).sum(dim=1)
    ideal = truth.sort(dim=1, descending=True).values
    idcg = ((2.0**ideal - 1.0) / discount).sum(dim=1).clamp_min(1e-8)

    k = min(max(1, top_k), pred.shape[1])
    pred_top = pred.topk(k, dim=1).indices
    truth_top = truth.topk(k, dim=1).indices
    overlap = (
        pred_top.unsqueeze(2) == truth_top.unsqueeze(1)
    ).any(dim=2).to(torch.float32).sum(dim=1) / k
    return {
        "spearman": spearman,
        "ndcg": (dcg / idcg).mean(),
        "topk_overlap": overlap.mean(),
        "valid_rate": valid_samples.to(torch.float32).mean(),
    }