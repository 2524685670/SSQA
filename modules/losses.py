import math
from typing import Dict

import torch
import torch.nn.functional as F

from utils.common import l2norm


def bidirectional_contrastive_loss(logits):
    batch_size = logits.size(0)
    labels = torch.arange(batch_size, device=logits.device)

    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.t(), labels)

    return 0.5 * (loss_i2t + loss_t2i)


def multi_positive_contrastive_loss(
    logits: torch.Tensor,
    positive_mask: torch.Tensor,
) -> torch.Tensor:
    """Symmetric InfoNCE where all captions of the same image are positives."""
    if logits.dim() != 2 or logits.size(0) != logits.size(1):
        raise ValueError("logits must be a square [batch, batch] matrix")
    if positive_mask.shape != logits.shape:
        raise ValueError("positive_mask must have the same shape as logits")
    positive_mask = positive_mask.to(device=logits.device, dtype=torch.bool)
    if not positive_mask.any(dim=1).all() or not positive_mask.any(dim=0).all():
        raise ValueError("every row and column must contain at least one positive")

    def directional(scores: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        positive_scores = scores.masked_fill(~mask, float("-inf"))
        return (
            torch.logsumexp(scores, dim=-1)
            - torch.logsumexp(positive_scores, dim=-1)
        ).mean()

    return 0.5 * (
        directional(logits, positive_mask)
        + directional(logits.t(), positive_mask.t())
    )


def _masked_sample_mean(values: torch.Tensor, sample_mask: torch.Tensor | None) -> torch.Tensor:
    """Mean over samples; ``sample_mask`` False rows are excluded."""
    if sample_mask is None:
        return values.mean()
    keep = sample_mask.to(device=values.device, dtype=torch.bool)
    if not bool(keep.any()):
        return values.sum() * 0.0
    return values[keep].mean()


def unit_covariance_loss(
    units: torch.Tensor, sample_mask: torch.Tensor | None = None
) -> torch.Tensor:
    """Penalize squared cross-unit cosine covariance."""
    if units.dim() != 3:
        raise ValueError("units must be [batch, units, hidden_dim]")
    normalized = l2norm(units, dim=-1)
    covariance = torch.bmm(normalized, normalized.transpose(1, 2))
    num_units = covariance.size(-1)
    off_diagonal = ~torch.eye(num_units, dtype=torch.bool, device=units.device)
    return _masked_sample_mean(covariance[:, off_diagonal].pow(2).mean(dim=-1), sample_mask)


def diversity_loss(
    units: torch.Tensor,
    cosine_margin: float = 0.2,
    sample_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    normalized = l2norm(units, dim=-1)
    num_units = normalized.size(1)
    similarity = torch.bmm(normalized, normalized.transpose(1, 2))
    off_diagonal = ~torch.eye(num_units, dtype=torch.bool, device=units.device)
    redundant_similarity = similarity[:, off_diagonal].abs()
    per_sample = F.relu(redundant_similarity - cosine_margin).pow(2).mean(dim=-1)
    return _masked_sample_mean(per_sample, sample_mask)


def assignment_regularization(
    assignment: torch.Tensor,
    key_padding_mask: torch.Tensor | None = None,
    sample_mask: torch.Tensor | None = None,
) -> Dict[str, torch.Tensor]:
    if assignment.dim() != 4:
        raise ValueError("assignment must be [batch, heads, units, tokens]")

    valid = torch.ones(
        assignment.size(0),
        1,
        1,
        assignment.size(-1),
        dtype=assignment.dtype,
        device=assignment.device,
    )
    if key_padding_mask is not None:
        valid = (~key_padding_mask).to(assignment.dtype).view(
            assignment.size(0), 1, 1, assignment.size(-1)
        )

    valid_token_count = valid.sum(dim=-1).clamp_min(1.0)
    unit_mass = (assignment * valid).sum(dim=-1) / valid_token_count
    relative_unit_mass = unit_mass * assignment.size(-2)
    # Each term is reduced per sample first, so samples whose units contain
    # short-text duplicates can be excluded (duplicates split token mass and
    # inflate entropy/overlap by construction).
    balance = _masked_sample_mean(
        (relative_unit_mass - 1.0).pow(2).mean(dim=(1, 2)), sample_mask
    )

    token_entropy = -(
        assignment.clamp_min(1e-8) * assignment.clamp_min(1e-8).log()
    ).sum(dim=-2)
    normalized_entropy = token_entropy / math.log(assignment.size(-2))
    valid_per_head = valid.squeeze(-2).expand(-1, assignment.size(1), -1)
    entropy_per_sample = (normalized_entropy * valid_per_head).sum(dim=(1, 2))
    entropy_per_sample = entropy_per_sample / valid_per_head.sum(
        dim=(1, 2)
    ).clamp_min(1.0)
    sharpness = _masked_sample_mean(entropy_per_sample, sample_mask)

    normalized_assignment = assignment / assignment.norm(
        dim=-1, keepdim=True
    ).clamp_min(1e-8)
    overlap = torch.matmul(normalized_assignment, normalized_assignment.transpose(-1, -2))
    off_diagonal = ~torch.eye(
        assignment.size(-2),
        dtype=torch.bool,
        device=assignment.device,
    )
    overlap = _masked_sample_mean(
        overlap[..., off_diagonal].pow(2).mean(dim=(1, 2)), sample_mask
    )

    mean_unit_mass = unit_mass.mean(dim=1)
    relative_mean_unit_mass = mean_unit_mass * assignment.size(-2)
    unit_mass_cv = mean_unit_mass.std(dim=-1) / mean_unit_mass.mean(
        dim=-1
    ).clamp_min(1e-8)

    return {
        "balance": balance,
        "sharpness": sharpness,
        "overlap": overlap,
        "unit_mass_cv": _masked_sample_mean(unit_mass_cv, sample_mask),
        "min_relative_unit_mass": _masked_sample_mean(
            relative_mean_unit_mass.min(dim=-1).values, sample_mask
        ),
        "max_relative_unit_mass": _masked_sample_mean(
            relative_mean_unit_mass.max(dim=-1).values, sample_mask
        ),
        "near_inactive_unit_fraction": _masked_sample_mean(
            (relative_mean_unit_mass < 0.1).to(assignment.dtype).mean(dim=-1),
            sample_mask,
        ),
    }


def _effective_rank(vectors: torch.Tensor) -> torch.Tensor:
    singular_values = torch.linalg.svdvals(vectors.float())
    spectrum = singular_values.pow(2)
    total = spectrum.sum(dim=-1, keepdim=True)
    probabilities = spectrum / total.clamp_min(1e-8)
    entropy = -(probabilities * probabilities.clamp_min(1e-8).log()).sum(dim=-1)
    rank = torch.exp(entropy)
    return torch.where(total.squeeze(-1) > 1e-8, rank, torch.zeros_like(rank))


def semantic_unit_statistics(units: torch.Tensor) -> Dict[str, torch.Tensor]:
    normalized = l2norm(units, dim=-1)
    num_units = normalized.size(1)
    off_diagonal = ~torch.eye(num_units, dtype=torch.bool, device=units.device)

    similarity = torch.bmm(normalized, normalized.transpose(1, 2))
    pairwise = similarity[:, off_diagonal]
    effective_rank = _effective_rank(normalized)

    centered = units - units.mean(dim=1, keepdim=True)
    centered_normalized = l2norm(centered, dim=-1)
    centered_similarity = torch.bmm(
        centered_normalized, centered_normalized.transpose(1, 2)
    )
    centered_pairwise = centered_similarity[:, off_diagonal]
    centered_effective_rank = _effective_rank(centered_normalized)
    centered_energy = centered.float().pow(2).sum(dim=(1, 2))
    total_energy = units.float().pow(2).sum(dim=(1, 2)).clamp_min(1e-8)

    return {
        "mean_pairwise_cosine": pairwise.mean(),
        "mean_abs_pairwise_cosine": pairwise.abs().mean(),
        "max_pairwise_cosine": pairwise.max(dim=-1).values.mean(),
        "effective_rank": effective_rank.mean(),
        "centered_mean_abs_pairwise_cosine": centered_pairwise.abs().mean(),
        "centered_max_pairwise_cosine": centered_pairwise.max(dim=-1).values.mean(),
        "centered_effective_rank": centered_effective_rank.mean(),
        "centered_energy_ratio": (centered_energy / total_energy).mean(),
    }
