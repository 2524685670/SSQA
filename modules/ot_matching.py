import torch

from utils.common import l2norm

def sinkhorn_logsumexp(log_alpha, n_iters=20):
    for _ in range(n_iters):
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-1, keepdim=True)
        log_alpha = log_alpha - torch.logsumexp(log_alpha, dim=-2, keepdim=True)
    return log_alpha

def sinkhorn_transport_from_similarity(sim, eps=0.05, n_iters=20):
    cost = 1.0 - sim
    log_alpha = -cost / eps

    log_P = sinkhorn_logsumexp(log_alpha, n_iters=n_iters)
    P = torch.exp(log_P)

    # 重要：归一化总质量，避免 OT score 随 K 放大
    P = P / P.sum(dim=(-1, -2), keepdim=True).clamp_min(1e-8)

    return P

def ot_unit_matching_score(
    image_units,
    text_units,
    eps=0.05,
    n_iters=20,
):
    image_units = l2norm(image_units, dim=-1)
    text_units = l2norm(text_units, dim=-1)

    sim = torch.einsum("bkd,cmd->bckm", image_units, text_units)

    transport = sinkhorn_transport_from_similarity(
        sim=sim,
        eps=eps,
        n_iters=n_iters,
    )

    ot_scores = (transport * sim).sum(dim=(-1, -2))

    return ot_scores, transport

def ot_alignment_loss(
    image_units,
    text_units,
    eps=0.05,
    n_iters=20,
    return_score=False,
):
    image_units = l2norm(image_units, dim=-1)
    text_units = l2norm(text_units, dim=-1)

    sim_pos = torch.einsum("bkd,bmd->bkm", image_units, text_units)

    transport_pos = sinkhorn_transport_from_similarity(
        sim=sim_pos,
        eps=eps,
        n_iters=n_iters,
    )

    ot_score_pos = (transport_pos * sim_pos).sum(dim=(-1, -2)).mean()

    loss = 1.0 - ot_score_pos

    if return_score:
        return loss, ot_score_pos

    return loss