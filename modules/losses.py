import torch
import torch.nn.functional as F

from utils.common import l2norm

def bidirectional_contrastive_loss(logits):
    B = logits.size(0)
    labels = torch.arange(B, device=logits.device)

    loss_i2t = F.cross_entropy(logits, labels)
    loss_t2i = F.cross_entropy(logits.t(), labels)

    return 0.5 * (loss_i2t + loss_t2i)

def diversity_loss(units):
    units = l2norm(units, dim=-1)
    B, K, D = units.shape

    gram = torch.bmm(units, units.transpose(1, 2))

    eye = torch.eye(K, device=units.device).unsqueeze(0)
    loss = ((gram - eye) ** 2).mean()

    return loss