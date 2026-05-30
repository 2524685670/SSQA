import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from utils.common import l2norm
from modules.ot_matching import ot_unit_matching_score

class SemanticUnitRetrievalHead(nn.Module):
    def __init__(
        self,
        hidden_dim: int,
        temperature_init: float = 0.07,
        global_weight: float = 0.5,
        unit_weight: float = 0.5,
        learnable_temperature: bool = True,
        learnable_score_weight: bool = False,
        ot_eps: float = 0.05,
        ot_iters: int = 20,
    ):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.ot_eps = ot_eps
        self.ot_iters = ot_iters

        if learnable_temperature:
            self.logit_scale = nn.Parameter(torch.ones([]) * math.log(1.0 / temperature_init))
        else:
            self.register_buffer(
                "logit_scale",
                torch.tensor(math.log(1.0 / temperature_init))
            )

        self.learnable_score_weight = learnable_score_weight

        if learnable_score_weight:
            self.score_weight_logits = nn.Parameter(
                torch.tensor([global_weight, unit_weight], dtype=torch.float)
            )
        else:
            self.global_weight = global_weight
            self.unit_weight = unit_weight

    def forward(
        self,
        image_global,
        text_global,
        image_units,
        text_units,
    ):
        image_global = l2norm(image_global, dim=-1)
        text_global = l2norm(text_global, dim=-1)

        image_units = l2norm(image_units, dim=-1)
        text_units = l2norm(text_units, dim=-1)

        global_logits = image_global @ text_global.t()

        unit_logits, transport = ot_unit_matching_score(
            image_units=image_units,
            text_units=text_units,
            eps=self.ot_eps,
            n_iters=self.ot_iters,
        )

        if self.learnable_score_weight:
            w = F.softmax(self.score_weight_logits, dim=0)
            logits = w[0] * global_logits + w[1] * unit_logits
        else:
            logits = self.global_weight * global_logits + self.unit_weight * unit_logits

        logit_scale = self.logit_scale.exp().clamp(max=100.0)
        logits = logits * logit_scale

        return logits, {
            "global_logits": global_logits.detach(),
            "unit_logits": unit_logits.detach(),
            "logit_scale": logit_scale.detach(),
        }