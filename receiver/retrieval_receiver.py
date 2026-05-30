import torch.nn as nn

from modules.retrieval_head import SemanticUnitRetrievalHead

class RetrievalReceiver(nn.Module):
    """
    接收端检索模块。

    输入是 semantic features：
        image_global
        text_global
        image_units
        text_units

    输出：
        logits
        aux
    """

    def __init__(
        self,
        hidden_dim: int,
        global_weight: float = 0.5,
        unit_weight: float = 0.5,
        ot_eps: float = 0.05,
        ot_iters: int = 20,
    ):
        super().__init__()

        self.retrieval_head = SemanticUnitRetrievalHead(
            hidden_dim=hidden_dim,
            temperature_init=0.07,
            global_weight=global_weight,
            unit_weight=unit_weight,
            learnable_temperature=True,
            learnable_score_weight=True,
            ot_eps=ot_eps,
            ot_iters=ot_iters,
        )

    def forward(self, semantic_features):
        logits, aux = self.retrieval_head(
            image_global=semantic_features["image_global"],
            text_global=semantic_features["text_global"],
            image_units=semantic_features["image_units"],
            text_units=semantic_features["text_units"],
        )

        return {
            "logits": logits,
            "aux": aux,
        }