import torch.nn as nn

from modules.clip_backbone import CLIPBackbone
from modules.semantic_aggregator import ContentDrivenSemanticSetAggregator

class SemanticUnitEncoder(nn.Module):
    """
    发送端/语义编码器：
    CLIP hidden states -> fixed number of semantic units.

    注意：
    这里不接 retrieval head。
    """

    def __init__(
        self,
        clip_model_path: str,
        num_units: int = 8,
        num_heads: int = 8,
        aggregator_type: str = "content_driven_set_v1",
        aggregator_layers: int = 1,
        dropout: float = 0.1,
        freeze_clip: bool = True,
        use_cls_in_tokens: bool = False,
        aggregation_temperature: float = 0.7,
    ):
        super().__init__()

        if aggregator_type != "content_driven_set_v1":
            raise ValueError(
                f"unsupported aggregator_type={aggregator_type!r}; "
                "旧 semantic-query/slot checkpoint 不能用于内容驱动集合聚合器"
            )

        self.clip_backbone = CLIPBackbone(
            clip_model_path=clip_model_path,
            freeze_clip=freeze_clip,
        )

        self.proj_dim = self.clip_backbone.proj_dim
        self.vision_hidden_dim = self.clip_backbone.vision_hidden_dim
        self.text_hidden_dim = self.clip_backbone.text_hidden_dim

        self.use_cls_in_tokens = use_cls_in_tokens

        self.vision_token_proj = nn.Sequential(
            nn.LayerNorm(self.vision_hidden_dim),
            nn.Linear(self.vision_hidden_dim, self.proj_dim),
        )

        self.text_token_proj = nn.Sequential(
            nn.LayerNorm(self.text_hidden_dim),
            nn.Linear(self.text_hidden_dim, self.proj_dim),
        )

        self.shared_aggregator = ContentDrivenSemanticSetAggregator(
            hidden_dim=self.proj_dim,
            num_units=num_units,
            num_heads=num_heads,
            dropout=dropout,
            num_layers=aggregator_layers,
            use_ffn=True,
            assignment_temperature=aggregation_temperature,
        )

    @property
    def clip(self):
        """
        为了兼容 evaluation 里 model.clip.xxx 的写法。
        """
        return self.clip_backbone.clip

    def text_padding_mask(self, attention_mask):
        """Mask padding and CLIP boundary tokens.

        CLIP's text encoder is causal, so the BOS hidden state is identical for
        every caption and carries no content; BOS is never used as an
        aggregator token. EOS is dropped only when enough content tokens remain;
        otherwise it is kept, and captions still short of ``num_units`` are
        handled by the aggregator's seed-reuse rule.
        """
        text_key_padding_mask = attention_mask == 0
        valid_counts = attention_mask.sum(dim=1)
        needed = self.shared_aggregator.num_units
        for row in range(attention_mask.size(0)):
            remaining = int(valid_counts[row].item()) - 1
            text_key_padding_mask[row, 0] = True
            eos_index = int(valid_counts[row].item()) - 1
            if remaining - 1 >= needed and eos_index > 0:
                text_key_padding_mask[row, eos_index] = True
        return text_key_padding_mask

    def forward(
        self,
        input_ids,
        pixel_values,
        attention_mask=None,
    ):
        clip_out = self.clip_backbone(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
        )

        image_global = clip_out["image_global"]
        text_global = clip_out["text_global"]

        v_hidden_minus_2 = clip_out["vision_hidden_minus_2"]
        t_hidden_minus_2 = clip_out["text_hidden_minus_2"]

        if self.use_cls_in_tokens:
            vision_tokens = v_hidden_minus_2
        else:
            vision_tokens = v_hidden_minus_2[:, 1:, :]

        text_tokens = t_hidden_minus_2

        vision_tokens = self.vision_token_proj(vision_tokens)
        text_tokens = self.text_token_proj(text_tokens)

        text_key_padding_mask = None
        if attention_mask is not None:
            text_key_padding_mask = self.text_padding_mask(attention_mask)

        image_units, image_aggregation = self.shared_aggregator(
            tokens=vision_tokens,
            key_padding_mask=None,
            return_details=True,
        )

        text_units, text_aggregation = self.shared_aggregator(
            tokens=text_tokens,
            key_padding_mask=text_key_padding_mask,
            return_details=True,
        )

        return {
            "image_global": image_global,
            "text_global": text_global,
            "image_units": image_units,
            "text_units": text_units,
            "image_aggregation": image_aggregation,
            "text_aggregation": text_aggregation,
            "text_key_padding_mask": text_key_padding_mask,
        }
