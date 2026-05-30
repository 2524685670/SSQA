import torch.nn as nn
from transformers import CLIPModel

class CLIPBackbone(nn.Module):
    """
    只负责 CLIP 特征提取，不接 semantic aggregator，也不接 retrieval head。
    """

    def __init__(self, clip_model_path: str, freeze_clip: bool = True):
        super().__init__()

        self.clip = CLIPModel.from_pretrained(clip_model_path)

        self.vision_hidden_dim = self.clip.config.vision_config.hidden_size
        self.text_hidden_dim = self.clip.config.text_config.hidden_size
        self.proj_dim = self.clip.config.projection_dim

        if freeze_clip:
            for p in self.clip.parameters():
                p.requires_grad = False

    def forward(
        self,
        input_ids,
        pixel_values,
        attention_mask=None,
    ):
        outputs = self.clip(
            input_ids=input_ids,
            pixel_values=pixel_values,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )

        return {
            "image_global": outputs.image_embeds,
            "text_global": outputs.text_embeds,
            "vision_hidden_minus_2": outputs.vision_model_output.hidden_states[-2],
            "text_hidden_minus_2": outputs.text_model_output.hidden_states[-2],
            "attention_mask": attention_mask,
        }