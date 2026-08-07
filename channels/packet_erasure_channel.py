from __future__ import annotations

from typing import Optional

import torch

from channels.base_channel import BasePacketChannel, ChannelOutput


class IIDPacketErasureChannel(BasePacketChannel):
    """Independent packet erasure over transmitted RVQ (unit, stage) packets."""

    def __init__(self, drop_probability: float) -> None:
        super().__init__()
        if not 0.0 <= drop_probability <= 1.0:
            raise ValueError("drop_probability must be in [0,1]")
        self.drop_probability = float(drop_probability)

    def forward(
        self,
        indices: torch.Tensor,
        sent_mask: torch.Tensor,
        generator: Optional[torch.Generator] = None,
        uniforms: Optional[torch.Tensor] = None,
    ) -> ChannelOutput:
        sent = self.validate(indices, sent_mask)
        if uniforms is None:
            uniforms = torch.rand(
                sent.shape, device=indices.device, generator=generator, dtype=torch.float32
            )
        elif uniforms.shape != sent.shape:
            raise ValueError("uniforms must have the same shape as sent_mask")
        else:
            uniforms = uniforms.to(device=indices.device, dtype=torch.float32)
        received = sent & (uniforms >= self.drop_probability)
        return self.package(indices, sent, received)