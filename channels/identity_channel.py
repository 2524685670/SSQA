from __future__ import annotations

from typing import Optional

import torch

from channels.base_channel import BasePacketChannel, ChannelOutput


class IdentityChannel(BasePacketChannel):
    def forward(
        self,
        indices: torch.Tensor,
        sent_mask: torch.Tensor,
        generator: Optional[torch.Generator] = None,
        uniforms: Optional[torch.Tensor] = None,
    ) -> ChannelOutput:
        del generator, uniforms
        sent = self.validate(indices, sent_mask)
        return self.package(indices, sent, sent)