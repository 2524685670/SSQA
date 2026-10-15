from __future__ import annotations

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Dict, Optional

import torch
import torch.nn as nn


@dataclass(frozen=True)
class ChannelOutput:
    indices: torch.Tensor
    sent_mask: torch.Tensor
    received_mask: torch.Tensor
    erased_mask: torch.Tensor
    stats: Dict[str, torch.Tensor]


class BasePacketChannel(nn.Module, ABC):
    @abstractmethod
    def forward(
        self,
        indices: torch.Tensor,
        sent_mask: torch.Tensor,
        generator: Optional[torch.Generator] = None,
        uniforms: Optional[torch.Tensor] = None,
    ) -> ChannelOutput:
        raise NotImplementedError

    @staticmethod
    def validate(indices: torch.Tensor, sent_mask: torch.Tensor) -> torch.Tensor:
        if indices.shape != sent_mask.shape:
            raise ValueError("indices and sent_mask must have identical shapes")
        if indices.ndim < 3:
            raise ValueError("packet tensors must end with [unit, stage]")
        if indices.is_floating_point():
            raise ValueError("packet indices must use an integer dtype")
        sent = sent_mask.to(device=indices.device, dtype=torch.bool)
        if sent.ndim == 3 and bool((sent[:, :, 1:] & ~sent[:, :, :-1]).any()):
            raise ValueError("sent_mask must obey the RVQ prefix constraint")
        return sent

    @staticmethod
    def package(
        indices: torch.Tensor,
        sent_mask: torch.Tensor,
        received_mask: torch.Tensor,
    ) -> ChannelOutput:
        erased = sent_mask & ~received_mask
        received_indices = indices.masked_fill(~received_mask, 0)
        sent_count = sent_mask.sum().to(torch.float32)
        received_count = received_mask.sum().to(torch.float32)
        return ChannelOutput(
            indices=received_indices,
            sent_mask=sent_mask,
            received_mask=received_mask,
            erased_mask=erased,
            stats={
                "sent_packets": sent_count,
                "received_packets": received_count,
                "erased_packets": erased.sum().to(torch.float32),
                "realized_drop_rate": erased.sum().to(torch.float32) / sent_count.clamp_min(1.0),
            },
        )