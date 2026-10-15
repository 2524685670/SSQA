from __future__ import annotations

import math
from typing import Optional

import torch

from channels.base_channel import BasePacketChannel, ChannelOutput


class RayleighPacketErasureChannel(BasePacketChannel):
    """CRC-detected packet erasures under coherent block-Rayleigh fading.

    Each RVQ index is carried by one packet. Header, CRC, coding rate and
    independent retransmissions are included in the transmitted-bit count.
    The FEC effect is represented by an explicit coding-gain parameter; this
    is a link abstraction, not a substitute for a bit-exact channel-code test.
    """

    def __init__(
        self,
        snr_db: float,
        payload_bits: int,
        header_bits: int = 16,
        crc_bits: int = 16,
        coding_rate: float = 1.0,
        coding_gain_db: float = 0.0,
        max_retransmissions: int = 0,
    ) -> None:
        super().__init__()
        if payload_bits <= 0 or header_bits < 0 or crc_bits < 0:
            raise ValueError("invalid payload/header/CRC bit count")
        if not 0 < coding_rate <= 1:
            raise ValueError("coding_rate must be in (0, 1]")
        if max_retransmissions < 0:
            raise ValueError("max_retransmissions must be non-negative")
        self.snr_db = float(snr_db)
        self.payload_bits = int(payload_bits)
        self.header_bits = int(header_bits)
        self.crc_bits = int(crc_bits)
        self.coding_rate = float(coding_rate)
        self.coding_gain_db = float(coding_gain_db)
        self.max_retransmissions = int(max_retransmissions)

    @property
    def uncoded_packet_bits(self) -> int:
        return self.payload_bits + self.header_bits + self.crc_bits

    @property
    def coded_packet_bits(self) -> int:
        return math.ceil(self.uncoded_packet_bits / self.coding_rate)

    def conditional_packet_error_probability(self, fading_power: torch.Tensor) -> torch.Tensor:
        """Coherent BPSK/QPSK bit error followed by ideal CRC detection."""
        average_snr = 10.0 ** ((self.snr_db + self.coding_gain_db) / 10.0)
        bit_snr = fading_power.clamp_min(0.0) * average_snr * self.coding_rate
        bit_error = 0.5 * torch.erfc(torch.sqrt(bit_snr.clamp_min(0.0)))
        return -torch.expm1(
            self.uncoded_packet_bits * torch.log1p(-bit_error.clamp(max=1.0 - 1e-7))
        )

    def average_residual_packet_error_probability(self, samples: int = 4096) -> float:
        """Deterministic midpoint quadrature over exponential fading power."""
        if samples <= 0:
            raise ValueError("samples must be positive")
        uniform = (torch.arange(samples, dtype=torch.float64) + 0.5) / samples
        fading_power = -torch.log1p(-uniform)
        one_attempt = self.conditional_packet_error_probability(fading_power).mean()
        return float(one_attempt.pow(self.max_retransmissions + 1).item())

    def forward(
        self,
        indices: torch.Tensor,
        sent_mask: torch.Tensor,
        generator: Optional[torch.Generator] = None,
        uniforms: Optional[torch.Tensor] = None,
    ) -> ChannelOutput:
        sent = self.validate(indices, sent_mask)
        rounds = self.max_retransmissions + 1
        expected_shape = (rounds, 2, *sent.shape)
        if uniforms is None:
            draws = torch.rand(
                expected_shape,
                device=indices.device,
                generator=generator,
                dtype=torch.float32,
            )
        elif tuple(uniforms.shape) == tuple(sent.shape) and rounds == 1:
            # Backward-compatible deterministic tests: use one draw for the
            # CRC outcome and its antithetic value for fading.
            error_draw = uniforms.to(indices.device, torch.float32)
            draws = torch.stack((1.0 - error_draw, error_draw), dim=0).unsqueeze(0)
        elif tuple(uniforms.shape) == expected_shape:
            draws = uniforms.to(indices.device, torch.float32)
        else:
            raise ValueError(f"uniforms must have shape {expected_shape}")

        received = torch.zeros_like(sent)
        attempts = torch.zeros_like(indices, dtype=torch.float32)
        probability_sum = torch.zeros_like(indices, dtype=torch.float32)
        for attempt in range(rounds):
            active = sent & ~received
            fading_power = -torch.log(draws[attempt, 0].clamp_min(1e-7))
            packet_error = self.conditional_packet_error_probability(fading_power)
            failed = draws[attempt, 1] < packet_error
            received |= active & ~failed
            attempts += active.to(torch.float32)
            probability_sum += packet_error * active

        base = self.package(indices, sent, received)
        sent_count = base.stats["sent_packets"]
        stats = dict(base.stats)
        stats.update(
            {
                "mean_conditional_packet_error": probability_sum.sum() / attempts.sum().clamp_min(1.0),
                "mean_attempts_per_sent_packet": attempts.sum() / sent_count.clamp_min(1.0),
                "transmitted_bits": attempts.sum() * float(self.coded_packet_bits),
                "payload_bits_delivered": received.sum().to(torch.float32) * float(self.payload_bits),
                "goodput": (
                    received.sum().to(torch.float32) * float(self.payload_bits)
                    / (attempts.sum() * float(self.coded_packet_bits)).clamp_min(1.0)
                ),
            }
        )
        return ChannelOutput(
            indices=base.indices,
            sent_mask=base.sent_mask,
            received_mask=base.received_mask,
            erased_mask=base.erased_mask,
            stats=stats,
        )
