import torch

from modules.losses import multi_positive_contrastive_loss, unit_covariance_loss
from modules.rvq_simvq import RVQSimVQ
from channels.rayleigh_packet_channel import RayleighPacketErasureChannel


def test_multi_positive_loss_accepts_all_same_image_captions():
    logits = torch.tensor(
        [[3.0, 2.0, -1.0], [2.5, 3.5, -1.0], [-1.0, -1.0, 4.0]]
    )
    positives = torch.tensor(
        [[True, True, False], [True, True, False], [False, False, True]]
    )
    grouped = multi_positive_contrastive_loss(logits, positives)
    diagonal = multi_positive_contrastive_loss(logits, torch.eye(3, dtype=torch.bool))
    assert grouped < diagonal


def test_covariance_loss_prefers_orthogonal_units():
    orthogonal = torch.eye(4).unsqueeze(0)
    repeated = torch.ones(1, 4, 4)
    assert unit_covariance_loss(orthogonal) < unit_covariance_loss(repeated)


def test_task_loss_on_direct_quantized_vectors_reaches_codebooks():
    quantizer = RVQSimVQ(hidden_dim=4, num_stages=2, codebook_size=8)
    units = torch.randn(3, 2, 4)
    output = quantizer(units)
    task_loss = output["stage_quantized"].sum(dim=-2).pow(2).mean()
    task_loss.backward()
    assert all(stage.codebook.grad is not None for stage in quantizer.stages)
    assert all(stage.codebook.grad.abs().sum() > 0 for stage in quantizer.stages)


def test_rayleigh_channel_accounts_for_overhead_and_preserves_prefix_input():
    channel = RayleighPacketErasureChannel(
        snr_db=10.0, payload_bits=8, header_bits=8, crc_bits=8,
        coding_rate=0.5, max_retransmissions=1,
    )
    indices = torch.ones(2, 3, 4, dtype=torch.long)
    sent = torch.ones_like(indices, dtype=torch.bool)
    result = channel(indices, sent, generator=torch.Generator().manual_seed(4))
    assert channel.coded_packet_bits == 48
    assert torch.equal(result.erased_mask, sent & ~result.received_mask)
    assert result.stats["transmitted_bits"] >= sent.numel() * channel.coded_packet_bits
    assert 0.0 <= result.stats["goodput"] <= 1.0
    low_snr = RayleighPacketErasureChannel(-5.0, payload_bits=8)
    high_snr = RayleighPacketErasureChannel(20.0, payload_bits=8)
    assert high_snr.average_residual_packet_error_probability() < low_snr.average_residual_packet_error_probability()
