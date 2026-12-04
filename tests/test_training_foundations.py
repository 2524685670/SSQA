import torch

from data.flickr30k import normalize_caption
from modules.losses import diversity_loss, multi_positive_contrastive_loss, unit_covariance_loss
from modules.rvq_simvq import RVQSimVQ
from modules.semantic_aggregator import ContentDrivenSemanticSetAggregator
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


def test_task_loss_reaches_simvq_linear_map_but_not_frozen_basis():
    quantizer = RVQSimVQ(hidden_dim=4, num_stages=2, codebook_size=8)
    units = torch.randn(3, 2, 4)
    output = quantizer(units)
    task_loss = output["stage_quantized"].sum(dim=-2).pow(2).mean()
    task_loss.backward()
    trainable = dict(quantizer.named_parameters())
    assert all(not name.endswith(".codebook") for name in trainable)
    assert all(not stage.codebook.requires_grad for stage in quantizer.stages)
    assert all(stage.reparam.weight.grad.abs().sum() > 0 for stage in quantizer.stages)
    assert "stages.0.codebook" in quantizer.state_dict()


def test_flickr30k_entities_markup_is_stripped():
    raw = "[/EN#1/people Two young , White males] are near [/EN#4/scene/other many bushes] ."
    assert normalize_caption(raw) == "Two young , White males are near many bushes ."
    assert normalize_caption("  A  plain caption . ") == "A plain caption ."


def test_short_text_reuses_seeds_and_marks_duplicates():
    aggregator = ContentDrivenSemanticSetAggregator(hidden_dim=16, num_units=4, num_heads=2, dropout=0.0).eval()
    tokens = torch.randn(2, 6, 16)
    padding = torch.zeros(2, 6, dtype=torch.bool)
    padding[1, 2:] = True  # second sample has only two valid tokens
    units, details = aggregator(tokens, key_padding_mask=padding, return_details=True)
    duplicates = details["duplicate_unit_mask"]
    assert duplicates.tolist() == [[False] * 4, [False, False, True, True]]
    assert set(details["seed_indices"][1].tolist()) <= {0, 1}
    assert torch.allclose(units[1, 0], units[1, 2]) and torch.allclose(units[1, 1], units[1, 3])
    assert len(set(details["seed_indices"][0].tolist())) == 4


def test_regularizers_ignore_masked_samples():
    units = torch.randn(3, 4, 8)
    units[2] = units[2, :1].expand(4, -1)  # fully duplicated sample
    keep = torch.tensor([True, True, False])
    assert torch.allclose(unit_covariance_loss(units, sample_mask=keep), unit_covariance_loss(units[:2]))
    assert torch.allclose(diversity_loss(units, sample_mask=keep), diversity_loss(units[:2]))
    assert torch.allclose(unit_covariance_loss(units), unit_covariance_loss(units, sample_mask=torch.ones(3, dtype=torch.bool)))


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
