from __future__ import annotations

import torch

from channels.packet_erasure_channel import IIDPacketErasureChannel
from modules.importance_protection import (
    StageImportancePredictor,
    allocate_prefix_budget,
    allocate_uniform_budget,
)
from modules.importance_targets import estimate_stage_marginal_utility, ranking_metrics


def test_predictor_is_unit_permutation_equivariant() -> None:
    torch.manual_seed(7)
    model = StageImportancePredictor(16, 4, 32, 4, 1, 0.0).eval()
    units = torch.randn(3, 5, 16)
    global_feature = torch.randn(3, 16)
    permutation = torch.tensor([2, 4, 0, 1, 3])
    expected = model(units, global_feature, 0)["stage_utility"][:, permutation]
    actual = model(units[:, permutation], global_feature, 0)["stage_utility"]
    torch.testing.assert_close(actual, expected, atol=1e-5, rtol=1e-5)


def test_allocators_preserve_exact_budget_and_prefix() -> None:
    utility = torch.rand(3, 5, 4)
    importance = allocate_prefix_budget(utility, budget_ratio=0.5, min_stages=1)
    uniform = allocate_uniform_budget(3, 5, 4, 0.5, 1, utility.device)
    assert importance.sum(dim=(1, 2)).tolist() == [10, 10, 10]
    assert uniform.sum(dim=(1, 2)).tolist() == [10, 10, 10]
    assert not bool((importance[:, :, 1:] & ~importance[:, :, :-1]).any())
    assert not bool((uniform[:, :, 1:] & ~uniform[:, :, :-1]).any())


def test_channel_only_erases_sent_packets_and_replays_uniforms() -> None:
    indices = torch.randint(0, 256, (3, 5, 4))
    sent = allocate_prefix_budget(torch.rand(3, 5, 4), 0.5, 1)
    uniforms = torch.rand(indices.shape)
    channel = IIDPacketErasureChannel(0.3)
    first = channel(indices, sent, uniforms=uniforms)
    second = channel(indices, sent, uniforms=uniforms)
    assert torch.equal(first.received_mask, second.received_mask)
    assert not bool((first.received_mask & ~sent).any())
    assert torch.equal(first.erased_mask, sent & ~first.received_mask)


def test_teacher_outputs_stage_task_utility() -> None:
    class MeanReceiver(torch.nn.Module):
        def forward(self, features):
            image = torch.nn.functional.normalize(features["image_units"].mean(1), dim=-1)
            text = torch.nn.functional.normalize(features["text_units"].mean(1), dim=-1)
            return {"logits": image @ text.t()}

    torch.manual_seed(9)
    batch, units, stages, hidden = 4, 3, 4, 8
    image_stage = torch.randn(batch, units, stages, hidden)
    text_stage = torch.randn(batch, units, stages, hidden)
    output = estimate_stage_marginal_utility(
        MeanReceiver(),
        {"image_global": torch.randn(batch, hidden), "text_global": torch.randn(batch, hidden)},
        image_stage,
        text_stage,
        torch.eye(batch, dtype=torch.bool),
    )
    assert output["image_targets"].shape == (batch, units, stages)
    metrics = ranking_metrics(
        output["image_targets"], output["image_targets"], output["image_valid_mask"]
    )
    assert float(metrics["ndcg"]) > 0.999