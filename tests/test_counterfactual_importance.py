import torch

from modules.counterfactual_importance import (
    CounterfactualStageImportance,
    allocate_joint_prefix_budget,
    allocate_prefix_budget,
    cross_modal_recovery_proxy,
    ranking_metrics,
)
from scripts.train_counterfactual_importance import (
    action_metrics,
    masked_standardize,
    soft_target_ranking_loss,
)
from scripts.eval_importance_full_retrieval import (
    allocate_single_baseline,
    recall_from_ranked_indices,
)


def _model() -> CounterfactualStageImportance:
    return CounterfactualStageImportance(8, 4, model_dim=24, num_heads=4, num_layers=1, dropout=0.0).eval()


def test_cross_modal_predictor_is_equivariant_to_own_units_and_invariant_to_partner_order() -> None:
    torch.manual_seed(12)
    model = _model()
    units = torch.randn(2, 5, 8)
    partner = torch.randn(2, 4, 8)
    own_order = torch.tensor([3, 0, 4, 1, 2])
    partner_order = torch.tensor([2, 0, 3, 1])
    counts = torch.tensor([[1, 2, 1, 3, 1], [1, 1, 2, 1, 3]])
    expected = model(units, partner, torch.randn(2, 8), torch.randn(2, 8), "image", counts)["task_gain"]
    # Keep globals equal: only unit ordering is changing here.
    image_global, text_global = torch.randn(2, 8), torch.randn(2, 8)
    expected = model(units, partner, image_global, text_global, "image", counts)["task_gain"]
    actual = model(units[:, own_order], partner[:, partner_order], image_global, text_global, "image", counts[:, own_order])["task_gain"]
    torch.testing.assert_close(actual, expected[:, own_order], atol=1e-5, rtol=1e-5)


def test_risk_is_the_planned_expected_unrecovered_loss() -> None:
    torch.manual_seed(8)
    model = _model()
    units, partner = torch.randn(2, 3, 8), torch.randn(2, 3, 8)
    counts = torch.ones(2, 3, dtype=torch.long)
    output = model(
        units, partner, torch.randn(2, 8), torch.randn(2, 8), 0, counts,
        error_probability=0.4, recovery_probability=0.25,
    )
    torch.testing.assert_close(output["residual_risk"], output["task_gain"] * 0.4 * 0.75)
    proxy = cross_modal_recovery_proxy(units, partner)
    assert proxy.shape == (2, 3)
    assert bool(((proxy >= 0) & (proxy <= 1)).all())


def test_partner_prefix_is_an_explicit_state_condition() -> None:
    torch.manual_seed(19)
    model = _model()
    units, partner = torch.randn(2, 3, 8), torch.randn(2, 3, 8)
    own_counts = torch.ones(2, 3, dtype=torch.long)
    globals_ = (torch.randn(2, 8), torch.randn(2, 8))
    early = model(units, partner, *globals_, "image", own_counts, partner_stage_counts=own_counts)["stage_logits"]
    late = model(units, partner, *globals_, "image", own_counts, partner_stage_counts=own_counts + 2)["stage_logits"]
    assert not torch.allclose(early, late)


def test_prefix_allocation_is_exact_and_never_skips_an_rvq_stage() -> None:
    torch.manual_seed(3)
    model = _model()
    output = allocate_prefix_budget(
        model, torch.randn(3, 5, 8), torch.randn(3, 5, 8),
        torch.randn(3, 8), torch.randn(3, 8), "text", 0.5,
        min_stages=1, error_probability=0.3,
    )
    allocation = output["allocation"]
    assert allocation.sum(dim=(1, 2)).tolist() == [10, 10, 10]
    assert not bool((allocation[:, :, 1:] & ~allocation[:, :, :-1]).any())


def test_stage_targets_are_invariant_to_gain_units_and_listwise_loss_has_direction() -> None:
    gain = torch.tensor([[0.001, -0.002, 0.004, 0.0005]])
    valid = torch.ones_like(gain, dtype=torch.bool)
    target, mask = masked_standardize(gain, valid)
    rescaled, rescaled_mask = masked_standardize(17.0 * gain + 3.0, valid)
    torch.testing.assert_close(target, rescaled, atol=1e-5, rtol=1e-5)
    assert torch.equal(mask, rescaled_mask)
    good = soft_target_ranking_loss(target, target, mask, 0.5)
    bad = soft_target_ranking_loss(-target, target, mask, 0.5)
    assert good < bad


def test_action_metrics_and_top4_ranking_are_nontrivial() -> None:
    gain = torch.tensor([[0.1, 0.4, -0.2, 0.2, 0.0]])
    valid = torch.ones_like(gain, dtype=torch.bool)
    perfect = action_metrics(gain, gain, valid)
    assert perfect["stage_top1_accuracy"].item() == 1.0
    assert perfect["stage_gain_capture"].item() > 0.99
    metric = ranking_metrics(
        torch.tensor([[5.0, 4.0, 3.0, 2.0, 1.0]]),
        torch.tensor([[1.0, 0.0, 0.2, 0.4, 0.8]]),
        valid,
        top_k=4,
    )
    assert metric["topk_overlap"].item() < 1.0


def test_joint_allocator_uses_one_exact_cross_modal_budget() -> None:
    torch.manual_seed(31)
    model = _model()
    image = torch.randn(2, 3, 8)
    text = torch.randn(2, 3, 8)
    image_stage = torch.randn(2, 3, 4, 8)
    text_stage = torch.randn(2, 3, 4, 8)
    output = allocate_joint_prefix_budget(
        model, image, text, torch.randn(2, 8), torch.randn(2, 8),
        image_stage, text_stage, budget_ratio=0.5,
    )
    total = output["image_stage_counts"].sum(1) + output["text_stage_counts"].sum(1)
    assert total.tolist() == [12, 12]
    assert not bool((output["image_allocation"][:, :, 1:] & ~output["image_allocation"][:, :, :-1]).any())
    assert not bool((output["text_allocation"][:, :, 1:] & ~output["text_allocation"][:, :, :-1]).any())


def test_current_reconstruction_and_candidate_vector_condition_scores() -> None:
    torch.manual_seed(41)
    model = _model()
    units, partner = torch.randn(2, 3, 8), torch.randn(2, 3, 8)
    counts = torch.ones(2, 3, dtype=torch.long)
    globals_ = (torch.randn(2, 8), torch.randn(2, 8))
    zeros = torch.zeros_like(units)
    base = model(
        units, partner, *globals_, "image", counts,
        current_units=zeros, next_stage_vectors=zeros,
    )["stage_logits"]
    changed = model(
        units, partner, *globals_, "image", counts,
        current_units=torch.randn_like(units), next_stage_vectors=torch.randn_like(units),
    )["stage_logits"]
    assert not torch.allclose(base, changed)


def test_single_object_baselines_keep_exact_prefix_budget() -> None:
    attention = torch.tensor([[0.4, 0.1, 0.3, 0.2], [0.1, 0.5, 0.2, 0.2]])
    for policy in ("uniform", "attention", "random"):
        generator = torch.Generator().manual_seed(9)
        counts = allocate_single_baseline(policy, attention, 4, 0.5, generator)
        assert counts.sum(1).tolist() == [8, 8]
        assert bool(((counts >= 1) & (counts <= 4)).all())


def test_full_pool_recall_uses_unique_images_and_all_caption_positives() -> None:
    image_ranked_texts = torch.tensor([[1, 3], [2, 0]])
    text_ranked_images = torch.tensor([[1, 0], [0, 1], [1, 0], [0, 1]])
    metrics = recall_from_ranked_indices(
        image_ranked_texts,
        text_ranked_images,
        image_to_text_gt=[[0, 1], [2, 3]],
        text_to_image_gt=[0, 0, 1, 1],
        ks=(1, 2),
    )
    assert metrics["i2t_R@1"] == 100.0
    assert metrics["t2i_R@1"] == 50.0
    assert metrics["i2t_R@2"] == 100.0
    assert metrics["t2i_R@2"] == 100.0
