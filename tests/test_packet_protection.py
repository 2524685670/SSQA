import torch
import pytest
from types import SimpleNamespace

from modules.counterfactual_importance import CounterfactualStageImportance
from modules.packet_protection import (
    PROFILES, manifest_bits, packet_bits, packet_error_rate, plan_packets, transmit_packets,
    prefix_upgrade_gain,
)
from modules.rvq_simvq import RVQSimVQ
from scripts.eval_protected_transmission import transmit_modality
from scripts.train_global_anchor import compute_losses, initialize_from_globals, distillation_loss
from scripts.eval_importance_full_retrieval import evaluate_full_pool_recall
from receiver.retrieval_receiver import RetrievalReceiver


def test_stop_reserves_budget_per_object_and_keeps_mandatory_prefix():
    class Predictor:
        num_stages = 3

        def __call__(self, own, *args, **kwargs):
            return {"task_gain": own[:, :, 0].clamp_min(0), "drop_logits": torch.zeros_like(own[:, :, 0])}

    own = torch.ones(2, 2, 4)
    own[1] *= 0.001
    stage = torch.ones(2, 2, 3, 4)
    arguments = ("predicted", Predictor(), own, own, own[:, 0], own[:, 0], stage, stage,
                 torch.ones(2, 2), 2, 16, 16, 408, 100.0)
    plan = plan_packets(*arguments, stop_threshold=0.01)
    assert plan["counts"].tolist() == [[3, 3], [1, 1]]
    assert plan["stopped"].tolist() == [False, True]
    assert plan["planned_bits"].tolist() == [408, 264]
    assert plan["threshold_reserved_bits"].tolist() == [0, 144]
    assert plan["profiles"][1].tolist() == [[0, -1, -1], [0, -1, -1]]
    assert plan["stop_action"].tolist() == [-1, 0]
    assert plan["stop_stage"].tolist() == [0, 2]
    assert plan["stop_add_gain_per_bit"][1] == pytest.approx(0.001 / 36)
    assert plan["stop_protect_gain_per_bit"][1] == 0
    no_stop = plan_packets(*arguments, stop_threshold=0)
    assert no_stop["counts"].tolist() == [[3, 3], [3, 3]]
    for threshold in (-1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="stop_threshold"):
            plan_packets(*arguments, stop_threshold=threshold)


def test_stop_competes_with_protection_and_retains_bit_accounting():
    class Predictor:
        num_stages = 3

        def __call__(self, own, *args, **kwargs):
            return {"task_gain": torch.zeros_like(own[:, :, 0]), "drop_logits": torch.zeros_like(own[:, :, 0])}

    own = torch.ones(1, 2, 4)
    stages = torch.ones(1, 2, 3, 4)
    arguments = ("predicted", Predictor(), own, own, own[:, 0], own[:, 0], stages, stages,
                 torch.ones(1, 2), 2, 16, 16, 1000, 10.0, 0.3)
    protected = plan_packets(*arguments, stop_threshold=0.001)
    assert bool((protected["profiles"][:, :, 0] >= 1).all())
    assert protected["counts"].tolist() == [[1, 1]]
    assert protected["stopped"].item()
    assert (protected["planned_bits"] + protected["unused_bits"]).item() == 1000
    stopped = plan_packets(*arguments, stop_threshold=1)
    assert stopped["profiles"][0, :, 0].tolist() == [0, 0]
    assert stopped["planned_bits"].item() == 264
    assert stopped["stop_action"].item() == 1
    assert stopped["stop_stage"].item() == 1
    assert stopped["stop_protect_gain_per_bit"].item() > stopped["stop_add_gain_per_bit"].item()


@pytest.mark.parametrize("gain,thresholds,expected_counts,fallback", [
    (10.0, (1.0, 0.0), [1, 1], "fallback_protect_actions"),
    (0.1, (0.0, 1.0), [3, 3], "fallback_add_actions"),
])
def test_separate_gates_continue_other_family(monkeypatch, gain, thresholds, expected_counts, fallback):
    monkeypatch.setattr("modules.packet_protection.packet_error_rate", lambda snr, profile, *args: 0.5 ** profile.copies)

    class Predictor:
        num_stages = 3

        def __call__(self, own, *args, **kwargs):
            return {"task_gain": torch.full_like(own[:, :, 0], gain), "drop_logits": torch.zeros_like(own[:, :, 0])}

    own = torch.ones(1, 2, 4)
    stages = torch.ones(1, 2, 3, 4)
    arguments = ("predicted", Predictor(), own, own, own[:, 0], own[:, 0], stages, stages,
                 torch.ones(1, 2), 2, 16, 16, 1000, 10.0)
    plan = plan_packets(*arguments, add_threshold=thresholds[0], protect_threshold=thresholds[1])
    assert plan["counts"].tolist() == [expected_counts]
    assert plan[fallback].item() > 0
    assert plan["stopped"].item()
    if fallback == "fallback_protect_actions":
        assert plan["profiles"][0, :, 0].tolist() == [2, 2]
    else:
        assert plan["profiles"].eq(0).all()
    assert (plan["planned_bits"] + plan["unused_bits"]).item() == 1000
    for threshold in [0, 0.003, 0.01, 1]:
        shared = plan_packets(*arguments, stop_threshold=threshold)
        separate = plan_packets(*arguments, add_threshold=threshold, protect_threshold=threshold)
        for name in ["counts", "profiles", "planned_bits", "stopped", "stop_action", "stop_stage"]:
            assert torch.equal(shared[name], separate[name])
        assert separate["fallback_add_actions"].item() == separate["fallback_protect_actions"].item() == 0
    for kwargs in ({"add_threshold": 0}, {"add_threshold": -1, "protect_threshold": 0},
                   {"add_threshold": 0, "protect_threshold": float("nan")},
                   {"add_threshold": 0, "protect_threshold": float("inf")},
                   {"stop_threshold": 1, "add_threshold": 0, "protect_threshold": 0}):
        with pytest.raises(ValueError):
            plan_packets(*arguments, **kwargs)


def test_family_gate_is_recomputed_after_protection(monkeypatch):
    monkeypatch.setattr("modules.packet_protection.packet_error_rate", lambda snr, profile, *args: 0.5 ** profile.copies)

    class Predictor:
        num_stages = 2

        def __call__(self, own, *args, **kwargs):
            return {"task_gain": torch.ones_like(own[:, :, 0]), "drop_logits": torch.zeros_like(own[:, :, 0])}

    own = torch.ones(1, 1, 4)
    stages = torch.ones(1, 1, 2, 4)
    plan = plan_packets("predicted", Predictor(), own, own, own[:, 0], own[:, 0], stages, stages,
                        torch.ones(1, 1), 2, 16, 16, 1000, 10.0,
                        add_threshold=0.009, protect_threshold=0.0)
    # Initially .5*.5/36 < .009; after protecting the base .75*.5/36 > .009.
    assert plan["fallback_protect_actions"].item() >= 1
    assert plan["counts"].item() == 2


def test_link_budget_and_channel_monotonicity():
    assert packet_bits(256, PROFILES[0]) < packet_bits(256, PROFILES[1]) < packet_bits(256, PROFILES[2])
    assert manifest_bits(8, 4) > 0
    per = [packet_error_rate(10, profile, 256) for profile in PROFILES]
    assert per[0] > per[1] > per[2]
    assert packet_error_rate(0, PROFILES[2], 256) > packet_error_rate(20, PROFILES[2], 256)
    assert packet_error_rate(10, PROFILES[2], 256, iid_loss=1) == 1


def sample_plan(policy="predicted"):
    torch.manual_seed(2)
    batch, units, stages, hidden = 2, 3, 3, 16
    predictor = CounterfactualStageImportance(hidden, stages, 16, 4, 1, 0).eval()
    own = torch.randn(batch, units, hidden)
    partner = torch.randn(batch, units, hidden)
    stage = torch.randn(batch, units, stages, hidden) * 0.1
    other_stage = torch.randn_like(stage)
    plan = plan_packets(
        policy, predictor, own, partner, torch.randn(batch, hidden), torch.randn(batch, hidden),
        stage, other_stage, torch.ones(batch, units) / units, 2, 16, 16, 520, 10, 0.3,
        modality="image", generator=torch.Generator().manual_seed(4),
    )
    return plan


def test_planner_prefix_and_exact_bit_accounting():
    for policy in ("predicted", "uniform", "attention", "random", "predicted_no_uep"):
        plan = sample_plan(policy)
        profiles = plan["profiles"]
        assert bool((plan["planned_bits"] <= plan["bit_limit"]).all())
        assert bool((plan["counts"] >= 1).all())
        assert bool((profiles >= 0).sum(-1).eq(plan["counts"]).all())
        assert bool((profiles[:, :, 1:] >= 0).le(profiles[:, :, :-1] >= 0).all())
        assert bool(plan["retry_eligible"][:, :, 0].all())
        assert bool((plan["retry_eligible"] <= (profiles >= 0)).all())
        local_bits = sum((profiles == i).sum((1, 2)) * packet_bits(16, profile) for i, profile in enumerate(PROFILES))
        assert torch.equal(plan["planned_bits"], local_bits + plan["fixed_anchor_bits"])


def test_transmission_erasure_prefix_and_decoder():
    plan = sample_plan("uniform")
    local = torch.randint(0, 16, plan["profiles"].shape)
    anchor = torch.randint(0, 16, (2, 1, 2))
    good = transmit_packets(anchor, local, plan["profiles"], 16, 16, 30, 0,
                            torch.Generator().manual_seed(0))
    assert torch.equal(good["initial_bits"] + plan["manifest_bits"], plan["planned_bits"])
    assert bool((good["local_usable_mask"] <= (plan["profiles"] >= 0)).all())
    bad = transmit_packets(anchor, local, plan["profiles"], 16, 16, 10, 1,
                           torch.Generator().manual_seed(0))
    assert not bool(bad["anchor_usable_mask"].any())
    assert not bool(bad["local_usable_mask"].any())
    codec = RVQSimVQ(16, 3, 16)
    decoded = codec.decode_indices(bad["local_indices"], bad["local_usable_mask"])
    assert torch.allclose(decoded, torch.zeros_like(decoded))


def test_selective_retry_charged_and_bounded():
    plan = sample_plan("attention")
    local = torch.randint(0, 16, plan["profiles"].shape)
    anchor = torch.randint(0, 16, (2, 1, 2))
    retry_limit = packet_bits(16, symbols=2) + 32
    result = transmit_packets(anchor, local, plan["profiles"], 16, 16, 10, 1,
                              torch.Generator().manual_seed(1), 1, retry_limit,
                              plan["selected_gain"], plan["retry_eligible"])
    assert bool((result["retry_count"] <= 1).all())
    assert bool((result["retry_bits"] <= retry_limit).all())
    assert bool((result["retry_bits"] > 0).all())


def test_anchor_training_has_task_gradient():
    torch.manual_seed(7)
    codec = RVQSimVQ(16, 2, 16)
    codec.stages[0].requires_grad_(False)
    local = RVQSimVQ(16, 2, 16).eval()
    receiver = RetrievalReceiver(16).eval()
    semantic = {
        "image_global": torch.randn(3, 16), "text_global": torch.randn(3, 16),
        "image_units": torch.randn(3, 3, 16), "text_units": torch.randn(3, 3, 16),
    }
    loss, details = compute_losses(codec, receiver, semantic, local, ["a", "b", "c"], True)
    loss.backward()
    assert torch.isfinite(loss)
    assert details["task"] > 0
    assert any(parameter.grad is not None and bool(parameter.grad.abs().sum() > 0)
               for parameter in codec.parameters())
    assert all(p.grad is None for p in codec.stages[0].parameters())
    assert details["distillation"] >= 0


def test_anchor_codebook_initialization_uses_requested_device():
    class Encoder:
        def __call__(self, **batch):
            return {"image_global": batch["image"], "text_global": batch["text"]}

    codec = RVQSimVQ(8, 2, 4)
    loader = [{"image": torch.randn(6, 8), "text": torch.randn(6, 8)}]
    initialize_from_globals(codec, Encoder(), loader, torch.device("cpu"), max_batches=1)
    assert all(torch.isfinite(stage.codebook).all() for stage in codec.stages)


@pytest.mark.parametrize("policy", ["predicted", "stop_1.0", "split_1.0_1.0", "split_1.0_0.0", "split_0.0_1.0"])
def test_end_to_end_packet_decode_statistics(policy):
    torch.manual_seed(5)
    hidden, stages = 16, 3
    local = RVQSimVQ(hidden, stages, 16).eval()
    anchor = RVQSimVQ(hidden, 2, 16).eval()
    predictor = CounterfactualStageImportance(hidden, stages, 16, 4, 1, 0).eval()
    def objects():
        units = torch.randn(2, 3, hidden)
        globals_ = torch.randn(2, hidden)
        local_quant = local(units)
        anchor_quant = anchor(globals_[:, None])
        return {"globals": globals_, "units": units, "attention": torch.ones(2, 3) / 3,
                "ids": ["object_0", "object_1"],
                "local_stages": local_quant["stage_quantized"],
                "local_indices": local_quant["indices"],
                "anchor_indices": anchor_quant["indices"]}
    own, partner = objects(), objects()
    args = SimpleNamespace(batch_size=2, max_retransmissions=0, retry_budget_bits=0,
                           link_bitrate_bps=1_000_000, round_trip_ms=10, anchor_copies=3,
                           calibrate_stop=policy.startswith(("stop_", "split_")), separate_stop=policy.startswith("split_"))
    global_decoded, local_decoded, stats = transmit_modality(
        policy, predictor, anchor, local, own, partner, torch.arange(2),
        "image", 520, 10, 0.1, 0, args, torch.device("cpu"),
    )
    assert global_decoded.shape == own["globals"].shape
    assert local_decoded.shape == own["units"].shape
    assert stats["planned_bits"] == stats["initial_bits"]
    assert stats["transmitted_bits"] <= stats["bit_limit"]
    assert 0 <= stats["goodput"] <= 1
    assert stats["mean_latency_ms"] > 0
    assert stats["usable_goodput"] <= stats["goodput"]
    assert sum(stats[k] for k in ("local_single", "local_repeat2", "local_repeat3")) == stats["sent_packets"] - stats["objects"]
    assert stats["stop_before_add_count"] + stats["stop_before_protect_count"] == stats["stopped_objects"]
    assert stats["protection_actions"] == stats["local_repeat2"] + 2 * stats["local_repeat3"]
    detail = stats["stop_diagnostics"]
    assert sum(sum(v) for v in detail["stopped_next_action_by_stage"].values()) == stats["stopped_objects"]
    assert sum(detail["sent_local_packets_by_stage"]) - 6 == stats["optional_add_actions"]
    assert stats["fallback_add_actions"] <= stats["optional_add_actions"]
    assert stats["fallback_protect_actions"] <= stats["protection_actions"]
    if policy in ("stop_1.0", "split_1.0_1.0"):
        assert stats["stopped_objects"] == 2
        assert stats["optional_add_actions"] == stats["protection_actions"] == 0
        assert detail["candidate_gain_per_bit_at_stop"]["best"]["count"] == 2
        assert detail["sent_local_packets_by_stage"] == [6, 0, 0]
    elif policy == "predicted":
        assert detail["candidate_gain_per_bit_at_stop"]["best"]["mean"] is None
    import json
    json.dumps(stats, allow_nan=False)


def test_prefix_protection_gain_includes_downstream_packets():
    values = torch.tensor([[[1.0, 2.0, 3.0]]])
    profiles = torch.zeros(1, 1, 3, dtype=torch.long)
    success = torch.tensor([0.5, 0.75, 0.875])
    gains, _ = prefix_upgrade_gain(values, profiles, success)
    base_utility = (values * success[profiles].cumprod(-1)).sum()
    for stage in range(3):
        upgraded = profiles.clone()
        upgraded[:, :, stage] += 1
        exact = (values * success[upgraded].cumprod(-1)).sum() - base_utility
        assert torch.allclose(gains[0, 0, stage], exact)
    assert gains[0, 0, 0] > gains[0, 0, -1]


def test_separate_calibration_and_frozen_cli_cpu_smoke(monkeypatch, tmp_path):
    """Exercise the real CLI/save/resume path with tiny synthetic features/codecs."""
    import json
    import sys
    from pathlib import Path
    from scripts import eval_protected_transmission as script
    from utils.transmission_reporting import expected_keys

    hidden, stages = 16, 2
    local = RVQSimVQ(hidden, stages, 16).eval()
    anchor = RVQSimVQ(hidden, 2, 16).eval()
    predictor = CounterfactualStageImportance(hidden, stages, 16, 4, 1, 0).eval()
    receiver = RetrievalReceiver(hidden).eval()
    encoder = SimpleNamespace(shared_aggregator=SimpleNamespace(num_units=2))
    monkeypatch.setattr(script, "load_models", lambda *args: (
        encoder, receiver, None, local, predictor, anchor, {"importance": Path("synthetic_model")}))
    monkeypatch.setattr(script, "SplitRetrievalEvalData", lambda *args: SimpleNamespace(
        images=["a", "b"], captions=[str(i) for i in range(10)],
        image_to_text_gt=[list(range(5)), list(range(5, 10))], text_to_image_gt=[0] * 5 + [1] * 5))

    def encode(model, processor, items, *args, **kwargs):
        return torch.randn(len(items), hidden), torch.randn(len(items), 2, hidden), torch.ones(len(items), 2)

    monkeypatch.setattr(script, "encode_images_raw", encode)
    monkeypatch.setattr(script, "encode_texts_raw", encode)
    monkeypatch.setattr(script, "read_split_ids", lambda path: [str(path)])
    # Fingerprints and split readers are deterministic stubs only in this test.
    monkeypatch.setattr(script, "file_fingerprint", lambda path: str(path))
    calibration_path, test_path = tmp_path / "calibration.json", tmp_path / "test.json"
    common = ["script", "--device", "cpu", "--batch-size", "10", "--ks", "1",
              "--bit-budgets", "300,336", "--snrs", "20", "--iid-losses", "0", "--realizations", "2", "--resume"]
    calibration_args = common + ["--calibrate-stop", "--separate-stop", "--test-split", "validation",
                                 "--add-threshold-grid", "0,0.004", "--protect-threshold-grid", "0,0.004",
                                 "--output", str(calibration_path)]
    monkeypatch.setattr(sys, "argv", calibration_args)
    script.main()
    result = json.loads(calibration_path.read_text())
    assert result["status"] == "complete"
    assert result["progress"] == {"completed": 16, "expected": 16}
    assert len(result["threshold_calibration"]["ablations"]) == 3
    # Continue a complete calibration: no duplicate journal entries or cells.
    script.main()
    assert len(calibration_path.with_suffix(".jsonl").read_text().splitlines()) == 16
    monkeypatch.setattr(sys, "argv", common + ["--stop-calibration", str(calibration_path), "--test-split", "test",
        "--policies", "predicted,predicted_stop_shared,predicted_stop_add,predicted_stop_protect,predicted_stop_split",
        "--output", str(test_path)])
    script.main()
    result = json.loads(test_path.read_text())
    assert result["status"] == "complete"
    assert set(result["results"]) == set(expected_keys(result))
    assert result["progress"] == {"completed": 22, "expected": 22}
    assert "snr_20/loss_0" in result["frozen_stop_thresholds"]
    assert len(result["frozen_stop_ablation_thresholds"]) == 3
    assert any("predicted_stop_split_minus_predicted_stop_shared" in key for key in result["paired_differences"])


def test_degraded_channel_activates_local_repetition_and_ablation_disables_it():
    assert bool((sample_plan("uniform")["profiles"] > 0).any())
    assert not bool((sample_plan("predicted_no_uep")["profiles"] > 0).any())


def test_atomic_anchor_repetition_matches_model_and_is_batch_invariant():
    batch = 12000
    anchor = torch.zeros(batch, 1, 8, dtype=torch.long)
    local = torch.zeros(batch, 1, 1, dtype=torch.long)
    profiles = torch.zeros_like(local)
    uniforms = torch.rand(batch, 4, 2, 2, generator=torch.Generator().manual_seed(7))
    result = transmit_packets(anchor, local, profiles, 256, 256, 10, 0.3, uniforms=uniforms)
    # Every stage in an atomic anchor has the same delivery state.
    assert torch.equal(result["anchor_usable_mask"], result["anchor_usable_mask"][:, :, :1].expand_as(anchor))
    observed_loss = 1 - result["anchor_usable_mask"][:, 0, 0].float().mean().item()
    expected_loss = packet_error_rate(10, PROFILES[-1], 256, 0.3, symbols=8)
    assert abs(observed_loss - expected_loss) < 0.015
    half = transmit_packets(anchor[:10], local[:10], profiles[:10], 256, 256, 10, 0.3, uniforms=uniforms[:10])
    assert torch.equal(half["anchor_received_mask"], result["anchor_received_mask"][:10])
    assert torch.equal(half["local_received_mask"], result["local_received_mask"][:10])
    assert bool((result["initial_bits"] == 3 * (8 * 8 + 32) + 40).all())


def test_retry_does_not_waste_budget_on_broken_prerequisite():
    anchor = torch.zeros(1, 1, 2, dtype=torch.long)
    local = torch.zeros(1, 1, 2, dtype=torch.long)
    profiles = torch.zeros_like(local)
    draws = torch.full((1, 4, 2, 3), 0.5)
    draws[:, :, 1, 0] = 0.99  # anchor arrives
    draws[:, :, 1, 1:] = 0.0  # foundation always fails
    draws[:, 3, 1, 2] = 0.99  # enhancement retry would succeed, but unusable
    result = transmit_packets(anchor, local, profiles, 16, 16, 10, 0.1,
                              max_retransmissions=1, retry_budget_bits=500,
                              local_retry_priority=torch.tensor([[[1.0, 100.0]]]), uniforms=draws)
    assert result["retry_count"].item() == 1
    assert result["feedback_bits"].item() == 32
    assert result["retry_bits"].item() == 36 + 32
    assert not bool(result["local_usable_mask"].any())


def test_distillation_detaches_teacher_and_preserves_student_gradient():
    teacher = torch.randn(4, 4, requires_grad=True)
    student = torch.randn(4, 4, requires_grad=True)
    loss = distillation_loss(student, teacher)
    loss.backward()
    assert teacher.grad is None
    assert student.grad is not None and bool(student.grad.abs().sum() > 0)
    assert abs(float(distillation_loss(teacher, teacher).detach())) < 1e-6


def test_full_pool_matches_receiver_cosine_for_nonunit_global_norms():
    receiver = RetrievalReceiver(2).eval()
    image = torch.eye(2)
    text = torch.tensor([[1.0, 0.1], [0.2, 1.0]])
    local = torch.zeros(2, 1, 2)
    metrics = evaluate_full_pool_recall(
        receiver, image * torch.tensor([[0.01], [50.0]]), local,
        text * torch.tensor([[0.01], [100.0]]), local,
        [[0], [1]], [0, 1], (1,), 1, 1, torch.device("cpu"), "cosine regression",
    )
    assert metrics["i2t_R@1"] == metrics["t2i_R@1"] == 100


def test_anchor_training_entrypoint_extends_checkpoint_without_changing_copied_stages(tmp_path, monkeypatch):
    import json
    import scripts.train_global_anchor as training
    from utils.importance_io import file_fingerprint

    torch.manual_seed(17)
    encoder_path, local_path = tmp_path / "encoder.bin", tmp_path / "local.bin"
    encoder_path.write_bytes(b"frozen encoder fixture")
    local_path.write_bytes(b"frozen local codec fixture")
    train_split, val_split = tmp_path / "train.txt", tmp_path / "val.txt"
    train_split.write_text("train-image\n")
    val_split.write_text("val-image\n")
    source = RVQSimVQ(8, 2, 4)
    source_path = tmp_path / "anchor.bin"
    torch.save({"model_version": "global_anchor_rvq_v1", "state_dict": source.state_dict(),
                "config": {"hidden_dim": 8, "stages": 2, "codebook_size": 4},
                "provenance": {"encoder_sha256": file_fingerprint(encoder_path),
                               "rvq_sha256": file_fingerprint(local_path)}}, source_path)
    semantic = {"image_global": torch.randn(4, 8), "text_global": torch.randn(4, 8),
                "image_units": torch.randn(4, 2, 8), "text_units": torch.randn(4, 2, 8)}
    class Encoder:
        proj_dim = 8
        def __call__(self, **kwargs):
            return kwargs
    class Loader:
        def __len__(self):
            return 1
        def __iter__(self):
            yield {**semantic, "image_groups": ["a", "b", "c", "d"], "sample_ids": ["a", "b", "c", "d"]}
    receiver = RetrievalReceiver(8).requires_grad_(False).eval()
    local = RVQSimVQ(8, 2, 4).requires_grad_(False).eval()
    output = tmp_path / "trained"
    args = SimpleNamespace(stages=3, codebook_size=4, epochs=1, batch_size=4,
                           init_batches=1, lr=2e-5, output_dir=str(output), device="cpu",
                           max_train_pairs=None, max_validation_pairs=None, num_workers=0,
                           encoder_checkpoint=str(encoder_path), rvq_checkpoint=str(local_path),
                           init_from=str(source_path), tune_initial_stages=False)
    monkeypatch.setattr(training, "arguments", lambda: args)
    monkeypatch.setattr(training, "QuantTrainConfig", lambda **kw: SimpleNamespace(
        **kw, train_split_file=str(train_split), validation_split_file=str(val_split)))
    monkeypatch.setattr(training, "build_frozen_semantic_system", lambda *a: (Encoder(), receiver, None, {}))
    monkeypatch.setattr(training, "load_frozen_rvq", lambda *a: (local, {}))
    monkeypatch.setattr(training, "make_loader", lambda *a: Loader())
    training.main()
    last = torch.load(output / "last/pytorch_model.bin", weights_only=False)
    assert last["epoch"] == 1 and last["config"]["frozen_initial_stages"] == 2
    assert last["model_version"] == "global_anchor_rvq_v2"
    for name, tensor in source.state_dict().items():
        assert torch.equal(last["state_dict"][name], tensor)
    records = [json.loads(line) for line in (output / "train_log.jsonl").read_text().splitlines()]
    assert [record["epoch"] for record in records] == [0, 1]
    assert (output / "best/pytorch_model.bin").is_file()
