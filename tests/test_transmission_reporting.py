import copy
import csv
import json

import pytest

from utils.transmission_reporting import (
    EVAL_SOURCE, LEGACY_EVAL_SHA256, expected_keys, export_reports,
    mean_interval, merge_previous, refresh_summary, summarize_results,
)


def result_fixture():
    result = {
        "status": "running", "protocol_version": "v2", "scoring_version": "cosine",
        "test_split_sha256": "split", "candidate_pool": {"unique_images": 1000, "captions": 5000},
        "score_weights": {"global": 0.4}, "protocol": {"channel": "independent copies"},
        "checkpoints": {"anchor": {"sha256": "anchor"}},
        "source_sha256": {EVAL_SOURCE: "new-eval", "modules/packet_protection.py": "packets"},
        "arguments": {"skip_baselines": True, "baselines_only": False, "anchor_copies": 3},
        "bit_budgets": [1024, 2048], "snrs": [10.0], "iid_losses": [0.3],
        "realizations": 3, "ks": [1, 5, 10], "policies": ["predicted", "uniform"], "results": {},
    }
    return result


def test_student_t_interval_and_single_draw():
    stats = mean_interval([1, 2, 3])
    assert stats["mean"] == 2
    assert stats["sample_std"] == 1
    assert stats["ci95_low"] == pytest.approx(-0.484137712, abs=1e-8)
    assert stats["ci95_high"] == pytest.approx(4.484137712, abs=1e-8)
    assert mean_interval([10])["ci95_low"] is None
    with pytest.raises(ValueError):
        mean_interval([float("nan")])


def test_paired_interval_uses_matched_draws_not_independent_errors():
    records = {}
    for run, value in enumerate((1, 100, 1000)):
        records[f"bits_2048/snr_10/loss_0.3/run_{run}/predicted"] = {"rsum": value + 10, "i2t_R@7": value,
                                                                               "image": {"bits_per_object": 2048}}
        records[f"bits_2048/snr_10/loss_0.3/run_{run}/uniform"] = {"rsum": value, "i2t_R@7": value - 1}
    records["bits_2048/snr_10/loss_0.3/run_3/predicted"] = {"rsum": 9999}
    summary, paired = summarize_results(records)
    delta = paired["bits_2048/snr_10/loss_0.3/predicted_minus_uniform"]
    assert delta["realizations"] == 3
    assert delta["rsum"]["mean"] == delta["rsum"]["ci95_low"] == delta["rsum"]["ci95_high"] == 10
    assert delta["i2t_R@7"]["mean"] == 1
    assert summary["bits_2048/snr_10/loss_0.3/predicted"]["image.bits_per_object"]["n"] == 3


def test_reuse_and_resume_guard_against_mixing_or_discarding_results():
    current = result_fixture()
    previous = copy.deepcopy(current)
    key = expected_keys(previous)[0]
    previous["results"][key] = {"rsum": 300}
    previous["source_sha256"][EVAL_SOURCE] = LEGACY_EVAL_SHA256
    assert merge_previous(current, previous) == 1
    refresh_summary(current)
    assert current["progress"] == {"completed": 1, "expected": 12}
    for field in ("protocol_version", "test_split_sha256", "candidate_pool", "score_weights"):
        bad = copy.deepcopy(previous)
        bad[field] = "different"
        with pytest.raises(ValueError, match=field):
            merge_previous(current, bad)
    bad = copy.deepcopy(previous)
    bad["ks"] = [1, 5]
    with pytest.raises(ValueError, match="ks"):
        merge_previous(current, bad)
    for name in (EVAL_SOURCE, "modules/packet_protection.py"):
        bad = copy.deepcopy(previous)
        bad["source_sha256"][name] = "unknown-change"
        with pytest.raises(ValueError, match="source"):
            merge_previous(current, bad)
    bad = copy.deepcopy(previous)
    bad["checkpoints"]["anchor"]["sha256"] = "changed-weights"
    with pytest.raises(ValueError, match="checkpoint"):
        merge_previous(current, bad)
    bad = copy.deepcopy(previous)
    bad["arguments"]["anchor_copies"] = 1
    with pytest.raises(ValueError, match="anchor_copies"):
        merge_previous(current, bad)
    smaller = copy.deepcopy(current)
    smaller["bit_budgets"] = [2048]
    with pytest.raises(ValueError, match="discard"):
        merge_previous(smaller, previous, preserve_all=True)
    smaller["results"] = {}
    assert merge_previous(smaller, previous) == 0


def test_exports_include_partial_status_channel_metrics_and_curves(tmp_path, monkeypatch):
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "matplotlib"))
    result = result_fixture()
    for key in expected_keys(result):
        result["results"][key] = {"rsum": 300, "i2t_R@1": 40, "t2i_R@1": 30,
                                  "image": {"bits_per_object": 1008}}
    output = tmp_path / "sweep.json"
    directory = export_reports(result, output)
    rows = list(csv.DictReader((directory / "summary.csv").open()))
    assert any(r["metric"] == "image.bits_per_object" and r["mean"] == "1008.0" for r in rows)
    assert json.loads((directory / "report_info.json").read_text())["evaluation_status"] == "running"
    for metric in ("rsum", "i2t_R1", "t2i_R1"):
        for suffix in ("png", "pdf"):
            assert (directory / f"rate_{metric}.{suffix}").stat().st_size > 100


@pytest.mark.parametrize("calibrate", [False, True])
def test_main_recovers_after_interruption_without_recomputing_finished_cells(tmp_path, monkeypatch, calibrate):
    """Exercise the real CLI loop/checkpoint journal with tiny stand-in features."""
    import sys
    from types import SimpleNamespace
    import torch
    from scripts import eval_protected_transmission as evaluation

    split = tmp_path / "split.txt"
    split.write_text("fixture")
    output = tmp_path / "result.json"
    monkeypatch.setattr(sys, "argv", ["eval", "--device", "cpu", "--ks", "1", "--bit-budgets", "1024",
                                    "--snrs", "10", "--iid-losses", "0.3", "--realizations", "2",
                                    "--policies", "predicted,uniform", "--skip-baselines", "--resume",
                                    "--test-split", str(split), "--output", str(output)])
    if calibrate:
        sys.argv.extend(["--calibrate-stop", "--stop-threshold-grid", "0,0.01"])
        monkeypatch.setattr(evaluation, "read_split_ids", lambda path: ["validation"] if str(path) == str(split) else ["heldout"])
    codec = SimpleNamespace(num_stages=2, codebook_size=16)
    encoder = SimpleNamespace(shared_aggregator=SimpleNamespace(num_units=2))
    monkeypatch.setattr(evaluation, "load_models", lambda *a: (encoder, None, None, codec, None, codec, {"anchor": split}))
    data = SimpleNamespace(images=["a", "b"], captions=["one", "two"], image_to_text_gt=[[0], [1]], text_to_image_gt=[0, 1])
    monkeypatch.setattr(evaluation, "SplitRetrievalEvalData", lambda *a: data)
    monkeypatch.setattr(evaluation, "get_score_weights", lambda *a: {"global": 0.4})
    encode = lambda *a, **kw: (torch.ones(2, 4), torch.ones(2, 2, 4), torch.ones(2, 2))
    monkeypatch.setattr(evaluation, "encode_images_raw", encode)
    monkeypatch.setattr(evaluation, "encode_texts_raw", encode)
    monkeypatch.setattr(evaluation, "quantize", lambda codec, units, *a:
                        (units.unsqueeze(2).expand(-1, -1, 2, -1), torch.zeros(*units.shape[:2], 2, dtype=torch.long)))
    monkeypatch.setattr(evaluation, "transmit_modality", lambda *a:
                        (torch.ones(2, 4), torch.ones(2, 2, 4), {"bits_per_object": 1024}))
    monkeypatch.setattr(evaluation, "export_reports", lambda *a: tmp_path)
    completed = []

    def interrupt(*args):
        if completed:
            raise RuntimeError("simulated interruption")
        completed.append(args[-1])
        return {"rsum": 100}

    monkeypatch.setattr(evaluation, "evaluate_full_pool_recall", interrupt)
    with pytest.raises(RuntimeError, match="simulated interruption"):
        evaluation.main()
    saved = json.loads(output.read_text())
    assert saved["status"] == "running"
    assert len(saved["results"]) == 1
    # Simulate an interrupted JSONL append; resume must rebuild from JSON.
    output.with_suffix(".jsonl").write_text('{"truncated":')

    def finish(*args):
        assert args[-1] not in completed
        completed.append(args[-1])
        return {"rsum": 101}

    monkeypatch.setattr(evaluation, "evaluate_full_pool_recall", finish)
    evaluation.main()
    saved = json.loads(output.read_text())
    assert saved["status"] == "complete"
    assert saved["progress"] == {"completed": 4, "expected": 4}
    assert len(completed) == 4
    journal = [json.loads(line) for line in output.with_suffix(".jsonl").read_text().splitlines()]
    assert len(journal) == len({row["key"] for row in journal}) == 4
    if calibrate:
        assert saved["threshold_calibration"]["selected"]["snr_10/loss_0.3"]["threshold"] in (0, 0.01)
        assert saved["calibration_image_ids"] == ["validation"]
