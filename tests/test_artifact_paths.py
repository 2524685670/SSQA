"""Exercise CLI destinations and strict reuse after the output-path migration."""

import copy
import importlib
import json
import sys
from pathlib import Path

import pytest

from utils import artifact_paths
from utils.source_compatibility import migration_record, normalize_path_only_sources
from utils.transmission_reporting import expected_keys, merge_previous


@pytest.mark.parametrize("module,option,relative", [
    ("eval_head_ablation", "output_json", "evaluations/encoder/test_retrieval.json"),
    ("eval_rvq_simvq", "output_json", "evaluations/rvq/test_stage_sweep.json"),
    ("eval_counterfactual_importance", "output", "evaluations/importance/importance_eval_v3.json"),
    ("eval_importance_full_retrieval", "output", "evaluations/importance/full_pool_retrieval_v3.json"),
])
def test_evaluation_cli_defaults_are_independent_of_working_directory(monkeypatch, tmp_path, module, option, relative):
    monkeypatch.chdir(tmp_path)
    script = importlib.import_module("scripts." + module)
    argv = ["script"] + (["--checkpoint", "some_run/best"] if module.startswith("eval_" + "counterfactual") or module == "eval_importance_full_retrieval" else [])
    monkeypatch.setattr(sys, "argv", argv)
    args = script.parse_args()
    assert Path(getattr(args, option)) == artifact_paths.ARTIFACT_ROOT / relative
    monkeypatch.setattr(sys, "argv", argv + ["--" + option.replace("_", "-"), "custom/result.json"])
    assert getattr(script.parse_args(), option) == "custom/result.json"


@pytest.mark.parametrize("arguments,relative", [
    ([], "transmission/protected_rate_sweep.json"),
    (["--calibrate-stop"], "calibration/stop_calibration_fine.json"),
    (["--calibrate-stop", "--separate-stop"], "calibration/stop_calibration_actions.json"),
    (["--reselect-stop-from", "old.json"], "calibration/stop_calibration_quality_first.json"),
    (["--baselines-only"], "transmission/quantized_baselines.json"),
    (["--max-images", "20"], "transmission/smoke/protected_rate_sweep.json"),
    (["--stop-calibration", "stop_calibration_quality_first.json"], "transmission/protected_stop_quality_first_sweep.json"),
    (["--stop-calibration", "stop_calibration_quality_snr10_loss0_upper.json"], "transmission/protected_stop_quality_snr10_loss0_sweep.json"),
    (["--stop-calibration", "stop_calibration_quality_snr10_extended.json", "--iid-losses", "0.3"], "transmission/protected_stop_quality_snr10_loss03_sweep.json"),
    (["--stop-calibration", "stop_calibration_quality_snr20_loss03_extended.json"], "transmission/protected_stop_quality_snr20_loss03_sweep.json"),
])
def test_transmission_modes_follow_the_archive_layout(monkeypatch, arguments, relative):
    from scripts import eval_protected_transmission as script
    monkeypatch.setattr(sys, "argv", ["script", *arguments])
    assert artifact_paths.transmission_output(script.parse_args()) == artifact_paths.ARTIFACT_ROOT / relative


def test_partial_allocation_and_explicit_output_do_not_write_into_checkpoints(tmp_path):
    assert artifact_paths.allocation_output(0) == artifact_paths.ARTIFACT_ROOT / "evaluations/importance/allocation_eval_v3_full.json"
    assert artifact_paths.allocation_output(25).name == "allocation_eval_v3_25batches.json"
    assert artifact_paths.allocation_output(0, tmp_path / "custom.json") == tmp_path / "custom.json"


def test_report_only_reads_default_archive_and_writes_sibling_report(monkeypatch, tmp_path):
    from scripts import eval_protected_transmission as script
    monkeypatch.setattr(artifact_paths, "ARTIFACT_ROOT", tmp_path / "artifacts")
    output = artifact_paths.ARTIFACT_ROOT / "transmission/protected_rate_sweep.json"
    output.parent.mkdir(parents=True)
    output.write_text(json.dumps({"status": "complete", "results": {"saved": 42}}))

    def export(result, path):
        assert path == output and result["results"] == {"saved": 42}
        report = path.with_name(path.stem + "_report")
        report.mkdir()
        (report / "summary.csv").write_text("saved\n42\n")
        return report

    monkeypatch.setattr(script, "export_reports", export)
    monkeypatch.setattr(script, "load_models", lambda *args: pytest.fail("report-only loaded models"))
    monkeypatch.setattr(sys, "argv", ["script", "--report-only"])
    script.main()
    assert (output.parent / "protected_rate_sweep_report/summary.csv").is_file()
    assert json.loads(output.read_text())["results"] == {"saved": 42}


def reuse_fixture(sources):
    return {"status": "complete", "protocol_version": "v2", "scoring_version": "cosine",
            "test_split_sha256": "split", "candidate_pool": {"unique_images": 1, "captions": 5},
            "score_weights": {"global": 0.4}, "protocol": {}, "checkpoints": {"model": {"sha256": "weights"}},
            "source_sha256": sources, "arguments": {"skip_baselines": True}, "ks": [1],
            "bit_budgets": [1024], "snrs": [20], "iid_losses": [0], "realizations": 1,
            "policies": ["predicted"], "results": {}}


def test_only_the_exact_audited_path_migration_can_reuse_archived_sources():
    record = migration_record()
    old = reuse_fixture(record["previous_sources"])
    old["results"][expected_keys(old)[0]] = {"rsum": 123}
    new = reuse_fixture(record["current_sources"])
    assert merge_previous(new, old) == 1
    assert normalize_path_only_sources(record["previous_sources"], record["current_sources"]) == record["current_sources"]
    # Neither changing computation afterwards nor inventing an old fingerprint is allowed.
    for which in ["old", "new"]:
        previous, current = copy.deepcopy(old), reuse_fixture(dict(record["current_sources"]))
        (previous if which == "old" else current)["source_sha256"]["modules/packet_protection.py"] = "unreviewed-computation"
        with pytest.raises(ValueError, match="source"):
            merge_previous(current, previous)
    assert old["source_sha256"] == record["previous_sources"]
