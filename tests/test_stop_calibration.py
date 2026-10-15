import copy
from types import SimpleNamespace

import pytest

from utils.stop_calibration import (
    DEFAULT_THRESHOLDS, STOP_VERSION, condition_key, parse_thresholds, policy_threshold, select_thresholds,
    threshold_policy, validate_calibration, validate_disjoint,
    SPLIT_STOP_VERSION, SPLIT_POLICIES, planner_thresholds,
    QUALITY_SELECTION_VERSION, PRE_QUALITY_SOURCES, reselect_validation,
)
from utils.transmission_reporting import PRE_STOP_SOURCES, expected_keys, merge_previous, summarize_results


def calibration_fixture():
    result = {
        "status": "complete", "arguments": {"skip_baselines": True, "baselines_only": False,
            "anchor_copies": 3, "max_retransmissions": 0, "retry_budget_bits": 0, "image_context_caption": 0},
        "stop_configuration": {"mode": "calibration", "version": STOP_VERSION, "thresholds": [0, 0.01, 0.03],
                               "max_drop": 1.0, "tie_tolerance": 0.5},
        "policies": [threshold_policy(v) for v in (0, 0.01, 0.03)], "bit_budgets": [1024, 2048],
        "snrs": [10.0], "iid_losses": [0.3], "realizations": 3, "ks": [1, 5, 10],
        "results": {}, "calibration_image_ids": ["validation_a"],
        "checkpoints": {"importance": {"sha256": "model"}}, "source_sha256": {"module": "source"},
        "protocol_version": "v2", "scoring_version": "v2", "score_weights": {"global": 0.4}, "protocol": {},
    }
    for key in expected_keys(result):
        policy = key.rsplit("/", 1)[-1]
        score = {"stop_0.0": 100, "stop_0.01": 103, "stop_0.03": 102.8}[policy]
        bits = {"stop_0.0": 1000, "stop_0.01": 950, "stop_0.03": 900}[policy]
        result["results"][key] = {"rsum": score, "image": {"bits_per_object": bits}, "text": {"bits_per_object": bits}}
    return result


def test_selection_prefers_near_best_efficiency_and_guards_each_budget():
    result = calibration_fixture()
    chosen = select_thresholds(result)["selected"][condition_key(10, 0.3)]
    assert chosen["threshold"] == 0.03
    assert chosen["positive_grid_boundary"]
    # A good mean cannot hide a damaging result at one validation budget.
    for key, record in result["results"].items():
        if key.endswith("stop_0.03"):
            record["rsum"] = 98 if key.startswith("bits_1024/") else 150
    chosen = select_thresholds(result)["selected"][condition_key(10, 0.3)]
    assert chosen["threshold"] == 0.01
    assert not chosen["candidates"][-1]["admissible"]
    for key, record in result["results"].items():
        if not key.endswith("stop_0.0"):
            record["rsum"] = 0
    assert select_thresholds(result)["selected"][condition_key(10, 0.3)]["threshold"] == 0


def test_selection_requires_full_validation_and_realizations():
    assert parse_thresholds(DEFAULT_THRESHOLDS) == [0, 0.003, 0.004, 0.005, 0.006, 0.007, 0.008, 0.009, 0.01]
    result = calibration_fixture()
    del result["results"][next(iter(result["results"]))]
    with pytest.raises(ValueError, match="complete"):
        select_thresholds(result)
    result = calibration_fixture()
    result["realizations"] = 1
    with pytest.raises(ValueError, match="two"):
        select_thresholds(result)
    for raw in ("0", "0,-1", "0,nan", "0,inf", "0.01,0.03"):
        with pytest.raises(ValueError):
            parse_thresholds(raw)


def test_action_diagnostics_export_and_candidate_table_do_not_invent_missing_data(tmp_path):
    import csv
    import json
    from utils.transmission_reporting import export_stop_diagnostics

    result = calibration_fixture()
    first = next(iter(result["results"].values()))
    first["image"].update(objects=1000, stopped_objects=3, stop_before_add_count=1,
                          stop_before_protect_count=2, stop_before_protect_base_count=1,
                          stop_diagnostics={
        "candidate_gain_per_bit_at_stop": {"best": {"count": 3, "sum": 0.009, "mean": 0.003},
                                            "add": {"count": 0, "sum": 0, "mean": None},
                                            "protect": {"count": 2, "sum": 0.004, "mean": 0.002}},
        "stopped_next_action_by_stage": {"add": [0, 1], "protect": [1, 1]},
        "sent_local_packets_by_stage": [8000, 2000],
    })
    result["threshold_calibration"] = select_thresholds(result)
    export_stop_diagnostics(result, tmp_path)
    with (tmp_path / "stop_action_diagnostics.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert len(rows) == 1  # Old records without diagnostics remain absent.
    assert rows[0]["add_gain_count"] == "0" and rows[0]["add_gain_mean"] == ""
    assert json.loads(rows[0]["stop_protect_stage_counts"]) == [1, 1]
    with (tmp_path / "calibration_candidates.csv").open() as stream:
        candidates = list(csv.DictReader(stream))
    assert len(candidates) == 6
    assert sum(row["selected"] == "True" for row in candidates) == 2


def test_frozen_calibration_rejects_data_leakage_changed_models_and_tampering():
    calibration = calibration_fixture()
    calibration["threshold_calibration"] = select_thresholds(calibration)
    current = copy.deepcopy(calibration)
    current["evaluation_image_ids"] = ["test_a"]
    validate_calibration(calibration, current)
    for train, test in (([], ["validation_a"]), (["validation_a"], [])):
        with pytest.raises(ValueError, match="disjoint"):
            validate_disjoint(["validation_a"], test, train)
    current["evaluation_image_ids"] = ["validation_a"]
    with pytest.raises(ValueError, match="disjoint"):
        validate_calibration(calibration, current)
    current["evaluation_image_ids"] = ["test_a"]
    current["checkpoints"]["importance"]["sha256"] = "different"
    with pytest.raises(ValueError, match="checkpoint"):
        validate_calibration(calibration, current)
    current["checkpoints"] = copy.deepcopy(calibration["checkpoints"])
    calibration["threshold_calibration"]["selected"][condition_key(10, 0.3)]["threshold"] = 0
    with pytest.raises(ValueError, match="selection"):
        validate_calibration(calibration, current)


def test_stop_policy_and_paired_report_use_frozen_threshold():
    calibration = calibration_fixture()
    calibration["threshold_calibration"] = select_thresholds(calibration)
    args = SimpleNamespace(loaded_stop_calibration=calibration)
    assert policy_threshold("predicted_stop", 10, 0.3, args) == ("predicted", 0.03)
    assert policy_threshold("predicted", 10, 0.3, args) == ("predicted", 0)
    with pytest.raises(ValueError):
        policy_threshold("stop_0.01", 10, 0.3, args)
    records = {}
    for run in range(3):
        records[f"bits_2048/snr_10/loss_0.3/run_{run}/predicted"] = {"rsum": 100 + run}
        records[f"bits_2048/snr_10/loss_0.3/run_{run}/predicted_stop"] = {"rsum": 105 + run}
    _, paired = summarize_results(records)
    assert paired["bits_2048/snr_10/loss_0.3/predicted_stop_minus_predicted"]["rsum"]["ci95_low"] == 5


def test_old_sweep_reuse_is_restricted_to_audited_baselines():
    old = calibration_fixture()
    old.update(policies=["predicted"], results={}, source_sha256=dict(PRE_STOP_SOURCES))
    old.pop("stop_configuration")
    key = expected_keys(old)[0]
    old["results"][key] = {"rsum": 100}
    current = copy.deepcopy(old)
    current.update(results={}, stop_configuration={"mode": "frozen", "calibration_sha256": "new"})
    current["source_sha256"] = {name: "new" for name in PRE_STOP_SOURCES}
    current["source_sha256"]["utils/stop_calibration.py"] = "new"
    assert merge_previous(current, old) == 1
    old["results"][key.replace("/predicted", "/predicted_stop")] = {"rsum": 101}
    with pytest.raises(ValueError, match="STOP"):
        merge_previous(current, old)


def split_fixture():
    result = calibration_fixture()
    pairs = [[a, p] for a in [0.0, 0.004, 0.006] for p in [0.0, 0.004, 0.006]]
    result["stop_configuration"].update(version=SPLIT_STOP_VERSION, thresholds=pairs)
    result["policies"] = [threshold_policy(t) for t in pairs]
    result["results"] = {}
    for key in expected_keys(result):
        _, add, protect = key.rsplit("/", 1)[-1].split("_")
        a, p = float(add), float(protect)
        score = 100 + 100 * a + 50 * p
        result["results"][key] = {"rsum": score,
                                  "image": {"bits_per_object": 1000 - 1000 * a},
                                  "text": {"bits_per_object": 1000 - 1000 * p}}
    return result


def test_separate_calibration_selects_axes_diagonal_and_joint_on_validation_only():
    result = split_fixture()
    selected = select_thresholds(result)
    channel = condition_key(10, 0.3)
    assert selected["version"] == SPLIT_STOP_VERSION
    assert selected["selected"][channel]["threshold"] == [0.006, 0.006]
    assert selected["ablations"]["add"][channel]["threshold"] == [0.006, 0]
    assert selected["ablations"]["protect"][channel]["threshold"] == [0, 0.006]
    assert selected["ablations"]["shared"][channel]["threshold"] == [0.006, 0.006]
    result["threshold_calibration"] = selected
    current = copy.deepcopy(result)
    current["evaluation_image_ids"] = ["test_a"]
    validate_calibration(result, current)
    args = SimpleNamespace(loaded_stop_calibration=result)
    for policy in SPLIT_POLICIES:
        base, kwargs = planner_thresholds(policy, 10, 0.3, args)
        assert base == "predicted"
        assert set(kwargs) == {"add_threshold", "protect_threshold"}
    with pytest.raises(ValueError, match="shared-threshold"):
        planner_thresholds("predicted_stop", 10, 0.3, args)
    with pytest.raises(ValueError, match="validation-only"):
        planner_thresholds("split_0.004_0.0", 10, 0.3, args)
    args.calibrate_stop = args.separate_stop = True
    assert planner_thresholds("split_0.004_0.0", 10, 0.3, args)[1] == {"add_threshold": 0.004, "protect_threshold": 0}
    current["bit_budgets"] = [3072]
    with pytest.raises(ValueError, match="budget"):
        validate_calibration(result, current)
    current["bit_budgets"] = result["bit_budgets"]
    result["threshold_calibration"]["ablations"]["shared"][channel]["threshold"] = [0, 0]
    with pytest.raises(ValueError, match="selection"):
        validate_calibration(result, current)


def test_split_selection_rejects_per_budget_loss_and_falls_back_to_zero():
    result = split_fixture()
    for key, record in result["results"].items():
        if not key.endswith("split_0.0_0.0"):
            record["rsum"] = 98 if key.startswith("bits_1024/") else 150
    selected = select_thresholds(result)
    channel = condition_key(10, 0.3)
    assert selected["selected"][channel]["threshold"] == [0, 0]
    assert all(choices[channel]["threshold"] == [0, 0] for choices in selected["ablations"].values())


def test_split_reports_include_ablation_groups_and_more_than_ten_policies(tmp_path):
    import csv
    from utils.transmission_reporting import export_reports

    result = split_fixture()
    # Exercise >10 policies, including partial grids before selection completes.
    for i in range(5):
        policy = f"split_0.00{i + 7}_0.0"
        result["policies"].append(policy)
        result["results"][f"bits_1024/snr_10/loss_0.3/run_0/{policy}"] = {"rsum": 100}
    result["status"] = "running"
    directory = export_reports(result, tmp_path / "partial.json")
    assert (directory / "rate_rsum.png").exists()
    result = split_fixture()
    result["threshold_calibration"] = select_thresholds(result)
    directory = export_reports(result, tmp_path / "complete.json")
    with (directory / "calibration_candidates.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert {r["group"] for r in rows} == {"main", "shared", "add", "protect"}
    assert len(rows) == (9 + 3 + 3 + 3) * 2
    records = {f"bits_2048/snr_10/loss_0.3/run_{r}/{p}": {"rsum": score + r}
               for r in range(3) for p, score in [("predicted_stop_split", 103), ("predicted_stop_shared", 101), ("predicted", 100)]}
    _, paired = summarize_results(records)
    assert paired["bits_2048/snr_10/loss_0.3/predicted_stop_split_minus_predicted_stop_shared"]["rsum"]["mean"] == 2


@pytest.mark.parametrize("policy", ["split_0.0_0.0", "predicted_stop_split", "predicted_stop_add", "predicted_stop_shared"])
def test_split_resume_cannot_mix_frozen_thresholds(policy):
    old = split_fixture()
    old["results"] = {f"bits_1024/snr_10/loss_0.3/run_0/{policy}": {"rsum": 100}}
    current = copy.deepcopy(old)
    current["stop_configuration"]["thresholds"].append([0.01, 0.01])
    with pytest.raises(ValueError, match="STOP"):
        merge_previous(current, old)


def test_quality_first_requires_material_savings_and_retains_per_budget_guard(tmp_path):
    import csv
    from utils.transmission_reporting import export_stop_diagnostics
    result = calibration_fixture()
    result["stop_configuration"].update(selection_version=QUALITY_SELECTION_VERSION, min_bit_savings_fraction=0.01)
    # Reproduce the failure: lose quality to save only a tiny fraction of a bit.
    for key, record in result["results"].items():
        if key.endswith("stop_0.03"):
            record['image']['bits_per_object'] = record['text']['bits_per_object'] = 949.856
    channel = condition_key(10, .3)
    choice = select_thresholds(result)["selected"][channel]
    assert choice["threshold"] == .01
    assert choice["selection_details"]["reason"] == "highest_validation_quality"
    assert choice["selection_details"]["required_bit_savings_per_object"] == 9.5
    result["threshold_calibration"] = select_thresholds(result)
    export_stop_diagnostics(result, tmp_path)
    with (tmp_path / "calibration_candidates.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    assert all(r["material_savings_within_quality_tolerance"] == "False" for r in rows)
    for key, record in result["results"].items():
        if key.endswith("stop_0.03"):
            record['image']['bits_per_object'] = record['text']['bits_per_object'] = 940.5
    choice = select_thresholds(result)["selected"][channel]
    assert choice["threshold"] == .03  # Exactly 1% qualifies.
    assert choice["selection_details"]["reason"] == "material_bit_savings_within_quality_tolerance"
    for key, record in result["results"].items():
        if key.endswith("stop_0.03"):
            record["rsum"] = 102.49  # More than .5 quality loss is still forbidden.
    assert select_thresholds(result)["selected"][channel]["threshold"] == .01
    for key, record in result["results"].items():
        if key.endswith("stop_0.03"):
            record["rsum"] = 98 if key.startswith("bits_1024/") else 108
    assert select_thresholds(result)["selected"][channel]["threshold"] == .01
    for fraction in [0, -1, 1.01, float('nan'), float('inf')]:
        result["stop_configuration"]["min_bit_savings_fraction"] = fraction
        with pytest.raises(ValueError, match="savings"):
            select_thresholds(result)


def test_offline_reselection_preserves_measurements_and_rejects_changed_computation():
    result = split_fixture()
    result['evaluation_image_ids'] = result['calibration_image_ids'][:]
    result['source_sha256'] = {**PRE_QUALITY_SOURCES, 'modules/packet_protection.py': 'planner'}
    result['threshold_calibration'] = select_thresholds(result)
    original = copy.deepcopy(result)
    current_sources = {**{k: 'new_selection_code' for k in PRE_QUALITY_SOURCES}, 'modules/packet_protection.py': 'planner'}
    new = reselect_validation(result, current_sources)
    assert new['results'] == result['results'] and result == original
    assert new['source_sha256'] == current_sources
    current = copy.deepcopy(new)
    current['evaluation_image_ids'] = ['test_a']
    validate_calibration(new, current)
    new['stop_configuration']['min_bit_savings_fraction'] = .02
    with pytest.raises(ValueError, match='selection'):
        validate_calibration(new, current)
    with pytest.raises(ValueError, match='computation source'):
        reselect_validation(result, {**current_sources, 'modules/packet_protection.py': 'modified'})
    result['stop_configuration']['mode'] = 'frozen'
    with pytest.raises(ValueError, match='never test'):
        reselect_validation(result, current_sources)
    result = copy.deepcopy(original)
    result['status'] = 'running'
    with pytest.raises(ValueError, match='complete'):
        reselect_validation(result, current_sources)
    result = copy.deepcopy(original)
    result['source_sha256']['utils/stop_calibration.py'] = 'unknown'
    with pytest.raises(ValueError, match='source changed'):
        reselect_validation(result, current_sources)
