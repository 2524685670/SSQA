"""Validation-only calibration of a STOP action on surrogate utility/bit.

This tunes a decision threshold using retrieval outcomes. It does not turn the
rank-trained importance outputs into calibrated absolute task-loss estimates.
"""

from __future__ import annotations

import math
import statistics
import copy

from utils.transmission_reporting import expected_keys, mean_interval
from utils.source_compatibility import normalize_path_only_sources


STOP_VERSION = "validation_surrogate_gain_per_bit_stop_v1"
SPLIT_STOP_VERSION = "validation_action_gates_v1"
DEFAULT_ACTION_THRESHOLDS = "0,0.004,0.005,0.006"
SPLIT_POLICIES = ("predicted_stop_split", "predicted_stop_shared", "predicted_stop_add", "predicted_stop_protect")
DEFAULT_THRESHOLDS = "0,0.003,0.004,0.005,0.006,0.007,0.008,0.009,0.01"
STOP_DIAGNOSTICS_VERSION = "stop_next_action_stage_and_fallback_v2"
QUALITY_SELECTION_VERSION = "quality_first_material_savings_v2"
# Only selection, reporting and CLI plumbing changed from this audited revision.
PRE_QUALITY_SOURCES = {
    "utils/stop_calibration.py": "8af1a0fbbff6734740dec27f111866b82853923a0c8d63f06134f11029459fbe",
    "scripts/eval_protected_transmission.py": "922bef3cd6cc515232af1d8e13fcd88f31862d681abe47ba89c76b772f1068a8",
    "utils/transmission_reporting.py": "eb48f8bc3dd3cc5b7e306c22c1f317ef166dca12dae393b42c16f5a1728d422d",
}


def condition_key(snr, loss):
    return f"snr_{snr:g}/loss_{loss:g}"


def threshold_policy(threshold):
    if isinstance(threshold, (list, tuple)):
        return f"split_{float(threshold[0])!r}_{float(threshold[1])!r}"
    return f"stop_{float(threshold)!r}"


def parse_thresholds(raw):
    values = sorted(set(float(value.strip()) for value in raw.split(",") if value.strip()))
    if len(values) < 2 or values[0] != 0 or any(not math.isfinite(v) or v < 0 for v in values):
        raise ValueError("threshold grid must contain 0 and at least one positive finite value")
    return values


def validate_disjoint(calibration_ids, test_ids, train_ids=()):
    calibration_ids = set(calibration_ids)
    if not calibration_ids or calibration_ids & set(test_ids) or calibration_ids & set(train_ids):
        raise ValueError("calibration split must be nonempty and disjoint from test and training images")


def select_thresholds(result, max_drop=1.0, tie_tolerance=0.5):
    """One shared image/text threshold per channel, selected across all budgets.

    Reject candidates whose mean Rsum drops more than max_drop at ANY budget
    versus lambda=0. Within tie_tolerance of the highest mean Rsum, prefer the
    smallest mean actual bits/object. These tolerances are chosen before testing.
    """
    if result["status"] != "complete" or set(expected_keys(result)) - result["results"].keys():
        raise ValueError("threshold selection requires a complete validation sweep")
    if result["realizations"] < 2:
        raise ValueError("calibration requires at least two independent channel realizations")
    if any(not math.isfinite(v) or v < 0 for v in (max_drop, tie_tolerance)):
        raise ValueError("selection tolerances must be finite and nonnegative")
    thresholds = result["stop_configuration"]["thresholds"]
    config = result["stop_configuration"]
    quality_first = config.get("selection_version") == QUALITY_SELECTION_VERSION
    if config.get("selection_version") not in (None, QUALITY_SELECTION_VERSION):
        raise ValueError("unknown selection version")
    min_savings = config.get("min_bit_savings_fraction", 0.01)
    if quality_first and (not math.isfinite(min_savings) or not 0 < min_savings <= 1):
        raise ValueError("min_bit_savings_fraction must be in (0, 1]")
    split = result["stop_configuration"]["version"] == SPLIT_STOP_VERSION
    zero = [0.0, 0.0] if split else 0.0
    ablations = {name: {} for name in ("shared", "add", "protect")} if split else {}
    selected = {}

    def choose(candidates):
        admissible = [c for c in candidates if c["admissible"]]
        if not admissible:
            raise ValueError("zero-threshold reference must be an admissible fallback")
        best_score = max(c["mean_rsum"] for c in admissible)
        near_best = [c for c in admissible if c["mean_rsum"] >= best_score - tie_tolerance]
        quality_best = min(admissible, key=lambda c: (-c["mean_rsum"], c["mean_bits_per_object"], c["threshold"]))
        if quality_first:
            material = [c for c in near_best if c["mean_bits_per_object"] <=
                        quality_best["mean_bits_per_object"] * (1 - min_savings)]
            winner = min(material, key=lambda c: (c["mean_bits_per_object"], -c["mean_rsum"], c["threshold"])) if material else quality_best
        else:
            winner = min(near_best, key=lambda c: (c["mean_bits_per_object"], -c["mean_rsum"], c["threshold"]))
        boundary = (any(v > 0 and v == max(t[i] for t in thresholds)
                        for i, v in enumerate(winner["threshold"])) if split
                    else winner["threshold"] == max(thresholds))
        choice = {"threshold": winner["threshold"], "validation_mean_rsum": winner["mean_rsum"],
                "validation_mean_bits_per_object": winner["mean_bits_per_object"],
                "positive_grid_boundary": boundary, "candidates": candidates}
        if quality_first:
            choice["selection_details"] = {
                "reason": "material_bit_savings_within_quality_tolerance" if material else "highest_validation_quality",
                "quality_best_threshold": quality_best["threshold"],
                "quality_best_mean_rsum": quality_best["mean_rsum"],
                "quality_best_mean_bits_per_object": quality_best["mean_bits_per_object"],
                "required_bit_savings_per_object": quality_best["mean_bits_per_object"] * min_savings,
                "selected_quality_drop": quality_best["mean_rsum"] - winner["mean_rsum"],
                "selected_bit_savings_per_object": quality_best["mean_bits_per_object"] - winner["mean_bits_per_object"],
            }
        return choice

    for snr in result["snrs"]:
        for loss in result["iid_losses"]:
            channel = condition_key(snr, loss)
            candidates = []
            for threshold in thresholds:
                per_budget, scores, bits = {}, [], []
                for budget in result["bit_budgets"]:
                    deltas = []
                    for run in range(result["realizations"]):
                        prefix = f"bits_{budget}/{channel}/run_{run}/"
                        record = result["results"][prefix + threshold_policy(threshold)]
                        reference = result["results"][prefix + threshold_policy(zero)]
                        scores.append(record["rsum"])
                        # Equal image/text weight; a pair contains one of each.
                        bits.append((record["image"]["bits_per_object"] + record["text"]["bits_per_object"]) / 2)
                        deltas.append(record["rsum"] - reference["rsum"])
                    per_budget[str(budget)] = mean_interval(deltas)
                candidates.append({"threshold": threshold, "mean_rsum": statistics.mean(scores),
                                   "mean_bits_per_object": statistics.mean(bits),
                                   "paired_delta_by_budget": per_budget,
                                   "admissible": all(v["mean"] >= -max_drop for v in per_budget.values())})
            selected[channel] = choose(candidates)
            if split:
                for name in ablations:
                    subset = [c for c in candidates if (
                        c["threshold"][0] == c["threshold"][1] if name == "shared" else
                        c["threshold"][1 if name == "add" else 0] == 0)]
                    ablations[name][channel] = choose(subset)
    artifact = {"version": SPLIT_STOP_VERSION if split else STOP_VERSION, "threshold_units": "surrogate expected utility / additional wire bit",
            "selection": {"max_per_budget_mean_rsum_drop": max_drop, "tie_rsum_tolerance": tie_tolerance,
                          "criterion": "highest mean validation Rsum across budgets; near-ties use fewer actual bits",
                          "scope": "one threshold per channel, shared across budgets and modalities",
                          "statistical_note": "selection-set intervals are descriptive, not independent evidence of improvement"},
            "selected": selected}
    if split:
        artifact["selection"]["scope"] = "one add/protect threshold pair per channel, shared across budgets and modalities"
        artifact["action_rule"] = "reject gain/bit <= family threshold; rank surviving actions by raw gain/bit; STOP only if none survive"
        artifact["threshold_order"] = ["add", "protect"]
        artifact["ablations"] = ablations
    if quality_first:
        artifact["selection"].update(version=QUALITY_SELECTION_VERSION, min_bit_savings_fraction=min_savings,
            criterion="highest admissible mean validation Rsum; allow near-best quality only for material actual-bit savings relative to the quality winner")
    return artifact


def reselect_validation(result, current_sources, max_drop=1.0, tie_tolerance=0.5, min_savings=0.01):
    """Reuse measured validation cells only after an exact source audit.

    This changes a decision rule, not the measured allocation or retrieval.
    The caller also verifies split files and checkpoint contents on disk.
    """
    if result.get("status") != "complete" or result.get("stop_configuration", {}).get("mode") != "calibration":
        raise ValueError("reselection requires a complete validation calibration, never test results")
    if not result.get("calibration_image_ids") or result.get("evaluation_image_ids") != result["calibration_image_ids"]:
        raise ValueError("reselection requires matching validation image IDs")
    previous_sources = result["source_sha256"]
    audited = all(previous_sources.get(n) == h for n, h in PRE_QUALITY_SOURCES.items())
    previous_sources = normalize_path_only_sources(previous_sources, current_sources)
    if set(previous_sources) != set(current_sources):
        raise ValueError("reselection source inventory mismatch")
    for name, digest in current_sources.items():
        if audited and name in PRE_QUALITY_SOURCES:
            continue
        if previous_sources[name] != digest:
            raise ValueError(f"reselection computation source changed: {name}")
    config = result["stop_configuration"]
    if select_thresholds(result, config["max_drop"], config["tie_tolerance"]) != result["threshold_calibration"]:
        raise ValueError("original calibration selection does not match validation records")
    output = copy.deepcopy(result)
    output["source_sha256"] = current_sources.copy()
    output["stop_configuration"].update(selection_version=QUALITY_SELECTION_VERSION,
        min_bit_savings_fraction=min_savings, max_drop=max_drop, tie_tolerance=tie_tolerance)
    output["threshold_calibration"] = select_thresholds(output, max_drop, tie_tolerance)
    return output


def validate_calibration(calibration, current):
    if calibration.get("status") != "complete" or calibration.get("threshold_calibration", {}).get("version") not in {STOP_VERSION, SPLIT_STOP_VERSION}:
        raise ValueError("requires a completed STOP calibration result")
    if calibration.get("stop_configuration", {}).get("mode") != "calibration":
        raise ValueError("requires a validation calibration, not a test sweep")
    if set(expected_keys(calibration)) - calibration["results"].keys():
        raise ValueError("calibration records are incomplete")
    validate_disjoint(calibration["calibration_image_ids"], current["evaluation_image_ids"])
    for name, checkpoint in current["checkpoints"].items():
        if checkpoint["sha256"] != calibration["checkpoints"][name]["sha256"]:
            raise ValueError(f"calibration checkpoint mismatch: {name}")
    calibration_sources = normalize_path_only_sources(calibration["source_sha256"], current["source_sha256"])
    for name, digest in current["source_sha256"].items():
        if calibration_sources.get(name) != digest:
            raise ValueError(f"calibration source mismatch: {name}")
    for field in ("protocol_version", "scoring_version", "score_weights", "protocol"):
        if current[field] != calibration[field]:
            raise ValueError(f"calibration mismatch: {field}")
    if tuple(current["ks"]) != tuple(calibration["ks"]):
        raise ValueError("calibration Recall K mismatch")
    for field in ("anchor_copies", "max_retransmissions", "retry_budget_bits", "image_context_caption"):
        if current["arguments"][field] != calibration["arguments"][field]:
            raise ValueError(f"calibration argument mismatch: {field}")
    # Refuse a manually altered winner even if the result is marked complete.
    config = calibration["stop_configuration"]
    expected = select_thresholds(calibration, config["max_drop"], config["tie_tolerance"])
    if expected != calibration["threshold_calibration"]:
        raise ValueError("calibration selection does not match its validation records")
    for snr in current["snrs"]:
        for loss in current["iid_losses"]:
            if condition_key(snr, loss) not in expected["selected"]:
                raise ValueError("requested channel was not calibrated; extrapolation is disabled")
    if set(current["bit_budgets"]) - set(calibration["bit_budgets"]):
        raise ValueError("requested budget was not calibrated; extrapolation is disabled")


def planner_thresholds(policy, snr, loss, args):
    """Return planner policy and explicit keyword arguments, never test-time grids."""
    if policy.startswith("split_"):
        if not getattr(args, "calibrate_stop", False) or not getattr(args, "separate_stop", False):
            raise ValueError("split threshold grid policies are validation-only")
        _, add, protect = policy.split("_")
        return "predicted", {"add_threshold": float(add), "protect_threshold": float(protect)}
    if policy in SPLIT_POLICIES:
        calibration = getattr(args, "loaded_stop_calibration", None)
        if calibration is None or calibration["threshold_calibration"]["version"] != SPLIT_STOP_VERSION:
            raise ValueError("separate-action policies require a separate-action validation calibration")
        artifact = calibration["threshold_calibration"]
        group = policy.removeprefix("predicted_stop_")
        selected = artifact["selected"] if group == "split" else artifact["ablations"][group]
        add, protect = selected[condition_key(snr, loss)]["threshold"]
        return "predicted", {"add_threshold": add, "protect_threshold": protect}
    base, threshold = policy_threshold(policy, snr, loss, args)
    return base, {"stop_threshold": threshold}


def policy_threshold(policy, snr, loss, args):
    if policy.startswith("stop_"):
        if not getattr(args, "calibrate_stop", False):
            raise ValueError("threshold grid policies are validation-only")
        return "predicted", float(policy.removeprefix("stop_"))
    if policy == "predicted_stop":
        calibration = getattr(args, "loaded_stop_calibration", None)
        if calibration is None:
            raise ValueError("predicted_stop requires --stop-calibration")
        if calibration["threshold_calibration"]["version"] != STOP_VERSION:
            raise ValueError("predicted_stop requires a shared-threshold calibration; use predicted_stop_split/shared/add/protect")
        threshold = calibration["threshold_calibration"]["selected"][condition_key(snr, loss)]["threshold"]
        return "predicted", float(threshold)
    return policy, 0.0
