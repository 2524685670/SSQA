"""Channel-realization statistics, resumable sweep validation and plot exports.

Intervals condition on the fixed test set, trained checkpoints and allocation
seed. They describe channel randomness, not dataset or training uncertainty.
"""

from __future__ import annotations

import csv
import json
import math
import statistics
from functools import lru_cache
from pathlib import Path

from scipy.stats import t
from utils.source_compatibility import normalize_path_only_sources


# Audited predecessor: transmission/scoring/seeds are unchanged in this update.
LEGACY_EVAL_SHA256 = "c9d9af089bb2c8fe6b04707c91f2bf953229247aa1ce156202bab2025e673ef1"
EVAL_SOURCE = "scripts/eval_protected_transmission.py"
# Audited pre-STOP sweep: threshold=0 retains its exact allocation/transmission.
PRE_STOP_SOURCES = {
    EVAL_SOURCE: "3067ccf060c5d12ef7c280dee9a026dd780f4824f44835bbc420edf8e758ea88",
    "modules/packet_protection.py": "24c38859c0b5c95eb423fb8b22b856f8148b2b89e41233600466fd956b50808b",
    "utils/transmission_reporting.py": "e9c3ad726b7603e2b4fc418067d1606a68f3cc9ee1e959417d705d9f87ee01d2",
}
STATISTICS_PROTOCOL = {
    "method": "two-sided Student t interval for the mean, df=n-1",
    "confidence_level": 0.95,
    "paired_differences": "within the same budget, SNR, loss and channel realization",
    "scope": "channel randomness only; fixed test set, checkpoints and random allocation seed",
    "multiple_comparisons": "pointwise intervals; no family-wise correction or automatic significance claim",
    "single_realization": "sample_std and confidence interval are null",
}
CHANNEL_METRICS = (
    "bits_per_object", "goodput", "usable_goodput", "anchor_loss_rate",
    "base_local_loss_rate", "critical_loss_rate", "erasure_rate", "mean_latency_ms",
    "prefix_discarded_packets", "local_single", "local_repeat2", "local_repeat3",
    "stop_rate", "stop_threshold", "unused_bits_per_object", "threshold_reserved_bits_per_object", "budget_utilization",
    "stop_before_add_rate", "stop_before_protect_rate", "stop_before_protect_base_rate",
    "optional_add_actions", "protection_actions",
    "add_threshold", "protect_threshold", "fallback_add_actions", "fallback_protect_actions",
    "fallback_add_actions_per_object", "fallback_protect_actions_per_object",
)


@lru_cache(maxsize=128)
def t_critical(n):
    return float(t.ppf(0.975, n - 1))


def mean_interval(values):
    values = [float(value) for value in values]
    if not values or not all(math.isfinite(value) for value in values):
        raise ValueError("statistics require nonempty finite observations")
    n = len(values)
    mean = statistics.mean(values)
    std = statistics.stdev(values) if n > 1 else None
    half = t_critical(n) * std / math.sqrt(n) if n > 1 else None
    return {"n": n, "mean": mean, "sample_std": std,
            "ci95_low": mean - half if half is not None else None,
            "ci95_high": mean + half if half is not None else None}


def split_key(key):
    condition, tail = key.rsplit("/run_", 1)
    run, policy = tail.split("/")
    bits, snr, loss = condition.split("/")
    return condition, int(run), policy, int(bits.removeprefix("bits_")), float(snr.removeprefix("snr_")), float(loss.removeprefix("loss_"))


def flatten_metrics(record):
    out = {k: v for k, v in record.items() if k == "rsum" or k.startswith(("i2t_R@", "t2i_R@"))}
    for modality in ("image", "text"):
        out.update({f"{modality}.{k}": v for k, v in record.get(modality, {}).items() if k in CHANNEL_METRICS})
    return out


def summarize_results(results):
    grouped, paired = {}, {}
    for key, record in results.items():
        if "/run_" not in key:
            continue
        condition, run, policy, *_ = split_key(key)
        flat = flatten_metrics(record)
        grouped.setdefault(f"{condition}/{policy}", []).append(flat)
        paired.setdefault(condition, {}).setdefault(run, {})[policy] = flat

    def summarize(records):
        metrics = sorted(set().union(*(r.keys() for r in records)))
        return {"realizations": len(records), **{
            metric: mean_interval([r[metric] for r in records if metric in r]) for metric in metrics}}

    differences = {}
    for condition, runs in paired.items():
        for reference in ("predicted", "predicted_stop", "predicted_stop_split"):
            baselines = sorted(set().union(*(r.keys() for r in runs.values())) - {reference})
            for baseline in baselines:
                deltas = [{m: data[reference][m] - data[baseline][m]
                           for m in data[reference].keys() & data[baseline].keys()}
                          for data in runs.values() if reference in data and baseline in data]
                if deltas:
                    differences[f"{condition}/{reference}_minus_{baseline}"] = summarize(deltas)
    return {key: summarize(records) for key, records in grouped.items()}, differences


def expected_keys(result):
    args = result["arguments"]
    keys = [] if args.get("skip_baselines") else ["oracle_clean_global", "quantized_no_channel"]
    if not args.get("baselines_only"):
        keys += [f"bits_{b}/snr_{s:g}/loss_{loss:g}/run_{run}/{policy}"
                 for b in result["bit_budgets"] for s in result["snrs"] for loss in result["iid_losses"]
                 for run in range(result["realizations"]) for policy in result["policies"]]
    return keys


def merge_previous(current, previous, preserve_all=False):
    """Import only matching cells after validating all computation invariants."""
    if tuple(current.get("ks", ())) != tuple(previous.get("ks", ())):
        raise ValueError("cannot reuse results: Recall ks (and thus Rsum definition) changed")
    for key in ("protocol_version", "scoring_version", "test_split_sha256", "candidate_pool", "score_weights", "protocol"):
        if current.get(key) != previous.get(key):
            raise ValueError(f"cannot reuse results: {key} changed")
    for key, checkpoint in current["checkpoints"].items():
        if checkpoint["sha256"] != previous.get("checkpoints", {}).get(key, {}).get("sha256"):
            raise ValueError(f"cannot reuse results: {key} checkpoint changed")
    for key in ("anchor_copies", "max_retransmissions", "retry_budget_bits", "link_bitrate_bps",
                "round_trip_ms", "batch_size", "image_chunk_size", "text_chunk_size", "image_context_caption", "max_images", "device"):
        if current["arguments"].get(key) != previous["arguments"].get(key):
            raise ValueError(f"cannot reuse results: argument {key} changed")
    previous_sources = previous["source_sha256"]
    legacy = previous_sources.get(EVAL_SOURCE) == LEGACY_EVAL_SHA256
    pre_stop = all(previous_sources.get(name) == digest for name, digest in PRE_STOP_SOURCES.items())
    has_stop_records = any(k.rsplit("/", 1)[-1].startswith(("predicted_stop", "stop_", "split_"))
                           for k in previous["results"])
    if has_stop_records and current.get("stop_configuration") != previous.get("stop_configuration"):
        raise ValueError("cannot reuse results: STOP thresholds or calibration changed")
    if has_stop_records and (legacy or pre_stop):
        raise ValueError("pre-STOP sources cannot contain calibrated STOP records")
    previous_sources = normalize_path_only_sources(previous_sources, current["source_sha256"])
    for name, digest in current["source_sha256"].items():
        if pre_stop and (name in PRE_STOP_SOURCES or name == "utils/stop_calibration.py"):
            continue
        if name == EVAL_SOURCE and legacy:
            continue
        if legacy and name == "modules/packet_protection.py" and previous_sources.get(name) == PRE_STOP_SOURCES[name]:
            continue
        # The audited predecessor recorded only four source files.
        if legacy and name not in previous_sources:
            continue
        if previous_sources.get(name) != digest:
            raise ValueError(f"cannot reuse results: source {name} changed")
    wanted = set(expected_keys(current))
    if preserve_all and previous["results"].keys() - wanted:
        raise ValueError("resume cannot discard existing cells; keep or expand the grid/realizations, or choose a new output")
    current["results"].update({k: v for k, v in previous["results"].items() if k in wanted})
    if "anchor_reconstruction" in previous:
        current["anchor_reconstruction"] = previous["anchor_reconstruction"]
    return len(current["results"])


def refresh_summary(result):
    result["summary"], result["paired_differences"] = summarize_results(result["results"])
    result["statistics"] = STATISTICS_PROTOCOL
    wanted = set(expected_keys(result))
    result["progress"] = {"completed": len(wanted & result["results"].keys()), "expected": len(wanted)}


def export_reports(result, output):
    """Write compact tables and noninteractive publication-exportable curves."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    refresh_summary(result)
    directory = Path(output).with_suffix("").with_name(Path(output).stem + "_report")
    directory.mkdir(parents=True, exist_ok=True)
    columns = ["budget_bits", "snr_db", "iid_loss", "policy", "metric", "n", "mean", "sample_std", "ci95_low", "ci95_high"]
    for name, summaries in (("summary", result["summary"]), ("paired_differences", result["paired_differences"])):
        with (directory / f"{name}.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=columns)
            writer.writeheader()
            for key, metrics in summaries.items():
                condition, policy = key.rsplit("/", 1)
                _, _, _, bits, snr, loss = split_key(f"{condition}/run_0/{policy}")
                for metric, stats in metrics.items():
                    if metric != "realizations":
                        writer.writerow(dict(budget_bits=bits, snr_db=snr, iid_loss=loss, policy=policy, metric=metric, **stats))
    export_stop_diagnostics(result, directory)
    notes = {
        "source": str(Path(output).resolve()), "evaluation_status": result["status"],
        "progress": result["progress"], "statistics": result["statistics"],
        "x_axis": "configured wire-bit cap per object; actual image/text bits are in summary.csv",
        "baselines": "horizontal full-local-stage references are not budget-matched",
        "protocol": result["protocol"],
        "stop_diagnostics": "next best action at STOP, not all future actions removed; absent action gains have count=0 and mean=null",
        "fallback_actions": "executed actions after the raw best action's family failed its gate; counts, not object probabilities",
    }
    (directory / "report_info.json").write_text(json.dumps(notes, ensure_ascii=False, indent=2), encoding="utf-8")
    conditions = [(s, loss) for s in result["snrs"] for loss in result["iid_losses"]]
    if not conditions or not result["summary"]:
        return directory
    metrics = [m for m in ("rsum", "i2t_R@1", "t2i_R@1") if any(m in v for v in result["summary"].values())]
    palette = plt.get_cmap("tab20").colors
    colors = {policy: palette[i % len(palette)] for i, policy in enumerate(result["policies"])}
    for metric in metrics:
        cols = min(2, len(conditions))
        fig, axes = plt.subplots(math.ceil(len(conditions) / cols), cols, figsize=(6.4 * cols, 4.4 * math.ceil(len(conditions) / cols)), squeeze=False)
        for ax, (snr, loss) in zip(axes.flat, conditions):
            for policy in result["policies"]:
                points = [(b, result["summary"].get(f"bits_{b}/snr_{snr:g}/loss_{loss:g}/{policy}", {}).get(metric))
                          for b in sorted(result["bit_budgets"])]
                points = [(b, v) for b, v in points if v is not None]
                if not points:
                    continue
                ax.plot([b for b, _ in points], [v["mean"] for _, v in points], "o-", label=policy, color=colors[policy], markersize=4)
                intervals = [(b, v) for b, v in points if v["ci95_low"] is not None]
                if intervals:
                    ax.errorbar([b for b, _ in intervals], [v["mean"] for _, v in intervals],
                                yerr=[v["ci95_high"] - v["mean"] for _, v in intervals],
                                fmt="none", capsize=3, color=colors[policy])
            for baseline, style in (("oracle_clean_global", "--"), ("quantized_no_channel", ":")):
                if metric in result["results"].get(baseline, {}):
                    ax.axhline(result["results"][baseline][metric], color="0.4", linestyle=style, linewidth=1,
                               label=baseline + " (full-stage reference)")
            ax.set(title=f"SNR {snr:g} dB, IID loss {loss:g}", xlabel="Wire-bit budget / object", ylabel=metric)
            ax.grid(alpha=0.2)
        for ax in list(axes.flat)[len(conditions):]:
            ax.set_visible(False)
        handles, labels = {}, {}
        for ax in axes.flat:
            for handle, label in zip(*ax.get_legend_handles_labels()):
                handles[label], labels[label] = handle, label
        fig.legend(handles.values(), labels.values(), loc="lower center", ncol=2, fontsize=8)
        fig.suptitle(f"{metric}: mean and pointwise 95% CI over channel draws ({result['status']})")
        fig.tight_layout(rect=(0, 0.14, 1, 0.95))
        for extension in ("png", "pdf"):
            fig.savefig(directory / f"rate_{metric.replace('@', '')}.{extension}", dpi=180, bbox_inches="tight")
        plt.close(fig)
    return directory


def export_stop_diagnostics(result, directory):
    """Compact scalar/action-stage exports, with absent diagnostics left absent."""
    columns = ["budget_bits", "snr_db", "iid_loss", "run", "policy", "modality", "objects", "stopped_objects",
               "stop_before_add_count", "stop_before_protect_count", "stop_before_protect_base_count",
               "optional_add_actions", "protection_actions", "stop_rate", "bits_per_object", "unused_bits_per_object",
               "add_threshold", "protect_threshold", "fallback_add_actions", "fallback_protect_actions",
               "best_gain_count", "best_gain_mean", "add_gain_count", "add_gain_mean", "protect_gain_count", "protect_gain_mean",
               "stop_add_stage_counts", "stop_protect_stage_counts", "sent_stage_counts"]
    with (directory / "stop_action_diagnostics.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        for key, record in result["results"].items():
            if "/run_" not in key:
                continue
            _, run, policy, budget, snr, loss = split_key(key)
            for modality in ("image", "text"):
                stats = record.get(modality, {})
                diagnostic = stats.get("stop_diagnostics")
                if diagnostic is None:
                    continue
                row = {k: stats[k] for k in columns if k in stats}
                row.update(budget_bits=budget, snr_db=snr, iid_loss=loss, run=run, policy=policy, modality=modality)
                for name, values in diagnostic["candidate_gain_per_bit_at_stop"].items():
                    row[name + "_gain_count"] = values["count"]
                    row[name + "_gain_mean"] = values["mean"]
                row["stop_add_stage_counts"] = json.dumps(diagnostic["stopped_next_action_by_stage"]["add"])
                row["stop_protect_stage_counts"] = json.dumps(diagnostic["stopped_next_action_by_stage"]["protect"])
                row["sent_stage_counts"] = json.dumps(diagnostic["sent_local_packets_by_stage"])
                writer.writerow(row)
    selection = result.get("threshold_calibration", {}).get("selected")
    if selection is None:
        return
    fields = ["group", "channel", "threshold", "add_threshold", "protect_threshold", "selected", "admissible", "mean_rsum_all_budgets", "mean_bits_all_budgets",
              "budget_bits", "delta_rsum", "delta_ci95_low", "delta_ci95_high", "n",
              "quality_best_threshold", "quality_drop_vs_best", "bits_saved_vs_quality_best",
              "required_bit_savings", "material_savings_within_quality_tolerance", "selection_reason"]
    with (directory / "calibration_candidates.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        groups = {"main": selection, **result["threshold_calibration"].get("ablations", {})}
        for group, choices in groups.items():
            for channel, choice in choices.items():
                for candidate in choice["candidates"]:
                    threshold = candidate["threshold"]
                    add, protect = threshold if isinstance(threshold, (list, tuple)) else (threshold, threshold)
                    extra = {}
                    if "selection_details" in choice:
                        detail = choice["selection_details"]
                        drop = detail["quality_best_mean_rsum"] - candidate["mean_rsum"]
                        saved = detail["quality_best_mean_bits_per_object"] - candidate["mean_bits_per_object"]
                        config = result["threshold_calibration"]["selection"]
                        extra = {"quality_best_threshold": detail["quality_best_threshold"],
                                 "quality_drop_vs_best": drop, "bits_saved_vs_quality_best": saved,
                                 "required_bit_savings": detail["required_bit_savings_per_object"],
                                 "material_savings_within_quality_tolerance": candidate["admissible"] and
                                     drop <= config["tie_rsum_tolerance"] and
                                     candidate["mean_bits_per_object"] <= detail["quality_best_mean_bits_per_object"] * (1 - config["min_bit_savings_fraction"]),
                                 "selection_reason": detail["reason"] if threshold == choice["threshold"] else ""}
                    for budget, delta in candidate["paired_delta_by_budget"].items():
                        writer.writerow({**extra, "group": group, "channel": channel, "threshold": threshold,
                                         "add_threshold": add, "protect_threshold": protect,
                                         "selected": threshold == choice["threshold"], "admissible": candidate["admissible"],
                                         "mean_rsum_all_budgets": candidate["mean_rsum"], "mean_bits_all_budgets": candidate["mean_bits_per_object"],
                                         "budget_bits": budget, "delta_rsum": delta["mean"], "delta_ci95_low": delta["ci95_low"],
                                         "delta_ci95_high": delta["ci95_high"], "n": delta["n"]})
