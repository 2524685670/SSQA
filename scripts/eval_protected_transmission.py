"""Full-pool retrieval after charged global-anchor and local-RVQ transmission."""

from __future__ import annotations

import argparse
import fcntl
import json
import os
import sys
from pathlib import Path

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
from tqdm import tqdm

from configs.quant_config import QuantTrainConfig
from modules.counterfactual_importance import CounterfactualStageImportance
from modules.packet_protection import MAX_COPIES, PROFILES, PROTOCOL_VERSION, manifest_bits, packet_bits, plan_packets, transmit_packets
from modules.rvq_simvq import RVQSimVQ
from scripts.eval_head_ablation import SplitRetrievalEvalData, get_score_weights, iter_chunks, parse_ks, read_split_ids
from scripts.eval_importance_full_retrieval import evaluate_full_pool_recall, parse_csv_choices
from scripts.eval_rvq_simvq import encode_images_raw, encode_texts_raw
from scripts.train_rvq_simvq import build_frozen_semantic_system
from utils.common import l2norm, set_seed
from utils.artifact_paths import transmission_output
from utils.importance_io import file_fingerprint, load_frozen_rvq, sample_uniforms
from utils.transmission_reporting import export_reports, merge_previous, refresh_summary, summarize_results
from utils.stop_calibration import (DEFAULT_THRESHOLDS, STOP_VERSION, STOP_DIAGNOSTICS_VERSION, parse_thresholds, threshold_policy,
                                    planner_thresholds, select_thresholds, validate_calibration, validate_disjoint,
                                    SPLIT_STOP_VERSION, SPLIT_POLICIES, DEFAULT_ACTION_THRESHOLDS,
                                    QUALITY_SELECTION_VERSION, reselect_validation)


POLICIES = ("predicted", "uniform", "attention", "random", "predicted_no_uep", "predicted_stop") + SPLIT_POLICIES
DEFAULT_TEST_SPLIT = "/619_public/Dataset/flickr30k/splits/flickr30k_custom_test_1k.txt"
SOURCE_FILES = (
    "modules/packet_protection.py", "scripts/eval_protected_transmission.py",
    "scripts/eval_importance_full_retrieval.py", "utils/importance_io.py",
    "channels/base_channel.py", "channels/rayleigh_packet_channel.py",
    "modules/counterfactual_importance.py", "modules/rvq_simvq.py",
    "models/semantic_unit_encoder.py", "receiver/retrieval_receiver.py",
    "scripts/eval_head_ablation.py", "scripts/eval_rvq_simvq.py",
    "scripts/train_rvq_simvq.py", "utils/common.py", "configs/quant_config.py",
    "configs/train_config.py", "utils/transmission_reporting.py", "utils/stop_calibration.py",
    "utils/artifact_paths.py", "utils/source_compatibility.py",
)


def source_fingerprints():
    return {name: file_fingerprint(Path(PROJECT_ROOT) / name) for name in SOURCE_FILES}


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="importance_ckpt_v3/best")
    parser.add_argument("--anchor-checkpoint", default="global_anchor_ckpt_v2/best")
    parser.add_argument("--test-split", default=None, help="Evaluation split; defaults to validation for --calibrate-stop, test otherwise")
    parser.add_argument("--bit-budgets", default="1024,1536,2048,2560,3072", help="Absolute wire bits/object, including anchor and manifest")
    parser.add_argument("--anchor-copies", type=int, choices=(1, 2, 3), default=3)
    parser.add_argument("--snrs", default="10,20")
    parser.add_argument("--iid-losses", default="0,0.3")
    parser.add_argument("--policies", default=",".join(POLICIES[:5]))
    parser.add_argument("--calibrate-stop", action="store_true", help="Search STOP thresholds on a validation split, then freeze them")
    parser.add_argument("--separate-stop", action="store_true", help="With --calibrate-stop, scan separate add/protect gates and select three ablations")
    parser.add_argument("--add-threshold-grid", default=DEFAULT_ACTION_THRESHOLDS)
    parser.add_argument("--protect-threshold-grid", default=DEFAULT_ACTION_THRESHOLDS)
    parser.add_argument("--stop-threshold-grid", default=DEFAULT_THRESHOLDS, help="Validation-only fine grid; includes the zero-threshold control")
    parser.add_argument("--stop-max-validation-drop", type=float, default=1.0, help="Maximum allowed mean Rsum loss at any validation budget")
    parser.add_argument("--stop-tie-tolerance", type=float, default=0.5, help="Maximum quality concession, only when material bit savings also hold")
    parser.add_argument("--stop-min-bit-savings-fraction", type=float, default=0.01,
                        help="Required actual-bit reduction vs the quality winner before accepting lower quality (default 1%%)")
    parser.add_argument("--reselect-stop-from", help="Reselect a completed validation JSON offline; no encoding, channel simulation or GPU")
    parser.add_argument("--heldout-test-split", default=DEFAULT_TEST_SPLIT, help="Must be disjoint from the entire calibration split")
    parser.add_argument("--stop-calibration", help="Completed validation JSON used by predicted_stop")
    parser.add_argument("--ks", default="1,5,10")
    parser.add_argument("--realizations", type=int, default=10)
    parser.add_argument("--max-retransmissions", type=int, default=0, choices=(0, 1))
    parser.add_argument("--retry-budget-bits", type=int, default=0)
    parser.add_argument("--link-bitrate-bps", type=float, default=1_000_000)
    parser.add_argument("--round-trip-ms", type=float, default=10.0)
    parser.add_argument("--skip-baselines", action="store_true")
    parser.add_argument("--baselines-only", action="store_true", help="Recheck global quantization with corrected cosine scoring, without channel sweeps")
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--image-chunk-size", type=int, default=64)
    parser.add_argument("--text-chunk-size", type=int, default=512)
    parser.add_argument("--image-context-caption", type=int, default=0)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default=None)
    parser.add_argument("--resume", action="store_true", help="Resume this output if present; otherwise start a new sweep")
    parser.add_argument("--resume-from", help="Reuse compatible cells from an earlier JSON when starting a new output")
    parser.add_argument("--report-only", action="store_true", help="Export tables/curves from --output without loading models or running evaluation")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def floats(raw, name, low=None, high=None):
    values = tuple(dict.fromkeys(float(piece.strip()) for piece in raw.split(",") if piece.strip()))
    if not values or any(not (-float("inf") < value < float("inf")) or
                         (low is not None and value < low) or (high is not None and value > high)
                         for value in values):
        raise ValueError(f"invalid {name}")
    return values


def checkpoint_file(value):
    path = Path(value).expanduser().resolve()
    path = path / "pytorch_model.bin" if path.is_dir() else path
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


@torch.inference_mode()
def quantize(quantizer, units, batch_size, device, description):
    vectors, indices = [], []
    for start, end in tqdm(list(iter_chunks(len(units), batch_size)), desc=description):
        output = quantizer(units[start:end].to(device))
        vectors.append(output["stage_quantized"].cpu())
        indices.append(output["indices"].cpu())
    return torch.cat(vectors), torch.cat(indices)


def load_models(args, device):
    importance_path = checkpoint_file(args.checkpoint)
    anchor_path = checkpoint_file(args.anchor_checkpoint)
    saved = torch.load(importance_path, map_location="cpu", weights_only=False)
    if saved.get("model_version") != "joint_state_conditioned_task_utility_v3":
        raise ValueError("requires a V3 importance checkpoint")
    manifest = saved["label_manifest"]
    encoder_path = checkpoint_file(manifest["encoder_checkpoint"])
    rvq_path = checkpoint_file(manifest["rvq_checkpoint"])
    anchor_saved = torch.load(anchor_path, map_location="cpu", weights_only=False)
    if anchor_saved.get("model_version") not in {"global_anchor_rvq_v1", "global_anchor_rvq_v2"}:
        raise ValueError("requires a global-anchor RVQ checkpoint")
    for label, path, expected in (
        ("encoder/importance", encoder_path, manifest["encoder_sha256"]),
        ("RVQ/importance", rvq_path, manifest["rvq_sha256"]),
        ("encoder/anchor", encoder_path, anchor_saved["provenance"]["encoder_sha256"]),
        ("RVQ/anchor", rvq_path, anchor_saved["provenance"]["rvq_sha256"]),
    ):
        if file_fingerprint(path) != expected:
            raise ValueError(f"{label} checkpoint fingerprint mismatch")
    cfg = QuantTrainConfig(device=str(device))
    encoder, receiver, processor, _ = build_frozen_semantic_system(str(encoder_path), cfg, device)
    local_rvq, _ = load_frozen_rvq(str(rvq_path), encoder.proj_dim, device)
    model_cfg = saved["config"]
    predictor = CounterfactualStageImportance(
        int(manifest["hidden_dim"]), int(manifest["num_stages"]),
        int(model_cfg["model_dim"]), int(model_cfg["num_heads"]),
        int(model_cfg["num_layers"]), float(model_cfg["dropout"]),
    ).to(device)
    predictor.load_state_dict(saved["state_dict"], strict=True)
    predictor.eval()
    anchor_cfg = anchor_saved["config"]
    anchor_codec = RVQSimVQ(
        int(anchor_cfg["hidden_dim"]), int(anchor_cfg["stages"]),
        int(anchor_cfg["codebook_size"]),
    ).to(device)
    anchor_codec.load_state_dict(anchor_saved["state_dict"], strict=True)
    anchor_codec.eval()
    if predictor.num_stages != local_rvq.num_stages or anchor_codec.hidden_dim != encoder.proj_dim:
        raise ValueError("codec or importance dimensions mismatch")
    return (encoder, receiver, processor, local_rvq, predictor, anchor_codec,
            {"importance": importance_path, "anchor": anchor_path, "encoder": encoder_path, "local_rvq": rvq_path})


@torch.inference_mode()
def transmit_modality(policy, predictor, anchor_codec, local_codec, own, partner,
                      partner_indices, modality, bit_budget, snr, loss, realization,
                      args, device):
    count = len(own["globals"])
    planner_policy, threshold_kwargs = planner_thresholds(policy, snr, loss, args)
    decoded_globals = torch.empty_like(own["globals"])
    decoded_units = torch.empty_like(own["units"])
    totals = {key: 0 for key in (
        "planned_bits", "bit_limit", "initial_bits", "retry_bits", "retry_count",
        "sent_packets", "received_packets", "usable_packets", "erased_packets",
        "critical_sent", "critical_lost", "payload_bits_delivered", "anchor_bits", "manifest_bits",
        "objects_with_retry", "retry_candidates", "physical_copies", "feedback_bits",
        "initial_erased_packets", "usable_payload_bits", "anchor_lost", "base_local_lost",
        "local_single", "local_repeat2", "local_repeat3", "base_repeat2", "base_repeat3",
        "stopped_objects", "unused_bits", "threshold_reserved_bits",
        "stop_before_add_count", "stop_before_protect_count", "stop_before_protect_base_count",
        "optional_add_actions", "protection_actions", "fallback_add_actions", "fallback_protect_actions",
    )}
    stop_by_stage = {name: [0] * local_codec.num_stages for name in ("add", "protect")}
    sent_by_stage = [0] * local_codec.num_stages
    stop_gains = {name: {"count": 0, "sum": 0.0} for name in ("best", "add", "protect")}
    # The realization seed is independent of policy, giving a common random
    # stream for the same object and channel condition across baselines.
    policy_generator = torch.Generator(device=device).manual_seed(20260923 + (0 if modality == "image" else 1))
    for start, end in tqdm(list(iter_chunks(count, args.batch_size)), desc=f"{modality} {policy} {snr}dB/{loss}"):
        chosen = partner_indices[start:end]
        local_indices = own["local_indices"][start:end].to(device)
        anchor_indices = own["anchor_indices"][start:end].to(device)
        plan = plan_packets(
            planner_policy, predictor,
            own["units"][start:end].to(device), partner["units"][chosen].to(device),
            own["globals"][start:end].to(device), partner["globals"][chosen].to(device),
            own["local_stages"][start:end].to(device), partner["local_stages"][chosen].to(device),
            own["attention"][start:end].to(device), anchor_codec.num_stages,
            anchor_codec.codebook_size, local_codec.codebook_size, bit_budget, snr, loss,
            modality, policy_generator, args.anchor_copies, **threshold_kwargs,
        )
        uniforms = sample_uniforms(
            own["ids"][start:end], (MAX_COPIES + 1, 2, 1 + local_indices.size(1) * local_indices.size(2)),
            20260922, realization, device,
        )
        priority = plan["selected_gain"] / (1 + torch.arange(local_codec.num_stages, device=device).view(1, 1, -1))
        received = transmit_packets(
            anchor_indices, local_indices, plan["profiles"],
            anchor_codec.codebook_size, local_codec.codebook_size, snr, loss,
            None, args.max_retransmissions, args.retry_budget_bits,
            priority, plan["retry_eligible"], args.anchor_copies, uniforms,
        )
        decoded_globals[start:end] = anchor_codec.decode_indices(
            received["anchor_indices"], received["anchor_usable_mask"]
        )[:, 0].cpu()
        decoded_units[start:end] = local_codec.decode_indices(
            received["local_indices"], received["local_usable_mask"]
        ).cpu()
        sent_local = plan["profiles"] >= 0
        anchor_lost = (~received["anchor_usable_mask"][:, 0, 0]).sum()
        critical_sent = (end - start) + sent_local[:, :, 0].sum()
        base_lost = (
            sent_local[:, :, 0] & ~received["local_usable_mask"][:, :, 0]
        ).sum()
        if not torch.equal(received["initial_bits"] + plan["manifest_bits"], plan["planned_bits"]):
            raise RuntimeError("transmission did not match planned bits")
        updates = {
            "planned_bits": plan["planned_bits"].sum(),
            "bit_limit": plan["bit_limit"].sum(),
            "initial_bits": received["initial_bits"].sum() + (end - start) * plan["manifest_bits"],
            "retry_bits": received["retry_bits"].sum(),
            "retry_count": received["retry_count"].sum(),
            "objects_with_retry": (received["retry_count"] > 0).sum(),
            "retry_candidates": plan["retry_eligible"].sum() + (end - start),
            "sent_packets": received["sent_packets"].sum(),
            "received_packets": received["received_packets"].sum(),
            "usable_packets": received["usable_packets"].sum(),
            "erased_packets": received["erased_packets"].sum(),
            "initial_erased_packets": received["initial_erased_packets"].sum(),
            "physical_copies": received["physical_copies"].sum(),
            "feedback_bits": received["feedback_bits"].sum(),
            "critical_sent": critical_sent,
            "critical_lost": anchor_lost + base_lost,
            "anchor_lost": anchor_lost,
            "base_local_lost": base_lost,
            "payload_bits_delivered": received["payload_bits_delivered"].sum(),
            "usable_payload_bits": received["usable_payload_bits"].sum(),
            "anchor_bits": (end - start) * plan["anchor_bits"],
            "manifest_bits": (end - start) * manifest_bits(own["units"].size(1), local_codec.num_stages),
            "local_single": (plan["profiles"] == 0).sum(),
            "local_repeat2": (plan["profiles"] == 1).sum(),
            "local_repeat3": (plan["profiles"] == 2).sum(),
            "base_repeat2": (plan["profiles"][:, :, 0] == 1).sum(),
            "base_repeat3": (plan["profiles"][:, :, 0] == 2).sum(),
            "stopped_objects": plan["stopped"].sum(),
            "unused_bits": plan["unused_bits"].sum(),
            "threshold_reserved_bits": plan["threshold_reserved_bits"].sum(),
            "stop_before_add_count": (plan["stop_action"] == 0).sum(),
            "stop_before_protect_count": (plan["stop_action"] == 1).sum(),
            "stop_before_protect_base_count": ((plan["stop_action"] == 1) & (plan["stop_stage"] == 1)).sum(),
            "optional_add_actions": sent_local.sum() - (end - start) * local_indices.size(1),
            "protection_actions": plan["profiles"].clamp_min(0).sum(),
            "fallback_add_actions": plan["fallback_add_actions"].sum(),
            "fallback_protect_actions": plan["fallback_protect_actions"].sum(),
        }
        for key, value in updates.items():
            totals[key] += int(value)
        for stage in range(local_codec.num_stages):
            sent_by_stage[stage] += int(sent_local[:, :, stage].sum())
            for action_id, name in enumerate(("add", "protect")):
                stop_by_stage[name][stage] += int(((plan["stop_action"] == action_id) & (plan["stop_stage"] == stage + 1)).sum())
        for name, field in (("best", "stop_gain_per_bit"), ("add", "stop_add_gain_per_bit"), ("protect", "stop_protect_gain_per_bit")):
            valid = plan["stopped"] & torch.isfinite(plan[field])
            stop_gains[name]["count"] += int(valid.sum())
            stop_gains[name]["sum"] += float(plan[field][valid].double().sum())
    totals["objects"] = count
    totals["transmitted_bits"] = totals["initial_bits"] + totals["retry_bits"]
    totals["goodput"] = totals["payload_bits_delivered"] / max(1, totals["transmitted_bits"])
    totals["usable_goodput"] = totals["usable_payload_bits"] / max(1, totals["transmitted_bits"])
    totals["anchor_loss_rate"] = totals["anchor_lost"] / count
    totals["base_local_loss_rate"] = totals["base_local_lost"] / (count * own["units"].size(1))
    totals["prefix_discarded_packets"] = totals["received_packets"] - totals["usable_packets"]
    totals["critical_loss_rate"] = totals["critical_lost"] / max(1, totals["critical_sent"])
    totals["bits_per_object"] = totals["transmitted_bits"] / count
    if "stop_threshold" in threshold_kwargs:
        totals["stop_threshold"] = threshold_kwargs["stop_threshold"]
    totals["add_threshold"] = threshold_kwargs.get("add_threshold", threshold_kwargs.get("stop_threshold", 0))
    totals["protect_threshold"] = threshold_kwargs.get("protect_threshold", threshold_kwargs.get("stop_threshold", 0))
    for name in ("fallback_add_actions", "fallback_protect_actions"):
        totals[name + "_per_object"] = totals[name] / count
    totals["stop_rate"] = totals["stopped_objects"] / count
    totals["unused_bits_per_object"] = totals["unused_bits"] / count
    totals["threshold_reserved_bits_per_object"] = totals["threshold_reserved_bits"] / count
    totals["budget_utilization"] = totals["initial_bits"] / max(1, totals["bit_limit"])
    for name in ("stop_before_add", "stop_before_protect", "stop_before_protect_base"):
        totals[name + "_rate"] = totals[name + "_count"] / count
    if totals["stop_before_add_count"] + totals["stop_before_protect_count"] != totals["stopped_objects"]:
        raise RuntimeError("STOP action counts do not match stopped objects")
    totals["stop_diagnostics"] = {
        "version": STOP_DIAGNOSTICS_VERSION,
        "stopped_next_action_by_stage": stop_by_stage,
        "sent_local_packets_by_stage": sent_by_stage,
        "candidate_gain_per_bit_at_stop": {
            name: {**stats, "mean": stats["sum"] / stats["count"] if stats["count"] else None}
            for name, stats in stop_gains.items()},
    }
    totals["erasure_rate"] = totals["erased_packets"] / max(1, totals["sent_packets"])
    totals["mean_latency_ms"] = (
        1000 * totals["bits_per_object"] / args.link_bitrate_bps
        + args.round_trip_ms * totals["retry_count"] / count
    )
    return decoded_globals, decoded_units, totals


def save(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(temporary, path)


def reselect_stop(args):
    if any((args.calibrate_stop, args.separate_stop, args.stop_calibration, args.report_only,
            args.resume_from, args.overwrite, args.baselines_only, args.test_split)):
        raise ValueError("offline reselection only accepts its input/output, selection tolerances and --resume")
    source = Path(args.reselect_stop_from).expanduser().resolve()
    output = transmission_output(args)
    if source == output or output.suffix != ".json":
        raise ValueError("reselection needs a distinct .json output; original validation must be preserved")
    previous = json.loads(source.read_text(encoding="utf-8"))
    result = reselect_validation(previous, source_fingerprints(), args.stop_max_validation_drop,
                                 args.stop_tie_tolerance, args.stop_min_bit_savings_fraction)
    for name, checkpoint in previous["checkpoints"].items():
        if file_fingerprint(checkpoint["path"]) != checkpoint["sha256"]:
            raise ValueError(f"reselection checkpoint changed: {name}")
    validation_path = previous["test_split"]
    heldout_path = previous["arguments"]["heldout_test_split"]
    if (file_fingerprint(validation_path) != previous["test_split_sha256"] or
            file_fingerprint(heldout_path) != previous["heldout_test_split_sha256"]):
        raise ValueError("reselection split files changed")
    validation_ids = read_split_ids(validation_path)
    if validation_ids != previous["calibration_image_ids"]:
        raise ValueError("reselection validation IDs changed")
    validate_disjoint(validation_ids, read_split_ids(heldout_path), read_split_ids(QuantTrainConfig().train_split_file))
    result["reselection"] = {"input": str(source), "input_sha256": file_fingerprint(source),
        "measurement_source_sha256": previous.get("reselection", {}).get("measurement_source_sha256", previous["source_sha256"]),
        "previous_selection": previous["threshold_calibration"],
        "note": "validation measurements reused unchanged; only threshold selection and reports recomputed; no new channel draws"}
    result["arguments"].update(output=str(output), stop_max_validation_drop=args.stop_max_validation_drop,
        stop_tie_tolerance=args.stop_tie_tolerance, stop_min_bit_savings_fraction=args.stop_min_bit_savings_fraction)
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.with_suffix(".lock").open("a") as lock:
        fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        if output.exists():
            if not args.resume or json.loads(output.read_text(encoding="utf-8")) != result:
                raise FileExistsError("output already exists with a different configuration; choose a new path")
        elif output.with_suffix(".jsonl").exists():
            raise FileExistsError("journal already exists without its JSON; choose a new output path")
        save(output, result)
        output.with_suffix(".jsonl").write_text("".join(
            json.dumps({"key": key, **record}, ensure_ascii=False) + "\n" for key, record in result["results"].items()), encoding="utf-8")
        print_selection(result)
        print(f"Reports: {export_reports(result, output)}")
        print(f"Saved: {output}")


def print_selection(result):
    groups = {"main": result["threshold_calibration"]["selected"], **result["threshold_calibration"].get("ablations", {})}
    for name, choices in groups.items():
        for channel, choice in choices.items():
            print(json.dumps({"selection_group": name, "channel": channel, "threshold": choice["threshold"],
                              "decision": choice.get("selection_details")}, ensure_ascii=False), flush=True)


@torch.inference_mode()
def main():
    args = parse_args()
    if args.reselect_stop_from:
        reselect_stop(args)
        return
    if args.separate_stop and not args.calibrate_stop:
        raise ValueError("--separate-stop requires --calibrate-stop; frozen policies use --stop-calibration")
    args.test_split = args.test_split or (QuantTrainConfig().validation_split_file if args.calibrate_stop else DEFAULT_TEST_SPLIT)
    args.output = str(transmission_output(args))
    if args.report_only:
        output = Path(args.output).expanduser().resolve()
        result = json.loads(output.read_text(encoding="utf-8"))
        print(f"Reports: {export_reports(result, output)}")
        return
    if args.calibrate_stop:
        if args.stop_calibration or args.baselines_only or args.realizations < 2:
            raise ValueError("calibration requires >=2 draws and cannot use --stop-calibration/--baselines-only")
        if args.max_retransmissions:
            raise ValueError("calibrate STOP without retransmissions so reserved bits stay unspent")
        validate_disjoint(read_split_ids(args.test_split), read_split_ids(args.heldout_test_split),
                          read_split_ids(QuantTrainConfig().train_split_file))
        args.skip_baselines = True
    if (args.batch_size <= 0 or args.realizations < 1 or args.retry_budget_bits < 0
            or args.link_bitrate_bps <= 0 or args.round_trip_ms < 0):
        raise ValueError("invalid batch/realization/retry budget")
    if args.max_retransmissions == 0 and args.retry_budget_bits:
        raise ValueError("retry budget requires --max-retransmissions 1")
    if args.max_retransmissions == 1 and not args.retry_budget_bits:
        raise ValueError("retransmissions require --retry-budget-bits")
    budgets = tuple(dict.fromkeys(int(value.strip()) for value in args.bit_budgets.split(",") if value.strip()))
    if not budgets or min(budgets) <= 0 or args.image_chunk_size <= 0 or args.text_chunk_size <= 0:
        raise ValueError("invalid bit budgets or retrieval chunks")
    if args.baselines_only and args.skip_baselines:
        raise ValueError("--baselines-only and --skip-baselines conflict")
    snrs = floats(args.snrs, "snrs")
    losses = floats(args.iid_losses, "iid losses", 0, 1)
    thresholds = ([[a, p] for a in parse_thresholds(args.add_threshold_grid)
                   for p in parse_thresholds(args.protect_threshold_grid)] if args.separate_stop
                  else parse_thresholds(args.stop_threshold_grid)) if args.calibrate_stop else None
    if args.separate_stop and not any(a == p and a > 0 for a, p in thresholds):
        raise ValueError("action grids must share a positive threshold for the shared-threshold ablation")
    policies = (tuple(threshold_policy(t) for t in thresholds) if args.calibrate_stop
                else parse_csv_choices(args.policies, POLICIES))
    stop_policies = [p for p in policies if p == "predicted_stop" or p in SPLIT_POLICIES]
    if stop_policies and not args.stop_calibration:
        raise ValueError("STOP policies require --stop-calibration")
    calibration = json.loads(Path(args.stop_calibration).read_text(encoding="utf-8")) if args.stop_calibration else None
    if calibration is not None:
        separate_artifact = calibration.get("threshold_calibration", {}).get("version") == SPLIT_STOP_VERSION
        if any((p in SPLIT_POLICIES) != separate_artifact for p in stop_policies):
            raise ValueError("STOP policy and calibration type differ; shared legacy and separate-action artifacts cannot be mixed")
        if args.max_retransmissions:
            raise ValueError("frozen STOP evaluation requires no retransmissions, matching calibration")
    stop_configuration = {"version": STOP_VERSION, "mode": "disabled"}
    if args.calibrate_stop:
        stop_configuration.update(version=SPLIT_STOP_VERSION if args.separate_stop else STOP_VERSION,
                                  mode="calibration", thresholds=thresholds,
                                  max_drop=args.stop_max_validation_drop, tie_tolerance=args.stop_tie_tolerance,
                                  selection_version=QUALITY_SELECTION_VERSION,
                                  min_bit_savings_fraction=args.stop_min_bit_savings_fraction)
        if not 0 < args.stop_min_bit_savings_fraction <= 1:
            raise ValueError("minimum bit savings fraction must be in (0, 1]")
        if not all(0 <= v < float("inf") for v in (args.stop_max_validation_drop, args.stop_tie_tolerance)):
            raise ValueError("calibration tolerances must be finite and nonnegative")
    elif calibration is not None:
        stop_configuration.update(version=calibration["threshold_calibration"]["version"],
                                  mode="frozen", calibration_sha256=file_fingerprint(args.stop_calibration))
    ks = parse_ks(args.ks)
    device = torch.device(args.device)
    output = Path(args.output).expanduser().resolve()
    log = output.with_suffix(".jsonl")
    if log == output:
        raise ValueError("--output must not have a .jsonl suffix")
    if args.overwrite and (args.resume or args.resume_from):
        raise ValueError("--overwrite cannot be combined with --resume or --resume-from")
    output.parent.mkdir(parents=True, exist_ok=True)
    # Retain the handle through main(); the OS releases the lock on exit/crash.
    output_lock = output.with_suffix(".lock").open("a")
    try:
        fcntl.flock(output_lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
    except BlockingIOError as exc:
        raise RuntimeError(f"another evaluation is writing {output}") from exc
    previous, previous_path = None, None
    if args.resume and output.exists():
        previous_path = output
    elif args.resume_from:
        previous_path = Path(args.resume_from).expanduser().resolve()
        if previous_path == output:
            raise ValueError("use --resume to continue the same output")
    if previous_path is not None:
        previous = json.loads(previous_path.read_text(encoding="utf-8"))
    if (output.exists() or log.exists()) and not args.overwrite and not (args.resume and output.exists()):
        raise FileExistsError(f"result or log already exists: {output}; choose a new path or --overwrite")
    set_seed(20260922)
    encoder, receiver, processor, local_codec, predictor, anchor_codec, paths = load_models(args, device)
    cfg = QuantTrainConfig(device=str(device))
    data = SplitRetrievalEvalData(cfg.images_dir, cfg.sentences_dir, args.test_split, 5, args.max_images)
    if max(ks) > min(len(data.images), len(data.captions)):
        raise ValueError("largest Recall K exceeds candidate pool size")
    if not 0 <= args.image_context_caption < 5:
        raise ValueError("image context caption must be in [0,4]")
    num_units = encoder.shared_aggregator.num_units
    min_budget = (packet_bits(anchor_codec.codebook_size, PROFILES[args.anchor_copies - 1], symbols=anchor_codec.num_stages)
                  + manifest_bits(num_units, local_codec.num_stages) + num_units * packet_bits(local_codec.codebook_size))
    if not args.baselines_only and min(budgets) < min_budget:
        raise ValueError(f"all budgets must be >= {min_budget} bits for anchor, manifest and local base stages")
    image_global, image_units, image_attention = encode_images_raw(encoder, processor, data.images, args.batch_size, device, return_attention=True)
    text_global, text_units, text_attention = encode_texts_raw(encoder, processor, data.captions, args.batch_size, device, return_attention=True)
    image = {"globals": l2norm(image_global, dim=-1), "units": l2norm(image_units, dim=-1), "attention": image_attention,
             "ids": [f"image:{path}" for path in data.images]}
    text = {"globals": l2norm(text_global, dim=-1), "units": l2norm(text_units, dim=-1), "attention": text_attention,
            "ids": [f"text:{i}:{caption}" for i, caption in enumerate(data.captions)]}
    for label, value in (("images", image), ("captions", text)):
        value["local_stages"], value["local_indices"] = quantize(local_codec, value["units"], args.batch_size, device, f"Quantizing {label} local")
        _, value["anchor_indices"] = quantize(anchor_codec, value["globals"][:, None], args.batch_size, device, f"Quantizing {label} anchors")
    image_context = torch.tensor([indices[args.image_context_caption] for indices in data.image_to_text_gt], dtype=torch.long)
    text_context = torch.tensor(data.text_to_image_gt, dtype=torch.long)
    result = {
        "status": "running", "protocol_version": PROTOCOL_VERSION, "scoring_version": "normalized_global_cosine_v2",
        "arguments": vars(args).copy(), "stop_configuration": stop_configuration,
        "stop_diagnostics_version": STOP_DIAGNOSTICS_VERSION,
        "source_sha256": source_fingerprints(),
        "checkpoints": {key: {"path": str(path), "sha256": file_fingerprint(path)} for key, path in paths.items()},
        "test_split": str(Path(args.test_split).resolve()), "test_split_sha256": file_fingerprint(args.test_split),
        "candidate_pool": {"unique_images": len(image["globals"]), "captions": len(text["globals"])},
        "protocol": {"global_features": "all anchor RVQ indices in one CRC packet, independently repeated; no clean receiver bypass",
                     "local_features": "prefix-valid RVQ indices; 1/2/3 independent copies selected with prefix-dependency utility",
                     "importance": "V3 ranking scores are surrogate utility weights, not calibrated absolute task loss",
                     "channel": "per-copy independent block-Rayleigh and iid erasure; BPSK/ideal CRC link model, no assumed coding gain",
                     "manifest": "two charged control copies; reliable control is assumed (not simulated)",
                     "sender_context": "paired other modality known at sender; never used in receiver scoring",
                     "retry": "optional one extra copy per eligible lost packet; 32-bit reliable NACK charged for each, prerequisite-aware sequential attempts",
                     "baselines": "oracle_clean_global and quantized_no_channel use all local stages; not budget-matched channel baselines"},
        "score_weights": get_score_weights(receiver), "policies": policies, "bit_budgets": budgets,
        "snrs": snrs, "iid_losses": losses, "realizations": args.realizations, "ks": ks,
        "latency_assumptions": {"link_bitrate_bps": args.link_bitrate_bps, "round_trip_ms": args.round_trip_ms},
        "results": {},
    }
    result["evaluation_image_ids"] = read_split_ids(args.test_split)
    if args.calibrate_stop:
        result["calibration_image_ids"] = result["evaluation_image_ids"]
        result["heldout_test_split_sha256"] = file_fingerprint(args.heldout_test_split)
    if calibration is not None:
        validate_calibration(calibration, result)
        args.loaded_stop_calibration = calibration
        result["frozen_stop_thresholds"] = {
            key: value["threshold"] for key, value in calibration["threshold_calibration"]["selected"].items()}
        result["frozen_stop_ablation_thresholds"] = {
            name: {key: value["threshold"] for key, value in choices.items()}
            for name, choices in calibration["threshold_calibration"].get("ablations", {}).items()}
    if previous is not None:
        count = merge_previous(result, previous, preserve_all=previous_path == output)
        result["reused_from"] = {"path": str(previous_path), "sha256": file_fingerprint(previous_path),
                                 "records": count, "source_sha256": previous["source_sha256"]}
        print(f"Reused {count} compatible records from {previous_path}", flush=True)
    refresh_summary(result)
    save(output, result)
    # JSON is the atomic source of truth. Rebuild the journal on resume so a
    # crash between saving JSON and appending JSONL cannot lose/duplicate cells.
    log.write_text("".join(json.dumps({"key": key, **value}, ensure_ascii=False) + "\n"
                           for key, value in result["results"].items()), encoding="utf-8")
    print(f"Progress: {result['progress']}", flush=True)
    if not args.skip_baselines:
        full_image_units = image["local_stages"].sum(dim=2)
        full_text_units = text["local_stages"].sum(dim=2)
        quant_image = anchor_codec.decode_indices(image["anchor_indices"].to(device)).squeeze(1).cpu()
        quant_text = anchor_codec.decode_indices(text["anchor_indices"].to(device)).squeeze(1).cpu()
        result["anchor_reconstruction"] = {
            "stages": anchor_codec.num_stages,
            "payload_bits": anchor_codec.num_stages * (anchor_codec.codebook_size - 1).bit_length(),
            "image_mean_cosine": float((l2norm(quant_image, dim=-1) * image["globals"]).sum(-1).mean()),
            "text_mean_cosine": float((l2norm(quant_text, dim=-1) * text["globals"]).sum(-1).mean()),
        }
        for label, image_g, text_g in (
            ("oracle_clean_global", image["globals"], text["globals"]),
            ("quantized_no_channel", quant_image, quant_text),
        ):
            if label in result["results"]:
                continue
            metrics = evaluate_full_pool_recall(
                receiver, image_g, full_image_units, text_g, full_text_units,
                data.image_to_text_gt, data.text_to_image_gt, ks,
                args.image_chunk_size, args.text_chunk_size, device, label,
            )
            result["results"][label] = metrics
            refresh_summary(result)
            save(output, result)
            with log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"key": label, **metrics}, ensure_ascii=False) + "\n")
    for bit_budget in (() if args.baselines_only else budgets):
        for snr in snrs:
            for loss in losses:
                for realization in range(args.realizations):
                    for policy in policies:
                        key = f"bits_{bit_budget}/snr_{snr:g}/loss_{loss:g}/run_{realization}/{policy}"
                        if key in result["results"]:
                            continue
                        image_g, image_u, image_stats = transmit_modality(policy, predictor, anchor_codec, local_codec, image, text, image_context, "image", bit_budget, snr, loss, realization, args, device)
                        text_g, text_u, text_stats = transmit_modality(policy, predictor, anchor_codec, local_codec, text, image, text_context, "text", bit_budget, snr, loss, realization, args, device)
                        metrics = evaluate_full_pool_recall(receiver, image_g, image_u, text_g, text_u,
                                                            data.image_to_text_gt, data.text_to_image_gt, ks,
                                                            args.image_chunk_size, args.text_chunk_size, device, key)
                        result["results"][key] = {**metrics, "image": image_stats, "text": text_stats}
                        refresh_summary(result)
                        save(output, result)
                        with log.open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps({"key": key, **result["results"][key]}, ensure_ascii=False) + "\n")
                        print(json.dumps({"key": key, "rsum": metrics["rsum"], "image_bits": image_stats["bits_per_object"], "text_bits": text_stats["bits_per_object"], "progress": result["progress"]}), flush=True)
        print(f"Interim reports: {export_reports(result, output)}", flush=True)
    result["status"] = "complete"
    refresh_summary(result)
    if result["progress"]["completed"] != result["progress"]["expected"]:
        raise RuntimeError("refusing to mark an incomplete sweep as complete")
    if args.calibrate_stop:
        result["threshold_calibration"] = select_thresholds(result, args.stop_max_validation_drop, args.stop_tie_tolerance)
        print_selection(result)
        print("Selected validation STOP thresholds: " + json.dumps({k: v["threshold"] for k, v in result["threshold_calibration"]["selected"].items()}), flush=True)
        for name, choices in result["threshold_calibration"].get("ablations", {}).items():
            print(f"Selected validation {name} ablation: " + json.dumps({k: v["threshold"] for k, v in choices.items()}), flush=True)
    save(output, result)
    print(f"Reports: {export_reports(result, output)}")
    print(f"Saved: {output}")


if __name__ == "__main__":
    main()
