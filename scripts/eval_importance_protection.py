from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Tuple

DEFAULT_CUDA_VISIBLE_DEVICES = "3"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", DEFAULT_CUDA_VISIBLE_DEVICES)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from channels.packet_erasure_channel import IIDPacketErasureChannel
from configs.importance_config import ImportanceConfig
from modules.importance_protection import (
    StageImportancePredictor,
    allocate_prefix_budget,
    allocate_random_budget,
    allocate_uniform_budget,
)
from modules.importance_targets import (
    estimate_stage_marginal_utility,
    pair_retrieval_utility,
    ranking_metrics,
)
from scripts.eval_head_ablation import (
    DEFAULT_CAPTIONS_PER_IMAGE,
    DEFAULT_IMAGES_DIR,
    DEFAULT_SENTENCES_DIR,
    DEFAULT_SPLIT_FILE,
    SplitRetrievalEvalData,
    evaluate_three_heads,
    parse_ks,
)
from scripts.eval_rvq_simvq import (
    build_models,
    encode_images_raw,
    encode_texts_raw,
    print_retrieval_table,
    resolve_rvq_checkpoint_path,
    save_json,
)
from scripts.train_importance_protection import (
    ImportanceLabelDataset,
    collate_labels,
    split_indices,
)
from scripts.train_rvq_simvq import resolve_checkpoint_path
from utils.common import l2norm, set_seed
from utils.importance_io import file_fingerprint


def parse_float_list(value: str) -> Tuple[float, ...]:
    result = tuple(float(item.strip()) for item in value.split(",") if item.strip())
    if not result:
        raise argparse.ArgumentTypeError("expected a comma-separated float list")
    return result


def parse_args() -> argparse.Namespace:
    defaults = ImportanceConfig()
    parser = argparse.ArgumentParser(description="Evaluate task importance under matched RVQ packet budgets.")
    parser.add_argument("--importance-checkpoint", required=True)
    parser.add_argument("--encoder-checkpoint", default=None)
    parser.add_argument("--rvq-checkpoint", default=None)
    parser.add_argument("--labels-dir", default=None)
    parser.add_argument("--images-dir", default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--sentences-dir", default=DEFAULT_SENTENCES_DIR)
    parser.add_argument("--split-file", default=DEFAULT_SPLIT_FILE)
    parser.add_argument("--captions-per-image", type=int, default=DEFAULT_CAPTIONS_PER_IMAGE)
    parser.add_argument("--max-images", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-chunk-size", type=int, default=64)
    parser.add_argument("--text-chunk-size", type=int, default=512)
    parser.add_argument("--ks", default="1,5,10")
    parser.add_argument("--budget-ratios", type=parse_float_list, default=defaults.budget_ratios)
    parser.add_argument("--drop-probabilities", type=parse_float_list, default=defaults.drop_probabilities)
    parser.add_argument("--monte-carlo-runs", type=int, default=defaults.monte_carlo_runs)
    parser.add_argument("--min-stages", type=int, default=defaults.min_stages)
    parser.add_argument("--include-oracle", action="store_true")
    parser.add_argument("--deletion-audit-samples", type=int, default=512)
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-json", default="importance_eval.json")
    return parser.parse_args()


def load_predictor(path: str, device: torch.device) -> Tuple[StageImportancePredictor, Dict]:
    checkpoint_path = os.path.abspath(os.path.expanduser(path))
    if os.path.isdir(checkpoint_path):
        checkpoint_path = os.path.join(checkpoint_path, "pytorch_model.bin")
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint["importance_config"]
    model = StageImportancePredictor(
        hidden_dim=checkpoint["hidden_dim"],
        num_stages=checkpoint["num_stages"],
        model_dim=config.get("model_dim", 256),
        num_heads=config.get("num_heads", 8),
        num_layers=config.get("num_layers", 2),
        dropout=config.get("dropout", 0.1),
    ).to(device)
    model.load_state_dict(checkpoint["importance_state_dict"], strict=True)
    model.eval()
    return model, checkpoint


@torch.inference_mode()
def evaluate_label_ranking(
    model: StageImportancePredictor,
    dataset: ImportanceLabelDataset,
    batch_size: int,
    device: torch.device,
) -> Dict[str, float]:
    _, validation = split_indices(
        dataset.sample_ids,
        float(model_checkpoint_config(model).get("validation_fraction", 0.1)),
    )
    loader = DataLoader(
        Subset(dataset, validation), batch_size=batch_size, shuffle=False, collate_fn=collate_labels
    )
    totals = defaultdict(float)
    count = 0
    for batch in tqdm(loader, desc="Importance ranking audit"):
        size = len(batch["sample_ids"])
        for prefix, modality in (("image", 0), ("text", 1)):
            units = batch[f"{prefix}_units"].to(device=device, dtype=torch.float32)
            global_feature = batch[f"{prefix}_global"].to(device=device, dtype=torch.float32)
            target = batch[f"{prefix}_targets"].to(device=device, dtype=torch.float32)
            valid = batch[f"{prefix}_valid_mask"].to(device=device, dtype=torch.bool)
            prediction = model(units, global_feature, modality)["stage_logits"]
            metrics = ranking_metrics(prediction, target, valid, top_k=min(4, prediction[0].numel()))
            for key, value in metrics.items():
                totals[key] += float(value.item()) * size
            count += size
    return {key: value / max(1, count) for key, value in totals.items()}


def model_checkpoint_config(model: StageImportancePredictor) -> Dict:
    return getattr(model, "checkpoint_config", {})


@torch.inference_mode()
def oracle_stage_scores(
    receiver,
    semantic: Dict[str, torch.Tensor],
    quantizer,
    positive_mask: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor]:
    image_stage = quantizer(semantic["image_units"])["stage_quantized"]
    text_stage = quantizer(semantic["text_units"])["stage_quantized"]
    targets = estimate_stage_marginal_utility(
        receiver, semantic, image_stage, text_stage, positive_mask
    )
    return targets["image_stage_utility"], targets["text_stage_utility"]


@torch.inference_mode()
def build_official_oracle(
    receiver,
    quantizer,
    image_globals: torch.Tensor,
    image_units: torch.Tensor,
    text_globals: torch.Tensor,
    text_units: torch.Tensor,
    image_to_text_gt: List[List[int]],
    batch_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor]:
    image_sum = torch.zeros(image_units.shape[0], image_units.shape[1], quantizer.num_stages)
    image_count = torch.zeros(image_units.shape[0], 1, 1)
    text_result = torch.zeros(text_units.shape[0], text_units.shape[1], quantizer.num_stages)

    max_captions = max(len(ids) for ids in image_to_text_gt)
    for caption_slot in range(max_captions):
        valid_images = [index for index, ids in enumerate(image_to_text_gt) if caption_slot < len(ids)]
        for start in tqdm(range(0, len(valid_images), batch_size), desc=f"Oracle caption slot {caption_slot}"):
            image_ids = valid_images[start : start + batch_size]
            text_ids = [image_to_text_gt[index][caption_slot] for index in image_ids]
            semantic = {
                "image_global": image_globals[image_ids].to(device),
                "text_global": text_globals[text_ids].to(device),
                "image_units": image_units[image_ids].to(device),
                "text_units": text_units[text_ids].to(device),
            }
            identity = torch.eye(len(image_ids), dtype=torch.bool, device=device)
            image_score, text_score = oracle_stage_scores(receiver, semantic, quantizer, identity)
            image_sum[image_ids] += image_score.cpu()
            image_count[image_ids] += 1
            text_result[text_ids] = text_score.cpu()
    return image_sum / image_count.clamp_min(1), text_result


def policy_masks(
    prediction: torch.Tensor,
    attention: torch.Tensor,
    budget_ratio: float,
    min_stages: int,
    random_seed: int,
    oracle: Optional[torch.Tensor] = None,
) -> Dict[str, torch.Tensor]:
    batch, units, stages = prediction.shape
    device = prediction.device
    generator = torch.Generator(device=device).manual_seed(random_seed)
    masks = {
        "full": torch.ones(batch, units, stages, dtype=torch.bool, device=device),
        "uniform": allocate_uniform_budget(batch, units, stages, budget_ratio, min_stages, device),
        "random": allocate_random_budget(
            batch, units, stages, budget_ratio, min_stages, device, generator
        ),
        "attention": allocate_prefix_budget(
            attention.unsqueeze(-1).expand(-1, -1, stages), budget_ratio, min_stages
        ),
        "predicted": allocate_prefix_budget(prediction, budget_ratio, min_stages),
    }
    if oracle is not None:
        masks["oracle"] = allocate_prefix_budget(oracle.to(device), budget_ratio, min_stages)
    return masks


@torch.inference_mode()
def transmit_modality(
    quantizer,
    model: StageImportancePredictor,
    units: torch.Tensor,
    globals_: torch.Tensor,
    attention: torch.Tensor,
    modality: int,
    budget_ratio: float,
    min_stages: int,
    drop_probability: float,
    batch_size: int,
    seed: int,
    normalize_units: bool,
    oracle: Optional[torch.Tensor] = None,
) -> Tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, float]]]:
    variants: Dict[str, List[torch.Tensor]] = defaultdict(list)
    totals: Dict[str, Dict[str, float]] = defaultdict(lambda: defaultdict(float))
    channel = IIDPacketErasureChannel(drop_probability)

    for start in range(0, len(units), batch_size):
        end = min(start + batch_size, len(units))
        x = units[start:end].to(next(quantizer.parameters()).device)
        if normalize_units:
            x = l2norm(x, dim=-1)
        global_feature = globals_[start:end].to(x.device)
        output = quantizer(x)
        prediction = model(x, global_feature, modality)["stage_utility"]
        masks = policy_masks(
            prediction,
            attention[start:end].to(x.device),
            budget_ratio,
            min_stages,
            seed + start,
            None if oracle is None else oracle[start:end],
        )
        uniforms = torch.rand(
            output["indices"].shape,
            device=x.device,
            generator=torch.Generator(device=x.device).manual_seed(seed + 1_000_000 + start),
        )
        for name, sent_mask in masks.items():
            channel_output = channel(output["indices"], sent_mask, uniforms=uniforms)
            decoded = quantizer.decode_indices(
                channel_output.indices, stage_mask=channel_output.received_mask
            )
            variants[name].append(decoded.cpu())
            totals[name]["samples"] += end - start
            totals[name]["sent_packets"] += float(sent_mask.sum().item())
            totals[name]["received_packets"] += float(channel_output.received_mask.sum().item())
            totals[name]["erased_packets"] += float(channel_output.erased_mask.sum().item())

    bits = math.log2(quantizer.codebook_size)
    stats = {}
    for name, values in totals.items():
        sample_count = values["samples"]
        stats[name] = {
            "sent_bits_per_sample": values["sent_packets"] * bits / sample_count,
            "received_bits_per_sample": values["received_packets"] * bits / sample_count,
            "realized_drop_rate": values["erased_packets"] / max(1.0, values["sent_packets"]),
        }
    return {name: torch.cat(chunks) for name, chunks in variants.items()}, stats


def average_metric_records(records: List[Dict]) -> Dict:
    if not records:
        return {}
    result = {}
    for key in records[0]:
        if isinstance(records[0][key], dict):
            result[key] = average_metric_records([record[key] for record in records])
        elif isinstance(records[0][key], (int, float)):
            result[key] = sum(float(record[key]) for record in records) / len(records)
    return result


@torch.inference_mode()
def deletion_audit(
    model: StageImportancePredictor,
    receiver,
    dataset: ImportanceLabelDataset,
    max_samples: int,
    batch_size: int,
    device: torch.device,
    seed: int,
) -> Dict[str, List[float]]:
    _, validation = split_indices(dataset.sample_ids, float(model_checkpoint_config(model).get("validation_fraction", 0.1)))
    validation = validation[:max_samples]
    loader = DataLoader(Subset(dataset, validation), batch_size=batch_size, collate_fn=collate_labels)
    totals: Dict[str, Optional[torch.Tensor]] = {name: None for name in ("predicted", "attention", "oracle", "random")}
    batches = 0

    for batch_id, batch in enumerate(tqdm(loader, desc="Deletion audit")):
        image = batch["image_units"].to(device=device, dtype=torch.float32)
        text = batch["text_units"].to(device=device, dtype=torch.float32)
        image_global = batch["image_global"].to(device=device, dtype=torch.float32)
        text_global = batch["text_global"].to(device=device, dtype=torch.float32)
        image_pred = model(image, image_global, 0)["unit_importance"]
        text_pred = model(text, text_global, 1)["unit_importance"]
        generator = torch.Generator(device=device).manual_seed(seed + batch_id)
        orders = {
            "predicted": (image_pred.argsort(1, descending=True), text_pred.argsort(1, descending=True)),
            "attention": (
                batch["image_attention"].to(device).argsort(1, descending=True),
                batch["text_attention"].to(device).argsort(1, descending=True),
            ),
            "oracle": (
                batch["image_utility"].sum(-1).to(device).argsort(1, descending=True),
                batch["text_utility"].sum(-1).to(device).argsort(1, descending=True),
            ),
            "random": (
                torch.rand(image.shape[:2], device=device, generator=generator).argsort(1),
                torch.rand(text.shape[:2], device=device, generator=generator).argsort(1),
            ),
        }
        identity = torch.eye(len(image), dtype=torch.bool, device=device)
        for name, (image_order, text_order) in orders.items():
            curve = []
            for dropped in range(image.shape[1] + 1):
                image_mask = torch.ones(image.shape[:2], device=device, dtype=torch.bool)
                text_mask = torch.ones(text.shape[:2], device=device, dtype=torch.bool)
                if dropped:
                    image_mask.scatter_(1, image_order[:, :dropped], False)
                    text_mask.scatter_(1, text_order[:, :dropped], False)
                logits = receiver(
                    {
                        "image_global": image_global,
                        "text_global": text_global,
                        "image_units": image * image_mask.unsqueeze(-1),
                        "text_units": text * text_mask.unsqueeze(-1),
                    }
                )["logits"]
                curve.append(pair_retrieval_utility(logits, identity).mean().cpu())
            curve_tensor = torch.stack(curve)
            totals[name] = curve_tensor if totals[name] is None else totals[name] + curve_tensor
        batches += 1

    return {
        name: (curve / max(1, batches)).tolist()
        for name, curve in totals.items()
        if curve is not None
    }


def communication_summary(averaged: Dict) -> Dict[str, Dict[str, float]]:
    summary = {}
    uniform_rsum = averaged["metrics"]["uniform"]["weighted"]["rsum"]
    oracle_rsum = (
        averaged["metrics"].get("oracle", {}).get("weighted", {}).get("rsum")
    )
    for policy, metrics in averaged["metrics"].items():
        sent_bits = 0.5 * (
            averaged["image_channel"][policy]["sent_bits_per_sample"]
            + averaged["text_channel"][policy]["sent_bits_per_sample"]
        )
        rsum = metrics["weighted"]["rsum"]
        summary[policy] = {
            "weighted_rsum": rsum,
            "sent_bits_per_sample": sent_bits,
            "utility_per_bit": rsum / max(sent_bits, 1e-8),
            "rsum_delta_vs_uniform": rsum - uniform_rsum,
        }
        if oracle_rsum is not None:
            summary[policy]["rsum_gap_to_oracle"] = oracle_rsum - rsum
    return summary


def deletion_auc(curves: Dict[str, List[float]]) -> Dict[str, float]:
    result = {}
    for name, values in curves.items():
        if len(values) < 2:
            result[name] = float(values[0]) if values else 0.0
            continue
        result[name] = sum(
            0.5 * (values[index] + values[index + 1])
            for index in range(len(values) - 1)
        ) / (len(values) - 1)
    return result


def main() -> None:
    args = parse_args()
    ks = parse_ks(args.ks)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model, checkpoint = load_predictor(args.importance_checkpoint, device)
    model.checkpoint_config = checkpoint["importance_config"]
    label_manifest = checkpoint["label_manifest"]

    encoder_path = resolve_checkpoint_path(args.encoder_checkpoint or label_manifest["encoder_checkpoint"])
    rvq_path = resolve_rvq_checkpoint_path(args.rvq_checkpoint or label_manifest["rvq_checkpoint"])
    if file_fingerprint(encoder_path) != label_manifest["encoder_sha256"]:
        raise ValueError("encoder checkpoint does not match importance training labels")
    if file_fingerprint(rvq_path) != label_manifest["rvq_sha256"]:
        raise ValueError("RVQ checkpoint does not match importance training labels")

    encoder, receiver, processor, quantizer, _, quant_config = build_models(
        encoder_path, rvq_path, device
    )
    if quantizer.num_stages != model.num_stages:
        raise ValueError("importance predictor and RVQ stage counts differ")
    set_seed(int(checkpoint["importance_config"].get("seed", 42)))

    labels_dir = args.labels_dir or checkpoint["importance_config"]["labels_dir"]
    label_dataset = ImportanceLabelDataset(labels_dir)
    importance_quality = evaluate_label_ranking(model, label_dataset, args.batch_size, device)
    deletion = deletion_audit(
        model, receiver, label_dataset, args.deletion_audit_samples, args.batch_size, device, 2047
    )

    eval_data = SplitRetrievalEvalData(
        images_dir=os.path.abspath(os.path.expanduser(args.images_dir)),
        sentences_dir=os.path.abspath(os.path.expanduser(args.sentences_dir)),
        split_file=os.path.abspath(os.path.expanduser(args.split_file)),
        captions_per_image=args.captions_per_image,
        max_images=args.max_images,
    )
    image_globals, image_units, image_attention = encode_images_raw(
        encoder, processor, eval_data.images, args.batch_size, device, return_attention=True
    )
    text_globals, text_units, text_attention = encode_texts_raw(
        encoder, processor, eval_data.captions, args.batch_size, device, return_attention=True
    )
    normalize_units = quant_config.get("quantize_normalized_units", True)
    normalized_image = l2norm(image_units, dim=-1) if normalize_units else image_units
    normalized_text = l2norm(text_units, dim=-1) if normalize_units else text_units

    image_oracle = text_oracle = None
    if args.include_oracle:
        image_oracle, text_oracle = build_official_oracle(
            receiver,
            quantizer,
            image_globals,
            normalized_image,
            text_globals,
            normalized_text,
            eval_data.image_to_text_gt,
            args.batch_size,
            device,
        )

    clean_metrics = evaluate_three_heads(
        receiver,
        image_globals,
        image_units,
        text_globals,
        text_units,
        eval_data.image_to_text_gt,
        eval_data.text_to_image_gt,
        ks,
        args.image_chunk_size,
        args.text_chunk_size,
        device,
    )
    experiments = []
    for budget in args.budget_ratios:
        for drop_probability in args.drop_probabilities:
            run_records = []
            for run in range(args.monte_carlo_runs):
                image_variants, image_stats = transmit_modality(
                    quantizer, model, image_units, image_globals, image_attention, 0,
                    budget, args.min_stages, drop_probability, args.batch_size,
                    10_000 + run, normalize_units, image_oracle,
                )
                text_variants, text_stats = transmit_modality(
                    quantizer, model, text_units, text_globals, text_attention, 1,
                    budget, args.min_stages, drop_probability, args.batch_size,
                    20_000 + run, normalize_units, text_oracle,
                )
                metrics = {}
                for policy in image_variants:
                    metrics[policy] = evaluate_three_heads(
                        receiver,
                        image_globals,
                        image_variants[policy],
                        text_globals,
                        text_variants[policy],
                        eval_data.image_to_text_gt,
                        eval_data.text_to_image_gt,
                        ks,
                        args.image_chunk_size,
                        args.text_chunk_size,
                        device,
                    )
                run_records.append(
                    {"metrics": metrics, "image_channel": image_stats, "text_channel": text_stats}
                )
            averaged = average_metric_records(run_records)
            experiments.append(
                {
                    "budget_ratio": budget,
                    "drop_probability": drop_probability,
                    **averaged,
                    "summary": communication_summary(averaged),
                }
            )
            print_retrieval_table(
                f"budget={budget:.2f}, drop={drop_probability:.2f}, predicted",
                averaged["metrics"]["predicted"],
            )

    payload = {
        "importance_checkpoint": os.path.abspath(args.importance_checkpoint),
        "encoder_checkpoint": encoder_path,
        "rvq_checkpoint": rvq_path,
        "clean_metrics": clean_metrics,
        "importance_quality": importance_quality,
        "deletion_utility_curves": deletion,
        "deletion_auc": deletion_auc(deletion),
        "experiments": experiments,
        "settings": {
            "budget_ratios": args.budget_ratios,
            "drop_probabilities": args.drop_probabilities,
            "monte_carlo_runs": args.monte_carlo_runs,
            "min_stages": args.min_stages,
            "oracle_enabled": args.include_oracle,
        },
    }
    save_json(args.output_json, payload)


if __name__ == "__main__":
    main()