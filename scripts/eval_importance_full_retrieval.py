"""Full-candidate Flickr30K retrieval evaluation for importance allocation.

The importance predictor is cross-modal, while standard Flickr30K retrieval
contains one copy of every image and five independent captions per image.  To
produce a valid 1000 x 5000 candidate pool, each unique image is allocated once
using one deterministic paired caption as encoder-side context.  Every caption
is allocated once using its paired image as context.  The context is never used
by the retrieval scorer; it is only an input to the sender-side allocation
policy.

Unlike ``eval_importance_allocation.py``, this evaluator fixes the packet
budget independently for every gallery object.  This preserves an exactly
equal transmitted-prefix budget across predicted, uniform, attention, and
random policies after images are deduplicated.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, Sequence, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
from tqdm import tqdm

from configs.quant_config import QuantTrainConfig
from modules.counterfactual_importance import (
    CounterfactualStageImportance,
    allocate_prefix_budget,
    decode_prefix_vectors,
)
from modules.ot_matching import ot_unit_matching_score
from scripts.build_counterfactual_labels import attention_score
from scripts.eval_head_ablation import (
    SplitRetrievalEvalData,
    get_score_weights,
    iter_chunks,
    parse_ks,
    update_topk,
)
from scripts.eval_importance_allocation import resolve_checkpoint
from scripts.eval_rvq_simvq import encode_images_raw, encode_texts_raw
from scripts.train_rvq_simvq import build_frozen_semantic_system
from utils.common import l2norm, set_seed
from utils.importance_io import file_fingerprint, load_frozen_rvq


SUPPORTED_POLICIES = ("predicted", "uniform", "attention", "random")

from utils.artifact_paths import evaluation_output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate importance allocation over the full Flickr30K retrieval pool."
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--test-split",
        default="/619_public/Dataset/flickr30k/splits/flickr30k_custom_test_1k.txt",
    )
    parser.add_argument("--budget-ratios", default="0.25,0.50,0.75")
    parser.add_argument("--policies", default=",".join(SUPPORTED_POLICIES))
    parser.add_argument("--ks", default="1,5,10")
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--image-chunk-size", type=int, default=64)
    parser.add_argument("--text-chunk-size", type=int, default=512)
    parser.add_argument(
        "--image-context-caption",
        type=int,
        default=0,
        help="Caption ordinal used only as sender-side context for each unique image.",
    )
    parser.add_argument(
        "--max-images",
        type=int,
        default=None,
        help="Debug only; omit for the standard 1000-image/5000-caption evaluation.",
    )
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default=str(evaluation_output("importance", "full_pool_retrieval_v3.json")))
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace an existing result. By default an existing result is protected.",
    )
    return parser.parse_args()


def parse_csv_choices(raw: str, allowed: Sequence[str]) -> Tuple[str, ...]:
    values = tuple(dict.fromkeys(value.strip() for value in raw.split(",") if value.strip()))
    if not values or any(value not in allowed for value in values):
        raise ValueError(f"choices must be a non-empty subset of {tuple(allowed)}")
    return values


def parse_ratios(raw: str) -> Tuple[float, ...]:
    ratios = tuple(dict.fromkeys(float(value) for value in raw.split(",") if value.strip()))
    if not ratios or any(not 0 < ratio <= 1 for ratio in ratios):
        raise ValueError("budget ratios must lie in (0, 1]")
    return ratios


def object_packet_budget(unit_count: int, stages: int, ratio: float, min_stages: int = 1) -> int:
    if unit_count <= 0 or stages <= 0 or not 0 <= min_stages <= stages:
        raise ValueError("invalid unit/stage configuration")
    if not 0 < ratio <= 1:
        raise ValueError("ratio must lie in (0, 1]")
    return max(unit_count * min_stages, min(unit_count * stages, round(unit_count * stages * ratio)))


def allocate_single_baseline(
    policy: str,
    attention: torch.Tensor,
    stages: int,
    budget_ratio: float,
    generator: torch.Generator,
    min_stages: int = 1,
) -> torch.Tensor:
    """Allocate one exact, prefix-valid budget independently per object."""
    if attention.ndim != 2 or stages <= 0 or not 0 <= min_stages <= stages:
        raise ValueError("attention must be [batch, units] with valid stages")
    batch, units = attention.shape
    total = object_packet_budget(units, stages, budget_ratio, min_stages)
    counts = torch.full(
        (batch, units), min_stages, dtype=torch.long, device=attention.device
    )
    while bool((counts.sum(1) < total).any()):
        legal = counts < stages
        if policy == "uniform":
            score = -counts.float() + attention * 1e-4
        elif policy == "attention":
            score = attention - counts.float() * 1e-4
        elif policy == "random":
            score = torch.rand(
                counts.shape, device=counts.device, generator=generator
            )
        else:
            raise ValueError(f"unsupported baseline: {policy}")
        score = score.masked_fill(~legal, -torch.inf)
        active = counts.sum(1) < total
        action = score.argmax(1)
        rows = torch.arange(batch, device=counts.device)[active]
        counts[rows, action[active]] += 1
    return counts


@torch.inference_mode()
def quantize_stage_vectors(
    quantizer: torch.nn.Module,
    units: torch.Tensor,
    batch_size: int,
    device: torch.device,
    description: str,
) -> torch.Tensor:
    chunks = []
    ranges = list(iter_chunks(units.size(0), batch_size))
    for start, end in tqdm(ranges, desc=description):
        output = quantizer(units[start:end].to(device, non_blocking=True))
        chunks.append(output["stage_quantized"].cpu())
    return torch.cat(chunks, dim=0)


def recall_from_ranked_indices(
    image_ranked_texts: torch.Tensor,
    text_ranked_images: torch.Tensor,
    image_to_text_gt: Sequence[Sequence[int]],
    text_to_image_gt: Sequence[int],
    ks: Sequence[int],
) -> Dict[str, float]:
    if image_ranked_texts.size(0) != len(image_to_text_gt):
        raise ValueError("image rankings and ground truth have different lengths")
    if text_ranked_images.size(0) != len(text_to_image_gt):
        raise ValueError("text rankings and ground truth have different lengths")
    metrics: Dict[str, float] = {}
    for k in ks:
        image_hits = 0
        for ranked, positives in zip(image_ranked_texts[:, :k], image_to_text_gt):
            if set(ranked.tolist()).intersection(positives):
                image_hits += 1
        text_hits = sum(
            target in ranked.tolist()
            for target, ranked in zip(text_to_image_gt, text_ranked_images[:, :k])
        )
        metrics[f"i2t_R@{k}"] = 100.0 * image_hits / len(image_to_text_gt)
        metrics[f"t2i_R@{k}"] = 100.0 * text_hits / len(text_to_image_gt)
    metrics["rsum"] = sum(metrics.values())
    return metrics


@torch.inference_mode()
def evaluate_full_pool_recall(
    receiver: torch.nn.Module,
    image_globals: torch.Tensor,
    image_units: torch.Tensor,
    text_globals: torch.Tensor,
    text_units: torch.Tensor,
    image_to_text_gt: Sequence[Sequence[int]],
    text_to_image_gt: Sequence[int],
    ks: Tuple[int, ...],
    image_chunk_size: int,
    text_chunk_size: int,
    device: torch.device,
    description: str,
) -> Dict[str, float]:
    """Compute standard unique-image/full-caption Recall with chunked scores."""
    num_images, num_texts = image_globals.size(0), text_globals.size(0)
    if image_units.size(0) != num_images or text_units.size(0) != num_texts:
        raise ValueError("global and unit feature counts must match")
    if len(image_to_text_gt) != num_images or len(text_to_image_gt) != num_texts:
        raise ValueError("retrieval ground truth does not match candidate pool")
    kmax = max(ks)
    if kmax > min(num_images, num_texts):
        raise ValueError("largest recall K exceeds a candidate pool")

    weights = get_score_weights(receiver)
    head = receiver.retrieval_head
    image_ranked = torch.full((num_images, kmax), -1, dtype=torch.long)
    text_values = torch.full((num_texts, kmax), -float("inf"), dtype=torch.float32)
    text_ranked = torch.full((num_texts, kmax), -1, dtype=torch.long)

    image_ranges = list(iter_chunks(num_images, image_chunk_size))
    for image_start, image_end in tqdm(image_ranges, desc=description):
        batch = image_end - image_start
        # Match SemanticUnitRetrievalHead even for quantized/partially received
        # globals, whose norms are not necessarily one. Zero stays zero.
        image_global = l2norm(image_globals[image_start:image_end].to(device, non_blocking=True), dim=-1)
        image_unit = image_units[image_start:image_end].to(device, non_blocking=True)
        image_values = torch.full((batch, kmax), -float("inf"), dtype=torch.float32)
        image_indices = torch.full((batch, kmax), -1, dtype=torch.long)

        for text_start, text_end in iter_chunks(num_texts, text_chunk_size):
            text_global = l2norm(text_globals[text_start:text_end].to(device, non_blocking=True), dim=-1)
            text_unit = text_units[text_start:text_end].to(device, non_blocking=True)
            global_scores = image_global @ text_global.t()
            unit_scores, _ = ot_unit_matching_score(
                image_units=image_unit,
                text_units=text_unit,
                eps=head.ot_eps,
                n_iters=head.ot_iters,
            )
            scores = weights["global"] * global_scores + weights["unit"] * unit_scores

            candidate_texts = torch.arange(text_start, text_end).view(1, -1).expand(batch, -1)
            image_values, image_indices = update_topk(
                image_values, image_indices, scores, candidate_texts, kmax
            )

            candidate_images = (
                torch.arange(image_start, image_end)
                .view(1, -1)
                .expand(text_end - text_start, -1)
            )
            text_slice = slice(text_start, text_end)
            updated_values, updated_indices = update_topk(
                text_values[text_slice],
                text_ranked[text_slice],
                scores.t(),
                candidate_images,
                kmax,
            )
            text_values[text_slice] = updated_values
            text_ranked[text_slice] = updated_indices
        image_ranked[image_start:image_end] = image_indices

    return recall_from_ranked_indices(
        image_ranked, text_ranked, image_to_text_gt, text_to_image_gt, ks
    )


@torch.inference_mode()
def allocate_and_decode_modality(
    policy: str,
    predictor: CounterfactualStageImportance,
    own_units: torch.Tensor,
    partner_units: torch.Tensor,
    partner_indices: torch.Tensor,
    own_globals: torch.Tensor,
    partner_globals: torch.Tensor,
    own_stages: torch.Tensor,
    partner_stages: torch.Tensor,
    own_attention: torch.Tensor,
    modality: str,
    budget_ratio: float,
    batch_size: int,
    device: torch.device,
    seed: int,
    description: str,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    if partner_indices.shape != (own_units.size(0),):
        raise ValueError("partner_indices must contain one source index per object")
    received = torch.empty_like(own_units)
    packet_total = 0
    ranges = list(iter_chunks(own_units.size(0), batch_size))
    generator = torch.Generator(device=device).manual_seed(seed)
    for start, end in tqdm(ranges, desc=description):
        own_stage = own_stages[start:end].to(device, non_blocking=True)
        if policy == "predicted":
            selected = partner_indices[start:end]
            own = own_units[start:end].to(device, non_blocking=True)
            partner = partner_units[selected].to(device, non_blocking=True)
            own_global = own_globals[start:end].to(device, non_blocking=True)
            partner_global = partner_globals[selected].to(device, non_blocking=True)
            partner_stage = partner_stages[selected].to(device, non_blocking=True)
            allocation = allocate_prefix_budget(
                predictor,
                own,
                partner,
                own_global,
                partner_global,
                modality,
                budget_ratio,
                min_stages=1,
                stage_vectors=own_stage,
                partner_stage_vectors=partner_stage,
            )
            counts = allocation["stage_counts"]
        else:
            counts = allocate_single_baseline(
                policy,
                own_attention[start:end].to(device, non_blocking=True),
                predictor.num_stages,
                budget_ratio,
                generator,
            )
        received[start:end] = decode_prefix_vectors(own_stage, counts).cpu()
        packet_total += int(counts.sum().item())

    expected_per_object = object_packet_budget(
        own_units.size(1), predictor.num_stages, budget_ratio
    )
    expected_total = own_units.size(0) * expected_per_object
    if packet_total != expected_total:
        raise RuntimeError(
            f"{modality} packet budget mismatch: {packet_total} != {expected_total}"
        )
    return received, {
        "objects": own_units.size(0),
        "packets_per_object": expected_per_object,
        "packets_total": packet_total,
    }


def write_json(path: Path, payload: Dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    if args.batch_size <= 0 or args.image_chunk_size <= 0 or args.text_chunk_size <= 0:
        raise ValueError("batch and chunk sizes must be positive")
    ratios = parse_ratios(args.budget_ratios)
    policies = parse_csv_choices(args.policies, SUPPORTED_POLICIES)
    ks = parse_ks(args.ks)
    device = torch.device(args.device)
    set_seed(20260920)

    importance_path = resolve_checkpoint(args.checkpoint)
    output = (
        Path(args.output).expanduser().resolve()
        if args.output
        else evaluation_output("importance", "full_pool_retrieval_v3.json")
    )
    if output.exists() and not args.overwrite:
        raise FileExistsError(f"result already exists: {output}; use --overwrite to replace it")
    progress_log = output.with_name(f"{output.stem}_progress.jsonl")

    saved = torch.load(importance_path, map_location="cpu", weights_only=False)
    if saved.get("model_version") != "joint_state_conditioned_task_utility_v3":
        raise ValueError("requires a V3 joint importance checkpoint")
    manifest = saved["label_manifest"]
    encoder_path = Path(manifest["encoder_checkpoint"]).resolve()
    rvq_path = Path(manifest["rvq_checkpoint"]).resolve()
    if file_fingerprint(encoder_path) != manifest["encoder_sha256"]:
        raise ValueError("semantic encoder checkpoint no longer matches the training labels")
    if file_fingerprint(rvq_path) != manifest["rvq_sha256"]:
        raise ValueError("RVQ checkpoint no longer matches the training labels")

    cfg = QuantTrainConfig(device=str(device))
    encoder, receiver, processor, _ = build_frozen_semantic_system(
        str(encoder_path), cfg, device
    )
    quantizer, _ = load_frozen_rvq(str(rvq_path), encoder.proj_dim, device)
    config = saved["config"]
    predictor = CounterfactualStageImportance(
        int(manifest["hidden_dim"]),
        int(manifest["num_stages"]),
        int(config["model_dim"]),
        int(config["num_heads"]),
        int(config["num_layers"]),
        float(config["dropout"]),
    ).to(device)
    predictor.load_state_dict(saved["state_dict"], strict=True)
    predictor.eval()

    eval_data = SplitRetrievalEvalData(
        images_dir=cfg.images_dir,
        sentences_dir=cfg.sentences_dir,
        split_file=args.test_split,
        captions_per_image=5,
        max_images=args.max_images,
    )
    if not 0 <= args.image_context_caption < 5:
        raise ValueError("--image-context-caption must be in [0, 4]")
    if any(len(indices) <= args.image_context_caption for indices in eval_data.image_to_text_gt):
        raise ValueError("an image has too few captions for the selected context ordinal")

    image_globals, image_units, image_attention = encode_images_raw(
        encoder,
        processor,
        eval_data.images,
        args.batch_size,
        device,
        return_attention=True,
    )
    text_globals, text_units, text_attention = encode_texts_raw(
        encoder,
        processor,
        eval_data.captions,
        args.batch_size,
        device,
        return_attention=True,
    )
    image_units = l2norm(image_units, dim=-1)
    text_units = l2norm(text_units, dim=-1)
    image_stages = quantize_stage_vectors(
        quantizer, image_units, args.batch_size, device, "Quantizing unique images"
    )
    text_stages = quantize_stage_vectors(
        quantizer, text_units, args.batch_size, device, "Quantizing all captions"
    )

    text_image_indices = torch.tensor(eval_data.text_to_image_gt, dtype=torch.long)
    context_text_indices = torch.tensor(
        [indices[args.image_context_caption] for indices in eval_data.image_to_text_gt],
        dtype=torch.long,
    )
    result: Dict = {
        "status": "running",
        "model_version": "joint_state_conditioned_task_utility_v3",
        "importance_checkpoint": str(importance_path),
        "importance_checkpoint_sha256": file_fingerprint(importance_path),
        "encoder_checkpoint_sha256": manifest["encoder_sha256"],
        "rvq_checkpoint_sha256": manifest["rvq_sha256"],
        "test_split": str(Path(args.test_split).resolve()),
        "test_split_sha256": file_fingerprint(args.test_split),
        "candidate_pool": {
            "unique_images": len(eval_data.images),
            "captions": len(eval_data.captions),
            "captions_per_image": 5,
        },
        "evaluation_protocol": {
            "metric": "full-candidate-pool Recall@K",
            "image_candidates_are_unique": True,
            "allocation_budget": "fixed independently and equally per gallery object",
            "image_sender_context_caption_ordinal": args.image_context_caption,
            "text_sender_context": "the caption's paired image",
            "retrieval_scorer_uses_sender_context": False,
            "global_features": "clean frozen encoder globals, matching the current receiver protocol",
            "interpretation": "paired-source full-pool retrieval; not a partner-free unimodal allocator",
        },
        "budget_ratios": list(ratios),
        "policies": list(policies),
        "ks": list(ks),
        "score_weights": get_score_weights(receiver),
        "results": {},
        "progress_log": str(progress_log),
    }
    write_json(output, result)
    with progress_log.open("w", encoding="utf-8") as stream:
        stream.write(
            json.dumps(
                {
                    "event": "start",
                    "images": len(eval_data.images),
                    "captions": len(eval_data.captions),
                    "ratios": ratios,
                    "policies": policies,
                }
            )
            + "\n"
        )

    for ratio_id, ratio in enumerate(ratios):
        for policy_id, policy in enumerate(policies):
            key = f"budget_{ratio:.3f}/{policy}"
            print(f"\n[FullPool] {key}", flush=True)
            seed = 20260920 + 1000 * ratio_id + 10 * policy_id
            received_images, image_packets = allocate_and_decode_modality(
                policy,
                predictor,
                image_units,
                text_units,
                context_text_indices,
                image_globals,
                text_globals,
                image_stages,
                text_stages,
                image_attention,
                "image",
                ratio,
                args.batch_size,
                device,
                seed,
                f"Allocating images: {key}",
            )
            received_texts, text_packets = allocate_and_decode_modality(
                policy,
                predictor,
                text_units,
                image_units,
                text_image_indices,
                text_globals,
                image_globals,
                text_stages,
                image_stages,
                text_attention,
                "text",
                ratio,
                args.batch_size,
                device,
                seed + 1,
                f"Allocating texts: {key}",
            )
            metrics = evaluate_full_pool_recall(
                receiver,
                image_globals,
                received_images,
                text_globals,
                received_texts,
                eval_data.image_to_text_gt,
                eval_data.text_to_image_gt,
                ks,
                args.image_chunk_size,
                args.text_chunk_size,
                device,
                f"Full-pool retrieval: {key}",
            )
            result["results"][key] = {
                **metrics,
                "packet_accounting": {
                    "image": image_packets,
                    "text": text_packets,
                    "total_packets": image_packets["packets_total"]
                    + text_packets["packets_total"],
                },
            }
            write_json(output, result)
            with progress_log.open("a", encoding="utf-8") as stream:
                stream.write(
                    json.dumps(
                        {"event": "completed", "key": key, "metrics": metrics},
                        ensure_ascii=False,
                    )
                    + "\n"
                )
            print(json.dumps({key: result["results"][key]}, ensure_ascii=False, indent=2))

    result["status"] = "complete"
    write_json(output, result)
    with progress_log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": "complete", "output": str(output)}) + "\n")
    print(f"\n[FullPool] saved to {output}")


if __name__ == "__main__":
    main()
