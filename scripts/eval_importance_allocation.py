"""Equal-budget end-to-end evaluation of joint image/text packet allocation."""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections import defaultdict
from pathlib import Path

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs.quant_config import QuantTrainConfig
from data.flickr30k import Flickr30KDataset
from modules.counterfactual_importance import (
    CounterfactualStageImportance,
    allocate_joint_prefix_budget,
    decode_prefix_vectors,
)
from scripts.build_counterfactual_labels import attention_score, collate, receiver_utility
from scripts.train_rvq_simvq import build_frozen_semantic_system
from utils.common import l2norm, set_seed
from utils.importance_io import file_fingerprint, load_frozen_rvq
from utils.artifact_paths import allocation_output


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate joint allocation at exactly equal packet budgets.")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--test-split",
        default="/619_public/Dataset/flickr30k/splits/flickr30k_custom_test_1k.txt",
    )
    parser.add_argument("--budget-ratios", default="0.25,0.50,0.75")
    parser.add_argument("--batch-size", type=int, default=40)
    parser.add_argument("--max-batches", type=int, default=0, help="0 evaluates the complete test split")
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output", default=None)
    return parser.parse_args()


def resolve_checkpoint(value: str) -> Path:
    path = Path(value).expanduser().resolve()
    path = path / "pytorch_model.bin" if path.is_dir() else path
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def baseline_counts(
    policy: str,
    image_attention: torch.Tensor,
    text_attention: torch.Tensor,
    stages: int,
    budget_ratio: float,
    generator: torch.Generator,
) -> tuple[torch.Tensor, torch.Tensor]:
    batch, units = image_attention.shape
    capacity = 2 * units * stages
    total = max(2 * units, min(capacity, round(capacity * budget_ratio)))
    counts = torch.ones(batch, 2 * units, dtype=torch.long, device=image_attention.device)
    fixed_score = torch.cat((image_attention, text_attention), dim=1)
    step = 0
    while bool((counts.sum(1) < total).any()):
        legal = counts < stages
        if policy == "uniform":
            score = -counts.float() + fixed_score * 1e-4
        elif policy == "attention":
            score = fixed_score - counts.float() * 1e-4
        elif policy == "random":
            score = torch.rand(counts.shape, device=counts.device, generator=generator)
        else:
            raise ValueError(policy)
        score = score.masked_fill(~legal, -torch.inf)
        action = score.argmax(1)
        active = counts.sum(1) < total
        rows = torch.arange(batch, device=counts.device)[active]
        counts[rows, action[active]] += 1
        step += 1
        if step > capacity:
            raise RuntimeError("baseline allocator failed to terminate")
    return counts[:, :units], counts[:, units:]


def retrieval_top1(logits: torch.Tensor, groups: list[str]) -> tuple[float, float]:
    predicted_text = logits.argmax(1).tolist()
    predicted_image = logits.argmax(0).tolist()
    image_to_text = sum(groups[index] == groups[predicted_text[index]] for index in range(len(groups)))
    text_to_image = sum(groups[index] == groups[predicted_image[index]] for index in range(len(groups)))
    return image_to_text / len(groups), text_to_image / len(groups)


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    set_seed(20260919)
    device = torch.device(args.device)
    importance_path = resolve_checkpoint(args.checkpoint)
    saved = torch.load(importance_path, map_location="cpu", weights_only=False)
    if saved.get("model_version") != "joint_state_conditioned_task_utility_v3":
        raise ValueError("requires a V3 joint importance checkpoint")
    manifest = saved["label_manifest"]
    encoder_path = str(Path(manifest["encoder_checkpoint"]).resolve())
    rvq_path = str(Path(manifest["rvq_checkpoint"]).resolve())
    if file_fingerprint(encoder_path) != manifest["encoder_sha256"]:
        raise ValueError("semantic encoder checkpoint no longer matches the training labels")
    if file_fingerprint(rvq_path) != manifest["rvq_sha256"]:
        raise ValueError("RVQ checkpoint no longer matches the training labels")

    cfg = QuantTrainConfig(device=str(device))
    encoder, receiver, processor, _ = build_frozen_semantic_system(
        encoder_path, cfg, device
    )
    quantizer, _ = load_frozen_rvq(rvq_path, encoder.proj_dim, device)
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

    dataset = Flickr30KDataset(
        cfg.images_dir,
        cfg.sentences_dir,
        split="test",
        split_file=args.test_split,
        captions_per_image=5,
        shuffle=False,
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=lambda rows: collate(rows, processor),
        drop_last=True,
    )
    ratios = [float(value) for value in args.budget_ratios.split(",")]
    if not ratios or any(not 0 < ratio <= 1 for ratio in ratios):
        raise ValueError("budget ratios must lie in (0, 1]")
    totals, samples = defaultdict(float), defaultdict(int)
    batch_utilities = defaultdict(list)
    evaluated_pairs = 0
    evaluated_groups = set()
    evaluated_batches = 0
    output = allocation_output(args.max_batches, args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    batch_log = output.with_name(f"{output.stem}_batches.jsonl")
    with batch_log.open("w", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": "start", "ratios": ratios, "test_split": args.test_split}) + "\n")

    for batch_id, raw in enumerate(tqdm(loader, desc="Equal-budget allocation")):
        if args.max_batches and batch_id >= args.max_batches:
            break
        sample_ids = raw.pop("sample_ids")
        groups = raw.pop("image_groups")
        evaluated_pairs += len(groups)
        evaluated_groups.update(groups)
        evaluated_batches += 1
        inputs = {key: value.to(device, non_blocking=True) for key, value in raw.items()}
        semantic = encoder(**inputs)
        image_units = l2norm(semantic["image_units"], dim=-1)
        text_units = l2norm(semantic["text_units"], dim=-1)
        image_stage = quantizer(image_units)["stage_quantized"]
        text_stage = quantizer(text_units)["stage_quantized"]
        image_attention = attention_score(semantic["image_aggregation"])
        text_attention = attention_score(semantic["text_aggregation"])
        positives = torch.tensor(
            [[left == right for right in groups] for left in groups],
            dtype=torch.bool,
            device=device,
        )
        generator = torch.Generator(device=device).manual_seed(20260919 + batch_id)
        batch_result = {"event": "batch", "batch": batch_id, "samples": sample_ids}
        for ratio in ratios:
            allocations = {}
            predicted = allocate_joint_prefix_budget(
                predictor,
                image_units,
                text_units,
                semantic["image_global"],
                semantic["text_global"],
                image_stage,
                text_stage,
                ratio,
            )
            allocations["predicted"] = (
                predicted["image_stage_counts"], predicted["text_stage_counts"]
            )
            for policy in ("uniform", "attention", "random"):
                allocations[policy] = baseline_counts(
                    policy, image_attention, text_attention,
                    quantizer.num_stages, ratio, generator,
                )
            for policy, (image_counts, text_counts) in allocations.items():
                image_received = decode_prefix_vectors(image_stage, image_counts)
                text_received = decode_prefix_vectors(text_stage, text_counts)
                logits = receiver(
                    {
                        "image_global": semantic["image_global"],
                        "text_global": semantic["text_global"],
                        "image_units": image_received,
                        "text_units": text_received,
                    }
                )["logits"]
                utility = float(receiver_utility(logits, positives).item())
                i2t, t2i = retrieval_top1(logits, groups)
                key = f"budget_{ratio:.3f}/{policy}"
                totals[f"{key}/utility"] += utility * len(groups)
                totals[f"{key}/image_to_text_top1"] += i2t * len(groups)
                totals[f"{key}/text_to_image_top1"] += t2i * len(groups)
                samples[key] += len(groups)
                batch_utilities[key].append(utility)
                batch_result[key] = {"utility": utility, "image_to_text_top1": i2t, "text_to_image_top1": t2i}
        with batch_log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(batch_result, ensure_ascii=False) + "\n")

    results = {}
    for key, count in samples.items():
        results[key] = {
            metric: totals[f"{key}/{metric}"] / count
            for metric in ("utility", "image_to_text_top1", "text_to_image_top1")
        }
    paired_advantage = {}
    for ratio in ratios:
        predicted_key = f"budget_{ratio:.3f}/predicted"
        paired_advantage[f"budget_{ratio:.3f}"] = {}
        for baseline in ("uniform", "attention", "random"):
            baseline_key = f"budget_{ratio:.3f}/{baseline}"
            delta = torch.tensor(batch_utilities[predicted_key]) - torch.tensor(
                batch_utilities[baseline_key]
            )
            mean = delta.mean()
            standard_error = (
                delta.std(unbiased=True) / delta.numel() ** 0.5
                if delta.numel() > 1 else delta.new_tensor(0.0)
            )
            paired_advantage[f"budget_{ratio:.3f}"][baseline] = {
                "mean_utility_delta": float(mean.item()),
                "ci95_low": float((mean - 1.96 * standard_error).item()),
                "ci95_high": float((mean + 1.96 * standard_error).item()),
                "batch_win_rate": float((delta > 0).float().mean().item()),
            }
    result = {
        "model_version": "joint_state_conditioned_task_utility_v3",
        "importance_checkpoint": str(importance_path),
        "importance_checkpoint_sha256": file_fingerprint(importance_path),
        "encoder_sha256": manifest["encoder_sha256"],
        "rvq_sha256": manifest["rvq_sha256"],
        "test_split": str(Path(args.test_split).resolve()),
        "test_split_sha256": file_fingerprint(args.test_split),
        "requested_max_batches": args.max_batches,
        "evaluated_batches": evaluated_batches,
        "evaluated_pair_rows": evaluated_pairs,
        "evaluated_image_groups": len(evaluated_groups),
        "equal_budget_results": results,
        "paired_batch_utility_advantage": paired_advantage,
        "batch_log": str(batch_log),
    }
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[AllocationEval] saved to {output}")


if __name__ == "__main__":
    main()
