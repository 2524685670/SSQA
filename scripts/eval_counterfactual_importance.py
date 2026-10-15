"""Evaluate state-conditioned semantic importance against frozen task utility."""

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

from modules.counterfactual_importance import CounterfactualStageImportance, ranking_metrics
from receiver.retrieval_receiver import RetrievalReceiver
from utils.artifact_paths import evaluation_output
from scripts.train_counterfactual_importance import (
    StateLabelDataset,
    ShardAwareSubsetSampler,
    action_metrics,
    collate,
    masked_standardize,
    split,
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate fresh task-utility importance labels.")
    parser.add_argument("--checkpoint", required=True, help="checkpoint file or checkpoint directory")
    parser.add_argument("--labels-dir", default=None, help="defaults to the checkpoint configuration")
    parser.add_argument("--output", default=str(evaluation_output("importance", "importance_eval_v3.json")), help="defaults to artifacts/evaluations/importance/importance_eval_v3.json")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--deletion-max-batches", type=int, default=32, help="0 disables frozen-receiver deletion curves")
    return parser.parse_args()


def checkpoint_path(value: str) -> Path:
    path = Path(value).expanduser().resolve()
    path = path / "pytorch_model.bin" if path.is_dir() else path
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def positive_mask(groups, device: torch.device) -> torch.Tensor:
    return torch.tensor([[left == right for right in groups] for left in groups], dtype=torch.bool, device=device)


def retrieval_utility(logits: torch.Tensor, positives: torch.Tensor) -> torch.Tensor:
    """Same multi-positive retrieval margin used by fresh label generation."""
    def direction(values: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        neg = ~mask
        pos_mean = torch.logsumexp(values.masked_fill(~mask, -torch.inf), dim=1) - mask.sum(1).to(values.dtype).log()
        neg_mean = torch.logsumexp(values.masked_fill(~neg, -torch.inf), dim=1) - neg.sum(1).to(values.dtype).log()
        return (pos_mean - neg_mean).mean()
    return 0.5 * (direction(logits, positives) + direction(logits.t(), positives.t()))


def load_receiver(manifest, hidden_dim: int, device: torch.device) -> RetrievalReceiver:
    source = Path(manifest["encoder_checkpoint"])
    if not source.is_file():
        raise FileNotFoundError(f"label manifest references missing semantic checkpoint: {source}")
    payload = torch.load(source, map_location="cpu", weights_only=False)
    receiver = RetrievalReceiver(hidden_dim=hidden_dim).to(device)
    receiver.load_state_dict(payload["receiver_state_dict"], strict=True)
    return receiver.eval()


def model_output(model, batch, prefix: str, device: torch.device):
    partner = "text" if prefix == "image" else "image"
    return model(
        batch[f"{prefix}_units"].to(device, torch.float32),
        batch[f"{partner}_units"].to(device, torch.float32),
        batch[f"{prefix}_global"].to(device, torch.float32),
        batch[f"{partner}_global"].to(device, torch.float32),
        prefix,
        batch[f"{prefix}_counts"].to(device),
        partner_stage_counts=batch[f"{partner}_counts"].to(device),
        current_units=batch[f"{prefix}_current_units"].to(device, torch.float32),
        next_stage_vectors=batch[f"{prefix}_next_vectors"].to(device, torch.float32),
        partner_current_units=batch[f"{partner}_current_units"].to(device, torch.float32),
    )


@torch.inference_mode()
def main() -> None:
    args = parse_args()
    path = checkpoint_path(args.checkpoint)
    saved = torch.load(path, map_location="cpu", weights_only=False)
    if saved.get("model_version") != "joint_state_conditioned_task_utility_v3":
        raise ValueError("checkpoint is not a V3 joint task-utility predictor")
    config = saved["config"]
    labels_dir = args.labels_dir or config["labels_dir"]
    data = StateLabelDataset(labels_dir)
    _, valid = split(data.groups, float(config["validation_fraction"]))
    device = torch.device(args.device)
    model = CounterfactualStageImportance(
        int(data.manifest["hidden_dim"]), int(data.manifest["num_stages"]),
        int(config["model_dim"]), int(config["num_heads"]), int(config["num_layers"]), float(config["dropout"]),
    ).to(device).eval()
    model.load_state_dict(saved["state_dict"], strict=True)
    loader = DataLoader(
        data,
        sampler=ShardAwareSubsetSampler(valid, data.offsets, shuffle=False),
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collate,
    )
    receiver = load_receiver(data.manifest, int(data.manifest["hidden_dim"]), device) if args.deletion_max_batches else None
    sums, samples = defaultdict(float), 0
    curves, deletion_batches = {}, 0
    ranking_generator = torch.Generator(device=device).manual_seed(20260918)
    for batch in tqdm(loader, desc="Evaluating task-utility importance", dynamic_ncols=True):
        size = len(batch["sample_ids"])
        image_out = model_output(model, batch, "image", device)
        text_out = model_output(model, batch, "text", device)
        joint_logits = torch.cat((image_out["stage_logits"], text_out["stage_logits"]), dim=1)
        joint_gains = torch.cat(
            (
                batch["image_next_gain"].to(device, torch.float32),
                batch["text_next_gain"].to(device, torch.float32),
            ),
            dim=1,
        )
        joint_legal = torch.cat(
            (
                batch["image_legal"].to(device, torch.bool),
                batch["text_legal"].to(device, torch.bool),
            ),
            dim=1,
        )
        joint_target, joint_mask = masked_standardize(joint_gains, joint_legal)
        joint_sources = {
            "predicted": joint_logits,
            "attention": torch.cat(
                (
                    batch["image_attention"].to(device, torch.float32),
                    batch["text_attention"].to(device, torch.float32),
                ),
                dim=1,
            ),
            "random": torch.rand(joint_gains.shape, device=device, generator=ranking_generator),
        }
        for source, score in joint_sources.items():
            for name, value in ranking_metrics(score, joint_target, joint_mask, top_k=4).items():
                sums[f"joint_{source}_stage_{name}"] += float(value) * size
        for name, value in action_metrics(joint_logits, joint_gains, joint_legal).items():
            sums[f"joint_{name}"] += float(value) * size
        for prefix in ("image", "text"):
            out = image_out if prefix == "image" else text_out
            gains = batch[f"{prefix}_next_gain"].to(device, torch.float32)
            legal = batch[f"{prefix}_legal"].to(device, torch.bool)
            target, metric_mask = masked_standardize(gains, legal)
            ranking_sources = {
                "predicted": out["stage_logits"],
                "attention": batch[f"{prefix}_attention"].to(device, torch.float32),
                "random": torch.rand(gains.shape, device=device, generator=ranking_generator),
            }
            for source, score in ranking_sources.items():
                for name, value in ranking_metrics(score, target, metric_mask, top_k=4).items():
                    sums[f"{prefix}_{source}_stage_{name}"] += float(value) * size
            for name, value in action_metrics(out["stage_logits"], gains, legal).items():
                sums[f"{prefix}_{name}"] += float(value) * size
            drop = batch[f"{prefix}_drop_gain"].to(device, torch.float32)
            drop_target, drop_valid = masked_standardize(drop, torch.ones_like(drop, dtype=torch.bool))
            for name, value in ranking_metrics(out["drop_logits"], drop_target, drop_valid, top_k=4).items():
                sums[f"{prefix}_predicted_drop_{name}"] += float(value) * size
        if receiver is not None and deletion_batches < args.deletion_max_batches:
            image = batch["image_full_units"].to(device, torch.float32)
            text = batch["text_full_units"].to(device, torch.float32)
            image_global = batch["image_global"].to(device, torch.float32)
            text_global = batch["text_global"].to(device, torch.float32)
            random = torch.Generator(device=device).manual_seed(20260917 + deletion_batches)
            orders = {
                "predicted": (image_out["drop_logits"].argsort(1, descending=True), text_out["drop_logits"].argsort(1, descending=True)),
                "teacher": (batch["image_drop_gain"].to(device).argsort(1, descending=True), batch["text_drop_gain"].to(device).argsort(1, descending=True)),
                "attention": (batch["image_attention"].to(device).argsort(1, descending=True), batch["text_attention"].to(device).argsort(1, descending=True)),
                "random": (torch.rand(image.shape[:2], device=device, generator=random).argsort(1), torch.rand(text.shape[:2], device=device, generator=random).argsort(1)),
            }
            positives = positive_mask(batch["image_groups"], device)
            for name, (image_order, text_order) in orders.items():
                points = []
                for dropped in range(min(image.shape[1], text.shape[1]) + 1):
                    image_keep = torch.ones(image.shape[:2], dtype=torch.bool, device=device)
                    text_keep = torch.ones(text.shape[:2], dtype=torch.bool, device=device)
                    if dropped:
                        image_keep.scatter_(1, image_order[:, :dropped], False)
                        text_keep.scatter_(1, text_order[:, :dropped], False)
                    logits = receiver({"image_global": image_global, "text_global": text_global, "image_units": image * image_keep.unsqueeze(-1), "text_units": text * text_keep.unsqueeze(-1)})["logits"]
                    points.append(retrieval_utility(logits, positives))
                curve = torch.stack(points).cpu()
                curves[name] = curve if name not in curves else curves[name] + curve
            deletion_batches += 1
        samples += size
    ranking = {key: value / samples for key, value in sums.items() if key.endswith(("spearman", "ndcg", "topk_overlap", "valid_rate"))}
    action_names = {
        "stage_predicted_gain", "stage_random_gain", "stage_teacher_gain", "stage_gain_capture",
        "stage_top1_accuracy", "stage_top3_hit", "stage_positive_rate",
        "stage_random_top1_expected", "stage_random_top3_expected",
    }
    actions = {key: value / samples for key, value in sums.items() if any(key.endswith(name) for name in action_names)}
    for prefix in ("joint", "image", "text"):
        actions[f"{prefix}_stage_predicted_minus_random"] = actions[f"{prefix}_stage_predicted_gain"] - actions[f"{prefix}_stage_random_gain"]
        actions[f"{prefix}_stage_teacher_regret"] = actions[f"{prefix}_stage_teacher_gain"] - actions[f"{prefix}_stage_predicted_gain"]
    deletion = {}
    for name, curve in curves.items():
        values = (curve / deletion_batches).tolist()
        deletion[name] = {"utility_curve": values, "auc": sum((left + right) / 2 for left, right in zip(values, values[1:])) / max(1, len(values) - 1)}
    result = {
        "model_version": "joint_state_conditioned_task_utility_v3",
        "checkpoint": str(path), "labels_dir": str(Path(labels_dir).resolve()), "evaluation_samples": samples,
        "checkpoint_validation": saved.get("validation", {}),
        "fresh_next_stage_ranking_at_4": ranking,
        "fresh_next_action_utility": actions,
        "frozen_receiver_deletion": {"batches": deletion_batches, "lower_auc_means_faster_utility_loss": True, "results": deletion},
    }
    output = evaluation_output("importance", "importance_eval_v3.json", args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(result, ensure_ascii=False, indent=2))
    print(f"[TaskUtilityImportance] evaluation saved to {output}")


if __name__ == "__main__":
    main()
