"""Train the state-conditioned task-utility importance predictor (V2)."""

from __future__ import annotations

import argparse
import bisect
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Dict, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Sampler
from tqdm import tqdm

from configs.counterfactual_importance_config import CounterfactualImportanceConfig
from modules.counterfactual_importance import (
    CounterfactualStageImportance,
    masked_huber_loss,
    ranking_metrics,
)
from utils.common import environment_info, set_seed


class StateLabelDataset(Dataset):
    required = {
        "sample_ids", "image_groups", "image_units", "text_units",
        "image_current_units", "text_current_units",
        "image_next_vectors", "text_next_vectors",
        "image_full_units", "text_full_units", "image_global", "text_global",
        "image_counts", "text_counts", "image_next_gain", "text_next_gain",
        "image_legal", "text_legal", "image_drop_gain", "text_drop_gain",
        "image_attention", "text_attention",
    }

    def __init__(self, root: str) -> None:
        self.root = Path(root)
        self.manifest = json.loads((self.root / "manifest.json").read_text(encoding="utf-8"))
        if self.manifest.get("target_type") != "joint_state_conditioned_next_stage_with_vectors_plus_full_unit_erasure":
            raise ValueError("requires V3 joint state-conditioned labels")
        self.shards = [self.root / item["path"] for item in self.manifest["shards"]]
        self.offsets, self.groups = [0], []
        for path, info in zip(self.shards, self.manifest["shards"]):
            data = torch.load(path, map_location="cpu", weights_only=False)["data"]
            if missing := self.required - set(data):
                raise ValueError(f"incomplete label shard {path}: {sorted(missing)}")
            self.groups.extend(data["image_groups"])
            self.offsets.append(self.offsets[-1] + int(info["samples"]))
        self.cached_id, self.cached = -1, {}

    def __len__(self) -> int:
        return self.offsets[-1]

    def __getitem__(self, index: int) -> Dict:
        if not 0 <= index < len(self):
            raise IndexError(index)
        shard = bisect.bisect_right(self.offsets, index) - 1
        if shard != self.cached_id:
            self.cached = torch.load(self.shards[shard], map_location="cpu", weights_only=False)["data"]
            self.cached_id = shard
        return {key: value[index - self.offsets[shard]] for key, value in self.cached.items()}


class ShardAwareSubsetSampler(Sampler[int]):
    """Shuffle within and across shards without loading a new shard per sample."""

    def __init__(self, indices, offsets, shuffle: bool, seed: int = 0) -> None:
        self.indices = list(indices)
        self.offsets = list(offsets)
        self.shuffle = shuffle
        self.generator = torch.Generator().manual_seed(seed)
        self.buckets = [[] for _ in range(len(offsets) - 1)]
        for index in self.indices:
            shard = bisect.bisect_right(self.offsets, index) - 1
            self.buckets[shard].append(index)

    def __len__(self) -> int:
        return len(self.indices)

    def __iter__(self):
        shard_ids = [index for index, bucket in enumerate(self.buckets) if bucket]
        if self.shuffle:
            shard_ids = [shard_ids[i] for i in torch.randperm(len(shard_ids), generator=self.generator).tolist()]
        for shard_id in shard_ids:
            bucket = self.buckets[shard_id]
            order = torch.randperm(len(bucket), generator=self.generator).tolist() if self.shuffle else range(len(bucket))
            for local in order:
                yield bucket[local]


def split(groups, fraction: float) -> Tuple[list[int], list[int]]:
    """Group split prevents two captions/states of one image crossing the boundary."""
    unique = sorted(set(groups))
    count = min(len(unique) - 1, max(1, round(len(unique) * fraction)))
    validation_groups = set(sorted(unique, key=lambda value: hashlib.sha256(value.encode()).digest())[:count])
    return (
        [index for index, group in enumerate(groups) if group not in validation_groups],
        [index for index, group in enumerate(groups) if group in validation_groups],
    )


def collate(items) -> Dict:
    return {
        key: [item[key] for item in items] if isinstance(items[0][key], str) else torch.stack([item[key] for item in items])
        for key in items[0]
    }


def normalize(value: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Backward-compatible min-max target used by the evaluator."""
    low = value.masked_fill(~mask, torch.inf).min(1, keepdim=True).values
    high = value.masked_fill(~mask, -torch.inf).max(1, keepdim=True).values
    valid = mask & ((high - low) > 1e-7)
    return ((value - low) / (high - low).clamp_min(1e-7)).masked_fill(~valid, 0.0), valid


def masked_standardize(value: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
    """Remove the arbitrary per-state gain scale while preserving its action order."""
    mask = mask.bool()
    count = mask.sum(1, keepdim=True).clamp_min(1)
    mean = value.masked_fill(~mask, 0.0).sum(1, keepdim=True) / count
    variance = ((value - mean).square().masked_fill(~mask, 0.0).sum(1, keepdim=True) / count).clamp_min(0.0)
    std = variance.sqrt()
    valid_rows = (mask.sum(1, keepdim=True) > 1) & (std > 1e-7)
    valid = mask & valid_rows
    target = ((value - mean) / std.clamp_min(1e-7)).clamp(-4.0, 4.0)
    return target.masked_fill(~valid, 0.0), valid


def soft_target_ranking_loss(
    logits: torch.Tensor,
    standardized_target: torch.Tensor,
    valid: torch.Tensor,
    teacher_temperature: float,
) -> torch.Tensor:
    """ListNet-style loss after scale normalization of the tiny task gains."""
    rows = valid.any(1)
    if not bool(rows.any()):
        return logits.sum() * 0.0
    floor = torch.finfo(logits.dtype).min
    prediction = F.log_softmax(logits[rows].masked_fill(~valid[rows], floor), dim=1)
    teacher = F.softmax(
        standardized_target[rows].masked_fill(~valid[rows], floor) / teacher_temperature,
        dim=1,
    )
    return -(teacher * prediction).masked_fill(~valid[rows], 0.0).sum(1).mean()


def top1_action_loss(logits: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    rows = valid.any(1)
    if not bool(rows.any()):
        return logits.sum() * 0.0
    floor = torch.finfo(logits.dtype).min
    teacher_action = target[rows].masked_fill(~valid[rows], floor).argmax(1)
    return F.cross_entropy(logits[rows].masked_fill(~valid[rows], floor), teacher_action)


def weighted_pairwise_loss(
    logits: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    min_delta: float,
) -> torch.Tensor:
    """Rank pairs in proportion to their normalized task-utility separation."""
    target_delta = target.unsqueeze(2) - target.unsqueeze(1)
    logit_delta = logits.unsqueeze(2) - logits.unsqueeze(1)
    upper = torch.ones_like(target_delta, dtype=torch.bool).triu(1)
    pairs = valid.unsqueeze(2) & valid.unsqueeze(1) & upper & (target_delta.abs() > min_delta)
    if not bool(pairs.any()):
        return logits.sum() * 0.0
    weight = target_delta.abs()[pairs].clamp_max(4.0)
    loss = F.softplus(-target_delta.sign()[pairs] * logit_delta[pairs])
    return (loss * weight).sum() / weight.sum().clamp_min(1e-8)


def action_metrics(logits: torch.Tensor, gains: torch.Tensor, legal: torch.Tensor) -> Dict[str, torch.Tensor]:
    floor = torch.finfo(logits.dtype).min
    predicted = logits.masked_fill(~legal, floor).argmax(1)
    teacher = gains.masked_fill(~legal, floor).argmax(1)
    rows = torch.arange(len(gains), device=gains.device)
    predicted_gain = gains[rows, predicted]
    teacher_gain = gains[rows, teacher]
    random_gain = gains.masked_fill(~legal, 0.0).sum(1) / legal.sum(1).clamp_min(1)
    advantage = teacher_gain - random_gain
    capture = torch.where(advantage.abs() > 1e-7, (predicted_gain - random_gain) / advantage, torch.zeros_like(advantage))
    top3 = logits.masked_fill(~legal, floor).topk(min(3, logits.shape[1]), dim=1).indices
    return {
        "stage_predicted_gain": predicted_gain.mean(),
        "stage_random_gain": random_gain.mean(),
        "stage_teacher_gain": teacher_gain.mean(),
        "stage_gain_capture": capture.clamp(-1.0, 1.0).mean(),
        "stage_top1_accuracy": (predicted == teacher).float().mean(),
        "stage_top3_hit": (top3 == teacher[:, None]).any(1).float().mean(),
        "stage_positive_rate": (predicted_gain > 0).float().mean(),
        "stage_random_top1_expected": (1.0 / legal.sum(1).float().clamp_min(1.0)).mean(),
        "stage_random_top3_expected": (legal.sum(1).clamp_max(3).float() / legal.sum(1).float().clamp_min(1.0)).mean(),
    }


def model_output(model, batch: Dict, prefix: str, device: torch.device) -> Dict[str, torch.Tensor]:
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


def joint_loss(model, batch: Dict, cfg, device: torch.device):
    image_output = model_output(model, batch, "image", device)
    text_output = model_output(model, batch, "text", device)
    logits = torch.cat((image_output["stage_logits"], text_output["stage_logits"]), dim=1)
    gain = torch.cat(
        (
            batch["image_next_gain"].to(device, torch.float32),
            batch["text_next_gain"].to(device, torch.float32),
        ),
        dim=1,
    )
    legal = torch.cat(
        (
            batch["image_legal"].to(device, torch.bool),
            batch["text_legal"].to(device, torch.bool),
        ),
        dim=1,
    )
    target, valid = masked_standardize(gain, legal)

    listwise = soft_target_ranking_loss(logits, target, valid, cfg.teacher_temperature)
    top1 = top1_action_loss(logits, target, valid)
    pairwise = weighted_pairwise_loss(logits, target, valid, cfg.ranking_min_delta)
    regression = masked_huber_loss(
        torch.tanh(logits / 2.0),
        torch.tanh(target / 2.0),
        valid,
        cfg.huber_delta,
    )
    sign_valid = legal & (gain.abs() > 1e-6)
    sign = (
        F.binary_cross_entropy_with_logits(logits[sign_valid], (gain[sign_valid] > 0).float())
        if bool(sign_valid.any()) else logits.sum() * 0.0
    )
    stage_loss = (
        cfg.lambda_stage_listwise * listwise
        + cfg.lambda_stage_top1 * top1
        + cfg.lambda_stage_ranking * pairwise
        + cfg.lambda_stage_regression * regression
        + cfg.lambda_stage_sign * sign
    )

    drop_logits = torch.cat((image_output["drop_logits"], text_output["drop_logits"]), dim=1)
    drop = torch.cat(
        (
            batch["image_drop_gain"].to(device, torch.float32),
            batch["text_drop_gain"].to(device, torch.float32),
        ),
        dim=1,
    )
    drop_valid = torch.ones_like(drop, dtype=torch.bool)
    drop_target, drop_valid = masked_standardize(drop, drop_valid)
    drop_loss = soft_target_ranking_loss(drop_logits, drop_target, drop_valid, cfg.teacher_temperature)
    drop_loss = drop_loss + 0.5 * weighted_pairwise_loss(drop_logits, drop_target, drop_valid, cfg.ranking_min_delta)

    stage_rank = ranking_metrics(logits, target, valid, top_k=4)
    drop_rank = ranking_metrics(drop_logits, drop_target, drop_valid, top_k=4)
    metrics = {
        "stage_loss": stage_loss.detach(),
        "drop_loss": drop_loss.detach(),
        "stage_ndcg_at_4": stage_rank["ndcg"],
        "stage_spearman": stage_rank["spearman"],
        "stage_top4_overlap": stage_rank["topk_overlap"],
        "drop_ndcg_at_4": drop_rank["ndcg"],
        "drop_spearman": drop_rank["spearman"],
        **action_metrics(logits, gain, legal),
    }
    return stage_loss + cfg.lambda_drop * drop_loss, metrics


def run_epoch(model, loader, cfg, device: torch.device, optimizer=None) -> Dict[str, float]:
    model.train(optimizer is not None)
    totals, samples = {}, 0
    for batch in tqdm(loader, desc="train" if optimizer else "validation", dynamic_ncols=True):
        with torch.set_grad_enabled(optimizer is not None):
            loss, joint_metrics = joint_loss(model, batch, cfg, device)
        if optimizer is not None:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            optimizer.step()
        size = len(batch["sample_ids"])
        samples += size
        metrics = {"loss": loss.detach(), **joint_metrics}
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value.detach()) * size
    return {key: value / samples for key, value in totals.items()}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train V3 joint task-utility importance predictor.")
    parser.add_argument("--labels-dir", default=os.path.join(PROJECT_ROOT, "importance_labels_v3"))
    parser.add_argument("--output-dir", default=os.path.join(PROJECT_ROOT, "importance_ckpt_v3"))
    parser.add_argument("--epochs", type=int, default=16)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def save_checkpoint(root: Path, name: str, payload: Dict, history) -> None:
    target = root / name
    target.mkdir(parents=True, exist_ok=True)
    torch.save(payload, target / "pytorch_model.bin")
    (target / "training_metrics.json").write_text(json.dumps(history, indent=2), encoding="utf-8")


def main() -> None:
    args = parse_args()
    cfg = CounterfactualImportanceConfig(
        labels_dir=args.labels_dir, output_dir=args.output_dir, epochs=args.epochs,
        batch_size=args.batch_size, num_workers=args.num_workers, device=args.device,
    )
    cfg.validate()
    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    data = StateLabelDataset(cfg.labels_dir)
    train_indices, validation_indices = split(data.groups, cfg.validation_fraction)
    loader_args = {
        "batch_size": cfg.batch_size,
        "num_workers": cfg.num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": cfg.num_workers > 0,
        "collate_fn": collate,
    }
    model = CounterfactualStageImportance(
        int(data.manifest["hidden_dim"]), int(data.manifest["num_stages"]),
        cfg.model_dim, cfg.num_heads, cfg.num_layers, cfg.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=1, min_lr=1e-6)

    root = Path(cfg.output_dir)
    log = root / "training_log.jsonl"
    if log.exists():
        raise FileExistsError(f"{root} already contains a training run; choose a new --output-dir")
    root.mkdir(parents=True, exist_ok=True)
    history, best_score, best_epoch, stale = [], -float("inf"), 0, 0
    log.write_text(json.dumps({"event": "start", "train": len(train_indices), "validation": len(validation_indices), "config": cfg.__dict__}) + "\n", encoding="utf-8")
    (root / "run_config.json").write_text(
        json.dumps({"config": cfg.__dict__, "environment": environment_info()}, indent=2),
        encoding="utf-8",
    )

    for epoch in range(1, cfg.epochs + 1):
        train_sampler = ShardAwareSubsetSampler(
            train_indices, data.offsets, shuffle=True, seed=cfg.seed + epoch
        )
        validation_sampler = ShardAwareSubsetSampler(
            validation_indices, data.offsets, shuffle=False
        )
        train_metrics = run_epoch(
            model, DataLoader(data, sampler=train_sampler, **loader_args), cfg, device, optimizer,
        )
        with torch.inference_mode():
            validation_metrics = run_epoch(
                model, DataLoader(data, sampler=validation_sampler, **loader_args), cfg, device,
            )
        score = (
            validation_metrics["stage_gain_capture"]
            + 0.10 * validation_metrics["stage_top1_accuracy"]
            + 0.25 * validation_metrics["drop_spearman"]
        )
        scheduler.step(score)
        record = {
            "epoch": epoch,
            "lr": optimizer.param_groups[0]["lr"],
            "selection_score": score,
            "train": train_metrics,
            "validation": validation_metrics,
        }
        history.append(record)
        payload = {
            "model_version": "joint_state_conditioned_task_utility_v3",
            "state_dict": model.state_dict(),
            "config": cfg.__dict__,
            "label_manifest": data.manifest,
            "validation": validation_metrics,
            "history": history,
        }
        save_checkpoint(root, "last", payload, history)
        improved = score > best_score + cfg.early_stopping_min_delta
        if improved:
            best_score, best_epoch, stale = score, epoch, 0
            save_checkpoint(root, "best", payload, history)
        else:
            stale += 1
        with log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"event": "epoch", **record, "best_epoch": best_epoch}) + "\n")
        summary = {
            "best_score": best_score,
            "best_epoch": best_epoch,
            "stopped_early": stale >= cfg.early_stopping_patience,
            "history": history,
        }
        (root / "training_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
        print(json.dumps(record))
        if stale >= cfg.early_stopping_patience:
            with log.open("a", encoding="utf-8") as stream:
                stream.write(json.dumps({"event": "early_stop", "epoch": epoch, "best_epoch": best_epoch, "best_score": best_score}) + "\n")
            break


if __name__ == "__main__":
    main()
