from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from bisect import bisect_right
from pathlib import Path
from typing import Dict, List, Sequence, Tuple

DEFAULT_CUDA_VISIBLE_DEVICES = "3"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", DEFAULT_CUDA_VISIBLE_DEVICES)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
from torch.utils.data import DataLoader, Dataset, Subset
from tqdm import tqdm

from configs.importance_config import ImportanceConfig
from modules.importance_protection import StageImportancePredictor
from modules.importance_targets import (
    listwise_kl_loss,
    masked_huber_loss,
    pairwise_ranking_loss,
    ranking_metrics,
)
from utils.common import set_seed


class ImportanceLabelDataset(Dataset):
    def __init__(self, labels_dir: str) -> None:
        self.root = Path(labels_dir)
        manifest_path = self.root / "manifest.json"
        if not manifest_path.is_file():
            raise FileNotFoundError(f"label manifest 不存在: {manifest_path}")
        with open(manifest_path, "r", encoding="utf-8") as stream:
            self.manifest = json.load(stream)

        self.shards = [self.root / item["path"] for item in self.manifest["shards"]]
        self.offsets = [0]
        self.sample_ids: List[str] = []
        for shard_path, descriptor in zip(self.shards, self.manifest["shards"]):
            payload = torch.load(shard_path, map_location="cpu", weights_only=False)
            self._validate_metadata(payload["metadata"])
            ids = payload["data"]["sample_ids"]
            if len(ids) != descriptor["samples"]:
                raise ValueError(f"shard sample count mismatch: {shard_path}")
            self.sample_ids.extend(ids)
            self.offsets.append(self.offsets[-1] + len(ids))

        self._cached_shard_id = -1
        self._cached_data: Dict = {}

    def _validate_metadata(self, metadata: Dict) -> None:
        for key in ("encoder_sha256", "rvq_sha256", "num_stages"):
            expected = self.manifest[key]
            if metadata[key] != expected:
                raise ValueError(f"label shard metadata mismatch: {key}")

    def __len__(self) -> int:
        return self.offsets[-1]

    def __getitem__(self, index: int) -> Dict:
        if index < 0:
            index += len(self)
        if not 0 <= index < len(self):
            raise IndexError(index)
        shard_id = bisect_right(self.offsets, index) - 1
        if shard_id != self._cached_shard_id:
            payload = torch.load(self.shards[shard_id], map_location="cpu", weights_only=False)
            self._validate_metadata(payload["metadata"])
            self._cached_data = payload["data"]
            self._cached_shard_id = shard_id
        local_index = index - self.offsets[shard_id]
        return {
            key: value[local_index] if key != "sample_ids" else value[local_index]
            for key, value in self._cached_data.items()
        }


def stable_validation_member(sample_id: str, fraction: float) -> bool:
    value = int.from_bytes(hashlib.sha256(sample_id.encode("utf-8")).digest()[:8], "big")
    return value / float(2**64) < fraction


def split_indices(sample_ids: Sequence[str], validation_fraction: float) -> Tuple[List[int], List[int]]:
    scores = [
        int.from_bytes(hashlib.sha256(sample_id.encode("utf-8")).digest()[:8], "big")
        / float(2**64)
        for sample_id in sample_ids
    ]
    validation = [index for index, score in enumerate(scores) if score < validation_fraction]
    train = [index for index, score in enumerate(scores) if score >= validation_fraction]
    if len(sample_ids) < 2:
        raise ValueError("at least two samples are required for train/validation splitting")
    if not train or not validation:
        validation_count = min(len(sample_ids) - 1, max(1, round(len(sample_ids) * validation_fraction)))
        validation_set = set(sorted(range(len(sample_ids)), key=scores.__getitem__)[:validation_count])
        validation = sorted(validation_set)
        train = [index for index in range(len(sample_ids)) if index not in validation_set]
    return train, validation


def collate_labels(batch: List[Dict]) -> Dict:
    result = {"sample_ids": [item["sample_ids"] for item in batch]}
    for key in batch[0]:
        if key != "sample_ids":
            result[key] = torch.stack([item[key] for item in batch], dim=0)
    return result


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train the stage-level task-importance predictor.")
    parser.add_argument("--labels-dir", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def combine_modalities(batch: Dict, device: torch.device) -> Dict[str, torch.Tensor]:
    def floating(name: str) -> torch.Tensor:
        return batch[name].to(device=device, dtype=torch.float32, non_blocking=True)

    return {
        "units": torch.cat([floating("image_units"), floating("text_units")], dim=0),
        "global": torch.cat([floating("image_global"), floating("text_global")], dim=0),
        "target": torch.cat([floating("image_targets"), floating("text_targets")], dim=0),
        "valid": torch.cat(
            [batch["image_valid_mask"], batch["text_valid_mask"]], dim=0
        ).to(device=device, dtype=torch.bool, non_blocking=True),
        "modality": torch.cat(
            [
                torch.zeros(len(batch["sample_ids"]), dtype=torch.long),
                torch.ones(len(batch["sample_ids"]), dtype=torch.long),
            ]
        ).to(device),
    }


def compute_objective(
    model: StageImportancePredictor,
    tensors: Dict[str, torch.Tensor],
    cfg: ImportanceConfig,
) -> Tuple[torch.Tensor, Dict[str, torch.Tensor]]:
    output = model(tensors["units"], tensors["global"], tensors["modality"])
    logits = output["stage_logits"]
    normalized = output["normalized_stage_utility"]
    huber = masked_huber_loss(normalized, tensors["target"], tensors["valid"], cfg.huber_delta)
    listwise = listwise_kl_loss(
        logits, tensors["target"], tensors["valid"], cfg.listwise_temperature
    )
    ranking = pairwise_ranking_loss(
        logits, tensors["target"], tensors["valid"], cfg.ranking_min_delta
    )
    loss = cfg.lambda_huber * huber + cfg.lambda_listwise * listwise + cfg.lambda_ranking * ranking
    metrics = ranking_metrics(
        logits, tensors["target"], tensors["valid"], top_k=min(cfg.top_k, logits[0].numel())
    )
    metrics.update(
        {
            "loss": loss.detach(),
            "huber": huber.detach(),
            "listwise": listwise.detach(),
            "ranking": ranking.detach(),
            "prediction_std": normalized.flatten(1).std(dim=1).mean().detach(),
        }
    )
    return loss, metrics


def run_epoch(
    model: StageImportancePredictor,
    dataloader: DataLoader,
    cfg: ImportanceConfig,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
) -> Dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals: Dict[str, float] = {}
    count = 0
    progress = tqdm(dataloader, desc="train" if training else "validation", dynamic_ncols=True)

    for batch in progress:
        tensors = combine_modalities(batch, device)
        with torch.set_grad_enabled(training):
            loss, metrics = compute_objective(model, tensors, cfg)
        if training:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip_norm)
            optimizer.step()

        weight = tensors["units"].shape[0]
        count += weight
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value.item()) * weight
        progress.set_postfix(
            loss=f"{totals['loss'] / count:.4f}",
            ndcg=f"{totals['ndcg'] / count:.3f}",
            rho=f"{totals['spearman'] / count:.3f}",
        )
    return {key: value / max(1, count) for key, value in totals.items()}


def save_checkpoint(
    path: Path,
    model: StageImportancePredictor,
    cfg: ImportanceConfig,
    manifest: Dict,
    epoch: int,
    metrics: Dict,
    history: List[Dict],
) -> None:
    path.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "importance_state_dict": model.state_dict(),
            "importance_config": cfg.__dict__,
            "label_manifest": manifest,
            "hidden_dim": model.hidden_dim,
            "num_stages": model.num_stages,
            "epoch": epoch,
            "validation_metrics": metrics,
            "history": history,
        },
        path / "pytorch_model.bin",
    )
    with open(path / "training_metrics.json", "w", encoding="utf-8") as stream:
        json.dump(history, stream, ensure_ascii=False, indent=2)


def main() -> None:
    args = parse_args()
    cfg = ImportanceConfig()
    for name in ("labels_dir", "output_dir", "epochs", "batch_size", "num_workers", "device"):
        value = getattr(args, name)
        if value is not None:
            setattr(cfg, name, os.path.abspath(os.path.expanduser(value)) if name.endswith("dir") else value)
    cfg.validate()
    set_seed(cfg.seed)
    device = torch.device(cfg.device)

    dataset = ImportanceLabelDataset(cfg.labels_dir)
    cfg.validate(int(dataset.manifest["num_stages"]))
    train_indices, validation_indices = split_indices(dataset.sample_ids, cfg.validation_fraction)
    train_loader = DataLoader(
        Subset(dataset, train_indices),
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        collate_fn=collate_labels,
    )
    validation_loader = DataLoader(
        Subset(dataset, validation_indices),
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        collate_fn=collate_labels,
    )

    model = StageImportancePredictor(
        hidden_dim=int(dataset.manifest["hidden_dim"]),
        num_stages=int(dataset.manifest["num_stages"]),
        model_dim=cfg.model_dim,
        num_heads=cfg.num_heads,
        num_layers=cfg.num_layers,
        dropout=cfg.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    output = Path(cfg.output_dir)
    history: List[Dict] = []
    best_ndcg = -float("inf")
    print(f"[ImportanceTrain] train={len(train_indices)}, validation={len(validation_indices)}")
    print(f"[ImportanceTrain] parameters={sum(p.numel() for p in model.parameters()):,}")

    for epoch in range(1, cfg.epochs + 1):
        train_metrics = run_epoch(model, train_loader, cfg, device, optimizer)
        with torch.inference_mode():
            validation_metrics = run_epoch(model, validation_loader, cfg, device, None)
        scheduler.step()
        record = {"epoch": epoch, "train": train_metrics, "validation": validation_metrics}
        history.append(record)
        save_checkpoint(output / f"epoch_{epoch}", model, cfg, dataset.manifest, epoch, validation_metrics, history)
        if validation_metrics["ndcg"] > best_ndcg:
            best_ndcg = validation_metrics["ndcg"]
            save_checkpoint(output / "best", model, cfg, dataset.manifest, epoch, validation_metrics, history)
        print(json.dumps(record, ensure_ascii=False))


if __name__ == "__main__":
    main()