from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import asdict
from functools import partial
from typing import Dict, Iterable

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import CLIPProcessor

from configs.train_config import TrainConfig
from data.flickr30k import CAPTION_PREPROCESSING, Flickr30KDataset, collate_fn, validate_disjoint_splits
from models.semantic_unit_encoder import SemanticUnitEncoder
from modules.losses import (
    assignment_regularization,
    diversity_loss,
    multi_positive_contrastive_loss,
    semantic_unit_statistics,
    unit_covariance_loss,
)
from modules.ot_matching import ot_alignment_loss
from receiver.retrieval_receiver import RetrievalReceiver
from utils.common import environment_info, set_seed
from utils.checkpoints import trainable_state_dict
from utils.importance_io import config_fingerprint, file_fingerprint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train the semantic-unit encoder on leakage-free train/validation splits."
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--train-split", default=None)
    parser.add_argument("--validation-split", default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    return parser.parse_args()


def apply_args(cfg: TrainConfig, args: argparse.Namespace) -> TrainConfig:
    mapping = {
        "output_dir": "output_dir",
        "train_split": "train_split_file",
        "validation_split": "validation_split_file",
        "epochs": "epochs",
        "batch_size": "batch_size",
        "max_samples": "max_samples",
        "device": "device",
        "num_workers": "num_workers",
    }
    for argument, field in mapping.items():
        value = getattr(args, argument)
        if value is not None:
            setattr(cfg, field, value)
    return cfg


def positive_mask(groups: Iterable[str], device: torch.device) -> torch.Tensor:
    groups = list(groups)
    return torch.tensor(
        [[left == right for right in groups] for left in groups],
        dtype=torch.bool,
        device=device,
    )


def move_tensor_batch(batch: Dict, device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        key: value.to(device, non_blocking=True)
        for key, value in batch.items()
        if torch.is_tensor(value)
    }


def keep_frozen_clip_in_eval(encoder: SemanticUnitEncoder) -> None:
    if not any(parameter.requires_grad for parameter in encoder.clip_backbone.parameters()):
        encoder.clip_backbone.eval()


def forward_losses(
    encoder: SemanticUnitEncoder,
    receiver: RetrievalReceiver,
    tensor_batch: Dict[str, torch.Tensor],
    groups: Iterable[str],
    cfg: TrainConfig,
) -> Dict[str, torch.Tensor]:
    semantic_features = encoder(
        input_ids=tensor_batch["input_ids"],
        attention_mask=tensor_batch.get("attention_mask"),
        pixel_values=tensor_batch["pixel_values"],
    )
    receiver_out = receiver(semantic_features)
    image_units = semantic_features["image_units"]
    text_units = semantic_features["text_units"]
    # Captions with fewer valid tokens than units carry duplicate units
    # (short-text rule); they still train retrieval/OT but are excluded from
    # unit-pair regularizers.
    text_full = ~semantic_features["text_aggregation"]["duplicate_unit_mask"].any(dim=-1)

    retr_loss = multi_positive_contrastive_loss(
        receiver_out["logits"],
        positive_mask(groups, receiver_out["logits"].device),
    )
    align_loss, ot_score = ot_alignment_loss(
        image_units=image_units,
        text_units=text_units,
        eps=cfg.ot_eps,
        n_iters=cfg.ot_iters,
        return_score=True,
    )
    div_loss = 0.5 * (
        diversity_loss(image_units, cfg.diversity_cosine_margin)
        + diversity_loss(text_units, cfg.diversity_cosine_margin, sample_mask=text_full)
    )
    covariance_loss = 0.5 * (
        unit_covariance_loss(image_units) + unit_covariance_loss(text_units, sample_mask=text_full)
    )
    image_assignment = assignment_regularization(
        semantic_features["image_aggregation"]["assignment"]
    )
    text_assignment = assignment_regularization(
        semantic_features["text_aggregation"]["assignment"],
        key_padding_mask=semantic_features["text_key_padding_mask"],
        sample_mask=text_full,
    )
    balance_loss = 0.5 * (image_assignment["balance"] + text_assignment["balance"])
    sharpness_loss = 0.5 * (
        image_assignment["sharpness"] + text_assignment["sharpness"]
    )
    overlap_loss = 0.5 * (image_assignment["overlap"] + text_assignment["overlap"])
    total = (
        retr_loss
        + cfg.alpha_align * align_loss
        + cfg.beta_div * div_loss
        + cfg.beta_unit_covariance * covariance_loss
        + cfg.beta_assignment_balance * balance_loss
        + cfg.beta_assignment_sharpness * sharpness_loss
        + cfg.beta_assignment_overlap * overlap_loss
    )
    with torch.no_grad():
        image_stats = semantic_unit_statistics(image_units)
        text_stats = semantic_unit_statistics(
            text_units[text_full] if bool(text_full.any()) else text_units
        )
    return {
        "loss": total,
        "retrieval": retr_loss,
        "alignment": align_loss,
        "ot_score": ot_score,
        "diversity": div_loss,
        "covariance": covariance_loss,
        "assignment_balance": balance_loss,
        "assignment_sharpness": sharpness_loss,
        "assignment_overlap": overlap_loss,
        "unit_abs_cosine": 0.5
        * (image_stats["mean_abs_pairwise_cosine"] + text_stats["mean_abs_pairwise_cosine"]),
        "unit_effective_rank": 0.5
        * (image_stats["effective_rank"] + text_stats["effective_rank"]),
        "centered_effective_rank": 0.5
        * (image_stats["centered_effective_rank"] + text_stats["centered_effective_rank"]),
        "logit_scale": receiver_out["aux"]["logit_scale"],
        "short_text_fraction": (~text_full).float().mean(),
    }


def mean_metrics(totals: Dict[str, float], batches: int) -> Dict[str, float]:
    return {key: value / max(batches, 1) for key, value in totals.items()}


@torch.no_grad()
def validate(
    encoder: SemanticUnitEncoder,
    receiver: RetrievalReceiver,
    dataloader: DataLoader,
    cfg: TrainConfig,
    device: torch.device,
) -> Dict[str, float]:
    encoder.eval()
    receiver.eval()
    totals: Dict[str, float] = {}
    batches = 0
    for batch in tqdm(dataloader, desc="Validation", leave=False):
        metrics = forward_losses(
            encoder,
            receiver,
            move_tensor_batch(batch, device),
            batch["positive_groups"],
            cfg,
        )
        for key, value in metrics.items():
            totals[key] = totals.get(key, 0.0) + float(value.detach().item())
        batches += 1
    return mean_metrics(totals, batches)


def save_checkpoint(
    destination: str,
    encoder: SemanticUnitEncoder,
    receiver: RetrievalReceiver,
    processor: CLIPProcessor,
    cfg: TrainConfig,
    epoch: int,
    validation_metrics: Dict[str, float],
    provenance: Dict,
) -> None:
    os.makedirs(destination, exist_ok=True)
    torch.save(
        {
            "format_version": "semantic-unit-clean-split-v2",
            "encoder_state_dict_format": "trainable_only_v1",
            "epoch": epoch,
            "encoder_state_dict": trainable_state_dict(encoder),
            "receiver_state_dict": receiver.state_dict(),
            "config": asdict(cfg),
            "validation_metrics": validation_metrics,
            "provenance": provenance,
        },
        os.path.join(destination, "pytorch_model.bin"),
    )
    processor.save_pretrained(destination)


def train() -> None:
    cfg = apply_args(TrainConfig(), parse_args())
    device = torch.device(cfg.device)
    set_seed(cfg.seed)
    os.makedirs(cfg.output_dir, exist_ok=True)
    validate_disjoint_splits(
        train=cfg.train_split_file,
        validation=cfg.validation_split_file,
    )
    processor = CLIPProcessor.from_pretrained(cfg.clip_model_path)
    train_dataset = Flickr30KDataset(
        images_dir=cfg.images_dir,
        sentences_dir=cfg.sentences_dir,
        split="train",
        split_file=cfg.train_split_file,
        max_samples=cfg.max_samples,
        shuffle=False,
    )
    validation_dataset = Flickr30KDataset(
        images_dir=cfg.images_dir,
        sentences_dir=cfg.sentences_dir,
        split="validation",
        split_file=cfg.validation_split_file,
        shuffle=False,
    )
    collator = partial(collate_fn, processor=processor, include_metadata=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collator,
        drop_last=True,
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collator,
        drop_last=False,
    )
    if len(train_loader) == 0 or len(validation_loader) == 0:
        raise ValueError("train or validation dataloader is empty")

    encoder = SemanticUnitEncoder(
        clip_model_path=cfg.clip_model_path,
        num_units=cfg.num_units,
        num_heads=cfg.num_heads,
        aggregator_type=cfg.aggregator_type,
        aggregator_layers=cfg.aggregator_layers,
        dropout=cfg.dropout,
        freeze_clip=cfg.freeze_clip,
        use_cls_in_tokens=False,
        aggregation_temperature=cfg.aggregation_temperature,
    ).to(device)
    receiver = RetrievalReceiver(
        hidden_dim=encoder.proj_dim,
        global_weight=0.5,
        unit_weight=0.5,
        ot_eps=cfg.ot_eps,
        ot_iters=cfg.ot_iters,
    ).to(device)
    trainable = [
        parameter
        for parameter in [*encoder.parameters(), *receiver.parameters()]
        if parameter.requires_grad
    ]
    optimizer = torch.optim.AdamW(trainable, lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=max(1, len(train_loader) * cfg.epochs)
    )
    config_payload = asdict(cfg)
    provenance = {
        "config_sha256": config_fingerprint(config_payload),
        "train_split_sha256": file_fingerprint(cfg.train_split_file),
        "validation_split_sha256": file_fingerprint(cfg.validation_split_file),
        "train_pairs": len(train_dataset),
        "validation_pairs": len(validation_dataset),
        "caption_preprocessing": CAPTION_PREPROCESSING,
    }
    log_path = os.path.join(cfg.output_dir, "train_log.jsonl")
    with open(os.path.join(cfg.output_dir, "run_config.json"), "w", encoding="utf-8") as stream:
        json.dump({"config": config_payload, "provenance": provenance,
                   "environment": environment_info()}, stream, indent=2, ensure_ascii=False)
    best_loss = float("inf")
    stale_epochs = 0
    global_step = 0

    print(f"[Train] device={device}, train={len(train_dataset)}, val={len(validation_dataset)}")
    print(f"[Train] output={cfg.output_dir}, trainable_parameters={sum(p.numel() for p in trainable):,}")
    for epoch in range(1, cfg.epochs + 1):
        encoder.train()
        keep_frozen_clip_in_eval(encoder)
        receiver.train()
        totals: Dict[str, float] = {}
        batches = 0
        progress = tqdm(train_loader, desc=f"Semantic units {epoch}/{cfg.epochs}")
        for batch in progress:
            metrics = forward_losses(
                encoder,
                receiver,
                move_tensor_batch(batch, device),
                batch["positive_groups"],
                cfg,
            )
            optimizer.zero_grad(set_to_none=True)
            metrics["loss"].backward()
            torch.nn.utils.clip_grad_norm_(trainable, max_norm=1.0)
            optimizer.step()
            scheduler.step()
            global_step += 1
            batches += 1
            for key, value in metrics.items():
                totals[key] = totals.get(key, 0.0) + float(value.detach().item())
            if global_step % cfg.log_interval == 0:
                average = mean_metrics(totals, batches)
                progress.set_postfix(
                    loss=f"{average['loss']:.4f}",
                    retr=f"{average['retrieval']:.4f}",
                    cosine=f"{average['unit_abs_cosine']:.3f}",
                    rank=f"{average['unit_effective_rank']:.2f}",
                )

        train_metrics = mean_metrics(totals, batches)
        validation_metrics = validate(encoder, receiver, validation_loader, cfg, device)
        record = {
            "epoch": epoch,
            "global_step": global_step,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train": train_metrics,
            "validation": validation_metrics,
            "provenance": provenance,
        }
        with open(log_path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        save_checkpoint(
            os.path.join(cfg.output_dir, "last"), encoder, receiver, processor,
            cfg, epoch, validation_metrics, provenance,
        )
        if validation_metrics["loss"] < best_loss:
            best_loss = validation_metrics["loss"]
            stale_epochs = 0
            save_checkpoint(
                os.path.join(cfg.output_dir, "best"), encoder, receiver, processor,
                cfg, epoch, validation_metrics, provenance,
            )
            marker = "best"
        else:
            stale_epochs += 1
            marker = f"stale={stale_epochs}"
        print(
            f"[Epoch {epoch}] train_loss={train_metrics['loss']:.5f}, "
            f"val_loss={validation_metrics['loss']:.5f}, "
            f"val_rank={validation_metrics['unit_effective_rank']:.3f}, {marker}"
        )
        if stale_epochs >= cfg.early_stopping_patience:
            print(f"[Early stop] no validation improvement for {stale_epochs} epochs")
            break

    summary = {
        "best_validation_loss": best_loss,
        "best_checkpoint": os.path.join(cfg.output_dir, "best", "pytorch_model.bin"),
        "last_checkpoint": os.path.join(cfg.output_dir, "last", "pytorch_model.bin"),
        "log": log_path,
        "provenance": provenance,
    }
    with open(os.path.join(cfg.output_dir, "summary.json"), "w", encoding="utf-8") as stream:
        json.dump(summary, stream, indent=2, ensure_ascii=False)
    print(json.dumps(summary, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    train()
