import argparse
import json
import os
import re
import sys
from dataclasses import asdict
from functools import partial
from typing import Dict, Optional, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import CLIPProcessor

from configs.quant_config import QuantTrainConfig
from configs.train_config import TrainConfig
from data.flickr30k import CAPTION_PREPROCESSING, Flickr30KDataset, collate_fn, validate_disjoint_splits
from models.semantic_unit_encoder import SemanticUnitEncoder
from modules.losses import multi_positive_contrastive_loss
from modules.rvq_simvq import CODEBOOK_PARAMETERIZATION, RVQSimVQ
from receiver.retrieval_receiver import RetrievalReceiver
from utils.common import environment_info, l2norm, set_seed
from utils.checkpoints import load_encoder_checkpoint_state
from utils.importance_io import config_fingerprint, file_fingerprint


def parse_args():
    parser = argparse.ArgumentParser(description="Train RVQ-SimVQ codebooks for semantic units.")
    parser.add_argument("--checkpoint", default=None, help="已有语义单元 checkpoint 目录或 pytorch_model.bin")
    parser.add_argument("--output-dir", default=None, help="RVQ-SimVQ checkpoint 输出目录")
    parser.add_argument("--max-samples", type=int, default=None, help="调试时限制训练样本数")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖默认训练轮数")
    parser.add_argument("--batch-size", type=int, default=None, help="覆盖默认 batch size")
    parser.add_argument("--device", default=None, help="覆盖默认 device")
    parser.add_argument("--train-split", default=None)
    parser.add_argument("--validation-split", default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    return parser.parse_args()


def apply_args(cfg: QuantTrainConfig, args) -> QuantTrainConfig:
    if args.checkpoint is not None:
        cfg.encoder_checkpoint = args.checkpoint
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.max_samples is not None:
        cfg.max_samples = args.max_samples
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.batch_size is not None:
        cfg.batch_size = args.batch_size
    if args.device is not None:
        cfg.device = args.device
    if args.train_split is not None:
        cfg.train_split_file = args.train_split
    if args.validation_split is not None:
        cfg.validation_split_file = args.validation_split
    if args.num_workers is not None:
        cfg.num_workers = args.num_workers
    return cfg


def resolve_checkpoint_path(checkpoint: Optional[str]) -> str:
    if checkpoint is not None:
        path = os.path.abspath(os.path.expanduser(checkpoint))
        if os.path.isdir(path):
            path = os.path.join(path, "pytorch_model.bin")
        if not os.path.exists(path):
            raise FileNotFoundError(f"checkpoint 不存在: {path}")
        return path

    ckpt_root = os.path.join(PROJECT_ROOT, "clip_semantic_unit_ckpt_clean_v2")
    best_path = os.path.join(ckpt_root, "best", "pytorch_model.bin")
    if os.path.exists(best_path):
        return best_path

    candidates = []
    if os.path.isdir(ckpt_root):
        for name in os.listdir(ckpt_root):
            match = re.fullmatch(r"epoch_(\d+)", name)
            if match is None:
                continue
            path = os.path.join(ckpt_root, name, "pytorch_model.bin")
            if os.path.exists(path):
                candidates.append((int(match.group(1)), path))

    if len(candidates) == 0:
        raise FileNotFoundError("没有找到默认语义单元 checkpoint，请用 --checkpoint 指定")

    return max(candidates, key=lambda x: x[0])[1]


def freeze_module(module: torch.nn.Module):
    module.eval()
    for param in module.parameters():
        param.requires_grad = False


def build_frozen_semantic_system(
    checkpoint_path: str,
    cfg: QuantTrainConfig,
    device: torch.device,
) -> Tuple[SemanticUnitEncoder, RetrievalReceiver, CLIPProcessor, Dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    ckpt_config = checkpoint.get("config", {})
    train_cfg = TrainConfig()

    clip_model_path = ckpt_config.get("clip_model_path", cfg.clip_model_path)

    encoder = SemanticUnitEncoder(
        clip_model_path=clip_model_path,
        num_units=ckpt_config.get("num_units", train_cfg.num_units),
        num_heads=ckpt_config.get("num_heads", train_cfg.num_heads),
        aggregator_type=ckpt_config.get(
            "aggregator_type", "legacy_semantic_query"
        ),
        aggregator_layers=ckpt_config.get("aggregator_layers", train_cfg.aggregator_layers),
        dropout=ckpt_config.get("dropout", train_cfg.dropout),
        freeze_clip=ckpt_config.get("freeze_clip", train_cfg.freeze_clip),
        use_cls_in_tokens=False,
        aggregation_temperature=ckpt_config.get(
            "aggregation_temperature", train_cfg.aggregation_temperature
        ),
    ).to(device)

    receiver = RetrievalReceiver(
        hidden_dim=encoder.proj_dim,
        global_weight=0.5,
        unit_weight=0.5,
        ot_eps=ckpt_config.get("ot_eps", train_cfg.ot_eps),
        ot_iters=ckpt_config.get("ot_iters", train_cfg.ot_iters),
    ).to(device)

    load_encoder_checkpoint_state(encoder, checkpoint)
    receiver.load_state_dict(checkpoint["receiver_state_dict"], strict=True)

    freeze_module(encoder)
    freeze_module(receiver)

    processor_dir = os.path.dirname(checkpoint_path)
    try:
        processor = CLIPProcessor.from_pretrained(processor_dir)
    except Exception:
        processor = CLIPProcessor.from_pretrained(clip_model_path)

    return encoder, receiver, processor, ckpt_config


def build_quantized_features(semantic_features: Dict[str, torch.Tensor], image_quantized, text_quantized):
    return {
        "image_global": semantic_features["image_global"],
        "text_global": semantic_features["text_global"],
        "image_units": image_quantized,
        "text_units": text_quantized,
    }


def progressive_stage_loss(units: torch.Tensor, stage_quantized: torch.Tensor) -> torch.Tensor:
    cumulative = stage_quantized.cumsum(dim=-2)
    target = units.unsqueeze(-2).expand_as(cumulative)
    stage_count = stage_quantized.size(-2)
    weights = torch.linspace(1.0, 0.25, steps=stage_count, device=units.device)
    weights = weights.view(*([1] * (stage_quantized.dim() - 2)), stage_count, 1)
    return ((cumulative - target).pow(2) * weights).mean()


def positive_mask(groups, device: torch.device) -> torch.Tensor:
    groups = list(groups)
    return torch.tensor(
        [[left == right for right in groups] for left in groups],
        dtype=torch.bool,
        device=device,
    )


def tensor_batch(batch: Dict, device: torch.device) -> Dict[str, torch.Tensor]:
    return {
        key: value.to(device, non_blocking=True)
        for key, value in batch.items()
        if torch.is_tensor(value)
    }


@torch.no_grad()
def collect_units_for_codebook_init(
    encoder: SemanticUnitEncoder,
    dataloader: DataLoader,
    cfg: QuantTrainConfig,
    max_batches: int,
) -> torch.Tensor:
    units = []
    encoder.eval()

    for batch_id, batch in enumerate(tqdm(dataloader, desc="Collecting units for RVQ init")):
        if batch_id >= max_batches:
            break
        batch = tensor_batch(batch, torch.device(cfg.device))
        semantic_features = encoder(
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask", None),
            pixel_values=batch["pixel_values"],
        )
        image_units = semantic_features["image_units"].detach()
        text_units = semantic_features["text_units"].detach()
        if cfg.quantize_normalized_units:
            image_units = l2norm(image_units, dim=-1)
            text_units = l2norm(text_units, dim=-1)
        units.append(torch.cat([image_units, text_units], dim=1).reshape(-1, image_units.size(-1)).cpu())

    if len(units) == 0:
        raise ValueError("无法收集 RVQ 初始化样本")

    return torch.cat(units, dim=0)


@torch.no_grad()
def simple_kmeans(x: torch.Tensor, num_clusters: int, num_iters: int, device: torch.device) -> torch.Tensor:
    if x.size(0) < num_clusters:
        repeats = (num_clusters + x.size(0) - 1) // x.size(0)
        x = x.repeat(repeats, 1)

    perm = torch.randperm(x.size(0))[:num_clusters]
    centers = x[perm].to(device)
    x_device = x.to(device)

    for _ in range(num_iters):
        distances = torch.cdist(x_device, centers, p=2)
        labels = distances.argmin(dim=1)
        new_centers = centers.clone()
        for cluster_id in range(num_clusters):
            mask = labels == cluster_id
            if mask.any():
                new_centers[cluster_id] = x_device[mask].mean(dim=0)
        centers = new_centers

    return centers.cpu()


@torch.no_grad()
def initialize_rvq_codebooks(
    quantizer: RVQSimVQ,
    samples: torch.Tensor,
    cfg: QuantTrainConfig,
) -> None:
    residual = samples
    for stage_id, stage in enumerate(quantizer.stages):
        centers = simple_kmeans(
            x=residual,
            num_clusters=quantizer.codebook_size,
            num_iters=cfg.init_kmeans_iters,
            device=torch.device(cfg.device),
        ).to(cfg.device)
        stage.codebook.data.copy_(centers)
        stage.reparam.weight.data.copy_(torch.eye(quantizer.hidden_dim, device=cfg.device))

        distances = torch.cdist(residual.to(cfg.device), centers, p=2)
        nearest = centers[distances.argmin(dim=1)].cpu()
        residual = residual - nearest
        print(f"[RVQ Init] stage={stage_id + 1}, residual_mse={residual.pow(2).mean().item():.6f}")


@torch.no_grad()
def validate_quantizer(
    encoder: SemanticUnitEncoder,
    receiver: RetrievalReceiver,
    quantizer: RVQSimVQ,
    dataloader: DataLoader,
    cfg: QuantTrainConfig,
    device: torch.device,
) -> Dict[str, float]:
    encoder.eval()
    receiver.eval()
    quantizer.eval()
    totals = {"loss": 0.0, "task": 0.0, "recon": 0.0, "cosine": 0.0, "perplexity": 0.0}
    batches = 0
    validation_stages = sorted({1, max(1, cfg.rvq_stages // 2), cfg.rvq_stages})
    for raw_batch in tqdm(dataloader, desc="RVQ validation", leave=False):
        batch = tensor_batch(raw_batch, device)
        semantic_features = encoder(
            input_ids=batch["input_ids"],
            attention_mask=batch.get("attention_mask"),
            pixel_values=batch["pixel_values"],
        )
        image_units = semantic_features["image_units"]
        text_units = semantic_features["text_units"]
        if cfg.quantize_normalized_units:
            image_units = l2norm(image_units, dim=-1)
            text_units = l2norm(text_units, dim=-1)
        image_out = quantizer(image_units)
        text_out = quantizer(text_units)
        task_losses = []
        for stage_count in validation_stages:
            features = build_quantized_features(
                semantic_features,
                image_out["stage_quantized"][..., :stage_count, :].sum(dim=-2),
                text_out["stage_quantized"][..., :stage_count, :].sum(dim=-2),
            )
            task_losses.append(
                multi_positive_contrastive_loss(
                    receiver(features)["logits"],
                    positive_mask(raw_batch["positive_groups"], device),
                )
            )
        task_loss = torch.stack(task_losses).mean()
        recon_loss = 0.5 * (
            F.mse_loss(image_out["quantized"], image_units)
            + F.mse_loss(text_out["quantized"], text_units)
        )
        cosine_loss = 0.5 * (
            1.0 - F.cosine_similarity(image_out["quantized"].flatten(0, 1), image_units.flatten(0, 1), dim=-1).mean()
            + 1.0 - F.cosine_similarity(text_out["quantized"].flatten(0, 1), text_units.flatten(0, 1), dim=-1).mean()
        )
        selection_loss = (
            cfg.lambda_recon * recon_loss
            + cfg.lambda_cosine * cosine_loss
            + cfg.lambda_task * task_loss
        )
        totals["loss"] += float(selection_loss.item())
        totals["task"] += float(task_loss.item())
        totals["recon"] += float(recon_loss.item())
        totals["cosine"] += float(cosine_loss.item())
        totals["perplexity"] += 0.5 * float(
            image_out["stats"]["perplexity"].item() + text_out["stats"]["perplexity"].item()
        )
        batches += 1
    return {key: value / max(batches, 1) for key, value in totals.items()}


def save_quantizer_checkpoint(
    destination: str,
    quantizer: RVQSimVQ,
    processor: CLIPProcessor,
    cfg: QuantTrainConfig,
    encoder_config: Dict,
    encoder_checkpoint: str,
    encoder_checkpoint_sha256: str,
    epoch: int,
    validation_metrics: Dict[str, float],
    provenance: Dict,
) -> None:
    os.makedirs(destination, exist_ok=True)
    torch.save(
        {
            "format_version": "rvq-simvq-clean-split-task-aware-v2",
            "epoch": epoch,
            "rvq_simvq_state_dict": quantizer.state_dict(),
            "codebook_parameterization": CODEBOOK_PARAMETERIZATION,
            "quant_config": asdict(cfg),
            "encoder_config": encoder_config,
            "encoder_checkpoint": encoder_checkpoint,
            "encoder_checkpoint_sha256": encoder_checkpoint_sha256,
            "hidden_dim": quantizer.hidden_dim,
            "bits_per_unit": quantizer.bits_per_unit,
            "validation_metrics": validation_metrics,
            "provenance": provenance,
        },
        os.path.join(destination, "pytorch_model.bin"),
    )
    processor.save_pretrained(destination)


def train():
    args = parse_args()
    cfg = apply_args(QuantTrainConfig(), args)
    device = torch.device(cfg.device)

    set_seed(cfg.seed)
    os.makedirs(cfg.output_dir, exist_ok=True)
    validate_disjoint_splits(
        train=cfg.train_split_file,
        validation=cfg.validation_split_file,
    )

    checkpoint_path = resolve_checkpoint_path(cfg.encoder_checkpoint)
    encoder, receiver, processor, encoder_config = build_frozen_semantic_system(
        checkpoint_path=checkpoint_path,
        cfg=cfg,
        device=device,
    )

    dataset = Flickr30KDataset(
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
    dataloader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        collate_fn=collator,
        drop_last=True,
    )
    validation_dataloader = DataLoader(
        validation_dataset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=device.type == "cuda",
        collate_fn=collator,
        drop_last=False,
    )
    if len(dataloader) == 0:
        raise ValueError("训练数据为空，或 batch_size 大于样本数且 drop_last=True")
    if len(validation_dataloader) == 0:
        raise ValueError("验证数据为空")

    quantizer = RVQSimVQ(
        hidden_dim=encoder.proj_dim,
        num_stages=cfg.rvq_stages,
        codebook_size=cfg.rvq_codebook_size,
        assignment_temperature=cfg.rvq_assignment_temperature,
    ).to(device)

    if cfg.init_codebook:
        init_samples = collect_units_for_codebook_init(
            encoder=encoder,
            dataloader=dataloader,
            cfg=cfg,
            max_batches=cfg.init_max_batches,
        )
        initialize_rvq_codebooks(
            quantizer=quantizer,
            samples=init_samples,
            cfg=cfg,
        )

    optimizer = torch.optim.AdamW(
        quantizer.parameters(),
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )
    total_steps = len(dataloader) * cfg.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_steps)

    print(f"[RVQ-SimVQ] Device: {device}")
    print(f"[RVQ-SimVQ] Frozen checkpoint: {checkpoint_path}")
    print(f"[RVQ-SimVQ] Total steps: {total_steps}")
    print(f"[RVQ-SimVQ] Stages: {cfg.rvq_stages}, codebook size: {cfg.rvq_codebook_size}")
    print(f"[RVQ-SimVQ] Bits per semantic unit: {quantizer.bits_per_unit:.2f}")
    print(f"[RVQ-SimVQ] Trainable parameters: {sum(p.numel() for p in quantizer.parameters()):,}")

    global_step = 0
    encoder_checkpoint_sha256 = file_fingerprint(checkpoint_path)
    provenance = {
        "config_sha256": config_fingerprint(asdict(cfg)),
        "encoder_checkpoint_sha256": encoder_checkpoint_sha256,
        "train_split_sha256": file_fingerprint(cfg.train_split_file),
        "validation_split_sha256": file_fingerprint(cfg.validation_split_file),
        "train_pairs": len(dataset),
        "validation_pairs": len(validation_dataset),
        "caption_preprocessing": CAPTION_PREPROCESSING,
        "codebook_parameterization": CODEBOOK_PARAMETERIZATION,
    }
    log_path = os.path.join(cfg.output_dir, "train_log.jsonl")
    best_loss = float("inf")
    stale_epochs = 0
    run_config = {
        "arguments": vars(args),
        "config": asdict(cfg),
        "provenance": provenance,
        "environment": environment_info(),
    }
    with open(os.path.join(cfg.output_dir, "run_config.json"), "w", encoding="utf-8") as stream:
        json.dump(run_config, stream, indent=2, ensure_ascii=False)

    for epoch in range(cfg.epochs):
        quantizer.train()
        encoder.eval()
        receiver.eval()

        running = {
            "loss": 0.0,
            "task": 0.0,
            "recon": 0.0,
            "cos": 0.0,
            "codebook": 0.0,
            "commit": 0.0,
            "usage": 0.0,
            "stage": 0.0,
            "ppl": 0.0,
        }

        pbar = tqdm(dataloader, desc=f"RVQ-SimVQ Epoch {epoch + 1}/{cfg.epochs}")
        for epoch_step, raw_batch in enumerate(pbar, start=1):
            groups = raw_batch["positive_groups"]
            batch = tensor_batch(raw_batch, device)

            with torch.no_grad():
                semantic_features = encoder(
                    input_ids=batch["input_ids"],
                    attention_mask=batch.get("attention_mask", None),
                    pixel_values=batch["pixel_values"],
                )
                image_units = semantic_features["image_units"].detach()
                text_units = semantic_features["text_units"].detach()
                if cfg.quantize_normalized_units:
                    image_units = l2norm(image_units, dim=-1)
                    text_units = l2norm(text_units, dim=-1)

            image_out = quantizer(image_units)
            text_out = quantizer(text_units)

            if cfg.lambda_task > 0.0:
                # Optimize a randomly selected prefix, not only the full RVQ.
                # Use the real codebook vectors so task gradients reach SimVQ.
                active_stages = int(
                    torch.randint(1, cfg.rvq_stages + 1, (1,), device=device).item()
                )
                quantized_features = build_quantized_features(
                    semantic_features=semantic_features,
                    image_quantized=image_out["stage_quantized"][..., :active_stages, :].sum(dim=-2),
                    text_quantized=text_out["stage_quantized"][..., :active_stages, :].sum(dim=-2),
                )
                receiver_out = receiver(quantized_features)
                task_loss = multi_positive_contrastive_loss(
                    receiver_out["logits"],
                    positive_mask(groups, device),
                )
            else:
                task_loss = image_units.new_tensor(0.0)
            recon_loss = 0.5 * (
                F.mse_loss(image_out["quantized"], image_units)
                + F.mse_loss(text_out["quantized"], text_units)
            )
            cosine_loss = 0.5 * (
                1.0 - F.cosine_similarity(image_out["quantized"].flatten(0, 1), image_units.flatten(0, 1), dim=-1).mean()
                + 1.0 - F.cosine_similarity(text_out["quantized"].flatten(0, 1), text_units.flatten(0, 1), dim=-1).mean()
            )
            codebook_loss = 0.5 * (image_out["losses"]["codebook"] + text_out["losses"]["codebook"])
            commitment_loss = 0.5 * (image_out["losses"]["commitment"] + text_out["losses"]["commitment"])
            usage_loss = 0.5 * (image_out["losses"]["usage"] + text_out["losses"]["usage"])
            stage_loss = 0.5 * (
                progressive_stage_loss(image_units, image_out["stage_quantized"])
                + progressive_stage_loss(text_units, text_out["stage_quantized"])
            )

            loss = (
                cfg.lambda_recon * recon_loss
                + cfg.lambda_cosine * cosine_loss
                + cfg.lambda_task * task_loss
                + cfg.lambda_codebook * codebook_loss
                + cfg.lambda_commitment * commitment_loss
                + cfg.lambda_usage * usage_loss
                + cfg.lambda_stage_decay * stage_loss
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(quantizer.parameters(), max_norm=1.0)
            optimizer.step()
            scheduler.step()

            global_step += 1

            running["loss"] += loss.item()
            running["task"] += task_loss.item()
            running["recon"] += recon_loss.item()
            running["cos"] += cosine_loss.item()
            running["codebook"] += codebook_loss.item()
            running["commit"] += commitment_loss.item()
            running["usage"] += usage_loss.item()
            running["stage"] += stage_loss.item()
            running["ppl"] += 0.5 * (
                image_out["stats"]["perplexity"].item()
                + text_out["stats"]["perplexity"].item()
            )

            if global_step % cfg.log_interval == 0:
                # Metrics accumulate from the start of this epoch, not the last log.
                denom = epoch_step
                pbar.set_postfix({
                    "loss": f"{running['loss'] / denom:.4f}",
                    "task": f"{running['task'] / denom:.4f}",
                    "recon": f"{running['recon'] / denom:.4f}",
                    "cos": f"{running['cos'] / denom:.4f}",
                    "cb": f"{running['codebook'] / denom:.4f}",
                    "commit": f"{running['commit'] / denom:.4f}",
                    "usage": f"{running['usage'] / denom:.4f}",
                    "stage": f"{running['stage'] / denom:.4f}",
                    "ppl": f"{running['ppl'] / denom:.2f}",
                })

        train_metrics = {key: value / max(len(dataloader), 1) for key, value in running.items()}
        validation_metrics = validate_quantizer(
            encoder, receiver, quantizer, validation_dataloader, cfg, device
        )
        record = {
            "epoch": epoch + 1,
            "global_step": global_step,
            "learning_rate": optimizer.param_groups[0]["lr"],
            "train": train_metrics,
            "validation": validation_metrics,
            "provenance": provenance,
        }
        with open(log_path, "a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
        save_quantizer_checkpoint(
            os.path.join(cfg.output_dir, "last"), quantizer, processor, cfg,
            encoder_config, checkpoint_path, encoder_checkpoint_sha256,
            epoch + 1, validation_metrics, provenance,
        )
        if validation_metrics["loss"] < best_loss:
            best_loss = validation_metrics["loss"]
            stale_epochs = 0
            save_quantizer_checkpoint(
                os.path.join(cfg.output_dir, "best"), quantizer, processor, cfg,
                encoder_config, checkpoint_path, encoder_checkpoint_sha256,
                epoch + 1, validation_metrics, provenance,
            )
            marker = "best"
        else:
            stale_epochs += 1
            marker = f"stale={stale_epochs}"
        print(
            f"[RVQ epoch {epoch + 1}] train_loss={train_metrics['loss']:.5f}, "
            f"val_loss={validation_metrics['loss']:.5f}, "
            f"task={validation_metrics['task']:.5f}, cosine={validation_metrics['cosine']:.5f}, "
            f"ppl={validation_metrics['perplexity']:.1f}, {marker}"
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
