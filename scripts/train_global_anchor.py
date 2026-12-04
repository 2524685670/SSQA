"""Train a charged RVQ codec for the CLIP global image/text anchor stream."""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from itertools import islice
from pathlib import Path

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs.quant_config import QuantTrainConfig
from data.flickr30k import CAPTION_PREPROCESSING, Flickr30KDataset, validate_disjoint_splits
from modules.losses import multi_positive_contrastive_loss
from modules.rvq_simvq import CODEBOOK_PARAMETERIZATION, RVQSimVQ
from modules.ot_matching import ot_unit_matching_score
from scripts.build_counterfactual_labels import collate
from scripts.train_rvq_simvq import (
    build_frozen_semantic_system,
    simple_kmeans,
    positive_mask,
)
from utils.common import environment_info, l2norm, set_seed
from utils.importance_io import file_fingerprint, load_frozen_rvq


def arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a separately transmitted global-anchor RVQ codec")
    parser.add_argument("--encoder-checkpoint", default="clip_semantic_unit_ckpt_clean_v2/best")
    parser.add_argument("--rvq-checkpoint", default="rvq_simvq_ckpt_clean_v2/best")
    parser.add_argument("--output-dir", default="global_anchor_ckpt_v2")
    parser.add_argument("--stages", type=int, default=16)
    parser.add_argument("--init-from", default=None, help="Extend an existing anchor; copied stages are frozen by default")
    parser.add_argument("--tune-initial-stages", action="store_true")
    parser.add_argument("--init-batches", type=int, default=64)
    parser.add_argument("--codebook-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--max-train-pairs", type=int, default=None)
    parser.add_argument("--max-validation-pairs", type=int, default=None)
    parser.add_argument("--device", default="cuda")
    return parser.parse_args()


def checkpoint_file(value: str) -> Path:
    path = Path(value).expanduser().resolve()
    path = path / "pytorch_model.bin" if path.is_dir() else path
    if not path.is_file():
        raise FileNotFoundError(path)
    return path


def distillation_loss(student, teacher, temperature=2.0):
    """Bidirectional soft-target KL; teacher receives no gradients."""
    teacher = teacher.detach()
    def direction(left, right):
        return F.kl_div(F.log_softmax(left / temperature, dim=-1),
                        F.softmax(right / temperature, dim=-1), reduction="batchmean") * temperature ** 2
    return 0.5 * (direction(student, teacher) + direction(student.t(), teacher.t()))


def compute_losses(codec, receiver, semantic, local_rvq, groups, training: bool):
    image = l2norm(semantic["image_global"].detach(), dim=-1)
    text = l2norm(semantic["text_global"].detach(), dim=-1)
    image_out = codec(image[:, None, :])
    text_out = codec(text[:, None, :])
    # The V2 anchor is one atomic packet. Optimize the full reconstruction
    # that is actually delivered, instead of a random independent RVQ prefix.
    full_image, full_text = image_out["quantized"][:, 0], text_out["quantized"][:, 0]
    head = receiver.retrieval_head
    with torch.no_grad():
        image_local = local_rvq(l2norm(semantic["image_units"], dim=-1))["quantized"]
        text_local = local_rvq(l2norm(semantic["text_units"], dim=-1))["quantized"]
        local_score, _ = ot_unit_matching_score(image_local, text_local, head.ot_eps, head.ot_iters)
        weights = head.score_weight_logits.softmax(0) if head.learnable_score_weight else image.new_tensor([head.global_weight, head.unit_weight])
        scale = head.logit_scale.exp().clamp(max=100)
        teacher_global = image @ text.t()
        teacher = scale * (weights[0] * teacher_global + weights[1] * local_score)
    student_global = l2norm(full_image, dim=-1) @ l2norm(full_text, dim=-1).t()
    student = scale * (weights[0] * student_global + weights[1] * local_score)
    task = multi_positive_contrastive_loss(student, positive_mask(groups, student.device))
    distill = 0.5 * (distillation_loss(student, teacher) + distillation_loss(scale * student_global, scale * teacher_global))
    # Dimension-summed error avoids making vector reconstruction negligible
    # just because CLIP has 512 coordinates.
    reconstruction = image.size(-1) * 0.5 * (F.mse_loss(full_image, image) + F.mse_loss(full_text, text))
    cosine = 1.0 - 0.5 * (
        F.cosine_similarity(full_image, image, dim=-1).mean()
        + F.cosine_similarity(full_text, text, dim=-1).mean()
    )
    codebook = image.size(-1) * 0.5 * (image_out["losses"]["codebook"] + text_out["losses"]["codebook"])
    usage = 0.5 * (image_out["losses"]["usage"] + text_out["losses"]["usage"])
    # Direct codeword vectors, not the straight-through copy, carry task gradients.
    loss = 0.25 * task + distill + 2.0 * cosine + reconstruction + codebook + 0.01 * usage
    return loss, {
        "task": float(task.detach()),
        "distillation": float(distill.detach()),
        "cosine": float(cosine.detach()),
        "reconstruction": float(reconstruction.detach()),
        "codebook": float(codebook.detach()),
        "usage": float(usage.detach()),
        "prefix": codec.num_stages,
    }


def make_loader(cfg, processor, split, batch_size, workers, max_pairs, shuffle):
    path = cfg.train_split_file if split == "train" else cfg.validation_split_file
    dataset = Flickr30KDataset(
        cfg.images_dir, cfg.sentences_dir, split=split, split_file=path,
        captions_per_image=5, max_samples=max_pairs, shuffle=shuffle,
        shuffle_by_image=shuffle,
    )
    loader = DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle, num_workers=workers,
        pin_memory=cfg.device.startswith("cuda"), drop_last=split == "train",
        collate_fn=lambda rows: collate(rows, processor),
    )
    if len(loader) == 0:
        raise ValueError(f"empty {split} loader")
    return loader


@torch.no_grad()
def initialize_from_globals(codec, encoder, loader, device, max_batches=64, preserved_stages=0):
    samples = []
    for raw in tqdm(islice(loader, max_batches), total=min(len(loader), max_batches), desc="Global anchor init"):
        semantic = encoder(**{k: v.to(device) for k, v in raw.items() if torch.is_tensor(v)})
        samples.append(l2norm(torch.cat((semantic["image_global"], semantic["text_global"])), dim=-1).cpu())
    if not samples:
        raise ValueError("no global features for codec initialization")
    residual = torch.cat(samples).to(device)
    for stage_id, stage in enumerate(codec.stages):
        if stage_id >= preserved_stages:
            centers = simple_kmeans(residual.cpu(), codec.codebook_size, 8, device).to(device)
            stage.codebook.copy_(centers)
            stage.reparam.weight.copy_(torch.eye(codec.hidden_dim, device=device))
        codebook = stage.effective_codebook()
        nearest = torch.cdist(residual, codebook).argmin(-1)
        residual = residual - codebook[nearest]
        print(f"[Anchor Init] stage={stage_id + 1} residual_mse={float(residual.square().mean()):.6f}", flush=True)


@torch.no_grad()
def validate(codec, encoder, receiver, local_rvq, loader, device):
    codec.eval()
    total = {key: 0.0 for key in ("loss", "task", "distillation", "cosine", "reconstruction")}
    count = 0
    for raw in tqdm(loader, desc="Global anchor validation", leave=False):
        groups = raw.pop("image_groups")
        raw.pop("sample_ids")
        semantic = encoder(**{k: v.to(device) for k, v in raw.items()})
        loss, details = compute_losses(codec, receiver, semantic, local_rvq, groups, False)
        weight = len(groups)
        for key in total:
            total[key] += (float(loss) if key == "loss" else details[key]) * weight
        count += weight
    return {key: value / count for key, value in total.items()}


def main():
    args = arguments()
    if args.stages < 1 or args.codebook_size < 2 or args.epochs < 1 or args.batch_size < 2 or args.init_batches < 1 or args.lr <= 0:
        raise ValueError("invalid codec/training configuration")
    if args.max_train_pairs is not None and args.max_train_pairs < args.batch_size:
        raise ValueError("max-train-pairs must cover one full batch")
    output = Path(args.output_dir).expanduser().resolve()
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"output is not empty: {output}; choose a fresh directory")
    output.mkdir(parents=True, exist_ok=True)
    set_seed(20260922)
    device = torch.device(args.device)
    cfg = QuantTrainConfig(device=str(device))
    validate_disjoint_splits(train=cfg.train_split_file, validation=cfg.validation_split_file)
    encoder_path = checkpoint_file(args.encoder_checkpoint)
    local_path = checkpoint_file(args.rvq_checkpoint)
    encoder, receiver, processor, _ = build_frozen_semantic_system(str(encoder_path), cfg, device)
    local_rvq, _ = load_frozen_rvq(str(local_path), encoder.proj_dim, device)
    train_loader = make_loader(cfg, processor, "train", args.batch_size, args.num_workers, args.max_train_pairs, True)
    val_loader = make_loader(cfg, processor, "validation", args.batch_size, args.num_workers, args.max_validation_pairs, False)
    codec = RVQSimVQ(encoder.proj_dim, args.stages, args.codebook_size).to(device)
    preserved = 0
    initialization = None
    if args.init_from:
        init_path = checkpoint_file(args.init_from)
        source = torch.load(init_path, map_location="cpu", weights_only=False)
        if source.get("model_version") not in {"global_anchor_rvq_v1", "global_anchor_rvq_v2"}:
            raise ValueError("init-from must be a global-anchor checkpoint")
        if source["config"]["hidden_dim"] != encoder.proj_dim or source["config"]["codebook_size"] != args.codebook_size:
            raise ValueError("initial anchor dimension/codebook mismatch")
        if source["provenance"]["encoder_sha256"] != file_fingerprint(encoder_path) or source["provenance"]["rvq_sha256"] != file_fingerprint(local_path):
            raise ValueError("initial anchor dependencies differ")
        preserved = source["config"]["stages"]
        if preserved > args.stages or (preserved == args.stages and not args.tune_initial_stages):
            raise ValueError("extend to more stages or use --tune-initial-stages")
        original = RVQSimVQ(encoder.proj_dim, preserved, args.codebook_size)
        original.load_state_dict(source["state_dict"], strict=True)
        for i in range(preserved):
            codec.stages[i].load_state_dict(original.stages[i].state_dict())
            if not args.tune_initial_stages:
                codec.stages[i].requires_grad_(False)
        initialization = {"path": str(init_path), "sha256": file_fingerprint(init_path), "copied_stages": preserved}
        del original, source
    initialize_from_globals(codec, encoder, train_loader, device, args.init_batches, preserved)
    optimizer = torch.optim.AdamW([p for p in codec.parameters() if p.requires_grad], lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, args.epochs, eta_min=args.lr * 0.1)
    provenance = {
        "encoder_checkpoint": str(encoder_path),
        "encoder_sha256": file_fingerprint(encoder_path),
        "rvq_checkpoint": str(local_path),
        "rvq_sha256": file_fingerprint(local_path),
        "train_split_sha256": file_fingerprint(cfg.train_split_file),
        "validation_split_sha256": file_fingerprint(cfg.validation_split_file),
        "training_source_sha256": file_fingerprint(__file__),
        "caption_preprocessing": CAPTION_PREPROCESSING,
    }
    config = {"hidden_dim": encoder.proj_dim, "stages": args.stages, "codebook_size": args.codebook_size,
              "bits_per_anchor": args.stages * math.ceil(math.log2(args.codebook_size)), "seed": 20260922,
              "packetization": "atomic", "initialization": initialization,
              "codebook_parameterization": CODEBOOK_PARAMETERIZATION,
              "frozen_initial_stages": preserved if not args.tune_initial_stages else 0}
    def save_checkpoint(epoch, metrics, name):
        saved = {"model_version": "global_anchor_rvq_v2", "state_dict": codec.state_dict(),
                 "config": config, "training_arguments": vars(args), "provenance": provenance,
                 "epoch": epoch, "validation": metrics}
        (output / name).mkdir(exist_ok=True)
        torch.save(saved, output / name / "pytorch_model.bin")
    # Initialization is a real candidate. If optimization worsens validation,
    # preserve the initialized codebooks instead of losing that baseline.
    metrics = validate(codec, encoder, receiver, local_rvq, val_loader, device)
    best = metrics["loss"]
    save_checkpoint(0, metrics, "best")
    stale = 0
    log_path = output / "train_log.jsonl"
    with log_path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"epoch": 0, "event": "initialized", "validation": metrics}) + "\n")
    (output / "run_config.json").write_text(json.dumps({"config": config, "arguments": vars(args), "provenance": provenance, "environment": environment_info()}, indent=2), encoding="utf-8")
    for epoch in range(1, args.epochs + 1):
        codec.train()
        running = 0.0
        count = 0
        for raw in tqdm(train_loader, desc=f"Global anchor epoch {epoch}/{args.epochs}"):
            groups = raw.pop("image_groups")
            raw.pop("sample_ids")
            with torch.no_grad():
                semantic = encoder(**{k: v.to(device) for k, v in raw.items()})
            loss, details = compute_losses(codec, receiver, semantic, local_rvq, groups, True)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(codec.parameters(), 1.0)
            optimizer.step()
            running += float(loss.detach()) * len(groups)
            count += len(groups)
        metrics = validate(codec, encoder, receiver, local_rvq, val_loader, device)
        record = {"epoch": epoch, "train_loss": running / count, "lr": optimizer.param_groups[0]["lr"], "validation": metrics}
        with log_path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record) + "\n")
        print(json.dumps(record), flush=True)
        save_checkpoint(epoch, metrics, "last")
        scheduler.step()
        if metrics["loss"] < best:
            best = metrics["loss"]
            stale = 0
            save_checkpoint(epoch, metrics, "best")
        else:
            stale += 1
            if stale >= 4:
                print("[GlobalAnchor] early stopping", flush=True)
                break
    print(f"[GlobalAnchor] best={output / 'best' / 'pytorch_model.bin'}")


if __name__ == "__main__":
    main()
