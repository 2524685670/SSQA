from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List

DEFAULT_CUDA_VISIBLE_DEVICES = "3"
os.environ.setdefault("CUDA_VISIBLE_DEVICES", DEFAULT_CUDA_VISIBLE_DEVICES)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
from torch.utils.data import DataLoader, Subset
from tqdm import tqdm

from configs.importance_config import ImportanceConfig
from data.flickr30k import Flickr30KDataset
from modules.importance_targets import estimate_stage_marginal_utility
from scripts.train_rvq_simvq import build_frozen_semantic_system, resolve_checkpoint_path
from utils.common import l2norm, set_seed
from utils.importance_io import file_fingerprint, load_frozen_rvq, resolve_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Build offline stage-level task-utility labels.")
    parser.add_argument("--encoder-checkpoint", default=None)
    parser.add_argument("--rvq-checkpoint", default=None)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--shard-size", type=int, default=None)
    parser.add_argument("--num-workers", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def collate_importance_batch(batch: List[Dict], processor) -> Dict:
    inputs = processor(
        text=[item["text"] for item in batch],
        images=[item["image"] for item in batch],
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=77,
    )
    image_paths = [item["image_path"] for item in batch]
    inputs["positive_mask"] = torch.tensor(
        [[left == right for right in image_paths] for left in image_paths], dtype=torch.bool
    )
    inputs["sample_ids"] = [item["sample_id"] for item in batch]
    return inputs


def attention_score(details: Dict[str, torch.Tensor]) -> torch.Tensor:
    assignment = details["assignment"]
    score = assignment.sum(dim=(1, 3))
    return score / score.sum(dim=1, keepdim=True).clamp_min(1e-8)


def to_storage(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.is_floating_point():
        return tensor.detach().to(device="cpu", dtype=torch.float16)
    return tensor.detach().cpu()


def concatenate_records(records: List[Dict]) -> Dict:
    keys = records[0].keys()
    result = {}
    for key in keys:
        if key == "sample_ids":
            result[key] = [item for record in records for item in record[key]]
        else:
            result[key] = torch.cat([record[key] for record in records], dim=0)
    return result


def atomic_torch_save(payload: Dict, path: Path) -> None:
    temporary = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, temporary)
    os.replace(temporary, path)


def write_manifest(path: Path, manifest: Dict) -> None:
    temporary = path.with_suffix(".tmp")
    with open(temporary, "w", encoding="utf-8") as stream:
        json.dump(manifest, stream, ensure_ascii=False, indent=2)
    os.replace(temporary, path)


def main() -> None:
    args = parse_args()
    cfg = ImportanceConfig()
    for name in ("encoder_checkpoint", "rvq_checkpoint", "max_samples", "batch_size", "shard_size", "num_workers", "device"):
        value = getattr(args, name)
        if value is not None:
            setattr(cfg, name, value)
    if args.output_dir is not None:
        cfg.labels_dir = os.path.abspath(os.path.expanduser(args.output_dir))

    set_seed(cfg.seed)
    device = torch.device(cfg.device)
    encoder_path = resolve_checkpoint_path(cfg.encoder_checkpoint)
    rvq_path = resolve_checkpoint(
        cfg.rvq_checkpoint,
        (
            os.path.join(PROJECT_ROOT, "rvq_simvq_ckpt_8stage"),
            os.path.join(PROJECT_ROOT, "rvq_simvq_ckpt"),
        ),
        "RVQ-SimVQ",
    )
    encoder, receiver, processor, encoder_config = build_frozen_semantic_system(
        encoder_path, cfg, device
    )
    quantizer, quant_config = load_frozen_rvq(rvq_path, encoder.proj_dim, device)
    cfg.validate(quantizer.num_stages)

    output_dir = Path(cfg.labels_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = output_dir / "manifest.json"
    encoder_sha = file_fingerprint(encoder_path)
    rvq_sha = file_fingerprint(rvq_path)
    manifest = {
        "format_version": 1,
        "encoder_checkpoint": encoder_path,
        "encoder_sha256": encoder_sha,
        "rvq_checkpoint": rvq_path,
        "rvq_sha256": rvq_sha,
        "encoder_config": encoder_config,
        "quant_config": quant_config,
        "hidden_dim": encoder.proj_dim,
        "num_units": int(encoder_config.get("num_units", 8)),
        "num_stages": quantizer.num_stages,
        "codebook_size": quantizer.codebook_size,
        "processed_samples": 0,
        "shards": [],
    }

    if manifest_path.exists() and not args.overwrite:
        with open(manifest_path, "r", encoding="utf-8") as stream:
            existing = json.load(stream)
        if existing["encoder_sha256"] != encoder_sha or existing["rvq_sha256"] != rvq_sha:
            raise ValueError("existing labels were produced by different encoder/RVQ checkpoints")
        manifest = existing
    elif args.overwrite:
        for shard in output_dir.glob("shard_*.pt"):
            shard.unlink()

    dataset = Flickr30KDataset(
        images_dir=cfg.images_dir,
        sentences_dir=cfg.sentences_dir,
        max_samples=cfg.max_samples,
        shuffle=False,
    )
    processed = int(manifest["processed_samples"])
    if processed > len(dataset):
        raise ValueError("manifest processed_samples exceeds current dataset length")
    subset = Subset(dataset, range(processed, len(dataset)))
    dataloader = DataLoader(
        subset,
        batch_size=cfg.batch_size,
        shuffle=False,
        num_workers=cfg.num_workers,
        pin_memory=True,
        collate_fn=lambda batch: collate_importance_batch(batch, processor),
    )

    pending: List[Dict] = []
    pending_count = 0
    shard_id = len(manifest["shards"])
    print(f"[ImportanceLabels] resume={processed}/{len(dataset)}, output={output_dir}")

    def flush() -> None:
        nonlocal pending, pending_count, shard_id, manifest
        if not pending:
            return
        payload = concatenate_records(pending)
        shard_name = f"shard_{shard_id:05d}.pt"
        atomic_torch_save(
            {
                "metadata": {
                    "encoder_sha256": encoder_sha,
                    "rvq_sha256": rvq_sha,
                    "num_stages": quantizer.num_stages,
                },
                "data": payload,
            },
            output_dir / shard_name,
        )
        count = len(payload["sample_ids"])
        manifest["shards"].append({"path": shard_name, "samples": count})
        manifest["processed_samples"] += count
        write_manifest(manifest_path, manifest)
        shard_id += 1
        pending = []
        pending_count = 0

    for batch in tqdm(dataloader, desc="Building task-utility labels"):
        sample_ids = batch.pop("sample_ids")
        positive_mask = batch.pop("positive_mask").to(device, non_blocking=True)
        batch = {key: value.to(device, non_blocking=True) for key, value in batch.items()}
        with torch.inference_mode():
            semantic = encoder(
                input_ids=batch["input_ids"],
                attention_mask=batch.get("attention_mask"),
                pixel_values=batch["pixel_values"],
            )
            image_units = semantic["image_units"]
            text_units = semantic["text_units"]
            if quant_config.get("quantize_normalized_units", True):
                image_units = l2norm(image_units, dim=-1)
                text_units = l2norm(text_units, dim=-1)
            image_stage = quantizer(image_units)["stage_quantized"]
            text_stage = quantizer(text_units)["stage_quantized"]
            targets = estimate_stage_marginal_utility(
                receiver,
                semantic,
                image_stage,
                text_stage,
                positive_mask,
                cfg.negative_temperature,
            )

        record = {
            "sample_ids": sample_ids,
            "image_units": to_storage(image_units),
            "text_units": to_storage(text_units),
            "image_global": to_storage(semantic["image_global"]),
            "text_global": to_storage(semantic["text_global"]),
            "image_targets": to_storage(targets["image_targets"]),
            "text_targets": to_storage(targets["text_targets"]),
            "image_utility": to_storage(targets["image_stage_utility"]),
            "text_utility": to_storage(targets["text_stage_utility"]),
            "image_valid_mask": to_storage(targets["image_valid_mask"]),
            "text_valid_mask": to_storage(targets["text_valid_mask"]),
            "image_attention": to_storage(attention_score(semantic["image_aggregation"])),
            "text_attention": to_storage(attention_score(semantic["text_aggregation"])),
        }
        pending.append(record)
        pending_count += len(sample_ids)
        if pending_count >= cfg.shard_size:
            flush()
    flush()
    print(f"[ImportanceLabels] completed samples={manifest['processed_samples']}")


if __name__ == "__main__":
    main()