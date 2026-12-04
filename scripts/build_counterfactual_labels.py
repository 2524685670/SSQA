"""Generate deployment-state labels for task-utility semantic importance.

Unlike the discarded bootstrap labels, every saved row is a sampled legal
two-modality RVQ prefix.  Its teacher labels are measured by the frozen
retrieval receiver at exactly that prefix: next-stage utility and whole-unit
erasure loss.  This makes the supervision match online allocation and the
planning document's counterfactual definition.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Dict, List, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from configs.quant_config import QuantTrainConfig
from data.flickr30k import CAPTION_PREPROCESSING, Flickr30KDataset
from modules.counterfactual_importance import gather_next_stage_vectors
from modules.rvq_simvq import RVQSimVQ
from scripts.train_rvq_simvq import build_frozen_semantic_system, resolve_checkpoint_path
from utils.common import l2norm, set_seed
from utils.importance_io import file_fingerprint, load_frozen_rvq, sample_uniforms


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate fresh state-conditioned task-utility labels.")
    parser.add_argument("--output-dir", default=os.path.join(PROJECT_ROOT, "importance_labels_v3"))
    parser.add_argument("--encoder-checkpoint", default=os.path.join(PROJECT_ROOT, "clip_semantic_unit_ckpt_clean_v2", "best"))
    parser.add_argument("--rvq-checkpoint", default=os.path.join(PROJECT_ROOT, "rvq_simvq_ckpt_clean_v2", "best"))
    parser.add_argument("--split-file", default="/619_public/Dataset/flickr30k/splits/flickr30k_custom_train.txt")
    parser.add_argument("--max-samples", type=int, default=100000)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--action-batch-size", type=int, default=128)
    parser.add_argument("--states-per-sample", type=int, default=2)
    parser.add_argument("--shard-size", type=int, default=512)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def collate(batch: List[Dict], processor) -> Dict:
    inputs = processor(text=[x["text"] for x in batch], images=[x["image"] for x in batch], return_tensors="pt", padding=True, truncation=True, max_length=77)
    inputs["sample_ids"] = [x["sample_id"] for x in batch]
    inputs["image_groups"] = [x["image_id"] for x in batch]
    return inputs


def receiver_utility(logits: torch.Tensor, positive_mask: torch.Tensor) -> torch.Tensor:
    """Bidirectional retrieval margin with all captions of one image positive.

    Flickr30K batches contain several captions for a single image.  Treating
    only the diagonal as positive would create contradictory counterfactual
    labels, so the exact same group-based positive relation used by retrieval
    evaluation is retained throughout every perturbation.
    """
    if logits.ndim != 2 or logits.shape[0] != logits.shape[1] or len(logits) < 2:
        raise ValueError("utility requires a square retrieval batch with negatives")
    positive_mask = positive_mask.to(device=logits.device, dtype=torch.bool)
    if positive_mask.shape != logits.shape:
        raise ValueError("positive_mask must match retrieval logits")
    negative_mask = ~positive_mask
    if not bool(negative_mask.any(dim=1).all()) or not bool(negative_mask.any(dim=0).all()):
        raise ValueError("each retrieval query needs at least one negative")
    def margin(values: torch.Tensor, positive: torch.Tensor) -> torch.Tensor:
        positive_score = torch.logsumexp(values.masked_fill(~positive, -torch.inf), dim=1)
        positive_score = positive_score - positive.sum(dim=1).to(values.dtype).log()
        negative = ~positive
        negative_score = torch.logsumexp(values.masked_fill(~negative, -torch.inf), dim=1)
        negative_score = negative_score - negative.sum(dim=1).to(values.dtype).log()
        return (positive_score - negative_score).mean()
    return 0.5 * (margin(logits, positive_mask) + margin(logits.t(), positive_mask.t()))


def decode(stage_vectors: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    stage = torch.arange(stage_vectors.shape[2], device=stage_vectors.device).view(1, 1, -1)
    return (stage_vectors * (stage < counts.unsqueeze(-1)).unsqueeze(-1)).sum(dim=2)


def sample_prefix_counts(sample_ids: List[str], units: int, stages: int, state: int, device: torch.device) -> torch.Tensor:
    """One reproducible random feasible prefix per sample and state index."""
    batch = len(sample_ids)
    counts = torch.ones(batch, units, dtype=torch.long, device=device)
    uniforms = sample_uniforms(sample_ids, (2,), 20260917, state, device)
    # Keep at least one upgrade and one remaining stage.  A 25% budget would
    # equal the mandatory stage-1 prefix when RVQ has four stages, producing
    # no valid next-action supervision at all.
    ratios = torch.tensor((0.375, 0.625, 0.875), device=device)
    budgets = (ratios[(uniforms[:, 0] * len(ratios)).long()] * units * stages).round().long().clamp_min(units)
    for row in range(batch):
        generator = torch.Generator(device="cpu").manual_seed(int(uniforms[row, 1].item() * (2**31 - 1)))
        while int(counts[row].sum()) < int(budgets[row]):
            legal = (counts[row] < stages).nonzero().flatten()
            choice = legal[torch.randint(len(legal), (1,), generator=generator)].to(device)
            counts[row, choice] += 1
    return counts


def action_gains(
    receiver, globals_: Dict[str, torch.Tensor], image_base: torch.Tensor, text_base: torch.Tensor,
    image_counts: torch.Tensor, text_counts: torch.Tensor, image_stage: torch.Tensor, text_stage: torch.Tensor,
    modality: str, action_batch_size: int, erase_unit: bool = False,
    positive_mask: torch.Tensor | None = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Parallel counterfactual gains for every legal next-stage or unit erasure."""
    batch, units = image_base.shape[:2]
    source_counts = image_counts if modality == "image" else text_counts
    legal = torch.ones_like(source_counts, dtype=torch.bool) if erase_unit else source_counts < image_stage.shape[2]
    actions = legal.nonzero(as_tuple=False)
    gains = image_base.new_zeros(batch, units)
    base_logits = receiver({**globals_, "image_units": image_base, "text_units": text_base})["logits"]
    if positive_mask is None:
        positive_mask = torch.eye(batch, dtype=torch.bool, device=image_base.device)
    base = receiver_utility(base_logits, positive_mask)
    collected = []
    for start in range(0, len(actions), action_batch_size):
        action = actions[start:start + action_batch_size]
        source, unit = action[:, 0], action[:, 1]
        if modality == "image":
            candidate = image_base[source].clone()
            if erase_unit:
                candidate[torch.arange(len(action), device=source.device), unit] = 0.0
            else:
                stage = image_counts[source, unit]
                candidate[torch.arange(len(action), device=source.device), unit] += image_stage[source, unit, stage]
            logits = receiver({"image_global": globals_["image_global"][source], "text_global": globals_["text_global"], "image_units": candidate, "text_units": text_base})["logits"]
        else:
            candidate = text_base[source].clone()
            if erase_unit:
                candidate[torch.arange(len(action), device=source.device), unit] = 0.0
            else:
                stage = text_counts[source, unit]
                candidate[torch.arange(len(action), device=source.device), unit] += text_stage[source, unit, stage]
            logits = receiver({"image_global": globals_["image_global"], "text_global": globals_["text_global"][source], "image_units": image_base, "text_units": candidate})["logits"].t()
        modified = base_logits.unsqueeze(0).expand(len(action), -1, -1).clone()
        row = torch.arange(len(action), device=source.device)
        if modality == "image":
            modified[row, source] = logits
        else:
            modified[row, :, source] = logits
        utility = torch.stack([receiver_utility(value, positive_mask) for value in modified])
        collected.append((base - utility) if erase_unit else (utility - base))
    gains[legal] = torch.cat(collected)
    return gains, legal


def attention_score(details: Dict[str, torch.Tensor]) -> torch.Tensor:
    assignment = details["assignment"]
    score = assignment.sum(dim=(1, 3))
    return score / score.sum(dim=1, keepdim=True).clamp_min(1e-8)


def store(tensor: torch.Tensor) -> torch.Tensor:
    return tensor.detach().cpu().to(torch.float16) if tensor.is_floating_point() else tensor.detach().cpu()


def main() -> None:
    args = parse_args()
    if args.batch_size <= 1 or args.states_per_sample <= 0 or args.shard_size <= 0:
        raise ValueError("batch-size must exceed one; state/shard counts must be positive")
    device = torch.device(args.device)
    set_seed(42)
    output = Path(args.output_dir).expanduser().resolve()
    if output.exists() and not args.overwrite:
        raise FileExistsError(
            f"{output} already exists; refusing to modify it. "
            "Choose a new --output-dir or explicitly remove the incomplete directory."
        )
    if args.overwrite and output.exists():
        for path in output.glob("*"):
            if path.is_file() or path.is_symlink():
                path.unlink()
            else:
                raise ValueError(f"refusing to overwrite non-file entry: {path}")
    output.mkdir(parents=True, exist_ok=args.overwrite)
    generation_log = output / "generation_log.jsonl"
    generation_log.write_text(
        json.dumps({"event": "start", "max_samples": args.max_samples, "states_per_sample": args.states_per_sample, "batch_size": args.batch_size, "action_batch_size": args.action_batch_size}) + "\n",
        encoding="utf-8",
    )
    cfg = QuantTrainConfig()
    cfg.device = str(device)
    encoder_path = resolve_checkpoint_path(args.encoder_checkpoint)
    rvq_path = str(Path(args.rvq_checkpoint).expanduser().resolve() / "pytorch_model.bin") if Path(args.rvq_checkpoint).is_dir() else str(Path(args.rvq_checkpoint).expanduser().resolve())
    encoder, receiver, processor, encoder_config = build_frozen_semantic_system(encoder_path, cfg, device)
    quantizer, quant_config = load_frozen_rvq(rvq_path, encoder.proj_dim, device)
    dataset = Flickr30KDataset(
        cfg.images_dir, cfg.sentences_dir, split_file=args.split_file,
        max_samples=args.max_samples, captions_per_image=5,
        shuffle=True, shuffle_by_image=True, seed=42,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers, pin_memory=True, collate_fn=lambda x: collate(x, processor))
    manifest = {
        "format_version": 2,
        "target_type": "joint_state_conditioned_next_stage_with_vectors_plus_full_unit_erasure",
        "encoder_checkpoint": encoder_path,
        "rvq_checkpoint": rvq_path,
        "encoder_sha256": file_fingerprint(encoder_path),
        "rvq_sha256": file_fingerprint(rvq_path),
        "split_file": str(Path(args.split_file).resolve()),
        "split_sha256": file_fingerprint(args.split_file),
        "caption_preprocessing": CAPTION_PREPROCESSING,
        "hidden_dim": encoder.proj_dim,
        "num_stages": quantizer.num_stages,
        "num_units": int(encoder_config["num_units"]),
        "states_per_sample": args.states_per_sample,
        "samples": len(dataset),
        "shuffle_by_image": True,
        "shards": [],
    }
    pending, shard_id = [], 0
    def flush() -> None:
        nonlocal pending, shard_id
        if not pending:
            return
        data = {key: ([x for record in pending for x in record[key]] if key in {"sample_ids", "source_ids", "image_groups"} else torch.cat([record[key] for record in pending])) for key in pending[0]}
        name = f"shard_{shard_id:05d}.pt"
        torch.save({"data": data}, output / name)
        manifest["shards"].append({"path": name, "samples": len(data["sample_ids"])})
        shard_id += 1
        pending = []
        (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        with generation_log.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"event": "shard", "path": name, "state_rows": len(data["sample_ids"]), "total_state_rows": sum(item["samples"] for item in manifest["shards"])}) + "\n")
    for batch_id, batch in enumerate(tqdm(loader, desc="Generating fresh counterfactual labels")):
        sample_ids, groups = batch.pop("sample_ids"), batch.pop("image_groups")
        positive_mask = torch.tensor(
            [[left == right for right in groups] for left in groups],
            dtype=torch.bool, device=device,
        )
        inputs = {name: value.to(device, non_blocking=True) for name, value in batch.items()}
        with torch.inference_mode():
            semantic = encoder(**inputs)
            image_units, text_units = l2norm(semantic["image_units"], dim=-1), l2norm(semantic["text_units"], dim=-1)
            image_stage, text_stage = quantizer(image_units)["stage_quantized"], quantizer(text_units)["stage_quantized"]
            full_image, full_text = image_stage.sum(dim=2), text_stage.sum(dim=2)
            globals_ = {"image_global": semantic["image_global"], "text_global": semantic["text_global"]}
            for state in range(args.states_per_sample):
                image_counts = sample_prefix_counts(sample_ids, image_units.shape[1], quantizer.num_stages, state * 2, device)
                text_counts = sample_prefix_counts(sample_ids, text_units.shape[1], quantizer.num_stages, state * 2 + 1, device)
                image_base, text_base = decode(image_stage, image_counts), decode(text_stage, text_counts)
                image_next, image_legal = action_gains(receiver, globals_, image_base, text_base, image_counts, text_counts, image_stage, text_stage, "image", args.action_batch_size, positive_mask=positive_mask)
                text_next, text_legal = action_gains(receiver, globals_, image_base, text_base, image_counts, text_counts, image_stage, text_stage, "text", args.action_batch_size, positive_mask=positive_mask)
                image_drop, _ = action_gains(receiver, globals_, full_image, full_text, image_counts, text_counts, image_stage, text_stage, "image", args.action_batch_size, erase_unit=True, positive_mask=positive_mask)
                text_drop, _ = action_gains(receiver, globals_, full_image, full_text, image_counts, text_counts, image_stage, text_stage, "text", args.action_batch_size, erase_unit=True, positive_mask=positive_mask)
                pending.append({
                    "sample_ids": [f"{sample}/state/{state}" for sample in sample_ids],
                    "source_ids": sample_ids,
                    "image_groups": groups,
                    "image_units": store(image_units),
                    "text_units": store(text_units),
                    "image_current_units": store(image_base),
                    "text_current_units": store(text_base),
                    "image_next_vectors": store(gather_next_stage_vectors(image_stage, image_counts)),
                    "text_next_vectors": store(gather_next_stage_vectors(text_stage, text_counts)),
                    "image_full_units": store(full_image),
                    "text_full_units": store(full_text),
                    "image_global": store(globals_["image_global"]),
                    "text_global": store(globals_["text_global"]),
                    "image_counts": store(image_counts),
                    "text_counts": store(text_counts),
                    "image_next_gain": store(image_next),
                    "text_next_gain": store(text_next),
                    "image_legal": store(image_legal),
                    "text_legal": store(text_legal),
                    "image_drop_gain": store(image_drop.clamp_min(0.0)),
                    "text_drop_gain": store(text_drop.clamp_min(0.0)),
                    "image_attention": store(attention_score(semantic["image_aggregation"])),
                    "text_attention": store(attention_score(semantic["text_aggregation"])),
                })
        if sum(len(record["sample_ids"]) for record in pending) >= args.shard_size:
            flush()
    flush()
    (output / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    with generation_log.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps({"event": "complete", "state_rows": sum(item["samples"] for item in manifest["shards"])}) + "\n")
    print(f"[CounterfactualLabels] wrote {sum(x['samples'] for x in manifest['shards'])} state rows to {output}")


if __name__ == "__main__":
    main()
