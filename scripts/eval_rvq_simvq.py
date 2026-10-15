import argparse
import json
import math
import os
import re
import sys
from typing import Dict, Iterable, List, Optional, Tuple

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import CLIPProcessor

from configs.train_config import TrainConfig
from models.semantic_unit_encoder import SemanticUnitEncoder
from modules.rvq_simvq import RVQSimVQ
from receiver.retrieval_receiver import RetrievalReceiver
from scripts.eval_head_ablation import (
    DEFAULT_CAPTIONS_PER_IMAGE,
    DEFAULT_IMAGES_DIR,
    DEFAULT_SENTENCES_DIR,
    DEFAULT_SPLIT_FILE,
    SplitRetrievalEvalData,
    evaluate_three_heads,
    get_score_weights,
    parse_ks,
    resolve_checkpoint_path,
)
from utils.common import l2norm, set_seed
from utils.checkpoints import load_encoder_checkpoint_state
from utils.importance_io import file_fingerprint
from utils.artifact_paths import evaluation_output


def iter_chunks(total: int, chunk_size: int) -> Iterable[Tuple[int, int]]:
    for start in range(0, total, chunk_size):
        yield start, min(start + chunk_size, total)


def resolve_rvq_checkpoint_path(checkpoint: Optional[str]) -> str:
    if checkpoint is not None:
        path = os.path.abspath(os.path.expanduser(checkpoint))
        if os.path.isdir(path):
            path = os.path.join(path, "pytorch_model.bin")
        if not os.path.exists(path):
            raise FileNotFoundError(f"RVQ-SimVQ checkpoint 不存在: {path}")
        return path

    ckpt_roots = [
        os.path.join(PROJECT_ROOT, "rvq_simvq_ckpt_clean_v2"),
        os.path.join(PROJECT_ROOT, "rvq_simvq_ckpt_8stage"),
        os.path.join(PROJECT_ROOT, "rvq_simvq_ckpt"),
    ]

    for ckpt_root in ckpt_roots:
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

        if len(candidates) > 0:
            return max(candidates, key=lambda x: x[0])[1]

    raise FileNotFoundError("没有找到默认 RVQ-SimVQ checkpoint，请用 --rvq-checkpoint 指定")


def build_models(
    encoder_checkpoint_path: str,
    rvq_checkpoint_path: str,
    device: torch.device,
) -> Tuple[SemanticUnitEncoder, RetrievalReceiver, CLIPProcessor, RVQSimVQ, Dict, Dict]:
    encoder_checkpoint = torch.load(encoder_checkpoint_path, map_location="cpu", weights_only=False)
    encoder_config = encoder_checkpoint.get("config", {})
    train_cfg = TrainConfig()

    clip_model_path = encoder_config.get("clip_model_path", train_cfg.clip_model_path)

    encoder = SemanticUnitEncoder(
        clip_model_path=clip_model_path,
        num_units=encoder_config.get("num_units", train_cfg.num_units),
        num_heads=encoder_config.get("num_heads", train_cfg.num_heads),
        aggregator_type=encoder_config.get(
            "aggregator_type", "legacy_semantic_query"
        ),
        aggregator_layers=encoder_config.get("aggregator_layers", train_cfg.aggregator_layers),
        dropout=encoder_config.get("dropout", train_cfg.dropout),
        freeze_clip=encoder_config.get("freeze_clip", train_cfg.freeze_clip),
        use_cls_in_tokens=False,
        aggregation_temperature=encoder_config.get(
            "aggregation_temperature", train_cfg.aggregation_temperature
        ),
    ).to(device)

    receiver = RetrievalReceiver(
        hidden_dim=encoder.proj_dim,
        global_weight=0.5,
        unit_weight=0.5,
        ot_eps=encoder_config.get("ot_eps", train_cfg.ot_eps),
        ot_iters=encoder_config.get("ot_iters", train_cfg.ot_iters),
    ).to(device)

    load_encoder_checkpoint_state(encoder, encoder_checkpoint)
    receiver.load_state_dict(encoder_checkpoint["receiver_state_dict"], strict=True)
    encoder.eval()
    receiver.eval()

    rvq_checkpoint = torch.load(rvq_checkpoint_path, map_location="cpu", weights_only=False)
    quant_config = rvq_checkpoint.get("quant_config", {})

    quantizer = RVQSimVQ(
        hidden_dim=rvq_checkpoint.get("hidden_dim", encoder.proj_dim),
        num_stages=quant_config.get("rvq_stages", 4),
        codebook_size=quant_config.get("rvq_codebook_size", 256),
        assignment_temperature=quant_config.get("rvq_assignment_temperature", 0.1),
    ).to(device)
    quantizer.load_state_dict(rvq_checkpoint["rvq_simvq_state_dict"], strict=True)
    quantizer.eval()

    processor_dir = os.path.dirname(encoder_checkpoint_path)
    try:
        processor = CLIPProcessor.from_pretrained(processor_dir)
    except Exception:
        processor = CLIPProcessor.from_pretrained(clip_model_path)

    return encoder, receiver, processor, quantizer, encoder_config, quant_config


@torch.inference_mode()
def encode_images_raw(
    encoder: SemanticUnitEncoder,
    processor: CLIPProcessor,
    image_paths: List[str],
    batch_size: int,
    device: torch.device,
    return_attention: bool = False,
) -> Tuple[torch.Tensor, ...]:
    all_globals = []
    all_units = []
    all_attention = []

    for start, end in tqdm(list(iter_chunks(len(image_paths), batch_size)), desc="Encoding images"):
        images = []
        for path in image_paths[start:end]:
            with Image.open(path) as image:
                images.append(image.convert("RGB"))

        inputs = processor(images=images, return_tensors="pt", padding=True)
        pixel_values = inputs["pixel_values"].to(device, non_blocking=True)

        outputs = encoder.clip.vision_model(
            pixel_values=pixel_values,
            output_hidden_states=True,
            return_dict=True,
        )
        image_global = encoder.clip.visual_projection(outputs.pooler_output)

        vision_tokens = outputs.hidden_states[-2]
        if not encoder.use_cls_in_tokens:
            vision_tokens = vision_tokens[:, 1:, :]
        vision_tokens = encoder.vision_token_proj(vision_tokens)
        if return_attention:
            image_units, aggregation = encoder.shared_aggregator(
                tokens=vision_tokens, key_padding_mask=None, return_details=True
            )
            attention = aggregation["assignment"].sum(dim=(1, 3))
            all_attention.append((attention / attention.sum(dim=1, keepdim=True).clamp_min(1e-8)).cpu())
        else:
            image_units = encoder.shared_aggregator(tokens=vision_tokens, key_padding_mask=None)

        all_globals.append(l2norm(image_global, dim=-1).cpu())
        all_units.append(image_units.cpu())

    result = (torch.cat(all_globals, dim=0), torch.cat(all_units, dim=0))
    if return_attention:
        return (*result, torch.cat(all_attention, dim=0))
    return result


@torch.inference_mode()
def encode_texts_raw(
    encoder: SemanticUnitEncoder,
    processor: CLIPProcessor,
    texts: List[str],
    batch_size: int,
    device: torch.device,
    return_attention: bool = False,
) -> Tuple[torch.Tensor, ...]:
    all_globals = []
    all_units = []
    all_attention = []

    for start, end in tqdm(list(iter_chunks(len(texts), batch_size)), desc="Encoding texts"):
        inputs = processor(
            text=texts[start:end],
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        )
        input_ids = inputs["input_ids"].to(device, non_blocking=True)
        attention_mask = inputs["attention_mask"].to(device, non_blocking=True)

        outputs = encoder.clip.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )
        text_global = encoder.clip.text_projection(outputs.pooler_output)
        text_tokens = encoder.text_token_proj(outputs.hidden_states[-2])
        text_key_padding_mask = encoder.text_padding_mask(attention_mask)
        if return_attention:
            text_units, aggregation = encoder.shared_aggregator(
                tokens=text_tokens,
                key_padding_mask=text_key_padding_mask,
                return_details=True,
            )
            attention = aggregation["assignment"].sum(dim=(1, 3))
            all_attention.append((attention / attention.sum(dim=1, keepdim=True).clamp_min(1e-8)).cpu())
        else:
            text_units = encoder.shared_aggregator(
                tokens=text_tokens, key_padding_mask=text_key_padding_mask
            )

        all_globals.append(l2norm(text_global, dim=-1).cpu())
        all_units.append(text_units.cpu())

    result = (torch.cat(all_globals, dim=0), torch.cat(all_units, dim=0))
    if return_attention:
        return (*result, torch.cat(all_attention, dim=0))
    return result


@torch.inference_mode()
def quantize_units(
    quantizer: RVQSimVQ,
    units: torch.Tensor,
    batch_size: int,
    device: torch.device,
    quantize_normalized_units: bool,
    max_stages: Optional[int] = None,
) -> Tuple[torch.Tensor, Dict[str, float]]:
    active_stages = max_stages or quantizer.num_stages
    quantized_chunks = []
    mse_values = []
    cosine_values = []
    perplexity_values = []
    used_codes = [set() for _ in range(active_stages)]

    desc = "Quantizing units" if max_stages is None else f"Quantizing units stage={active_stages}"
    for start, end in tqdm(list(iter_chunks(units.size(0), batch_size)), desc=desc):
        x = units[start:end].to(device, non_blocking=True)
        if quantize_normalized_units:
            x = l2norm(x, dim=-1)
        out = quantizer(x, max_stages=max_stages)
        q = out["quantized"]
        indices = out["indices"].detach().cpu()

        quantized_chunks.append(q.cpu())
        mse_values.append(F.mse_loss(q, x).detach().cpu())
        cosine_values.append(F.cosine_similarity(q.flatten(0, 1), x.flatten(0, 1), dim=-1).mean().detach().cpu())
        perplexity_values.append(out["stats"]["perplexity"].detach().cpu())

        for stage_id in range(active_stages):
            used_codes[stage_id].update(indices[..., stage_id].reshape(-1).tolist())

    usage_ratios = [len(stage_codes) / quantizer.codebook_size for stage_codes in used_codes]
    stats = {
        "active_stages": active_stages,
        "bits_per_unit": float(active_stages * math.log2(quantizer.codebook_size)),
        "mse": float(torch.stack(mse_values).mean().item()),
        "cosine": float(torch.stack(cosine_values).mean().item()),
        "perplexity": float(torch.stack(perplexity_values).mean().item()),
        "avg_code_usage": float(sum(usage_ratios) / len(usage_ratios)),
        "min_stage_code_usage": float(min(usage_ratios)),
        "max_stage_code_usage": float(max(usage_ratios)),
    }
    return torch.cat(quantized_chunks, dim=0), stats


def metrics_delta(clean: Dict[str, Dict[str, float]], quantized: Dict[str, Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    delta = {}
    for mode, mode_metrics in clean.items():
        delta[mode] = {}
        for key, value in mode_metrics.items():
            delta[mode][key] = quantized[mode][key] - value
    return delta


def print_retrieval_table(title: str, metrics: Dict[str, Dict[str, float]]) -> None:
    print(f"\n[{title}]")
    header = f"{'mode':<14} {'i2t_R@1':>9} {'i2t_R@5':>9} {'i2t_R@10':>10} {'t2i_R@1':>9} {'t2i_R@5':>9} {'t2i_R@10':>10} {'rsum':>9}"
    print(header)
    print("-" * len(header))
    for mode, m in metrics.items():
        print(
            f"{mode:<14} "
            f"{m.get('i2t_R@1', 0.0):>9.2f} "
            f"{m.get('i2t_R@5', 0.0):>9.2f} "
            f"{m.get('i2t_R@10', 0.0):>10.2f} "
            f"{m.get('t2i_R@1', 0.0):>9.2f} "
            f"{m.get('t2i_R@5', 0.0):>9.2f} "
            f"{m.get('t2i_R@10', 0.0):>10.2f} "
            f"{m.get('rsum', 0.0):>9.2f}"
        )


def print_stage_sweep_table(stage_sweep: List[Dict]) -> None:
    if len(stage_sweep) == 0:
        return

    print("\n[Stage Sweep: RVQ-SimVQ Truncation]")
    header = (
        f"{'stage':>5} {'bits':>7} {'img_cos':>9} {'txt_cos':>9} "
        f"{'img_mse':>10} {'txt_mse':>10} {'weighted':>9} {'Δweighted':>10} "
        f"{'unit':>9} {'Δunit':>9}"
    )
    print(header)
    print("-" * len(header))
    for item in stage_sweep:
        metrics = item["quantized_metrics"]
        deltas = item["delta_metrics"]
        weighted = metrics.get("weighted", {})
        unit = metrics.get("unit_only", {})
        weighted_delta = deltas.get("weighted", {})
        unit_delta = deltas.get("unit_only", {})
        print(
            f"{item['stage']:>5d} "
            f"{item['bits_per_unit']:>7.2f} "
            f"{item['quantization']['image']['cosine']:>9.4f} "
            f"{item['quantization']['text']['cosine']:>9.4f} "
            f"{item['quantization']['image']['mse']:>10.6f} "
            f"{item['quantization']['text']['mse']:>10.6f} "
            f"{weighted.get('rsum', 0.0):>9.2f} "
            f"{weighted_delta.get('rsum', 0.0):>10.2f} "
            f"{unit.get('rsum', 0.0):>9.2f} "
            f"{unit_delta.get('rsum', 0.0):>9.2f}"
        )


def build_stage_record(
    stage: int,
    bits_per_unit: float,
    image_quant_stats: Dict[str, float],
    text_quant_stats: Dict[str, float],
    clean_metrics: Dict[str, Dict[str, float]],
    quantized_metrics: Dict[str, Dict[str, float]],
) -> Dict:
    delta_metrics = metrics_delta(clean_metrics, quantized_metrics)
    return {
        "stage": stage,
        "bits_per_unit": bits_per_unit,
        "quantization": {
            "image": image_quant_stats,
            "text": text_quant_stats,
        },
        "quantized_metrics": quantized_metrics,
        "delta_metrics": delta_metrics,
    }


def save_json(path: str, payload: Dict) -> None:
    abs_path = os.path.abspath(os.path.expanduser(path))
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(abs_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n[Save] metrics saved to {abs_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate trained RVQ-SimVQ against clean semantic units.")
    parser.add_argument("--encoder-checkpoint", default=None, help="语义单元 checkpoint；默认自动找 clip_semantic_unit_ckpt 最新 epoch")
    parser.add_argument("--rvq-checkpoint", default=None, help="RVQ-SimVQ checkpoint；默认自动找 rvq_simvq_ckpt 最新 epoch")
    parser.add_argument("--images-dir", default=DEFAULT_IMAGES_DIR)
    parser.add_argument("--sentences-dir", default=DEFAULT_SENTENCES_DIR)
    parser.add_argument("--split-file", default=DEFAULT_SPLIT_FILE)
    parser.add_argument("--captions-per-image", type=int, default=DEFAULT_CAPTIONS_PER_IMAGE)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--image-chunk-size", type=int, default=64)
    parser.add_argument("--text-chunk-size", type=int, default=512)
    parser.add_argument("--ks", default="1,5,10")
    parser.add_argument("--device", default=None)
    parser.add_argument("--output-json", default=str(evaluation_output("rvq", "test_stage_sweep.json")))
    parser.add_argument("--stage-sweep", action="store_true", help="评估 stage=1..S 的截断曲线")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ks = parse_ks(args.ks)
    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    encoder_checkpoint_path = resolve_checkpoint_path(args.encoder_checkpoint, PROJECT_ROOT)
    rvq_checkpoint_path = resolve_rvq_checkpoint_path(args.rvq_checkpoint)

    print(f"[Encoder Checkpoint] {encoder_checkpoint_path}")
    print(f"[RVQ-SimVQ Checkpoint] {rvq_checkpoint_path}")
    print(f"[Device] {device}")

    encoder, receiver, processor, quantizer, encoder_config, quant_config = build_models(
        encoder_checkpoint_path=encoder_checkpoint_path,
        rvq_checkpoint_path=rvq_checkpoint_path,
        device=device,
    )
    set_seed(encoder_config.get("seed", 42))

    eval_data = SplitRetrievalEvalData(
        images_dir=os.path.abspath(os.path.expanduser(args.images_dir)),
        sentences_dir=os.path.abspath(os.path.expanduser(args.sentences_dir)),
        split_file=os.path.abspath(os.path.expanduser(args.split_file)),
        captions_per_image=args.captions_per_image,
    )

    image_globals, image_units = encode_images_raw(
        encoder=encoder,
        processor=processor,
        image_paths=eval_data.images,
        batch_size=args.batch_size,
        device=device,
    )
    text_globals, text_units = encode_texts_raw(
        encoder=encoder,
        processor=processor,
        texts=eval_data.captions,
        batch_size=args.batch_size,
        device=device,
    )

    quantize_normalized_units = quant_config.get("quantize_normalized_units", False)
    if not quantize_normalized_units:
        print("[Warn] 当前 RVQ-SimVQ checkpoint 未记录 quantize_normalized_units=True，按旧逻辑评估。建议重训新 checkpoint。")

    quant_image_units, image_quant_stats = quantize_units(
        quantizer=quantizer,
        units=image_units,
        batch_size=args.batch_size,
        device=device,
        quantize_normalized_units=quantize_normalized_units,
    )
    quant_text_units, text_quant_stats = quantize_units(
        quantizer=quantizer,
        units=text_units,
        batch_size=args.batch_size,
        device=device,
        quantize_normalized_units=quantize_normalized_units,
    )

    print("\n[Quantization Stats]")
    print(f"  quantize_normalized = {quantize_normalized_units}")
    print(f"  bits_per_unit        = {quantizer.bits_per_unit:.2f}")
    print(f"  image_mse            = {image_quant_stats['mse']:.6f}")
    print(f"  text_mse             = {text_quant_stats['mse']:.6f}")
    print(f"  image_cosine         = {image_quant_stats['cosine']:.6f}")
    print(f"  text_cosine          = {text_quant_stats['cosine']:.6f}")
    print(f"  image_code_usage     = {image_quant_stats['avg_code_usage']:.4f}")
    print(f"  text_code_usage      = {text_quant_stats['avg_code_usage']:.4f}")
    print(f"  image_perplexity     = {image_quant_stats['perplexity']:.2f}")
    print(f"  text_perplexity      = {text_quant_stats['perplexity']:.2f}")

    weights = get_score_weights(receiver)
    print("\n[Score Weights]")
    print(f"  global_weight = {weights['global']:.6f}")
    print(f"  unit_weight   = {weights['unit']:.6f}")

    clean_metrics = evaluate_three_heads(
        receiver=receiver,
        image_globals=image_globals,
        image_units=image_units,
        text_globals=text_globals,
        text_units=text_units,
        image_to_text_gt=eval_data.image_to_text_gt,
        text_to_image_gt=eval_data.text_to_image_gt,
        ks=ks,
        image_chunk_size=args.image_chunk_size,
        text_chunk_size=args.text_chunk_size,
        device=device,
    )
    quantized_metrics = evaluate_three_heads(
        receiver=receiver,
        image_globals=image_globals,
        image_units=quant_image_units,
        text_globals=text_globals,
        text_units=quant_text_units,
        image_to_text_gt=eval_data.image_to_text_gt,
        text_to_image_gt=eval_data.text_to_image_gt,
        ks=ks,
        image_chunk_size=args.image_chunk_size,
        text_chunk_size=args.text_chunk_size,
        device=device,
    )
    delta_metrics = metrics_delta(clean_metrics, quantized_metrics)

    print_retrieval_table("Clean Semantic Units", clean_metrics)
    print_retrieval_table("RVQ-SimVQ Quantized Units", quantized_metrics)
    print_retrieval_table("Change: Quantized minus Clean", delta_metrics)

    stage_sweep = []
    if args.stage_sweep:
        for active_stages in range(1, quantizer.num_stages + 1):
            if active_stages == quantizer.num_stages:
                stage_record = build_stage_record(
                    stage=active_stages,
                    bits_per_unit=float(quantizer.bits_per_unit),
                    image_quant_stats=image_quant_stats,
                    text_quant_stats=text_quant_stats,
                    clean_metrics=clean_metrics,
                    quantized_metrics=quantized_metrics,
                )
            else:
                stage_image_units, stage_image_stats = quantize_units(
                    quantizer=quantizer,
                    units=image_units,
                    batch_size=args.batch_size,
                    device=device,
                    quantize_normalized_units=quantize_normalized_units,
                    max_stages=active_stages,
                )
                stage_text_units, stage_text_stats = quantize_units(
                    quantizer=quantizer,
                    units=text_units,
                    batch_size=args.batch_size,
                    device=device,
                    quantize_normalized_units=quantize_normalized_units,
                    max_stages=active_stages,
                )
                stage_metrics = evaluate_three_heads(
                    receiver=receiver,
                    image_globals=image_globals,
                    image_units=stage_image_units,
                    text_globals=text_globals,
                    text_units=stage_text_units,
                    image_to_text_gt=eval_data.image_to_text_gt,
                    text_to_image_gt=eval_data.text_to_image_gt,
                    ks=ks,
                    image_chunk_size=args.image_chunk_size,
                    text_chunk_size=args.text_chunk_size,
                    device=device,
                )
                stage_record = build_stage_record(
                    stage=active_stages,
                    bits_per_unit=float(active_stages * math.log2(quantizer.codebook_size)),
                    image_quant_stats=stage_image_stats,
                    text_quant_stats=stage_text_stats,
                    clean_metrics=clean_metrics,
                    quantized_metrics=stage_metrics,
                )
            stage_sweep.append(stage_record)

        print_stage_sweep_table(stage_sweep)

    payload = {
        "encoder_checkpoint": encoder_checkpoint_path,
        "rvq_checkpoint": rvq_checkpoint_path,
        "encoder_checkpoint_sha256": file_fingerprint(encoder_checkpoint_path),
        "rvq_checkpoint_sha256": file_fingerprint(rvq_checkpoint_path),
        "split_file": os.path.abspath(os.path.expanduser(args.split_file)),
        "split_sha256": file_fingerprint(os.path.abspath(os.path.expanduser(args.split_file))),
        "quant_config": quant_config,
        "score_weights": weights,
        "quantization": {
            "bits_per_unit": quantizer.bits_per_unit,
            "image": image_quant_stats,
            "text": text_quant_stats,
        },
        "clean_metrics": clean_metrics,
        "quantized_metrics": quantized_metrics,
        "delta_metrics": delta_metrics,
        "stage_sweep": stage_sweep,
    }

    save_json(args.output_json, payload)


if __name__ == "__main__":
    main()
