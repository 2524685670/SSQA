import argparse
import json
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
from data.flickr30k import CAPTION_PREPROCESSING, _read_captions
from models.semantic_unit_encoder import SemanticUnitEncoder
from modules.losses import assignment_regularization, semantic_unit_statistics
from modules.ot_matching import ot_unit_matching_score
from receiver.retrieval_receiver import RetrievalReceiver
from utils.common import l2norm, set_seed
from utils.checkpoints import load_encoder_checkpoint_state
from utils.importance_io import file_fingerprint
from utils.artifact_paths import evaluation_output

MODES = ("global_only", "unit_only", "weighted")
DEFAULT_DATA_DIR = "/619_public/Dataset/flickr30k"
DEFAULT_IMAGES_DIR = os.path.join(DEFAULT_DATA_DIR, "flickr30k-images")
DEFAULT_SENTENCES_DIR = os.path.join(DEFAULT_DATA_DIR, "Sentences")
DEFAULT_SPLIT_FILE = os.path.join(
    DEFAULT_DATA_DIR,
    "splits",
    "flickr30k_custom_test_1k.txt",
)
DEFAULT_TEST_IMAGES = 1000
DEFAULT_CAPTIONS_PER_IMAGE = 5


class SplitRetrievalEvalData:
    def __init__(
        self,
        images_dir: str,
        sentences_dir: str,
        split_file: str,
        captions_per_image: int = DEFAULT_CAPTIONS_PER_IMAGE,
        max_images: Optional[int] = None,
    ):
        self.images_dir = images_dir
        self.sentences_dir = sentences_dir
        self.split_file = split_file
        self.captions_per_image = captions_per_image

        image_ids = read_split_ids(split_file)
        if max_images is None and len(image_ids) != DEFAULT_TEST_IMAGES:
            raise ValueError(
                f"默认评估固定为 {DEFAULT_TEST_IMAGES} 张图，当前 split 有 {len(image_ids)} 张: {split_file}"
            )
        if max_images is not None:
            if max_images <= 0:
                raise ValueError("max_images must be positive")
            image_ids = image_ids[:max_images]

        self.images = []
        self.image_ids = []
        self.captions = []
        self.caption_ids = []
        self.image_to_text_gt = []
        self.text_to_image_gt = []

        caption_idx = 0
        for image_id in image_ids:
            image_path = resolve_image_path(images_dir, image_id)
            sent_path = os.path.join(sentences_dir, image_id + ".txt")
            if image_path is None:
                raise FileNotFoundError(f"split 中的图片不存在: {image_id}")
            if not os.path.exists(sent_path):
                raise FileNotFoundError(f"split 中的句子文件不存在: {sent_path}")

            captions = read_captions(sent_path)[:captions_per_image]
            if len(captions) == 0:
                raise ValueError(f"句子文件为空: {sent_path}")

            self.images.append(image_path)
            self.image_ids.append(image_id)
            gt_caption_ids = []
            for ordinal, caption in enumerate(captions):
                self.captions.append(caption)
                self.caption_ids.append(f"flickr30k/{image_id}/caption/{ordinal}")
                self.text_to_image_gt.append(len(self.images) - 1)
                gt_caption_ids.append(caption_idx)
                caption_idx += 1
            self.image_to_text_gt.append(gt_caption_ids)

        print(
            f"[EvalDataset] split={split_file}, #Images={len(self.images)}, #Captions={len(self.captions)}"
        )


def read_split_ids(split_file: str) -> List[str]:
    path = os.path.abspath(os.path.expanduser(split_file))
    if not os.path.exists(path):
        raise FileNotFoundError(f"split 文件不存在: {path}")

    ids = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            value = line.strip()
            if not value or value.startswith("#"):
                continue
            ids.append(os.path.splitext(os.path.basename(value))[0])

    seen = set()
    duplicates = []
    for image_id in ids:
        if image_id in seen:
            duplicates.append(image_id)
        seen.add(image_id)
    if duplicates:
        raise ValueError(f"split 文件存在重复 image id，例如: {duplicates[:5]}")

    return ids


def resolve_image_path(images_dir: str, image_id: str) -> Optional[str]:
    for ext in (".jpg", ".jpeg", ".png"):
        path = os.path.join(images_dir, image_id + ext)
        if os.path.exists(path):
            return path
    return None


def read_captions(path: str) -> List[str]:
    # Share the training reader so evaluation captions are cleaned identically.
    return _read_captions(path)


def parse_ks(raw: str) -> Tuple[int, ...]:
    ks = tuple(sorted({int(x.strip()) for x in raw.split(",") if x.strip()}))
    if len(ks) == 0 or any(k <= 0 for k in ks):
        raise ValueError("--ks 至少需要一个正整数，例如 1,5,10")
    return ks


def resolve_checkpoint_path(checkpoint: Optional[str], project_root: str) -> str:
    if checkpoint is not None:
        path = os.path.abspath(os.path.expanduser(checkpoint))
        if os.path.isdir(path):
            path = os.path.join(path, "pytorch_model.bin")
        if not os.path.exists(path):
            raise FileNotFoundError(f"checkpoint 不存在: {path}")
        return path

    ckpt_root = os.path.join(project_root, "clip_semantic_unit_ckpt_clean_v2")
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
        raise FileNotFoundError(
            "没有找到默认 checkpoint，请用 --checkpoint 指定 pytorch_model.bin 或 checkpoint 目录"
        )

    return max(candidates, key=lambda x: x[0])[1]


def build_models(
    checkpoint_path: str,
    clip_model_path: Optional[str],
    device: torch.device,
) -> Tuple[SemanticUnitEncoder, RetrievalReceiver, CLIPProcessor, Dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu")
    ckpt_config = checkpoint.get("config", {})
    cfg = TrainConfig()

    resolved_clip_model_path = clip_model_path or ckpt_config.get("clip_model_path", cfg.clip_model_path)

    encoder = SemanticUnitEncoder(
        clip_model_path=resolved_clip_model_path,
        num_units=ckpt_config.get("num_units", cfg.num_units),
        num_heads=ckpt_config.get("num_heads", cfg.num_heads),
        aggregator_type=ckpt_config.get(
            "aggregator_type", "legacy_semantic_query"
        ),
        aggregator_layers=ckpt_config.get("aggregator_layers", cfg.aggregator_layers),
        dropout=ckpt_config.get("dropout", cfg.dropout),
        freeze_clip=ckpt_config.get("freeze_clip", cfg.freeze_clip),
        use_cls_in_tokens=False,
        aggregation_temperature=ckpt_config.get(
            "aggregation_temperature", cfg.aggregation_temperature
        ),
    ).to(device)

    receiver = RetrievalReceiver(
        hidden_dim=encoder.proj_dim,
        global_weight=0.5,
        unit_weight=0.5,
        ot_eps=ckpt_config.get("ot_eps", cfg.ot_eps),
        ot_iters=ckpt_config.get("ot_iters", cfg.ot_iters),
    ).to(device)

    load_encoder_checkpoint_state(encoder, checkpoint)
    receiver.load_state_dict(checkpoint["receiver_state_dict"], strict=True)

    encoder.eval()
    receiver.eval()

    processor_dir = os.path.dirname(checkpoint_path)
    try:
        processor = CLIPProcessor.from_pretrained(processor_dir)
    except Exception:
        processor = CLIPProcessor.from_pretrained(resolved_clip_model_path)

    return encoder, receiver, processor, ckpt_config


def iter_chunks(total: int, chunk_size: int) -> Iterable[Tuple[int, int]]:
    for start in range(0, total, chunk_size):
        yield start, min(start + chunk_size, total)


def summarize_assignment(
    assignment: torch.Tensor,
    key_padding_mask: Optional[torch.Tensor] = None,
    sample_mask: Optional[torch.Tensor] = None,
) -> Dict[str, float]:
    stats = assignment_regularization(
        assignment=assignment,
        key_padding_mask=key_padding_mask,
        sample_mask=sample_mask,
    )
    return {
        name: float(value.detach().cpu().item())
        for name, value in stats.items()
    }


def accumulate_statistics(
    totals: Dict[str, float],
    stats: Dict[str, float],
    sample_count: int,
) -> None:
    for name, value in stats.items():
        totals[name] = totals.get(name, 0.0) + value * sample_count


def average_statistics(
    totals: Dict[str, float],
    sample_count: int,
) -> Dict[str, float]:
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    return {name: value / sample_count for name, value in totals.items()}


@torch.inference_mode()
def encode_images_for_retrieval(
    encoder: SemanticUnitEncoder,
    processor: CLIPProcessor,
    image_paths: List[str],
    batch_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float]]:
    all_globals = []
    all_units = []
    assignment_totals: Dict[str, float] = {}
    encoded_samples = 0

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
        image_units, aggregation = encoder.shared_aggregator(
            tokens=vision_tokens,
            key_padding_mask=None,
            return_details=True,
        )
        current_count = image_units.size(0)
        accumulate_statistics(
            assignment_totals,
            summarize_assignment(aggregation["assignment"]),
            current_count,
        )
        encoded_samples += current_count

        all_globals.append(l2norm(image_global, dim=-1).cpu())
        all_units.append(l2norm(image_units, dim=-1).cpu())

    return (
        torch.cat(all_globals, dim=0),
        torch.cat(all_units, dim=0),
        average_statistics(assignment_totals, encoded_samples),
    )


@torch.inference_mode()
def encode_texts_for_retrieval(
    encoder: SemanticUnitEncoder,
    processor: CLIPProcessor,
    texts: List[str],
    batch_size: int,
    device: torch.device,
) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, float], torch.Tensor]:
    all_globals = []
    all_units = []
    assignment_totals: Dict[str, float] = {}
    encoded_samples = 0
    text_unit_samples = []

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
        text_units, aggregation = encoder.shared_aggregator(
            tokens=text_tokens,
            key_padding_mask=text_key_padding_mask,
            return_details=True,
        )
        current_count = text_units.size(0)
        text_full = ~aggregation["duplicate_unit_mask"].any(dim=-1)
        accumulate_statistics(
            assignment_totals,
            summarize_assignment(
                aggregation["assignment"],
                key_padding_mask=text_key_padding_mask,
                sample_mask=text_full,
            ),
            current_count,
        )
        encoded_samples += current_count
        text_unit_samples.append(text_units[text_full])

        all_globals.append(l2norm(text_global, dim=-1).cpu())
        all_units.append(l2norm(text_units, dim=-1).cpu())

    return (
        torch.cat(all_globals, dim=0),
        torch.cat(all_units, dim=0),
        average_statistics(assignment_totals, encoded_samples),
        torch.cat(text_unit_samples, dim=0),
    )


def get_score_weights(receiver: RetrievalReceiver) -> Dict[str, float]:
    head = receiver.retrieval_head
    if head.learnable_score_weight:
        weights = F.softmax(head.score_weight_logits.detach().cpu(), dim=0)
        return {
            "global": float(weights[0].item()),
            "unit": float(weights[1].item()),
        }

    return {
        "global": float(head.global_weight),
        "unit": float(head.unit_weight),
    }


def update_topk(
    current_values: torch.Tensor,
    current_indices: torch.Tensor,
    candidate_values: torch.Tensor,
    candidate_indices: torch.Tensor,
    kmax: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    values = torch.cat([current_values, candidate_values.float().cpu()], dim=1)
    indices = torch.cat([current_indices, candidate_indices.cpu()], dim=1)
    top_values, top_positions = torch.topk(values, k=kmax, dim=1, largest=True)
    top_indices = torch.gather(indices, 1, top_positions)
    return top_values, top_indices


@torch.inference_mode()
def evaluate_three_heads(
    receiver: RetrievalReceiver,
    image_globals: torch.Tensor,
    image_units: torch.Tensor,
    text_globals: torch.Tensor,
    text_units: torch.Tensor,
    image_to_text_gt: List[List[int]],
    text_to_image_gt: List[int],
    ks: Tuple[int, ...],
    image_chunk_size: int,
    text_chunk_size: int,
    device: torch.device,
) -> Dict[str, Dict[str, float]]:
    num_images = image_globals.size(0)
    num_texts = text_globals.size(0)
    kmax = max(ks)
    weights = get_score_weights(receiver)
    head = receiver.retrieval_head

    i2t_hits = {mode: {k: 0 for k in ks} for mode in MODES}
    t2i_values = {
        mode: torch.full((num_texts, kmax), -float("inf"), dtype=torch.float32)
        for mode in MODES
    }
    t2i_indices = {
        mode: torch.full((num_texts, kmax), -1, dtype=torch.long)
        for mode in MODES
    }

    outer = tqdm(
        list(iter_chunks(num_images, image_chunk_size)),
        desc="Evaluating retrieval heads",
    )

    for image_start, image_end in outer:
        batch_size = image_end - image_start
        ig = image_globals[image_start:image_end].to(device, non_blocking=True)
        iu = image_units[image_start:image_end].to(device, non_blocking=True)

        i2t_values = {
            mode: torch.full((batch_size, kmax), -float("inf"), dtype=torch.float32)
            for mode in MODES
        }
        i2t_indices = {
            mode: torch.full((batch_size, kmax), -1, dtype=torch.long)
            for mode in MODES
        }

        for text_start, text_end in iter_chunks(num_texts, text_chunk_size):
            tg = text_globals[text_start:text_end].to(device, non_blocking=True)
            tu = text_units[text_start:text_end].to(device, non_blocking=True)

            global_scores = ig @ tg.t()
            unit_scores, _ = ot_unit_matching_score(
                image_units=iu,
                text_units=tu,
                eps=head.ot_eps,
                n_iters=head.ot_iters,
            )
            weighted_scores = weights["global"] * global_scores + weights["unit"] * unit_scores

            score_map = {
                "global_only": global_scores,
                "unit_only": unit_scores,
                "weighted": weighted_scores,
            }

            text_indices = torch.arange(text_start, text_end, dtype=torch.long).view(1, -1).expand(batch_size, -1)
            image_indices = torch.arange(image_start, image_end, dtype=torch.long).view(1, -1).expand(text_end - text_start, -1)

            for mode, scores in score_map.items():
                i2t_values[mode], i2t_indices[mode] = update_topk(
                    current_values=i2t_values[mode],
                    current_indices=i2t_indices[mode],
                    candidate_values=scores,
                    candidate_indices=text_indices,
                    kmax=kmax,
                )

                text_slice = slice(text_start, text_end)
                updated_values, updated_indices = update_topk(
                    current_values=t2i_values[mode][text_slice],
                    current_indices=t2i_indices[mode][text_slice],
                    candidate_values=scores.t(),
                    candidate_indices=image_indices,
                    kmax=kmax,
                )
                t2i_values[mode][text_slice] = updated_values
                t2i_indices[mode][text_slice] = updated_indices

        for local_idx, gt_texts in enumerate(image_to_text_gt[image_start:image_end]):
            gt_set = set(gt_texts)
            for mode in MODES:
                ranked_texts = i2t_indices[mode][local_idx]
                for k in ks:
                    if gt_set.intersection(ranked_texts[:k].tolist()):
                        i2t_hits[mode][k] += 1

    metrics = {}
    for mode in MODES:
        mode_metrics = {}
        for k in ks:
            mode_metrics[f"i2t_R@{k}"] = 100.0 * i2t_hits[mode][k] / num_images

        for k in ks:
            hit = 0
            for text_idx, gt_image in enumerate(text_to_image_gt):
                if gt_image in t2i_indices[mode][text_idx, :k].tolist():
                    hit += 1
            mode_metrics[f"t2i_R@{k}"] = 100.0 * hit / num_texts

        mode_metrics["rsum"] = sum(mode_metrics.values())
        metrics[mode] = mode_metrics

    return metrics


def summarize_semantic_units(units: torch.Tensor) -> Dict[str, float]:
    stats = semantic_unit_statistics(units)
    return {
        name: float(value.detach().cpu().item())
        for name, value in stats.items()
    }


def print_semantic_unit_diagnostics(
    image_stats: Dict[str, float],
    text_stats: Dict[str, float],
) -> None:
    print("\n[Semantic Unit Diagnostics]")
    header = (
        f"{'modality':<10} {'mean|cos|':>11} {'max cos':>10} "
        f"{'erank':>8} {'c|cos|':>9} {'c-erank':>9} {'c-energy':>10}"
    )
    print(header)
    print("-" * len(header))
    for modality, stats in (("image", image_stats), ("text", text_stats)):
        print(
            f"{modality:<10} "
            f"{stats['mean_abs_pairwise_cosine']:>11.4f} "
            f"{stats['max_pairwise_cosine']:>10.4f} "
            f"{stats['effective_rank']:>8.3f} "
            f"{stats['centered_mean_abs_pairwise_cosine']:>9.4f} "
            f"{stats['centered_effective_rank']:>9.3f} "
            f"{stats['centered_energy_ratio']:>10.4f}"
        )


def print_assignment_diagnostics(
    image_stats: Dict[str, float],
    text_stats: Dict[str, float],
) -> None:
    print("\n[Assignment Diagnostics]")
    header = (
        f"{'modality':<10} {'balance':>9} {'entropy':>9} {'overlap':>9} "
        f"{'mass-cv':>9} {'min-mass':>10} {'max-mass':>10} {'inactive':>9}"
    )
    print(header)
    print("-" * len(header))
    for modality, stats in (("image", image_stats), ("text", text_stats)):
        print(
            f"{modality:<10} "
            f"{stats['balance']:>9.4f} "
            f"{stats['sharpness']:>9.4f} "
            f"{stats['overlap']:>9.4f} "
            f"{stats['unit_mass_cv']:>9.4f} "
            f"{stats['min_relative_unit_mass']:>10.4f} "
            f"{stats['max_relative_unit_mass']:>10.4f} "
            f"{stats['near_inactive_unit_fraction']:>9.4f}"
        )


def print_metrics(metrics: Dict[str, Dict[str, float]], weights: Dict[str, float], logit_scale: float) -> None:
    print("\n[Score Weights]")
    print(f"  global_weight = {weights['global']:.6f}")
    print(f"  unit_weight   = {weights['unit']:.6f}")
    print(f"  logit_scale   = {logit_scale:.6f}  # 只影响数值尺度，不影响排序指标")

    print("\n[Retrieval Metrics]")
    header = f"{'mode':<14} {'i2t_R@1':>9} {'i2t_R@5':>9} {'i2t_R@10':>10} {'t2i_R@1':>9} {'t2i_R@5':>9} {'t2i_R@10':>10} {'rsum':>9}"
    print(header)
    print("-" * len(header))
    for mode in MODES:
        m = metrics[mode]
        print(
            f"{mode:<14} "
            f"{m.get('i2t_R@1', 0.0):>9.2f} "
            f"{m.get('i2t_R@5', 0.0):>9.2f} "
            f"{m.get('i2t_R@10', 0.0):>10.2f} "
            f"{m.get('t2i_R@1', 0.0):>9.2f} "
            f"{m.get('t2i_R@5', 0.0):>9.2f} "
            f"{m.get('t2i_R@10', 0.0):>10.2f} "
            f"{m['rsum']:>9.2f}"
        )


def save_json(path: str, payload: Dict) -> None:
    abs_path = os.path.abspath(os.path.expanduser(path))
    parent = os.path.dirname(abs_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    with open(abs_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)
    print(f"\n[Save] metrics saved to {abs_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="默认在自定义 Flickr30K 1K test split 上对比 global-only、unit-only、weighted 三种检索头指标。"
    )
    parser.add_argument("--checkpoint", type=str, default=None, help="checkpoint 文件或目录；默认自动使用 best 或最大 epoch")
    parser.add_argument("--clip-model-path", type=str, default=None, help="覆盖 checkpoint/config 里的 CLIP 路径")
    parser.add_argument("--images-dir", type=str, default=DEFAULT_IMAGES_DIR, help="评估图片目录")
    parser.add_argument("--sentences-dir", type=str, default=DEFAULT_SENTENCES_DIR, help="评估文本目录")
    parser.add_argument("--split-file", type=str, default=DEFAULT_SPLIT_FILE, help="固定评估 split；默认是自定义 1K test")
    parser.add_argument("--captions-per-image", type=int, default=DEFAULT_CAPTIONS_PER_IMAGE)
    parser.add_argument("--batch-size", type=int, default=None, help="编码阶段 batch size，默认使用训练配置")
    parser.add_argument("--image-chunk-size", type=int, default=64, help="检索打分阶段 image chunk size")
    parser.add_argument("--text-chunk-size", type=int, default=512, help="检索打分阶段 text chunk size")
    parser.add_argument("--ks", type=str, default="1,5,10", help="Recall K 列表，例如 1,5,10")
    parser.add_argument("--device", type=str, default=None, help="默认自动选择 cuda/cpu")
    parser.add_argument("--output-json", type=str, default=str(evaluation_output("encoder", "test_retrieval.json")), help="指标 JSON 输出路径")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    ks = parse_ks(args.ks)
    checkpoint_path = resolve_checkpoint_path(args.checkpoint, PROJECT_ROOT)
    cfg = TrainConfig()

    device = torch.device(args.device or ("cuda" if torch.cuda.is_available() else "cpu"))

    print(f"[Checkpoint] {checkpoint_path}")
    print(f"[Device] {device}")

    encoder, receiver, processor, ckpt_config = build_models(
        checkpoint_path=checkpoint_path,
        clip_model_path=args.clip_model_path,
        device=device,
    )

    set_seed(ckpt_config.get("seed", cfg.seed))
    batch_size = args.batch_size or ckpt_config.get("batch_size", cfg.batch_size)
    images_dir = os.path.abspath(os.path.expanduser(args.images_dir))
    sentences_dir = os.path.abspath(os.path.expanduser(args.sentences_dir))
    split_file = os.path.abspath(os.path.expanduser(args.split_file))

    print(f"[Data] images={images_dir}")
    print(f"[Data] sentences={sentences_dir}")
    print(f"[Data] split={split_file}")

    eval_data = SplitRetrievalEvalData(
        images_dir=images_dir,
        sentences_dir=sentences_dir,
        split_file=split_file,
        captions_per_image=args.captions_per_image,
    )
    if len(eval_data.images) != DEFAULT_TEST_IMAGES:
        raise RuntimeError(f"评估集规模必须固定为 {DEFAULT_TEST_IMAGES} 张图")
    if len(eval_data.captions) == 0:
        raise RuntimeError("评估集文本为空，请检查 split/images_dir/sentences_dir")

    image_globals, image_units, image_assignment_stats = encode_images_for_retrieval(
        encoder=encoder,
        processor=processor,
        image_paths=eval_data.images,
        batch_size=batch_size,
        device=device,
    )
    text_globals, text_units, text_assignment_stats, text_full_units = encode_texts_for_retrieval(
        encoder=encoder,
        processor=processor,
        texts=eval_data.captions,
        batch_size=batch_size,
        device=device,
    )

    image_unit_stats = summarize_semantic_units(image_units)
    # Unit statistics exclude short-text duplicate units, matching training.
    text_unit_stats = summarize_semantic_units(text_full_units)
    print_semantic_unit_diagnostics(image_unit_stats, text_unit_stats)
    print_assignment_diagnostics(image_assignment_stats, text_assignment_stats)

    metrics = evaluate_three_heads(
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

    weights = get_score_weights(receiver)
    logit_scale = float(receiver.retrieval_head.logit_scale.detach().exp().clamp(max=100.0).cpu().item())
    print_metrics(metrics, weights, logit_scale)

    if args.output_json is not None:
        payload = {
            "checkpoint": checkpoint_path,
            "checkpoint_sha256": file_fingerprint(checkpoint_path),
            "device": str(device),
            "images_dir": images_dir,
            "sentences_dir": sentences_dir,
            "caption_preprocessing": CAPTION_PREPROCESSING,
            "split_file": split_file,
            "split_sha256": file_fingerprint(split_file),
            "num_images": len(eval_data.images),
            "num_captions": len(eval_data.captions),
            "ks": list(ks),
            "score_weights": weights,
            "logit_scale": logit_scale,
            "semantic_unit_diagnostics": {
                "image": image_unit_stats,
                "text": text_unit_stats,
            },
            "assignment_diagnostics": {
                "image": image_assignment_stats,
                "text": text_assignment_stats,
            },
            "metrics": metrics,
        }
        save_json(args.output_json, payload)


if __name__ == "__main__":
    main()
