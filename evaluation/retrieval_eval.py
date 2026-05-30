# evaluation/retrieval.py

from typing import List
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import CLIPProcessor

from data.flickr30k import Flickr30KRetrievalEvalDataset
from utils.misc import l2norm
from modules.ot_matching import ot_unit_matching_score

@torch.no_grad()
def encode_images_for_retrieval(
    model: nn.Module,
    processor: CLIPProcessor,
    image_paths: List[str],
    batch_size: int,
    device: str,
):
    """
    返回：
        image_globals: [N_img, D]
        image_units:   [N_img, K, D]
    """
    model.eval()

    all_globals = []
    all_units = []

    for i in tqdm(range(0, len(image_paths), batch_size), desc="Encoding images"):
        batch_paths = image_paths[i:i+batch_size]
        images = [Image.open(p).convert("RGB") for p in batch_paths]

        inputs = processor(
            images=images,
            return_tensors="pt",
            padding=True,
        )

        pixel_values = inputs["pixel_values"].to(device)

        # 只走视觉分支
        outputs = model.clip.vision_model(
            pixel_values=pixel_values,
            output_hidden_states=True,
            return_dict=True,
        )

        pooled_output = outputs.pooler_output
        image_global = model.clip.visual_projection(pooled_output)

        v_hidden_minus_2 = outputs.hidden_states[-2]
        if model.use_cls_in_tokens:
            vision_tokens = v_hidden_minus_2
        else:
            vision_tokens = v_hidden_minus_2[:, 1:, :]

        vision_tokens = model.vision_token_proj(vision_tokens)

        image_units = model.shared_aggregator(
            tokens=vision_tokens,
            key_padding_mask=None,
        )

        image_global = l2norm(image_global, dim=-1)
        image_units = l2norm(image_units, dim=-1)

        all_globals.append(image_global.cpu())
        all_units.append(image_units.cpu())

    all_globals = torch.cat(all_globals, dim=0)
    all_units = torch.cat(all_units, dim=0)

    return all_globals, all_units

@torch.no_grad()
def encode_texts_for_retrieval(
    model: nn.Module,
    processor: CLIPProcessor,
    texts: List[str],
    batch_size: int,
    device: str,
):
    """
    返回：
        text_globals: [N_txt, D]
        text_units:   [N_txt, K, D]
    """
    model.eval()

    all_globals = []
    all_units = []

    for i in tqdm(range(0, len(texts), batch_size), desc="Encoding texts"):
        batch_texts = texts[i:i+batch_size]

        inputs = processor(
            text=batch_texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=77,
        )

        input_ids = inputs["input_ids"].to(device)
        attention_mask = inputs["attention_mask"].to(device)

        outputs = model.clip.text_model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            output_hidden_states=True,
            return_dict=True,
        )

        pooled_output = outputs.pooler_output
        text_global = model.clip.text_projection(pooled_output)

        t_hidden_minus_2 = outputs.hidden_states[-2]
        text_tokens = model.text_token_proj(t_hidden_minus_2)

        text_key_padding_mask = attention_mask == 0

        text_units = model.shared_aggregator(
            tokens=text_tokens,
            key_padding_mask=text_key_padding_mask,
        )

        text_global = l2norm(text_global, dim=-1)
        text_units = l2norm(text_units, dim=-1)

        all_globals.append(text_global.cpu())
        all_units.append(text_units.cpu())

    all_globals = torch.cat(all_globals, dim=0)
    all_units = torch.cat(all_units, dim=0)

    return all_globals, all_units

@torch.no_grad()
def compute_retrieval_similarity_matrix(
    model: nn.Module,
    image_globals: torch.Tensor,   # [Ni, D]
    image_units: torch.Tensor,     # [Ni, K, D]
    text_globals: torch.Tensor,    # [Nt, D]
    text_units: torch.Tensor,      # [Nt, K, D]
    chunk_size: int = 256,
    device: str = "cuda",
):
    """
    计算完整相似度矩阵 S [Ni, Nt]
    使用 retrieval_head 中同样的 global + OT unit scoring。

    为防止爆显存，按 image chunk 分块计算。
    """
    model.eval()

    image_globals = image_globals.to(device)
    image_units = image_units.to(device)
    text_globals = text_globals.to(device)
    text_units = text_units.to(device)

    Ni = image_globals.size(0)
    Nt = text_globals.size(0)

    sims = []

    for i in tqdm(range(0, Ni, chunk_size), desc="Computing similarity matrix"):
        ig = image_globals[i:i+chunk_size]      # [b, D]
        iu = image_units[i:i+chunk_size]        # [b, K, D]

        # global
        global_logits = ig @ text_globals.t()   # [b, Nt]

        # unit OT
        unit_logits, _ = ot_unit_matching_score(
            image_units=iu,
            text_units=text_units,
            eps=model.retrieval_head.ot_eps,
            n_iters=model.retrieval_head.ot_iters,
        )

        if model.retrieval_head.learnable_score_weight:
            w = F.softmax(model.retrieval_head.score_weight_logits, dim=0)
            logits = w[0] * global_logits + w[1] * unit_logits
        else:
            logits = (
                model.retrieval_head.global_weight * global_logits
                + model.retrieval_head.unit_weight * unit_logits
            )

        sims.append(logits.cpu())

    sims = torch.cat(sims, dim=0)
    return sims


def compute_image_to_text_recall(sim_matrix, image_to_text_gt, ks=(1, 5, 10)):
    """
    sim_matrix: [N_img, N_txt]
    image_to_text_gt: list[list[int]]
    """
    recalls = {}

    ranked_txt = torch.argsort(sim_matrix, dim=1, descending=True)

    for k in ks:
        hit = 0
        for img_idx in range(sim_matrix.size(0)):
            topk = ranked_txt[img_idx, :k].tolist()
            gt = set(image_to_text_gt[img_idx])
            if len(gt.intersection(topk)) > 0:
                hit += 1
        recalls[f"R@{k}"] = 100.0 * hit / sim_matrix.size(0)

    return recalls

def compute_text_to_image_recall(sim_matrix, text_to_image_gt, ks=(1, 5, 10)):
    """
    sim_matrix: [N_img, N_txt]
    text_to_image_gt: list[int]
    """
    recalls = {}

    ranked_img = torch.argsort(sim_matrix.t(), dim=1, descending=True)
    # [N_txt, N_img]

    for k in ks:
        hit = 0
        for txt_idx in range(len(text_to_image_gt)):
            topk = ranked_img[txt_idx, :k].tolist()
            gt_img = text_to_image_gt[txt_idx]
            if gt_img in topk:
                hit += 1
        recalls[f"R@{k}"] = 100.0 * hit / len(text_to_image_gt)

    return recalls


@torch.no_grad()
def evaluate_flickr30k_retrieval(
    model: nn.Module,
    processor: CLIPProcessor,
    images_dir: str,
    sentences_dir: str,
    batch_size: int,
    device: str,
    max_images: int = None,
):
    eval_data = Flickr30KRetrievalEvalDataset(
        images_dir=images_dir,
        sentences_dir=sentences_dir,
        max_images=max_images,
        captions_per_image=5,
    )

    image_globals, image_units = encode_images_for_retrieval(
        model=model,
        processor=processor,
        image_paths=eval_data.images,
        batch_size=batch_size,
        device=device,
    )

    text_globals, text_units = encode_texts_for_retrieval(
        model=model,
        processor=processor,
        texts=eval_data.captions,
        batch_size=batch_size,
        device=device,
    )

    sim_matrix = compute_retrieval_similarity_matrix(
        model=model,
        image_globals=image_globals,
        image_units=image_units,
        text_globals=text_globals,
        text_units=text_units,
        chunk_size=256,
        device=device,
    )

    i2t = compute_image_to_text_recall(
        sim_matrix=sim_matrix,
        image_to_text_gt=eval_data.image_to_text_gt,
        ks=(1, 5, 10),
    )

    t2i = compute_text_to_image_recall(
        sim_matrix=sim_matrix,
        text_to_image_gt=eval_data.text_to_image_gt,
        ks=(1, 5, 10),
    )

    rsum = sum(i2t.values()) + sum(t2i.values())

    metrics = {
        "i2t_R@1": i2t["R@1"],
        "i2t_R@5": i2t["R@5"],
        "i2t_R@10": i2t["R@10"],
        "t2i_R@1": t2i["R@1"],
        "t2i_R@5": t2i["R@5"],
        "t2i_R@10": t2i["R@10"],
        "rsum": rsum,
    }

    return metrics
