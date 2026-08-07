from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Dict, Optional, Tuple

import torch

from modules.rvq_simvq import RVQSimVQ


def resolve_checkpoint(
    explicit: Optional[str],
    roots: tuple[str, ...],
    label: str,
) -> str:
    if explicit is not None:
        path = os.path.abspath(os.path.expanduser(explicit))
        if os.path.isdir(path):
            path = os.path.join(path, "pytorch_model.bin")
        if not os.path.isfile(path):
            raise FileNotFoundError(f"{label} checkpoint 不存在: {path}")
        return path

    for root in roots:
        best = os.path.join(root, "best", "pytorch_model.bin")
        if os.path.isfile(best):
            return best
        candidates = []
        if os.path.isdir(root):
            for name in os.listdir(root):
                match = re.fullmatch(r"epoch_(\d+)", name)
                candidate = os.path.join(root, name, "pytorch_model.bin")
                if match and os.path.isfile(candidate):
                    candidates.append((int(match.group(1)), candidate))
        if candidates:
            return max(candidates, key=lambda item: item[0])[1]
    raise FileNotFoundError(f"没有找到 {label} checkpoint")


def file_fingerprint(path: str, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        while chunk := stream.read(chunk_size):
            digest.update(chunk)
    return digest.hexdigest()


def config_fingerprint(payload: Dict) -> str:
    encoded = json.dumps(payload, sort_keys=True, ensure_ascii=True, default=str).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def freeze_module(module: torch.nn.Module) -> None:
    module.eval()
    for parameter in module.parameters():
        parameter.requires_grad = False


def load_frozen_rvq(
    checkpoint_path: str,
    hidden_dim: int,
    device: torch.device,
) -> Tuple[RVQSimVQ, Dict]:
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    config = checkpoint.get("quant_config", {})
    quantizer = RVQSimVQ(
        hidden_dim=checkpoint.get("hidden_dim", hidden_dim),
        num_stages=config.get("rvq_stages", 4),
        codebook_size=config.get("rvq_codebook_size", 256),
        assignment_temperature=config.get("rvq_assignment_temperature", 0.1),
    ).to(device)
    if quantizer.hidden_dim != hidden_dim:
        raise ValueError("RVQ hidden dimension does not match encoder")
    quantizer.load_state_dict(checkpoint["rvq_simvq_state_dict"], strict=True)
    freeze_module(quantizer)
    return quantizer, config