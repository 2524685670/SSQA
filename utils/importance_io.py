from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Dict, Iterable, Optional, Sequence, Tuple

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


def stable_seed(base_seed: int, *parts: Any) -> int:
    payload = json.dumps([int(base_seed), *parts], ensure_ascii=True, default=str)
    return int.from_bytes(hashlib.sha256(payload.encode("utf-8")).digest()[:8], "big") % (2**63)


def sample_uniforms(
    sample_ids: Sequence[str],
    packet_shape: Tuple[int, ...],
    base_seed: int,
    realization: int,
    device: torch.device,
) -> torch.Tensor:
    if not sample_ids:
        return torch.empty((0, *packet_shape), device=device)
    rows = []
    for sample_id in sample_ids:
        generator = torch.Generator(device="cpu")
        generator.manual_seed(stable_seed(base_seed, realization, sample_id))
        rows.append(torch.rand(packet_shape, generator=generator, dtype=torch.float32))
    return torch.stack(rows).to(device=device)


def dataset_fingerprint(records: Iterable[Dict[str, Any]]) -> str:
    digest = hashlib.sha256()
    for record in records:
        digest.update(
            json.dumps(record, sort_keys=True, ensure_ascii=True, separators=(",", ":")).encode("utf-8")
        )
        digest.update(b"\n")
    return digest.hexdigest()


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