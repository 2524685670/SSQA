from __future__ import annotations

from typing import Dict

import torch


def trainable_state_dict(module: torch.nn.Module) -> Dict[str, torch.Tensor]:
    """Return parameters learned by this run, excluding a frozen backbone."""
    trainable_names = {
        name for name, parameter in module.named_parameters() if parameter.requires_grad
    }
    state = module.state_dict()
    return {name: value for name, value in state.items() if name in trainable_names}


def load_encoder_checkpoint_state(
    encoder: torch.nn.Module,
    checkpoint: Dict,
) -> None:
    state = checkpoint["encoder_state_dict"]
    if checkpoint.get("encoder_state_dict_format") != "trainable_only_v1":
        encoder.load_state_dict(state, strict=True)
        return
    missing, unexpected = encoder.load_state_dict(state, strict=False)
    invalid_missing = [
        name for name in missing if not name.startswith("clip_backbone.clip.")
    ]
    if invalid_missing or unexpected:
        raise RuntimeError(
            "invalid partial encoder checkpoint: "
            f"missing={invalid_missing}, unexpected={unexpected}"
        )
