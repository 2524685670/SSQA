from __future__ import annotations

import os
from dataclasses import dataclass

from configs.train_config import PROJECT_ROOT


@dataclass
class CounterfactualImportanceConfig:
    """Configuration for state-conditioned task-utility importance learning."""

    labels_dir: str = os.path.join(PROJECT_ROOT, "importance_labels_v3")
    output_dir: str = os.path.join(PROJECT_ROOT, "importance_ckpt_v3")
    seed: int = 42
    batch_size: int = 64
    num_workers: int = 4
    epochs: int = 16
    model_dim: int = 128
    num_heads: int = 4
    num_layers: int = 2
    dropout: float = 0.2
    lr: float = 1e-4
    weight_decay: float = 5e-4
    grad_clip_norm: float = 1.0
    huber_delta: float = 0.5
    teacher_temperature: float = 0.5
    ranking_min_delta: float = 0.05
    lambda_stage_listwise: float = 1.0
    lambda_stage_top1: float = 0.5
    lambda_stage_ranking: float = 0.5
    lambda_stage_regression: float = 0.1
    lambda_stage_sign: float = 0.25
    lambda_drop: float = 0.35
    early_stopping_patience: int = 3
    early_stopping_min_delta: float = 0.002
    validation_fraction: float = 0.1
    device: str = "cuda"

    def validate(self) -> None:
        if self.model_dim % self.num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        if self.batch_size <= 1 or self.num_workers < 0 or self.epochs <= 0:
            raise ValueError("invalid batch size, worker count, or epoch count")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be in (0, 1)")
        if self.teacher_temperature <= 0 or self.early_stopping_patience <= 0:
            raise ValueError("teacher temperature and early-stopping patience must be positive")
