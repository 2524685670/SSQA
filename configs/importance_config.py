from __future__ import annotations

import os
from dataclasses import dataclass
from typing import Optional, Tuple

from configs.train_config import PROJECT_ROOT, images_dir, local_model_path, sentences_dir


@dataclass
class ImportanceConfig:
    clip_model_path: str = local_model_path
    images_dir: str = images_dir
    sentences_dir: str = sentences_dir
    encoder_checkpoint: Optional[str] = None
    rvq_checkpoint: Optional[str] = None
    labels_dir: str = os.path.join(PROJECT_ROOT, "importance_labels")
    output_dir: str = os.path.join(PROJECT_ROOT, "importance_ckpt")

    seed: int = 42
    batch_size: int = 64
    num_workers: int = 4
    epochs: int = 10
    max_samples: Optional[int] = None
    shard_size: int = 1024
    validation_fraction: float = 0.1

    model_dim: int = 256
    num_heads: int = 8
    num_layers: int = 2
    dropout: float = 0.1
    lr: float = 2e-4
    weight_decay: float = 1e-4
    grad_clip_norm: float = 1.0

    lambda_huber: float = 1.0
    lambda_listwise: float = 0.5
    lambda_ranking: float = 0.5
    huber_delta: float = 0.1
    listwise_temperature: float = 0.2
    ranking_min_delta: float = 1e-4
    negative_temperature: float = 1.0
    top_k: int = 16

    min_stages: int = 1
    budget_ratios: Tuple[float, ...] = (0.25, 0.5, 0.75, 1.0)
    drop_probabilities: Tuple[float, ...] = (0.0, 0.1, 0.3, 0.5)
    monte_carlo_runs: int = 3

    log_interval: int = 20
    device: str = "cuda"

    def validate(self, num_stages: Optional[int] = None) -> None:
        if self.model_dim % self.num_heads != 0:
            raise ValueError("model_dim must be divisible by num_heads")
        if not 0.0 < self.validation_fraction < 1.0:
            raise ValueError("validation_fraction must be in (0,1)")
        if self.shard_size <= 0 or self.batch_size <= 1:
            raise ValueError("shard_size must be positive and batch_size must exceed one")
        if self.epochs <= 0 or self.top_k <= 0:
            raise ValueError("epochs and top_k must be positive")
        if any(not 0.0 < ratio <= 1.0 for ratio in self.budget_ratios):
            raise ValueError("budget ratios must be in (0,1]")
        if any(not 0.0 <= probability <= 1.0 for probability in self.drop_probabilities):
            raise ValueError("drop probabilities must be in [0,1]")
        if num_stages is not None and not 0 <= self.min_stages <= num_stages:
            raise ValueError("min_stages must be compatible with RVQ stages")