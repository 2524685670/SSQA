import os
from dataclasses import dataclass

from configs.train_config import (
    PROJECT_ROOT,
    images_dir,
    local_model_path,
    sentences_dir,
    splits_dir,
)


@dataclass
class QuantTrainConfig:
    clip_model_path: str = local_model_path
    images_dir: str = images_dir
    sentences_dir: str = sentences_dir
    train_split_file: str = os.path.join(splits_dir, "flickr30k_custom_train.txt")
    validation_split_file: str = os.path.join(splits_dir, "flickr30k_custom_val.txt")

    encoder_checkpoint: str = None
    output_dir: str = os.path.join(PROJECT_ROOT, "rvq_simvq_ckpt_clean_v2")

    seed: int = 42

    batch_size: int = 64
    num_workers: int = 4
    epochs: int = 20
    early_stopping_patience: int = 4
    max_samples: int = None

    lr: float = 1e-4
    weight_decay: float = 1e-4

    num_units: int = 8
    num_heads: int = 8
    aggregator_layers: int = 2
    dropout: float = 0.1
    freeze_clip: bool = True

    rvq_stages: int = 8
    rvq_codebook_size: int = 256
    rvq_assignment_temperature: float = 0.1
    quantize_normalized_units: bool = True

    lambda_recon: float = 1.0
    lambda_cosine: float = 2.0
    lambda_task: float = 0.25
    lambda_codebook: float = 1.0
    lambda_commitment: float = 0.25
    lambda_usage: float = 0.05
    lambda_stage_decay: float = 0.05

    init_codebook: bool = True
    init_max_batches: int = 64
    init_kmeans_iters: int = 10
    init_chunk_size: int = 4096

    ot_eps: float = 0.05
    ot_iters: int = 20

    log_interval: int = 50
    save_interval_epochs: int = 1

    device: str = "cuda"
