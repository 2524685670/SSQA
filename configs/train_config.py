import os
from dataclasses import dataclass

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

local_model_path = "/home/yuhualong/hfmodal/clip-vit-base-patch32/"
data_dir = "/619_public/Dataset/flickr30k"
images_dir = os.path.join(data_dir, "flickr30k-images")
sentences_dir = os.path.join(data_dir, "Sentences")
splits_dir = os.path.join(data_dir, "splits")

@dataclass
class TrainConfig:
    clip_model_path: str = local_model_path
    images_dir: str = images_dir
    sentences_dir: str = sentences_dir
    train_split_file: str = os.path.join(splits_dir, "flickr30k_custom_train.txt")
    validation_split_file: str = os.path.join(splits_dir, "flickr30k_custom_val.txt")

    output_dir: str = os.path.join(PROJECT_ROOT, "clip_semantic_unit_ckpt_clean_v2")

    seed: int = 42

    batch_size: int = 64
    num_workers: int = 4
    epochs: int = 20
    early_stopping_patience: int = 4

    lr: float = 1e-4
    weight_decay: float = 1e-4

    max_samples: int = None

    num_units: int = 8
    num_heads: int = 8
    aggregator_type: str = "content_driven_set_v1"
    aggregator_layers: int = 2
    aggregation_temperature: float = 0.7
    dropout: float = 0.1

    freeze_clip: bool = True

    alpha_align: float = 0.05
    beta_div: float = 0.1
    beta_assignment_balance: float = 0.1
    beta_assignment_sharpness: float = 0.02
    beta_assignment_overlap: float = 0.05
    beta_unit_covariance: float = 0.1
    diversity_cosine_margin: float = 0.2

    ot_eps: float = 0.05
    ot_iters: int = 20

    log_interval: int = 50
    save_interval_epochs: int = 1

    device: str = "cuda"
