import os
os.environ["CUDA_VISIBLE_DEVICES"] = "1"
import sys
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import CLIPProcessor

from configs.train_config import TrainConfig
from data.flickr30k import Flickr30KDataset, collate_fn
from models.semantic_unit_encoder import SemanticUnitEncoder
from channels.identity_channel import IdentityChannel
from receiver.retrieval_receiver import RetrievalReceiver
from modules.losses import (
    assignment_regularization,
    bidirectional_contrastive_loss,
    diversity_loss,
    semantic_unit_statistics,
)
from modules.ot_matching import ot_alignment_loss
from utils.common import set_seed

def train():
    cfg = TrainConfig()

    set_seed(cfg.seed)
    os.makedirs(cfg.output_dir, exist_ok=True)

    processor = CLIPProcessor.from_pretrained(cfg.clip_model_path)

    dataset = Flickr30KDataset(
        images_dir=cfg.images_dir,
        sentences_dir=cfg.sentences_dir,
        max_samples=cfg.max_samples,
    )

    dataloader = DataLoader(
        dataset,
        batch_size=cfg.batch_size,
        shuffle=True,
        num_workers=cfg.num_workers,
        pin_memory=True,
        collate_fn=lambda batch: collate_fn(batch, processor),
        drop_last=True,
    )

    encoder = SemanticUnitEncoder(
        clip_model_path=cfg.clip_model_path,
        num_units=cfg.num_units,
        num_heads=cfg.num_heads,
        aggregator_type=cfg.aggregator_type,
        aggregator_layers=cfg.aggregator_layers,
        dropout=cfg.dropout,
        freeze_clip=cfg.freeze_clip,
        use_cls_in_tokens=False,
        aggregation_temperature=cfg.aggregation_temperature,
    ).to(cfg.device)

    channel = IdentityChannel().to(cfg.device)

    receiver = RetrievalReceiver(
        hidden_dim=encoder.proj_dim,
        global_weight=0.5,
        unit_weight=0.5,
        ot_eps=cfg.ot_eps,
        ot_iters=cfg.ot_iters,
    ).to(cfg.device)

    trainable_params = list(filter(lambda p: p.requires_grad, encoder.parameters())) + \
                       list(filter(lambda p: p.requires_grad, receiver.parameters()))

    optimizer = torch.optim.AdamW(
        trainable_params,
        lr=cfg.lr,
        weight_decay=cfg.weight_decay,
    )

    total_steps = len(dataloader) * cfg.epochs
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=total_steps,
    )

    print(f"[Train] Device: {cfg.device}")
    print(f"[Train] Total steps: {total_steps}")
    print(f"[Train] Trainable parameters: {sum(p.numel() for p in trainable_params):,}")

    global_step = 0

    for epoch in range(cfg.epochs):
        encoder.train()
        receiver.train()
        channel.train()

        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{cfg.epochs}")

        running_loss = 0.0
        running_retr_loss = 0.0
        running_align_loss = 0.0
        running_ot_score = 0.0
        running_div_loss = 0.0
        running_balance_loss = 0.0
        running_sharpness_loss = 0.0
        running_overlap_loss = 0.0
        running_unit_cosine = 0.0
        running_effective_rank = 0.0
        running_centered_unit_cosine = 0.0
        running_centered_effective_rank = 0.0
        running_centered_energy_ratio = 0.0
        running_unit_mass_cv = 0.0
        running_near_inactive_fraction = 0.0

        for step, batch in enumerate(pbar):
            batch = {k: v.to(cfg.device, non_blocking=True) for k, v in batch.items()}

            semantic_features = encoder(
                input_ids=batch["input_ids"],
                attention_mask=batch.get("attention_mask", None),
                pixel_values=batch["pixel_values"],
            )

            received_features = channel(semantic_features)

            out = receiver(received_features)

            logits = out["logits"]
            image_units = received_features["image_units"]
            text_units = received_features["text_units"]

            retr_loss = bidirectional_contrastive_loss(logits)

            align_loss, ot_score = ot_alignment_loss(
                image_units=image_units,
                text_units=text_units,
                eps=cfg.ot_eps,
                n_iters=cfg.ot_iters,
                return_score=True,
            )

            div_loss = 0.5 * (
                diversity_loss(image_units, cosine_margin=cfg.diversity_cosine_margin)
                + diversity_loss(text_units, cosine_margin=cfg.diversity_cosine_margin)
            )

            image_assignment_reg = assignment_regularization(
                semantic_features["image_aggregation"]["assignment"],
            )
            text_assignment_reg = assignment_regularization(
                semantic_features["text_aggregation"]["assignment"],
                key_padding_mask=semantic_features["text_key_padding_mask"],
            )
            balance_loss = 0.5 * (
                image_assignment_reg["balance"] + text_assignment_reg["balance"]
            )
            sharpness_loss = 0.5 * (
                image_assignment_reg["sharpness"] + text_assignment_reg["sharpness"]
            )
            overlap_loss = 0.5 * (
                image_assignment_reg["overlap"] + text_assignment_reg["overlap"]
            )
            unit_mass_cv = 0.5 * (
                image_assignment_reg["unit_mass_cv"]
                + text_assignment_reg["unit_mass_cv"]
            )
            near_inactive_fraction = 0.5 * (
                image_assignment_reg["near_inactive_unit_fraction"]
                + text_assignment_reg["near_inactive_unit_fraction"]
            )

            with torch.no_grad():
                image_unit_stats = semantic_unit_statistics(image_units)
                text_unit_stats = semantic_unit_statistics(text_units)
                unit_cosine = 0.5 * (
                    image_unit_stats["mean_abs_pairwise_cosine"]
                    + text_unit_stats["mean_abs_pairwise_cosine"]
                )
                effective_rank = 0.5 * (
                    image_unit_stats["effective_rank"]
                    + text_unit_stats["effective_rank"]
                )
                centered_unit_cosine = 0.5 * (
                    image_unit_stats["centered_mean_abs_pairwise_cosine"]
                    + text_unit_stats["centered_mean_abs_pairwise_cosine"]
                )
                centered_effective_rank = 0.5 * (
                    image_unit_stats["centered_effective_rank"]
                    + text_unit_stats["centered_effective_rank"]
                )
                centered_energy_ratio = 0.5 * (
                    image_unit_stats["centered_energy_ratio"]
                    + text_unit_stats["centered_energy_ratio"]
                )

            loss = (
                retr_loss
                + cfg.alpha_align * align_loss
                + cfg.beta_div * div_loss
                + cfg.beta_assignment_balance * balance_loss
                + cfg.beta_assignment_sharpness * sharpness_loss
                + cfg.beta_assignment_overlap * overlap_loss
            )

            optimizer.zero_grad()
            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                trainable_params,
                max_norm=1.0,
            )

            optimizer.step()
            scheduler.step()

            global_step += 1

            running_loss += loss.item()
            running_retr_loss += retr_loss.item()
            running_align_loss += align_loss.item()
            running_ot_score += ot_score.item()
            running_div_loss += div_loss.item()
            running_balance_loss += balance_loss.item()
            running_sharpness_loss += sharpness_loss.item()
            running_overlap_loss += overlap_loss.item()
            running_unit_cosine += unit_cosine.item()
            running_effective_rank += effective_rank.item()
            running_centered_unit_cosine += centered_unit_cosine.item()
            running_centered_effective_rank += centered_effective_rank.item()
            running_centered_energy_ratio += centered_energy_ratio.item()
            running_unit_mass_cv += unit_mass_cv.item()
            running_near_inactive_fraction += near_inactive_fraction.item()

            if global_step % cfg.log_interval == 0:
                avg_loss = running_loss / cfg.log_interval
                avg_retr = running_retr_loss / cfg.log_interval
                avg_align = running_align_loss / cfg.log_interval
                avg_ot = running_ot_score / cfg.log_interval
                avg_div = running_div_loss / cfg.log_interval
                avg_balance = running_balance_loss / cfg.log_interval
                avg_sharpness = running_sharpness_loss / cfg.log_interval
                avg_overlap = running_overlap_loss / cfg.log_interval
                avg_unit_cosine = running_unit_cosine / cfg.log_interval
                avg_effective_rank = running_effective_rank / cfg.log_interval
                avg_centered_unit_cosine = (
                    running_centered_unit_cosine / cfg.log_interval
                )
                avg_centered_effective_rank = (
                    running_centered_effective_rank / cfg.log_interval
                )
                avg_centered_energy_ratio = (
                    running_centered_energy_ratio / cfg.log_interval
                )
                avg_unit_mass_cv = running_unit_mass_cv / cfg.log_interval
                avg_near_inactive_fraction = (
                    running_near_inactive_fraction / cfg.log_interval
                )

                pbar.set_postfix({
                    "loss": f"{avg_loss:.4f}",
                    "retr": f"{avg_retr:.4f}",
                    "align": f"{avg_align:.4f}",
                    "ot": f"{avg_ot:.4f}",
                    "div": f"{avg_div:.4f}",
                    "bal": f"{avg_balance:.4f}",
                    "sharp": f"{avg_sharpness:.3f}",
                    "ovlp": f"{avg_overlap:.3f}",
                    "ucos": f"{avg_unit_cosine:.3f}",
                    "erank": f"{avg_effective_rank:.2f}",
                    "cucos": f"{avg_centered_unit_cosine:.3f}",
                    "cerank": f"{avg_centered_effective_rank:.2f}",
                    "cenergy": f"{avg_centered_energy_ratio:.3f}",
                    "mcv": f"{avg_unit_mass_cv:.3f}",
                    "inactive": f"{avg_near_inactive_fraction:.3f}",
                    "scale": f"{out['aux']['logit_scale'].item():.2f}",
                })

                running_loss = 0.0
                running_retr_loss = 0.0
                running_align_loss = 0.0
                running_ot_score = 0.0
                running_div_loss = 0.0
                running_balance_loss = 0.0
                running_sharpness_loss = 0.0
                running_overlap_loss = 0.0
                running_unit_cosine = 0.0
                running_effective_rank = 0.0
                running_centered_unit_cosine = 0.0
                running_centered_effective_rank = 0.0
                running_centered_energy_ratio = 0.0
                running_unit_mass_cv = 0.0
                running_near_inactive_fraction = 0.0

        if (epoch + 1) % cfg.save_interval_epochs == 0:
            save_path = os.path.join(cfg.output_dir, f"epoch_{epoch+1}")
            os.makedirs(save_path, exist_ok=True)

            torch.save(
                {
                    "encoder_state_dict": encoder.state_dict(),
                    "receiver_state_dict": receiver.state_dict(),
                    "config": cfg.__dict__,
                },
                os.path.join(save_path, "pytorch_model.bin")
            )

            processor.save_pretrained(save_path)

            print(f"[Save] checkpoint saved to {save_path}")

if __name__ == "__main__":
    train()