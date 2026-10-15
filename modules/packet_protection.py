"""V2: atomic global anchors, explicit packet repetition and prefix-aware UEP.

Each copy experiences independent block-Rayleigh fading and network erasure.
No assumed FEC coding gain is used. CRC detection is ideal. The charged frame
manifest and NACK control are assumed reliable; data packets are simulated.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from functools import lru_cache
from typing import Optional

import torch

from channels.rayleigh_packet_channel import RayleighPacketErasureChannel
from modules.counterfactual_importance import decode_prefix_vectors, gather_next_stage_vectors


@dataclass(frozen=True)
class ProtectionProfile:
    name: str
    copies: int

    def __post_init__(self):
        if self.copies < 1:
            raise ValueError("copies must be positive")


PROFILES = (ProtectionProfile("single", 1), ProtectionProfile("repeat2", 2), ProtectionProfile("repeat3", 3))
MAX_COPIES = 3
PROTOCOL_VERSION = "atomic_anchor_prefix_uep_v2"


def packet_bits(codebook_size, profile=PROFILES[0], header_bits=16, crc_bits=16, symbols=1):
    if codebook_size <= 1 or header_bits < 0 or crc_bits < 0 or symbols < 1:
        raise ValueError("invalid packet parameters")
    return (symbols * (codebook_size - 1).bit_length() + header_bits + crc_bits) * profile.copies


def manifest_bits(num_units, num_stages):
    if num_units < 1 or num_stages < 1:
        raise ValueError("invalid manifest shape")
    # Two charged control copies; reliable delivery is an explicit assumption.
    return 2 * (32 + num_units * math.ceil(math.log2(num_stages + 1)))


@lru_cache(maxsize=256)
def packet_error_rate(snr_db, profile, codebook_size, iid_loss=0.0,
                      header_bits=16, crc_bits=16, symbols=1):
    if not math.isfinite(snr_db) or not 0 <= iid_loss <= 1:
        raise ValueError("invalid channel condition")
    packet_bits(codebook_size, profile, header_bits, crc_bits, symbols)
    channel = RayleighPacketErasureChannel(
        snr_db, symbols * (codebook_size - 1).bit_length(), header_bits, crc_bits,
    )
    one_attempt = iid_loss + (1 - iid_loss) * channel.average_residual_packet_error_probability()
    return one_attempt ** profile.copies


def prefix_mask(counts, stages):
    return torch.arange(stages, device=counts.device).view(1, 1, -1) < counts[..., None]


def prefix_upgrade_gain(values, profiles, success):
    """Expected utility change of another copy, including dependent stages.

    V = sum_s value_s * product_{j<=s} P(receive_j). Protecting stage j
    changes every term at/after j. Values are surrogate ranking weights,
    not calibrated task losses.
    """
    sent = profiles >= 0
    probability = success[profiles.clamp_min(0)]
    probability = torch.where(sent, probability, torch.ones_like(probability))
    prefix_success = probability.cumprod(-1)
    delivered = values * prefix_success * sent
    downstream = delivered.flip(-1).cumsum(-1).flip(-1)
    next_success = success[(profiles + 1).clamp(0, len(success) - 1)]
    gain = downstream * (next_success - probability) / probability.clamp_min(1e-12)
    return gain.masked_fill(~sent | (profiles >= len(success) - 1), 0), prefix_success


@torch.no_grad()
def plan_packets(policy, predictor, units, partner_units, global_feature, partner_global,
                 stage_vectors, partner_stage_vectors, attention, anchor_stages,
                 anchor_codebook_size, local_codebook_size, bit_budget, snr_db,
                 iid_loss=0.0, modality="image", generator=None, anchor_copies=3,
                 stop_threshold=0.0, add_threshold=None, protect_threshold=None):
    """Gate each action family, then greedily choose by raw utility/bit.

    A rejected family does not stop the other family. Recompute both gates
    after every executed action; latch STOP only when neither has an eligible
    action. Equal thresholds reproduce the shared-threshold scheduler.
    """
    if policy not in {"predicted", "predicted_no_uep", "uniform", "attention", "random"}:
        raise ValueError("unknown allocation policy")
    if not math.isfinite(stop_threshold) or stop_threshold < 0:
        raise ValueError("stop_threshold must be finite and nonnegative")
    if (add_threshold is None) != (protect_threshold is None):
        raise ValueError("supply both add_threshold and protect_threshold")
    if add_threshold is not None and stop_threshold != 0:
        raise ValueError("shared and separate thresholds cannot be combined")
    add_threshold = stop_threshold if add_threshold is None else add_threshold
    protect_threshold = stop_threshold if protect_threshold is None else protect_threshold
    if any(not math.isfinite(v) or v < 0 for v in (add_threshold, protect_threshold)):
        raise ValueError("action thresholds must be finite and nonnegative")
    if modality not in {"image", "text"} or not 1 <= anchor_copies <= MAX_COPIES:
        raise ValueError("invalid modality or anchor repetition")
    if units.ndim != 3 or stage_vectors.shape[:2] != units.shape[:2]:
        raise ValueError("units/stage_vectors shape mismatch")
    batch, num_units = units.shape[:2]
    stages = stage_vectors.size(2)
    if stages != predictor.num_stages:
        raise ValueError("importance and local RVQ stage counts differ")
    local_cost = packet_bits(local_codebook_size)
    anchor_cost = packet_bits(anchor_codebook_size, ProtectionProfile("anchor", anchor_copies), symbols=anchor_stages)
    control = manifest_bits(num_units, stages)
    fixed = anchor_cost + control
    if int(bit_budget) != bit_budget or bit_budget < fixed + num_units * local_cost:
        raise ValueError(f"bit budget must cover anchor, manifest and base stages: >= {fixed + num_units * local_cost}")
    counts = torch.ones(batch, num_units, dtype=torch.long, device=units.device)
    profiles = torch.full((batch, num_units, stages), -1, dtype=torch.long, device=units.device)
    profiles[:, :, 0] = 0
    spent = torch.full((batch,), fixed + num_units * local_cost, dtype=torch.long, device=units.device)
    values = units.new_zeros(batch, num_units, stages)
    success = units.new_tensor([1 - packet_error_rate(snr_db, p, local_codebook_size, iid_loss) for p in PROFILES])
    generator = generator or torch.Generator(device=units.device).manual_seed(0)
    random_weights = torch.rand(counts.shape, device=units.device, generator=generator)
    rows = torch.arange(batch, device=units.device)
    partner_counts = torch.ones(partner_units.shape[:2], dtype=torch.long, device=units.device)
    partner_current = decode_prefix_vectors(partner_stage_vectors, partner_counts)
    stopped = torch.zeros(batch, dtype=torch.bool, device=units.device)
    stop_gain = units.new_zeros(batch)
    # Diagnostics describe the best action available at the stopping state,
    # not a counterfactual estimate of what all later actions would have done.
    stop_action = torch.full((batch,), -1, dtype=torch.long, device=units.device)
    stop_stage = torch.zeros(batch, dtype=torch.long, device=units.device)
    stop_add_gain = units.new_full((batch,), -torch.inf)
    stop_protect_gain = units.new_full((batch,), -torch.inf)
    fallback_add = torch.zeros(batch, dtype=torch.long, device=units.device)
    fallback_protect = torch.zeros_like(fallback_add)
    for action_round in range(num_units * stages * MAX_COPIES):
        if policy.startswith("predicted"):
            # Match the V3 training context defaults. Its budget/channel
            # inputs were not trained on repetition-bit budgets.
            prediction = predictor(
                units, partner_units, global_feature, partner_global, modality, counts,
                partner_stage_counts=partner_counts,
                current_units=decode_prefix_vectors(stage_vectors, counts),
                next_stage_vectors=gather_next_stage_vectors(stage_vectors, counts),
                partner_current_units=partner_current,
            )
            gain = prediction["task_gain"]
            # Drop logits are rank-trained; their common offset is arbitrary.
            base = prediction["drop_logits"].softmax(-1) * num_units
        else:
            if policy == "uniform":
                base = torch.ones_like(attention)
            elif policy == "attention":
                base = attention.clamp_min(0) / attention.mean(-1, keepdim=True).clamp_min(1e-8)
            else:
                base = random_weights / random_weights.mean(-1, keepdim=True).clamp_min(1e-8)
            gain = base / (counts.float() + 1)
        if action_round == 0:
            values[:, :, 0] = base
        upgrade, prefix_success = prefix_upgrade_gain(values, profiles, success)
        current_success = prefix_success.gather(-1, (counts - 1).unsqueeze(-1)).squeeze(-1)
        additions = gain * current_success * success[0] / local_cost
        additions = additions.masked_fill(counts >= stages, -torch.inf)
        upgrade = (upgrade / local_cost).masked_fill((profiles < 0) | (profiles >= MAX_COPIES - 1), -torch.inf)
        if policy == "predicted_no_uep":
            upgrade.fill_(-torch.inf)
        candidates = torch.cat((additions, upgrade.flatten(1)), 1)
        best_value, raw_action = candidates.max(1)
        feasible = (spent + local_cost <= bit_budget) & torch.isfinite(best_value) & ~stopped
        eligible_candidates = torch.cat((
            additions.masked_fill(additions <= add_threshold, -torch.inf),
            upgrade.masked_fill(upgrade <= protect_threshold, -torch.inf).flatten(1),
        ), 1)
        eligible_value, action = eligible_candidates.max(1)
        # Equality is rejected; STOP only wins when both families fail.
        stop_now = feasible & ~torch.isfinite(eligible_value)
        stop_gain[stop_now] = best_value[stop_now]
        stop_action[stop_now] = (raw_action[stop_now] >= num_units).long()
        stop_add = stop_now & (raw_action < num_units)
        stop_repeat = stop_now & (raw_action >= num_units)
        stop_stage[stop_add] = counts[rows[stop_add], raw_action[stop_add]] + 1
        stop_stage[stop_repeat] = (raw_action[stop_repeat] - num_units) % stages + 1
        stop_add_gain[stop_now] = additions.max(1).values[stop_now]
        stop_protect_gain[stop_now] = upgrade.flatten(1).max(1).values[stop_now]
        stopped |= stop_now
        active = feasible & ~stop_now
        fallback_add += (active & (raw_action >= num_units) & (action < num_units)).long()
        fallback_protect += (active & (raw_action < num_units) & (action >= num_units)).long()
        if not bool(active.any()):
            break
        adding = active & (action < num_units)
        rr, uu = rows[adding], action[adding]
        ss = counts[rr, uu]
        profiles[rr, uu, ss] = 0
        values[rr, uu, ss] = gain[rr, uu]
        counts[rr, uu] += 1
        upgrading = active & ~adding
        rr = rows[upgrading]
        flat = action[upgrading] - num_units
        profiles[rr, flat // stages, flat % stages] += 1
        spent[active] += local_cost
    expected = fixed + ((profiles + 1).clamp_min(0).sum((1, 2)) * local_cost)
    if not torch.equal(expected, spent) or bool((spent > bit_budget).any()):
        raise RuntimeError("invalid plan bit accounting")
    if not torch.equal(profiles >= 0, prefix_mask(counts, stages)):
        raise RuntimeError("plan violated RVQ prefix")
    eligible = profiles >= 1
    eligible[:, :, 0] = True
    return {"counts": counts, "profiles": profiles, "selected_gain": values,
            "retry_eligible": eligible, "planned_bits": spent,
            "bit_limit": torch.full_like(spent, int(bit_budget)),
            "anchor_bits": anchor_cost, "fixed_anchor_bits": fixed,
            "manifest_bits": control, "anchor_copies": anchor_copies,
            "stopped": stopped, "stop_gain_per_bit": stop_gain,
            "stop_action": stop_action, "stop_stage": stop_stage,
            "stop_add_gain_per_bit": stop_add_gain,
            "stop_protect_gain_per_bit": stop_protect_gain,
            "fallback_add_actions": fallback_add,
            "fallback_protect_actions": fallback_protect,
            "unused_bits": int(bit_budget) - spent,
            "threshold_reserved_bits": (int(bit_budget) - spent) * stopped}


@torch.no_grad()
def transmit_packets(anchor_indices, local_indices, local_profiles, codebook_size_anchor,
                     codebook_size_local, snr_db, iid_loss, generator=None,
                     max_retransmissions=0, retry_budget_bits=0,
                     local_retry_priority=None, local_retry_eligible=None,
                     anchor_copies=3, uniforms: Optional[torch.Tensor] = None):
    """Transmit atomic anchor and RVQ packets with independent charged copies.

    uniforms: [batch, MAX_COPIES+1, 2, 1+units*stages]. Object-addressed draws
    are reusable across policies, batch sizes, and protection choices.
    The last slot is reserved for one feedback-driven retry.
    """
    if anchor_indices.ndim != 3 or anchor_indices.size(1) != 1 or local_indices.ndim != 3:
        raise ValueError("invalid anchor/local index shape")
    if local_indices.shape != local_profiles.shape or anchor_indices.size(0) != local_indices.size(0):
        raise ValueError("packet shapes differ")
    if not math.isfinite(snr_db) or not 0 <= iid_loss <= 1 or not 1 <= anchor_copies <= MAX_COPIES:
        raise ValueError("invalid channel/repetition configuration")
    if bool(((local_profiles < -1) | (local_profiles >= MAX_COPIES)).any()):
        raise ValueError("invalid protection profile")
    sent_local = local_profiles >= 0
    if bool((sent_local[:, :, 1:] & ~sent_local[:, :, :-1]).any()):
        raise ValueError("sent local packets must form RVQ prefixes")
    if max_retransmissions not in (0, 1) or retry_budget_bits < 0:
        raise ValueError("invalid retry configuration")
    for tensor in (local_retry_priority, local_retry_eligible):
        if tensor is not None and tensor.shape != local_indices.shape:
            raise ValueError("retry metadata shape mismatch")
    batch, units, stages = local_indices.shape
    device = local_indices.device
    packet_count = 1 + units * stages
    shape = (batch, MAX_COPIES + 1, 2, packet_count)
    if uniforms is None:
        uniforms = torch.rand(shape, device=device, generator=generator)
    if tuple(uniforms.shape) != shape or not bool(torch.isfinite(uniforms).all()) or bool(((uniforms < 0) | (uniforms >= 1)).any()):
        raise ValueError(f"uniforms must lie in [0,1) with shape {shape}")
    uniforms = uniforms.to(device)
    anchor_payload = anchor_indices.size(2) * (codebook_size_anchor - 1).bit_length()
    local_payload = (codebook_size_local - 1).bit_length()
    anchor_channel = RayleighPacketErasureChannel(snr_db, anchor_payload)
    local_channel = RayleighPacketErasureChannel(snr_db, local_payload)
    fading = -torch.log(uniforms[:, :, 0].clamp_min(1e-7))
    conditional = torch.cat((
        anchor_channel.conditional_packet_error_probability(fading[:, :, :1]),
        local_channel.conditional_packet_error_probability(fading[:, :, 1:]),
    ), -1)
    success = uniforms[:, :, 1] >= iid_loss + (1 - iid_loss) * conditional
    copies = torch.cat((torch.full((batch, 1), anchor_copies, device=device, dtype=torch.long),
                        (local_profiles + 1).flatten(1)), 1)
    sent = copies > 0
    received = (success[:, :MAX_COPIES] &
                (torch.arange(MAX_COPIES, device=device)[None, :, None] < copies[:, None])).any(1)
    raw_received = received.clone()
    costs = torch.full((packet_count,), local_payload + 32, device=device, dtype=torch.long)
    costs[0] = anchor_payload + 32
    initial_bits = (copies * costs).sum(1)
    retry_bits = torch.zeros(batch, device=device, dtype=torch.long)
    feedback_bits = torch.zeros_like(retry_bits)
    retry_count = torch.zeros_like(retry_bits)
    eligible = sent.clone()
    if local_retry_eligible is not None:
        eligible[:, 1:] &= local_retry_eligible.flatten(1)
    priority = torch.zeros(batch, packet_count, device=device)
    priority[:, 0] = torch.inf
    if local_retry_priority is not None:
        priority[:, 1:] = local_retry_priority.flatten(1)
    else:
        priority[:, 1:] = -torch.arange(stages, device=device).expand(units, -1).flatten()
    if max_retransmissions and retry_budget_bits:
        attempted = torch.zeros_like(sent)
        for _ in range(packet_count):
            local_received = received[:, 1:].reshape(batch, units, stages)
            prerequisites = torch.cat((torch.ones(batch, units, 1, device=device, dtype=torch.bool),
                                       local_received[:, :, :-1].cumprod(-1).bool()), -1)
            actionable = eligible & ~received & ~attempted
            actionable[:, 1:] &= prerequisites.flatten(1)
            actionable &= retry_bits[:, None] + costs + 32 <= retry_budget_bits
            active = actionable.any(1)
            if not bool(active.any()):
                break
            choices = priority.masked_fill(~actionable, -torch.inf).argmax(1)
            rows = torch.arange(batch, device=device)[active]
            picked = choices[active]
            attempted[rows, picked] = True
            retry_bits[rows] += costs[picked] + 32
            feedback_bits[rows] += 32
            retry_count[rows] += 1
            received[rows, picked] = success[rows, MAX_COPIES, picked]
    anchor_ok = received[:, :1, None].expand_as(anchor_indices)
    local_ok = received[:, 1:].reshape_as(local_indices)
    usable_local = local_ok.cumprod(-1).bool()
    usable = torch.cat((received[:, :1], usable_local.flatten(1)), 1)
    return {
        "anchor_indices": anchor_indices.masked_fill(~anchor_ok, 0),
        "local_indices": local_indices.masked_fill(~usable_local, 0),
        "anchor_received_mask": anchor_ok, "anchor_usable_mask": anchor_ok,
        "local_received_mask": local_ok, "local_usable_mask": usable_local,
        "initial_bits": initial_bits, "retry_bits": retry_bits,
        "feedback_bits": feedback_bits, "retry_count": retry_count,
        "physical_copies": copies.sum(1) + retry_count,
        "sent_packets": sent.sum(1), "received_packets": received.sum(1),
        "usable_packets": usable.sum(1),
        "initial_erased_packets": (sent & ~raw_received).sum(1),
        "erased_packets": (sent & ~received).sum(1),
        "payload_bits_delivered": received[:, 0].long() * anchor_payload + local_ok.sum((1, 2)) * local_payload,
        "usable_payload_bits": received[:, 0].long() * anchor_payload + usable_local.sum((1, 2)) * local_payload,
    }
