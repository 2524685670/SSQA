#!/usr/bin/env bash
# Clean-caption retrain + evaluation chain (2026-11-10).
#
# Fixes in this chain relative to the 2026-09 runs:
#   * Flickr30k-Entities markup ([/EN#<id>/<type> ...]) is stripped from captions.
#   * CLIP BOS is never used as an aggregator token; short captions reuse seeds.
#   * SimVQ basis is frozen (k-means init); only the linear map is trained.
#
# Usage:
#   CUDA_VISIBLE_DEVICES=<free gpu> ./scripts/run_clean_v3.sh all
#   ./scripts/run_clean_v3.sh encoder encode_eval
#   ./scripts/run_clean_v3.sh rvq rvq_eval labels importance anchor grid
#
# Every stage writes console output to artifacts/logs/pipeline_v3/<stage>.log
# and keeps going only if the previous stage succeeded. Re-running a finished
# training stage fails on purpose (non-empty output dir) instead of overwriting.
set -euo pipefail

cd "$(dirname "$0")/.."
PY=${PY:-python}
LOGDIR=artifacts/logs/pipeline_v3
mkdir -p "$LOGDIR"

ENC=clip_semantic_unit_ckpt_clean_v3
RVQ=rvq_simvq_ckpt_clean_v3
LABELS=importance_labels_v3_clean
IMP=importance_ckpt_v3_clean
ANCHOR=global_anchor_ckpt_v3

run_stage() {
  local name=$1; shift
  echo "=== [$(date '+%F %T')] $name"
  "$@" 2>&1 | tee -a "$LOGDIR/$name.log"
  echo "=== [$(date '+%F %T')] $name rc=0"
}

stage_encoder() {
  run_stage encoder "$PY" -u scripts/train.py \
    --output-dir "$ENC" --epochs 20 --batch-size 64
}

stage_encode_eval() {
  run_stage encode_eval "$PY" -u scripts/eval_head_ablation.py \
    --checkpoint "$ENC/best" \
    --output-json artifacts/evaluations/encoder/test_retrieval_v3_clean.json
}

stage_rvq() {
  run_stage rvq "$PY" -u scripts/train_rvq_simvq.py \
    --checkpoint "$ENC/best" --output-dir "$RVQ" \
    --epochs 20 --batch-size 64
}

stage_rvq_eval() {
  run_stage rvq_eval "$PY" -u scripts/eval_rvq_simvq.py \
    --encoder-checkpoint "$ENC/best" --rvq-checkpoint "$RVQ/best" \
    --stage-sweep \
    --output-json artifacts/evaluations/rvq/test_stage_sweep_v3_clean.json
}

stage_labels() {
  run_stage labels "$PY" -u scripts/build_counterfactual_labels.py \
    --encoder-checkpoint "$ENC/best" --rvq-checkpoint "$RVQ/best" \
    --output-dir "$LABELS" \
    --max-samples 100000 --states-per-sample 2 \
    --batch-size 32 --action-batch-size 128 --shard-size 512
}

stage_importance() {
  run_stage importance_train "$PY" -u scripts/train_counterfactual_importance.py \
    --labels-dir "$LABELS" --output-dir "$IMP" \
    --epochs 16 --batch-size 64
  run_stage importance_eval "$PY" -u scripts/eval_counterfactual_importance.py \
    --checkpoint "$IMP/best" --labels-dir "$LABELS" \
    --output artifacts/evaluations/importance/importance_eval_v3_clean.json \
    --batch-size 64
  run_stage allocation_eval "$PY" -u scripts/eval_importance_allocation.py \
    --checkpoint "$IMP/best" --budget-ratios 0.25,0.50,0.75 \
    --batch-size 40 --max-batches 0 \
    --output artifacts/evaluations/importance/allocation_eval_v3_clean.json
  run_stage full_pool "$PY" -u scripts/eval_importance_full_retrieval.py \
    --checkpoint "$IMP/best" --budget-ratios 0.25,0.50,0.75 \
    --policies predicted,uniform,attention,random --ks 1,5,10 \
    --batch-size 40 --image-chunk-size 64 --text-chunk-size 512 \
    --output artifacts/evaluations/importance/full_pool_retrieval_v3_clean.json
}

stage_anchor() {
  run_stage global_anchor "$PY" -u scripts/train_global_anchor.py \
    --encoder-checkpoint "$ENC/best" --rvq-checkpoint "$RVQ/best" \
    --output-dir "$ANCHOR" --stages 16 --epochs 12 --batch-size 64 --lr 2e-5
}

stage_grid() {
  run_stage protected_grid "$PY" -u scripts/eval_protected_transmission.py \
    --checkpoint "$IMP/best" --anchor-checkpoint "$ANCHOR/best" \
    --bit-budgets 1024,1536,2048,2560,3072 \
    --snrs 10,20 --iid-losses 0,0.3 --realizations 10 \
    --policies predicted,uniform,attention,random,predicted_no_uep \
    --resume \
    --output artifacts/transmission/protected_rate_sweep_v3_clean.json
}

stages=${*:-all}
for stage in $stages; do
  if [ "$stage" = all ]; then
    stage_encoder; stage_encode_eval; stage_rvq; stage_rvq_eval; stage_labels
    stage_importance; stage_anchor; stage_grid
  else
    "stage_$stage"
  fi
done
