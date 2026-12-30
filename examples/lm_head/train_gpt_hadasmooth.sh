#!/usr/bin/env bash
# Clean official Megatron-LM (core_r0.17.0 / v0.17.2) launch template for HadaSmooth
# and the controlled LM-head causal ablations from:
#   "Incoherent Feedback: Eliminating Massive Activations at Softmax Boundaries"
#
# Usage (example single-node 8-GPU run):
#   MEGATRON_ARCHIVE_PATH=/path/to/Megatron-LM \
#   DATA_PATH=/path/to/indexed_dataset_prefix \
#   TOKENIZER_MODEL=/path/to/tokenizer \
#   SAVE_DIR=/path/to/checkpoints/hadasmooth \
#   ARM=hadasmooth \
#   bash examples/lm_head/train_gpt_hadasmooth.sh
#
# Supported ARM values:
#   baseline                Standard untied bias-free LM head (baseline)
#   hadasmooth              LM-head basis rotation: --hadamard-lm-head --hadamard-transform-impl fast_triton
#   hadasmooth_freezefinaln LM-head rotation + --freeze-final-layernorm (gamma == 1)
#   detach                  Stop-grad mean head: --lm-head-hidden-detach (covariance gradient only)
#   idh                     Stop-grad mean + bias: --lm-head-intercept-decoupled --lm-head-vocab-bias
#   frozenhead_rand         Frozen random head control: --freeze-lm-head random (W ~ N(0, 1/d), gamma == 1)

set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
MEGATRON_DIR="${MEGATRON_ARCHIVE_PATH:-}"
if [[ "${DRY_RUN:-0}" != "1" && -z "${MEGATRON_DIR}" ]]; then
  echo "ERROR: set MEGATRON_ARCHIVE_PATH to your Megatron-LM v0.17.2 checkout (or use DRY_RUN=1)." >&2
  exit 1
fi
PRETRAIN_ENTRY="${MEGATRON_DIR:-<MEGATRON_ARCHIVE_PATH>}/pretrain_gpt.py"
ARM="${ARM:-hadasmooth}"
HADAMARD_IMPL="${HADAMARD_IMPL:-fast_triton}"   # dense | fast | fast_triton (auto-falls back to fast on pure 2^k, multi-Paley, or dense_order > 64)
OPTIMIZER="${OPTIMIZER:-dist_muon}"             # official Megatron-LM v0.17.2: dist_muon | muon | adam
ENABLE_ACT_MONITOR="${ENABLE_ACT_MONITOR:-1}"
ENABLE_GRAD_MONITOR="${ENABLE_GRAD_MONITOR:-0}"
GRAD_MONITOR_COUNTS="${GRAD_MONITOR_COUNTS:-}"  # optional path to int64[vocab] .counts.npy

GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
NUM_NODES="${NUM_NODES:-1}"
NODE_RANK="${NODE_RANK:-0}"
MASTER_ADDR="${MASTER_ADDR:-127.0.0.1}"
MASTER_PORT="${MASTER_PORT:-6000}"

DATA_PATH="${DATA_PATH:?Set DATA_PATH to your Megatron indexed dataset prefix}"
TOKENIZER_MODEL="${TOKENIZER_MODEL:?Set TOKENIZER_MODEL to your tokenizer path/name}"
SAVE_DIR="${SAVE_DIR:-${REPO_ROOT}/checkpoints/${ARM}}"
TB_DIR="${TB_DIR:-${SAVE_DIR}/tensorboard}"

# Arm-specific flags
ARM_ARGS=()
case "${ARM}" in
  baseline)
    ;;
  hadasmooth)
    ARM_ARGS+=(--hadamard-lm-head --hadamard-transform-impl "${HADAMARD_IMPL}")
    ;;
  hadasmooth_freezefinaln)
    ARM_ARGS+=(--hadamard-lm-head --hadamard-transform-impl "${HADAMARD_IMPL}" --freeze-final-layernorm)
    ;;
  detach)
    ARM_ARGS+=(--lm-head-hidden-detach)
    ;;
  idh)
    ARM_ARGS+=(--lm-head-intercept-decoupled --lm-head-vocab-bias)
    ;;
  frozenhead_rand)
    ARM_ARGS+=(--freeze-lm-head random)
    ;;
  *)
    echo "ERROR: unknown ARM=${ARM}" >&2
    exit 1
    ;;
esac

OPT_DIST_ARGS=()
case "${OPTIMIZER}" in
  dist_muon)
    # Official Megatron-LM v0.17.2 dist_muon uses LayerWiseDistributedOptimizer (no --use-distributed-optimizer)
    OPT_DIST_ARGS+=(--overlap-grad-reduce --overlap-param-gather)
    ;;
  muon)
    ;;
  adam)
    OPT_DIST_ARGS+=(--use-distributed-optimizer --overlap-grad-reduce --overlap-param-gather)
    ;;
  *)
    echo "ERROR: unknown OPTIMIZER=${OPTIMIZER} (expected dist_muon|muon|adam)" >&2
    exit 1
    ;;
esac

MONITOR_ARGS=()
if [[ "${ENABLE_ACT_MONITOR}" == "1" ]]; then
  MONITOR_ARGS+=(--activation-stats-monitor --activation-stats-interval 100)
fi
if [[ "${ENABLE_GRAD_MONITOR}" == "1" ]]; then
  MONITOR_ARGS+=(--lm-head-grad-monitor --lm-head-grad-monitor-interval 50 --lm-head-grad-monitor-microbatches 8)
  if [[ -n "${GRAD_MONITOR_COUNTS}" ]]; then
    MONITOR_ARGS+=(--lm-head-grad-monitor-counts "${GRAD_MONITOR_COUNTS}")
  fi
fi

CMD=(
  torchrun
  --nproc_per_node="${GPUS_PER_NODE}"
  --nnodes="${NUM_NODES}"
  --node_rank="${NODE_RANK}"
  --master_addr="${MASTER_ADDR}"
  --master_port="${MASTER_PORT}"
  "${PRETRAIN_ENTRY}"
  # Model architecture (hidden_size=1280 => exact H_1280 = H_20 (x) H_64 for fast_triton)
  --num-layers 24
  --hidden-size 1280
  --ffn-hidden-size 5120
  --num-attention-heads 16
  --seq-length 4096
  --max-position-embeddings 4096
  --position-embedding-type rope
  --normalization RMSNorm
  --norm-epsilon 1e-6
  --swiglu
  --disable-bias-linear
  --untie-embeddings-and-output-weights
  --qk-layernorm
  # Optimizer & schedule
  --optimizer "${OPTIMIZER}"
  --lr 5.9e-4
  --min-lr 5.9e-5
  --lr-warmup-iters 2000
  --lr-decay-style cosine
  --train-iters 16000
  --weight-decay 0.1
  --adam-beta1 0.9
  --adam-beta2 0.95
  --clip-grad 1.0
  # Batch & parallelism
  --micro-batch-size 4
  --global-batch-size 256
  --tensor-model-parallel-size 1
  --pipeline-model-parallel-size 1
  --bf16
  "${OPT_DIST_ARGS[@]}"
  --cross-entropy-loss-fusion
  --cross-entropy-fusion-impl native
  # Data & logging
  --data-path "${DATA_PATH}"
  --tokenizer-type HuggingFaceTokenizer
  --tokenizer-model "${TOKENIZER_MODEL}"
  --split 99,1,0
  --save "${SAVE_DIR}"
  --load "${SAVE_DIR}"
  --tensorboard-dir "${TB_DIR}"
  --save-interval 2000
  --eval-interval 200
  --eval-iters 32
  --log-interval 10
  "${ARM_ARGS[@]}"
  "${MONITOR_ARGS[@]}"
)

if [[ "${DRY_RUN:-0}" == "1" ]]; then
  printf 'DRY_RUN:'
  printf ' %q' "${CMD[@]}"
  printf '\n'
  exit 0
fi

mkdir -p "${SAVE_DIR}" "${TB_DIR}"
exec "${CMD[@]}"
