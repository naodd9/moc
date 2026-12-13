#!/usr/bin/env bash
# Launch GPT-2 XL as a Mixture-of-Experts model in Megatron-DeepSpeed.
# Usage: bash run_gpt2xl_moe.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST_HELPER="$SCRIPT_DIR/tools/write_run_manifest.sh"

# -----------------------------
# Environment
# -----------------------------
export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.1}"
export PATH="$CUDA_HOME/bin:${PATH:-/usr/local/bin:/usr/bin:/bin}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"
export NCCL_IB_DISABLE="${NCCL_IB_DISABLE:-1}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
# Pin to the four 24 GiB RTX 3090s; exclude the 16 GiB V100 (GPU 0) and the
# memory-constrained GPU 5. DeepSpeed honors this for --num_gpus.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0,1,2,3}"
export MOC_STRICT_ZERO3=1

# Prefer the naod_env toolchain when available.
if [[ -x /home/naod/miniconda3/envs/naod_env/bin/deepspeed ]]; then
    export PATH="/home/naod/miniconda3/envs/naod_env/bin:$PATH"
fi

command -v deepspeed >/dev/null 2>&1 || { echo "deepspeed not found" >&2; exit 1; }
command -v jq >/dev/null 2>&1 || { echo "jq not found" >&2; exit 1; }

# -----------------------------
# Paths
# -----------------------------
MODEL_PATH="${MODEL_PATH:-/home/shujie/models/gpt2-xl}"
SAVE_DIR="${SAVE_DIR:-./checkpoints/gpt2xl_moe}"
LOG_DIR="${LOG_DIR:-/dev/shm/moc_logs}"
mkdir -p "$SAVE_DIR" "$LOG_DIR"

# -----------------------------
# Parallelism / MoE settings
# -----------------------------
NUM_GPUS="${NUM_GPUS:-4}"
TRAIN_ITERS="${TRAIN_ITERS:-149}"
MASTER_PORT="${MASTER_PORT:-29501}"
NUM_EXPERTS="${NUM_EXPERTS:-8}"
MOE_TOP_K="${MOE_TOP_K:-2}"
MOE_EVERY_N="${MOE_EVERY_N:-2}"
EP_SIZE="${EP_SIZE:-2}"
TP_SIZE="${TP_SIZE:-1}"
PP_SIZE="${PP_SIZE:-1}"
CONFIG_FILE="${CONFIG_FILE:-./ds_config_moc_zero3.json}"

(( NUM_GPUS > 0 )) || { echo "NUM_GPUS must be > 0" >&2; exit 1; }
(( EP_SIZE > 0 && NUM_GPUS % EP_SIZE == 0 )) || {
    echo "EP_SIZE must divide NUM_GPUS" >&2; exit 1; }

RUN_ID="$(date +%Y%m%d_%H%M%S)"
CONSOLE_LOG="$LOG_DIR/console_${RUN_ID}.log"
ZERO_STAGE=$(jq -r '.zero_optimization.stage // empty' "$CONFIG_FILE" 2>/dev/null || true)
DP_SIZE=$((NUM_GPUS / (TP_SIZE * PP_SIZE)))
if [[ "$(jq -r '._moc_status // empty' "$CONFIG_FILE" 2>/dev/null || true)" == "deprecated" ]]; then
    echo "WARNING: $CONFIG_FILE is a deprecated ZeRO-2 fallback; prefer ds_config_moc_zero3.json" >&2
fi
"$MANIFEST_HELPER" "$SAVE_DIR/run_manifest.json" \
    "run_gpt2xl_moe.sh" "$RUN_ID" "$ZERO_STAGE" "$NUM_GPUS" "$EP_SIZE" \
    "$TP_SIZE" "$PP_SIZE" "$DP_SIZE" "true" "$CONFIG_FILE" "disabled"
echo "[run_manifest] zero_stage=${ZERO_STAGE:-unknown} world=$NUM_GPUS dp=$DP_SIZE ep=$EP_SIZE tp=$TP_SIZE pp=$PP_SIZE manifest=$SAVE_DIR/run_manifest.json"

# -----------------------------
# Launch
# -----------------------------
TRAIN_CMD=(
    deepspeed --master_port "$MASTER_PORT"
    train.py
    --deepspeed --deepspeed_config "$CONFIG_FILE"
    --model-path "$MODEL_PATH"
    --n-layer 48
    --n-embd 1600
    --n-head 25
    --n-inner 6400
    --seq-length 64
    --n-positions 64
    --tp-size "$TP_SIZE"
    --pp-size "$PP_SIZE"
    --batch-size 1
    --lr 1e-4
    --num-experts "$NUM_EXPERTS"
    --moe-top-k "$MOE_TOP_K"
    --moe-every-n "$MOE_EVERY_N"
    --aux-loss-weight 0.01
    --capacity-factor 1.25
    --recompute-granularity full
    --recompute-method uniform
    --ep-size "$EP_SIZE"
    --no-pipeline-parallel
    --save-dir "$SAVE_DIR"
    --exp-name gpt2xl_moe
    --seed 42
    --train-iters "$TRAIN_ITERS"
    --no-replay-metadata
    --no-masked-softmax-fusion
    --cpu-optimizer \
    --fp16-optimizer-states \
    --no-gradient-accumulation-fusion
)

printf 'Launching: '; printf '%q ' "${TRAIN_CMD[@]}"; echo
"${TRAIN_CMD[@]}" > "$CONSOLE_LOG" 2>&1
EXIT_CODE=$?
echo "exit=$EXIT_CODE save_dir=$SAVE_DIR log=$CONSOLE_LOG"

# -----------------------------
# Post-run: convert log to CSV
# -----------------------------
if [[ -x /home/naod/miniconda3/envs/naod_env/bin/python ]]; then
    /home/naod/miniconda3/envs/naod_env/bin/python \
        tools/log_to_csv.py "$CONSOLE_LOG" "$LOG_DIR" || true
fi

exit "$EXIT_CODE"
