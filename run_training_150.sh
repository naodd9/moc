#!/usr/bin/env bash
# Production-ready MoE/MoC training launcher (150 iterations)
set -euo pipefail

CONFIG="${1:-config_moc_150.json}"

# Prefer the naod_env toolchain when available.
if [[ -x /home/naod/miniconda3/envs/naod_env/bin/deepspeed ]]; then
  export PATH="/home/naod/miniconda3/envs/naod_env/bin:$PATH"
fi
[[ -f "$CONFIG" ]] || { echo "config not found: $CONFIG" >&2; exit 1; }
command -v jq >/dev/null 2>&1 || { echo "jq is required" >&2; exit 1; }
command -v deepspeed >/dev/null 2>&1 || { echo "deepspeed is required" >&2; exit 1; }

EFFECTIVE="$CONFIG"
get()  { jq -r "$1 // empty" "$EFFECTIVE"; }
getn() { local v; v=$(jq -r "$1 // empty" "$EFFECTIVE"); echo "${v:-${2:-}}"; }

MODELS_FILE=$(get '.paths.models_file // empty')
MODEL_PROFILE=$(get '.model_profile // empty')
if [[ -n "$MODEL_PROFILE" && -n "$MODELS_FILE" && -f "$MODELS_FILE" ]]; then
  EFFECTIVE=$(mktemp)
  trap 'rm -f "$EFFECTIVE"' EXIT
  jq --arg p "$MODEL_PROFILE" --slurpfile models "$MODELS_FILE" \
     'if $p != "" then .model = $models[0][$p] else . end' "$CONFIG" > "$EFFECTIVE"
fi

export CUDA_HOME="${CUDA_HOME:-/usr/local/cuda-12.1}"
export PATH="$CUDA_HOME/bin:$PATH"
export LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export TORCH_CUDA_ARCH_LIST="${TORCH_CUDA_ARCH_LIST:-8.6}"
export NCCL_IB_DISABLE=1
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-4}"

NUM_GPUS=$(getn '.parallelism.num_gpus' '2')
(( NUM_GPUS > 0 )) || { echo "NUM_GPUS must be > 0" >&2; exit 1; }
MASTER_PORT=$(getn '.parallelism.master_port' '29501')
SAVE_DIR=$(getn '.paths.save_dir' './checkpoints/moc_150')
LOG_DIR=$(getn '.paths.log_dir' '/dev/shm/moc_logs')
mkdir -p "$SAVE_DIR" "$LOG_DIR"
RUN_ID="$(date +%Y%m%d_%H%M%S)"
CONSOLE_LOG="$LOG_DIR/console_${RUN_ID}.log"

export MOC_ENABLE=true MOC_TWO_LEVEL=true MOC_ASYNC=true
export MOC_K_SNAPSHOT=1 MOC_K_PERSIST=1
export MOC_SHARDING_STRATEGY=ee_an MOC_SELECTION=sequential
export MOC_PLT_THRESHOLD=0.0375
export MOC_SHM_ROOT="${MOC_SHM_ROOT:-/dev/shm/moc_150}"

TRAIN_CMD=(
  deepspeed --num_gpus "$NUM_GPUS" --master_port "$MASTER_PORT"
  train.py
  --deepspeed --deepspeed_config ./ds_config_moc_zero2.json
  --dataset wikitext-103
  --moe-size tiny
  --seq-length 256
  --lr 0.0005
  --ep-size 2
  --num-experts 4
  --moe-top-k 2
  --batch-size 1
  --gradient-accumulation-steps 1
  --steps-per-run 150
  --base-freq 50
  --max-dfs-keep 5
  --save-dir "$SAVE_DIR"
  --exp-name moc_150_run
  --seed 42
  --no-replay-metadata
  --moc-enable
  --moc-ksnapshot 1
  --moc-kpersist 1
  --moc-sharding-strategy ee_an
  --moc-selection sequential
  --moc-plt-threshold 0.0375
  --moc-two-level
  --moc-async
  --no-masked-softmax-fusion
  --no-gradient-accumulation-fusion
  --n-layer 4
  --n-embd 128
  --n-head 4
  --n-inner 256
  --n-positions 512
  --dense-ffn 256
  --expert-ffn 256
  --activation-function gelu
  --capacity-factor 1.25
)

printf 'Launching: '; printf '%q ' "${TRAIN_CMD[@]}"; echo
"${TRAIN_CMD[@]}" > "$CONSOLE_LOG" 2>&1
EXIT_CODE=$?
echo "exit=$EXIT_CODE save_dir=$SAVE_DIR log=$CONSOLE_LOG"
if [[ -x /home/naod/miniconda3/envs/naod_env/bin/python ]]; then
    /home/naod/miniconda3/envs/naod_env/bin/python tools/log_to_csv.py "$CONSOLE_LOG" "$LOG_DIR" || true
fi
exit "$EXIT_CODE"
EOF
chmod +x /home/naod/moc/run_training_150.sh
echo created