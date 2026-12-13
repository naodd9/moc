#!/usr/bin/env bash
# Generic MoE training runner driven by one JSON config.
# Usage: ./run_training.sh <config.json>
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MANIFEST_HELPER="$SCRIPT_DIR/tools/write_run_manifest.sh"

# ---- resolve config -------------------------------------------------------
CONFIG="${1:?Usage: $0 <config.json>}"
[[ -f "$CONFIG" ]] || { echo "config not found: $CONFIG" >&2; exit 1; }
command -v jq >/dev/null 2>&1 || { echo "jq is required" >&2; exit 1; }

# ---- helpers -------------------------------------------------------------
EFFECTIVE="$CONFIG"
get()  { jq -r "$1 // empty" "$EFFECTIVE"; }
getn() { local v; v=$(jq -r "$1 // empty" "$EFFECTIVE"); echo "${v:-${2:-}}"; }
getb() { jq -r "$1 // false" "$EFFECTIVE"; }

# ---- merge model profile into effective config ----------------------------
MODELS_FILE=$(get '.paths.models_file? // empty')
MODEL_PROFILE=$(get '.model_profile // empty')
if [[ -n "$MODEL_PROFILE" && -n "$MODELS_FILE" && -f "$MODELS_FILE" ]]; then
  EFFECTIVE=$(mktemp)
  jq --arg p "$MODEL_PROFILE" --slurpfile models "$MODELS_FILE" \
     'if $p != "" then .model = $models[0][$p] else . end' "$CONFIG" > "$EFFECTIVE"
  trap 'rm -f "$EFFECTIVE"' EXIT
else
  EFFECTIVE="$CONFIG"
  trap 'rm -f' EXIT
fi

# ---- environment ---------------------------------------------------------
CUDA_HOME=$(getn '.env.CUDA_HOME' '/usr/local/cuda-12.1')
export CUDA_HOME PATH="$CUDA_HOME/bin:${PATH:-/usr/local/bin:/usr/bin:/bin}" LD_LIBRARY_PATH="$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}"
export DEEPSPEED_LOG_LEVEL=$(getn '.env.DEEPSPEED_LOG_LEVEL' 'INFO') PYTHONUNBUFFERED=$(getn '.env.PYTHONUNBUFFERED' '1')
MASTER_ADDR=$(getn '.env.MASTER_ADDR' '127.0.0.1'); MASTER_PORT=$(getn '.parallelism.master_port' '29501')
export MASTER_ADDR MASTER_PORT
export GLOO_SOCKET_IFNAME=$(getn '.env.GLOO_SOCKET_IFNAME' 'lo') TP_SOCKET_IFNAME=$(getn '.env.TP_SOCKET_IFNAME' 'lo') NCCL_SOCKET_IFNAME=$(getn '.env.NCCL_SOCKET_IFNAME' 'lo')
export NCCL_IB_DISABLE=$(getn '.env.NCCL_IB_DISABLE' '1') NCCL_IB_HCA=$(getn '.env.NCCL_IB_HCA' '') NCCL_DEBUG=$(getn '.env.NCCL_DEBUG' 'WARN') NCCL_P2P_DISABLE=$(getn '.env.NCCL_P2P_DISABLE' '0') NCCL_SHM_DISABLE=$(getn '.env.NCCL_SHM_DISABLE' '0')
CUDA_VISIBLE_DEVICES=$(getn '.env.CUDA_VISIBLE_DEVICES' '0,1,2,3'); export CUDA_VISIBLE_DEVICES
export TORCH_CUDA_ARCH_LIST=$(getn '.env.TORCH_CUDA_ARCH_LIST' '8.6')
export TRANSFORMERS_OFFLINE=$(getn '.env.TRANSFORMERS_OFFLINE' '1') HF_DATASETS_OFFLINE=$(getn '.env.HF_DATASETS_OFFLINE' '1') HF_DATASETS_DISABLE_PROGRESS_BARS=$(getn '.env.HF_DATASETS_DISABLE_PROGRESS_BARS' '1') TOKENIZERS_PARALLELISM=$(getn '.env.TOKENIZERS_PARALLELISM' 'false')
export FLASHDIFF_MAX_COMPRESS_ELEMS=$(getn '.env.FLASHDIFF_MAX_COMPRESS_ELEMS' '33554432') FLASHDIFF_DIFF_PINNED_MB=$(getn '.env.FLASHDIFF_DIFF_PINNED_MB' '64')
export LOCAL_WORLD_SIZE=$(getn '.parallelism.num_gpus' '4')

# ---- paths ---------------------------------------------------------------
MODEL_PATH=$(get '.paths.model_path? // empty')
DATASET_PATH=$(get '.paths.dataset_path? // empty')
if [[ -z "$DATASET_PATH" ]]; then
  echo "paths.dataset_path must point to a preprocessed Megatron .bin/.idx prefix" >&2
  exit 1
fi
CONFIG_FILE=$(getn '.paths.deepspeed_config' './ds_config_moc_zero3.json')
SAVE_DIR=$(getn '.paths.save_dir' './checkpoints/moe_run')
LOG_DIR=$(getn '.paths.log_dir' '/dev/shm/flashdiff_logs')
DFS_DIR=$(get '.runtime.dfs_dir? // empty')
SAVE_DIR_OVERRIDE=$(get '.runtime.save_dir_override? // empty')
[[ -n "$SAVE_DIR_OVERRIDE" ]] && SAVE_DIR="$SAVE_DIR_OVERRIDE"

# ---- scalars -------------------------------------------------------------
MODEL=$(getn '.training.model' 'gpt-moe')
DATASET=$(getn '.training.dataset' 'wikitext-103')
MOE_SIZE=$(getn '.training.moe_size' 'small')
EPOCHS=$(getn '.training.epochs' '1')
BATCH_SIZE=$(getn '.training.batch_size' '1')
SEQ_LENGTH=$(getn '.training.seq_length' '256')
LR=$(getn '.training.lr' '5e-4')
GRADIENT_ACC_STEPS=$(getn '.training.gradient_accumulation_steps' '1')
SEED=$(getn '.training.seed' '42')
RESUME_VAL=$(getn '.training.resume_from' '0')
MAX_DFS_KEEP=$(getn '.training.max_dfs_keep' '5')
STEPS_PER_RUN=$(getn '.training.steps_per_run' '149')
BASE_FREQ=$(getn '.training.base_freq' '50')
DIFF_BATCH_FREQ=$(getn '.training.diff_batch_freq' '5')
REPLAY_FLAG=$(getn '.training.replay_flag' '--no-replay-metadata')
EXP_NAME=$(getn '.training.exp_name' 'moe_run')
NUM_EXPERTS=$(getn '.model.num_experts' '8')
MOE_TOP_K=$(getn '.model.top_k' '2')
AUX_LOSS_WEIGHT=$(getn '.model.aux_loss_weight' '0.01')
MOE_EVERY_N=$(getn '.model.moe_every_n' '1')
COMPRESSOR=$(getn '.flashdiff.compressor' 'topk')
COMPRESS_RATIO=$(getn '.flashdiff.compress_ratio' '0.01')
USE_DIFF=$(getb '.flashdiff.use_diff')
NUM_GPUS=$(getn '.parallelism.num_gpus' '4')
PP_SIZE=$(getn '.parallelism.pp_size' '1')
TP_SIZE=$(getn '.parallelism.tp_size' '1')
EP_SIZE=$(getn '.parallelism.ep_size' '2')
MOC_ENABLE=$(getn '.moc.enable' 'true')
MOC_TWO_LEVEL=$(getn '.moc.two_level' 'true')
MOC_ASYNC=$(getn '.moc.async' 'true')
MOC_ADAPTIVE_K=$(getn '.moc.adaptive_k' 'false')
MOC_K_SNAPSHOT=$(getn '.moc.k_snapshot' '1')
MOC_K_PERSIST=$(getn '.moc.k_persist' '1')
MOC_SHARDING=$(getn '.moc.sharding_strategy' 'ee_an')
MOC_SELECTION=$(getn '.moc.selection' 'sequential')
MOC_PLT_THRESHOLD=$(getn '.moc.plt_threshold' '0.0375')
MOC_SHM_ROOT=$(getn '.moc.shm_root' '')
MOC_NODE_ID=$(getn '.moc.node_id' '')
MOC_FAILED_NODES=$(getn '.moc.failed_nodes' '')
RUN_ID=$(getn '.runtime.run_id' '')
[[ -z "$RUN_ID" ]] && RUN_ID=$(date +%Y%m%d_%H%M%S)
RANK_LOG_DIR="${RANK_LOG_DIR:-$LOG_DIR/rank_logs}"
mkdir -p "$SAVE_DIR" "$LOG_DIR" "$RANK_LOG_DIR"
CONSOLE_LOG="$LOG_DIR/console_${RUN_ID}.log"
ZERO_STAGE=$(jq -r '.zero_optimization.stage // empty' "$CONFIG_FILE" 2>/dev/null || true)
DP_SIZE=$((NUM_GPUS / (TP_SIZE * PP_SIZE)))
IS_MOE=$(jq -r '
  (.model.num_experts // 1) as $n
  | (if ($n | type) == "array" then ($n | max) else $n end) > 1
' "$EFFECTIVE" 2>/dev/null || echo false)
PIPELINE_ENGINE="auto"
if [[ "$IS_MOE" == "true" || "$ZERO_STAGE" == "3" ]]; then
  PIPELINE_ENGINE="disabled"
fi
if [[ "$(jq -r '._moc_status // empty' "$CONFIG_FILE" 2>/dev/null || true)" == "deprecated" ]]; then
  echo "WARNING: $CONFIG_FILE is a deprecated ZeRO-2 fallback; prefer ds_config_moc_zero3.json" >&2
fi
"$MANIFEST_HELPER" "$SAVE_DIR/run_manifest.json" \
  "run_training.sh" "$RUN_ID" "$ZERO_STAGE" "$NUM_GPUS" "$EP_SIZE" \
  "$TP_SIZE" "$PP_SIZE" "$DP_SIZE" "$MOC_ENABLE" "$CONFIG_FILE" \
  "$PIPELINE_ENGINE"
echo "[run_manifest] zero_stage=${ZERO_STAGE:-unknown} world=$NUM_GPUS dp=$DP_SIZE ep=$EP_SIZE tp=$TP_SIZE pp=$PP_SIZE manifest=$SAVE_DIR/run_manifest.json"
export MOC_ENABLE MOC_TWO_LEVEL MOC_ASYNC MOC_ADAPTIVE_K
export MOC_K_SNAPSHOT MOC_K_PERSIST MOC_SHARDING MOC_SELECTION MOC_PLT_THRESHOLD
export MOC_SHARDING_STRATEGY="$MOC_SHARDING"
[[ -n "$MOC_SHM_ROOT" ]] && export MOC_SHM_ROOT
[[ -n "$MOC_NODE_ID" ]] && export MOC_NODE_ID
[[ -n "$MOC_FAILED_NODES" ]] && export MOC_FAILED_NODES
if [[ -z "${MOC_NODE_ID:-}" ]]; then
  export MOC_NODE_ID="$(hostname)"
fi
if [[ -z "${MOC_SHM_ROOT:-}" && -d /dev/shm ]]; then
  export MOC_SHM_ROOT="/dev/shm/moc_${EXP_NAME}"
fi

# ---- gpu list + model arch args -----------------------------------------
GPU_LIST=$(seq -s, 0 $((NUM_GPUS-1)) | tr -d ' ')
MODEL_ARGS=()
declare -A ARCH_MAP=(
  [n_embd]=--n-embd [n_inner]=--n-inner [n_head]=--n-head
  [n_layer]=--n-layer [n_positions]=--n-positions
  [activation_function]=--activation-function
  [capacity_factor]=--capacity-factor
  [dense_ffn]=--dense-ffn [expert_ffn]=--expert-ffn
)
for key in "${!ARCH_MAP[@]}"; do
  val=$(jq -r --arg k "$key" '.model[$k] // empty' "$EFFECTIVE")
  [[ -n "$val" && "$val" != "null" ]] && MODEL_ARGS+=("${ARCH_MAP[$key]}" "$val")
done
mapfile -t EXTRA < <(jq -r '.training.model_args[]? // empty' "$EFFECTIVE")
for a in "${EXTRA[@]}"; do [[ -n "$a" ]] && MODEL_ARGS+=("$a"); done

# ---- build TRAIN_CMD -----------------------------------------------------
TRAIN_CMD=(
  deepspeed --include "localhost:${GPU_LIST}" --master_port "$MASTER_PORT" \
    --enable_each_rank_log "$RANK_LOG_DIR" train.py
  --dataset "$DATASET" --dataset-path "$DATASET_PATH" --model "$MODEL" --model-path "$MODEL_PATH"
  --epochs "$EPOCHS" --batch-size "$BATCH_SIZE" --seq-length "$SEQ_LENGTH" --lr "$LR"
  --pp-size "$PP_SIZE" --tp-size "$TP_SIZE" --ep-size "$EP_SIZE"
  --num-experts "$NUM_EXPERTS" --moe-top-k "$MOE_TOP_K" --moe-size "$MOE_SIZE"
  --aux-loss-weight "$AUX_LOSS_WEIGHT" --moe-every-n "$MOE_EVERY_N"
  --gradient-accumulation-steps "$GRADIENT_ACC_STEPS" --save-dir "$SAVE_DIR"
  --max-dfs-keep "$MAX_DFS_KEEP" --base-freq "$BASE_FREQ" --diff-batch-freq "$DIFF_BATCH_FREQ"
  --steps-per-run "$STEPS_PER_RUN" --exp-name "$EXP_NAME" --seed "$SEED" --resume-from "$RESUME_VAL"
  $REPLAY_FLAG --deepspeed --deepspeed_config "$CONFIG_FILE"
  --compressor "$COMPRESSOR" --compress-ratio "$COMPRESS_RATIO"
)
[[ "$IS_MOE" == "true" ]] && TRAIN_CMD+=(--no-pipeline-parallel)
[[ "$USE_DIFF" == "true" ]] && TRAIN_CMD+=(--use-diff)
[[ -n "$DFS_DIR" ]] && TRAIN_CMD+=(--dfs-dir "$DFS_DIR")
if [[ "$MOC_ENABLE" == "true" ]]; then
  TRAIN_CMD+=(
    --moc-enable
    --moc-ksnapshot "$MOC_K_SNAPSHOT"
    --moc-kpersist "$MOC_K_PERSIST"
    --moc-sharding-strategy "$MOC_SHARDING"
    --moc-selection "$MOC_SELECTION"
    --moc-plt-threshold "$MOC_PLT_THRESHOLD"
  )
  [[ "$MOC_TWO_LEVEL" == "true" ]] && TRAIN_CMD+=(--moc-two-level)
  [[ "$MOC_ASYNC" == "true" ]] && TRAIN_CMD+=(--moc-async)
  [[ "$MOC_ADAPTIVE_K" == "true" ]] && TRAIN_CMD+=(--moc-adaptive-k)
fi
((${#MODEL_ARGS[@]} > 0)) && TRAIN_CMD+=("${MODEL_ARGS[@]}")

# ---- launch --------------------------------------------------------------
free -h 2>/dev/null || true
nvidia-smi --query-gpu=index,memory.total,memory.used \
  --format=csv,noheader 2>/dev/null || true
touch "$CONSOLE_LOG"
set +e
python -c 'import os, sys; os.setsid(); os.execvp(sys.argv[1], sys.argv[1:])' \
  "${TRAIN_CMD[@]}" > "$CONSOLE_LOG" 2>&1 &
TRAIN_PID=$!
wait "$TRAIN_PID"
EXIT_CODE=$?
set -e
echo "exit=$EXIT_CODE save_dir=$SAVE_DIR log=$CONSOLE_LOG"
exit "$EXIT_CODE"
