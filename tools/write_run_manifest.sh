#!/usr/bin/env bash
# Write the effective launch metadata used for experiment provenance.
#
# Usage:
#   write_run_manifest OUTPUT LAUNCHER RUN_ID ZERO_STAGE NUM_GPUS EP_SIZE \
#       TP_SIZE PP_SIZE DP_SIZE MOC_ENABLE CONFIG PIPELINE_ENGINE
#
# All numeric fields are written as JSON numbers; ZERO_STAGE may be empty or
# "unknown" when the config cannot be parsed (becomes null).
set -euo pipefail

write_run_manifest() {
  local output="$1"
  local launcher="$2"
  local run_id="$3"
  local zero_stage="${4:-unknown}"
  local num_gpus="${5:-0}"
  local ep_size="${6:-1}"
  local tp_size="${7:-1}"
  local pp_size="${8:-1}"
  local dp_size="${9:-0}"
  local moc_enable="${10:-false}"
  local config="${11:-}"
  local pipeline_engine="${12:-auto}"

  local zero_json="null"
  if [[ "$zero_stage" =~ ^[0-9]+$ ]]; then
    zero_json="$zero_stage"
  fi
  local moc_json="false"
  if [[ "$moc_enable" == "true" || "$moc_enable" == "1" ]]; then
    moc_json="true"
  fi

  local config_status="unknown"
  if [[ -n "$config" && -f "$config" ]]; then
    config_status=$(jq -r '._moc_status // "primary"' "$config" 2>/dev/null || true)
    [[ -n "$config_status" ]] || config_status="primary"
  fi

  mkdir -p "$(dirname "$output")"
  jq -n \
    --arg launcher "$launcher" \
    --arg run_id "$run_id" \
    --arg created_at "$(date -u +%Y-%m-%dT%H:%M:%SZ)" \
    --arg zero_stage_text "$zero_stage" \
    --argjson zero_stage "$zero_json" \
    --argjson num_gpus "$num_gpus" \
    --argjson ep_size "$ep_size" \
    --argjson tp_size "$tp_size" \
    --argjson pp_size "$pp_size" \
    --argjson dp_size "$dp_size" \
    --argjson moc_enable "$moc_json" \
    --arg deepspeed_config "$config" \
    --arg deepspeed_config_status "$config_status" \
    --arg pipeline_engine "$pipeline_engine" \
    '{
      schema: 1,
      launcher: $launcher,
      run_id: $run_id,
      created_at: $created_at,
      zero_stage: $zero_stage,
      num_gpus: $num_gpus,
      ep_size: $ep_size,
      dp_size: $dp_size,
      tp_size: $tp_size,
      pp_size: $pp_size,
      moc_enable: $moc_enable,
      effective: {
        zero_stage: $zero_stage,
        zero_stage_text: $zero_stage_text,
        world_size: $num_gpus,
        dp_size: $dp_size,
        ep_size: $ep_size,
        tp_size: $tp_size,
        pp_size: $pp_size,
        moc_enable: $moc_enable,
        pipeline_engine: $pipeline_engine
      },
      deepspeed_config: $deepspeed_config,
      deepspeed_config_status: $deepspeed_config_status
    }' > "${output}.tmp"
  mv "${output}.tmp" "$output"
}

if [[ "${BASH_SOURCE[0]}" == "$0" ]]; then
  write_run_manifest "$@"
fi
