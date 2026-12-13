"""MoC sharded checkpoint save/load for Megatron-DeepSpeed.

One file per (dp, tp, pp) rank. The file contains only the tensor slices that
the static ``ShardingPlan`` assigns to that rank, plus its (already
ZeRO-sharded) optimizer state with unsaved experts removed.
"""

import json
import os
from typing import Any, Dict, Optional, Tuple

import torch

from .autoep import (
    autoep_checkpoint_summary,
    collect_autoep_grouped_experts,
    load_autoep_grouped_experts,
)
from .optimizer_state import filter_optimizer_state_dict
from .parallel_state import MoCParallelState, unwrap_model
from .sharding import ShardingPlan
from .zero3 import (
    collect_local_shards,
    load_local_shards,
    payload_is_zero3,
    zero3_enabled,
)


def moc_checkpoint_dir(save_dir: str, iteration: int) -> str:
    return os.path.join(save_dir, "iter_{:07d}".format(iteration), "moc")


def shard_filename(directory: str, pstate: MoCParallelState) -> str:
    return os.path.join(
        directory,
        "shard_dp{:04d}_tp{:02d}_pp{:02d}.pt".format(
            pstate.dp_rank, pstate.tp_rank, pstate.pp_rank),
    )


def _select_state_dict(model, args) -> Dict[str, Any]:
    """Return a flat ``name -> tensor`` model state for ZeRO-2.

    ``state_dict_for_save_checkpoint`` nests the language model and moves MoE
    experts to the top level, which does not match the flat names produced by
    ``ModelParamIndex`` (built from ``named_parameters``). The standard
    ``state_dict`` is flat and is what the sharding plan is keyed by.

    ZeRO-2 keeps parameters replicated, so this is safe.  Under ZeRO-3 use
    :func:`collect_local_shards` instead; ``state_dict()`` there returns
    partitioned placeholders and must not be consumed directly.
    """
    return unwrap_model(model).state_dict()


def _local_shards(plan: ShardingPlan, pstate: MoCParallelState,
                  state_dict: Dict[str, Any]) -> Dict[str, torch.Tensor]:
    out: Dict[str, torch.Tensor] = {}
    for key, shard in plan.assignments.get(pstate.dp_rank, {}).items():
        if key not in state_dict:
            continue
        tensor = state_dict[key]
        if torch.is_tensor(tensor):
            out[key] = shard.slice(tensor.detach()).contiguous().cpu()
    return out


def save_moc_sharded(iteration: int,
                     model,
                     optimizer,
                     client_state: Dict[str, Any],
                     index,
                     plan: ShardingPlan,
                     pstate: MoCParallelState,
                     selected_by_layer: Dict[int, list],
                     metadata: Dict[str, Any]) -> None:
    """Write this rank's MoC shard and index entry.

    Under ZeRO-3 the payload stores this rank's local ``ds_tensor`` partitions
    (Option A in the migration guide) plus shard metadata; under ZeRO-2 it
    stores the full tensors sliced by the MoC sharding plan.
    """
    from megatron.global_vars import get_args
    args = get_args()
    if optimizer is None and getattr(args, 'deepspeed', False):
        optimizer = model[0].optimizer
    directory = moc_checkpoint_dir(args.save, iteration)
    os.makedirs(directory, exist_ok=True)

    zero3 = zero3_enabled(model, args)
    zero3_shards: Dict[str, Any] = {}
    autoep_experts: Dict[str, Any] = {}
    autoep_slices: Dict[str, Dict[str, Any]] = {}
    if zero3:
        local_model, zero3_shards = collect_local_shards(
            model, selected_by_layer, index=index, pstate=pstate)
        # AutoEP keeps its local experts in grouped tensors.  Gather each
        # selected grouped tensor and store only the selected expert slices.
        autoep_experts, autoep_slices = collect_autoep_grouped_experts(
            model, index, selected_by_layer, pstate=pstate)
    else:
        model_state = _select_state_dict(model, args)
        local_model = _local_shards(plan, pstate, model_state)

    # PEC for optimizer states. Keep the structure, drop unsaved expert states.
    if optimizer is not None and not getattr(args, 'no_save_optim', False):
        optimizer_state, dropped = filter_optimizer_state_dict(
            optimizer, unwrap_model(model), index, selected_by_layer)
    else:
        optimizer_state, dropped = {}, 0

    if isinstance(metadata, dict) and autoep_slices:
        metadata = dict(metadata)
        metadata["autoep_experts"] = autoep_checkpoint_summary(
            index, selected_by_layer)
        metadata["autoep_expert_slices"] = autoep_slices
    payload = {
        "iteration": iteration,
        "model": local_model,
        "optimizer": optimizer_state,
        "client_state": client_state,
        "moc_metadata": metadata,
        "dp_rank": pstate.dp_rank,
        "tp_rank": pstate.tp_rank,
        "pp_rank": pstate.pp_rank,
        "zero3": bool(zero3),
        "zero3_shards": zero3_shards,
        "autoep_experts": autoep_experts,
        "autoep_expert_slices": autoep_slices,
    }
    path = shard_filename(directory, pstate)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)

    # Per-rank key/value index. No collective in the hot path; rank 0 merges.
    if zero3:
        keys = {
            key: {"dim": 0, "start": 0,
                  "end": int(info.get("shard_numel", 0)),
                  "zero3": info}
            for key, info in zero3_shards.items()
        }
    else:
        keys = {
            key: {"dim": shard.dim, "start": shard.start, "end": shard.end}
            for key, shard in plan.assignments.get(pstate.dp_rank, {}).items()
        }
    # AutoEP logical slices live in ``payload['autoep_experts']``.  Index them
    # so recovery can search older iterations for a missing expert.
    for key, info in autoep_slices.items():
        keys[key] = {
            "dim": int(info.get("grouped_dim", 0)),
            "start": int(info.get("local_index", 0)),
            "end": int(info.get("local_index", 0)) + 1,
            "autoep": True,
        }
    index_entry = {
        "iteration": iteration,
        "dp_rank": pstate.dp_rank,
        "tp_rank": pstate.tp_rank,
        "pp_rank": pstate.pp_rank,
        "file": os.path.basename(path),
        "dropped_optimizer_states": dropped,
        "zero3": bool(zero3),
        "keys": keys,
    }
    index_path = os.path.join(
        directory,
        "index_dp{:04d}_tp{:04d}_pp{:04d}.json".format(
            pstate.dp_rank, pstate.tp_rank, pstate.pp_rank))
    with open(index_path + ".tmp", "w") as handle:
        json.dump(index_entry, handle)
    os.replace(index_path + ".tmp", index_path)

    if pstate.global_rank == 0:
        torch.save(client_state, os.path.join(directory, "client_state.pt"))


def load_moc_shard(iteration: int,
                   index,
                   plan: ShardingPlan,
                   pstate: MoCParallelState,
                   allow_storage_fallback: bool = True,
                   save_dir: Optional[str] = None
                   ) -> Tuple[Optional[Dict[str, Any]], Optional[Dict[str, Any]]]:
    """Load this rank's shard. Returns ``(payload, client_state)``."""
    from megatron.global_vars import get_args
    args = get_args()
    directory = moc_checkpoint_dir(save_dir or args.save, iteration)
    path = shard_filename(directory, pstate)
    if os.path.exists(path):
        payload = torch.load(
            path, map_location="cpu", weights_only=False)
        return payload, payload.get("client_state")

    if not allow_storage_fallback:
        return None, None

    # Fallback: scan the directory for a file written by a replica.
    names = sorted(os.listdir(directory)) if os.path.isdir(directory) else []
    for name in names:
        if not name.startswith("shard_") or not name.endswith(".pt"):
            continue
        try:
            payload = torch.load(
                os.path.join(directory, name),
                map_location="cpu", weights_only=False)
        except Exception:
            continue
        if payload.get("dp_rank") != pstate.dp_rank:
            continue
        if payload.get("tp_rank", pstate.tp_rank) != pstate.tp_rank:
            continue
        if payload.get("pp_rank", pstate.pp_rank) != pstate.pp_rank:
            continue
        return payload, payload.get("client_state")
    return None, None


def reconstruct_model(model, index, plan: ShardingPlan,
                      pstate: MoCParallelState,
                      local_payload: Dict[str, Any],
                      dp_group=None, ep_groups=None) -> None:
    """Fill parameters from per-rank shards.

    ZeRO-3 payloads store local ``ds_tensor`` partitions; copy them back into
    the local partition buffers directly (no broadcast/all-gather, so the EP
    process groups are never entered).  ZeRO-2 payloads store full tensors and
    delegate to the existing broadcast/EP-gather reconstruction.
    """
    payload_zero3 = payload_is_zero3(local_payload)
    model_zero3 = zero3_enabled(model)
    if model_zero3 and not payload_zero3:
        from .recovery import MoCCheckpointFormatError
        raise MoCCheckpointFormatError(
            "Cannot load ZeRO-2 full-tensor checkpoint into ZeRO-3 model "
            "without conversion")
    if payload_zero3 and not model_zero3:
        from .recovery import MoCCheckpointFormatError
        raise MoCCheckpointFormatError(
            "Cannot load ZeRO-3 shard checkpoint into a non-ZeRO-3 model "
            "without conversion")
    if payload_zero3:
        load_local_shards(model, local_payload, index=index, pstate=pstate)
        load_autoep_grouped_experts(
            model, local_payload, index=index, pstate=pstate)
        return
    from .recovery import broadcast_non_expert, gather_expert_slices
    broadcast_non_expert(
        model, index, plan, pstate, local_payload, dp_group=dp_group)
    gather_expert_slices(
        model, index, plan, pstate, local_payload, ep_groups=ep_groups)
