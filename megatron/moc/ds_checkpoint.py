"""MoC sharded checkpoint save/load for Megatron-DeepSpeed.

One file per (dp, tp, pp) rank. The file contains only the tensor slices that
the static ``ShardingPlan`` assigns to that rank, plus its (already
ZeRO-sharded) optimizer state with unsaved experts removed.
"""

import json
import os
from typing import Any, Dict, Optional, Tuple

import torch

from megatron.global_vars import get_args

from .optimizer_state import filter_optimizer_state_dict
from .parallel_state import MoCParallelState, unwrap_model
from .sharding import ShardingPlan


def moc_checkpoint_dir(save_dir: str, iteration: int) -> str:
    return os.path.join(save_dir, "iter_{:07d}".format(iteration), "moc")


def shard_filename(directory: str, pstate: MoCParallelState) -> str:
    return os.path.join(
        directory,
        "shard_dp{:04d}_tp{:02d}_pp{:02d}.pt".format(
            pstate.dp_rank, pstate.tp_rank, pstate.pp_rank),
    )


def _select_state_dict(model, args) -> Dict[str, Any]:
    """Return a flat ``name -> tensor`` model state.

    ``state_dict_for_save_checkpoint`` nests the language model and moves MoE
    experts to the top level, which does not match the flat names produced by
    ``ModelParamIndex`` (built from ``named_parameters``). The standard
    ``state_dict`` is flat and is what the sharding plan is keyed by.

    ZeRO-2 keeps parameters replicated, so this is safe. For ZeRO-3, wrap this
    call in ``deepspeed.zero.GatheredParameters`` before iterating.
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
    """Write this rank's MoC shard and index entry."""
    args = get_args()
    if optimizer is None and getattr(args, 'deepspeed', False):
        optimizer = model[0].optimizer
    directory = moc_checkpoint_dir(args.save, iteration)
    os.makedirs(directory, exist_ok=True)

    model_state = _select_state_dict(model, args)
    local_model = _local_shards(plan, pstate, model_state)

    # PEC for optimizer states. Keep the structure, drop unsaved expert states.
    if optimizer is not None and not getattr(args, 'no_save_optim', False):
        optimizer_state, dropped = filter_optimizer_state_dict(
            optimizer, unwrap_model(model), index, selected_by_layer)
    else:
        optimizer_state, dropped = {}, 0

    payload = {
        "iteration": iteration,
        "model": local_model,
        "optimizer": optimizer_state,
        "client_state": client_state,
        "moc_metadata": metadata,
        "dp_rank": pstate.dp_rank,
    }
    path = shard_filename(directory, pstate)
    tmp = path + ".tmp"
    torch.save(payload, tmp)
    os.replace(tmp, path)

    # Per-rank key/value index. No collective in the hot path; rank 0 merges.
    index_entry = {
        "iteration": iteration,
        "dp_rank": pstate.dp_rank,
        "file": os.path.basename(path),
        "dropped_optimizer_states": dropped,
        "keys": {
            key: {"dim": shard.dim, "start": shard.start, "end": shard.end}
            for key, shard in plan.assignments.get(pstate.dp_rank, {}).items()
        },
    }
    index_path = os.path.join(
        directory, "index_dp{:04d}.json".format(pstate.dp_rank))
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
        if payload.get("dp_rank") == pstate.dp_rank:
            return payload, payload.get("client_state")
    return None, None


def reconstruct_model(model, index, plan: ShardingPlan,
                      pstate: MoCParallelState,
                      local_payload: Dict[str, Any],
                      dp_group=None, ep_groups=None) -> None:
    """Fill full parameters from per-rank shards.

    Delegates to the canonical recovery implementation so the save/recovery
    layout cannot drift.
    """
    from .recovery import broadcast_non_expert, gather_expert_slices
    broadcast_non_expert(
        model, index, plan, pstate, local_payload, dp_group=dp_group)
    gather_expert_slices(
        model, index, plan, pstate, local_payload, ep_groups=ep_groups)
