"""CPU->distributed-storage persistence for MoC snapshot buffers.

Only the ``K_persist`` subset of a buffer's ``K_snapshot`` tensors is written.
Files are written atomically (``.tmp`` + ``os.replace``) and accompanied by a
small per-rank JSON version index so recovery can find the newest module
versions without scanning tensor files.
"""

import json
import os
import time
from typing import Any, Dict, List, Set, Tuple

import torch

from .parallel_state import MoCParallelState
from .sharding import ShardingPlan
from .telemetry import get_telemetry


def persist_dir(save_dir: str, iteration: int) -> str:
    return os.path.join(save_dir, "iter_{:07d}".format(iteration), "moc")


def _selection_set(selection: Dict[int, List[int]]) -> Set[Tuple[int, int]]:
    return {(int(layer), int(eid))
            for layer, ids in (selection or {}).items() for eid in ids}


def filter_persist_tensors(tensors: Dict[str, torch.Tensor],
                           plan: ShardingPlan,
                           pstate: MoCParallelState,
                           index,
                           selection: Dict[int, List[int]],
                           zero3: bool = False
                           ) -> Dict[str, torch.Tensor]:
    """Keep only this rank's tensors that belong to the K_persist selection.

    Under ZeRO-3 the tensors are already this rank's local ``ds_tensor``
    partitions, so ownership is implicit and only the PEC expert filter is
    applied.  Under ZeRO-2 the static sharding plan decides ownership.
    """
    keep = _selection_set(selection)
    if zero3:
        owned = set(tensors.keys())
    else:
        owned = set(plan.assignments.get(pstate.dp_rank, {}).keys())
    result: Dict[str, torch.Tensor] = {}
    for key, tensor in (tensors or {}).items():
        if key not in owned:
            continue
        spec = index.specs.get(key)
        if spec is not None and spec.is_expert:
            if (spec.layer_idx, spec.expert_id) not in keep:
                continue
        result[key] = tensor
    return result


def write_persist(buf, plan: ShardingPlan, pstate: MoCParallelState,
                  index, save_dir: str) -> str:
    """Write one rank's K_persist shard plus its JSON index entry."""
    if not save_dir:
        raise ValueError("MoC persist requires a save_dir")
    _t0 = time.perf_counter()
    directory = persist_dir(save_dir, buf.iteration)
    os.makedirs(directory, exist_ok=True)

    selection = buf.persist_selection or buf.snapshot_selection or {}
    snapshot_selection = buf.snapshot_selection or selection
    zero3 = bool(getattr(buf, "zero3", False))
    zero3_shards = dict(getattr(buf, "zero3_shards", {}) or {})
    tensors = filter_persist_tensors(
        buf.tensors, plan, pstate, index, selection, zero3=zero3)
    if zero3:
        zero3_shards = {
            key: info for key, info in zero3_shards.items()
            if key in tensors
        }

    path = os.path.join(
        directory,
        "persist_dp{:04d}_tp{:04d}_pp{:04d}_iter{:07d}.pt".format(
            pstate.dp_rank, pstate.tp_rank, pstate.pp_rank, buf.iteration),
    )
    tmp = path + ".tmp"
    layer_ids = sorted(
        {int(layer) for layer in selection.keys()}
        | {int(layer) for layer in snapshot_selection.keys()})
    metadata = dict(getattr(buf, "moc_metadata", {}) or {})
    if not metadata:
        metadata = {
            "schema": 2,
            "checkpointed_expert_ids": [
                list(selection.get(layer, [])) for layer in layer_ids
            ],
            "snapshot_expert_ids": [
                list(snapshot_selection.get(layer, [])) for layer in layer_ids
            ],
        }
    metadata["iteration"] = buf.iteration
    metadata["k_persist"] = getattr(buf, "k_persist", None)
    metadata["k_snapshot"] = getattr(buf, "k_snapshot", None)
    metadata.setdefault("moe_layer_indices", layer_ids)
    metadata_layers = [int(layer) for layer in metadata["moe_layer_indices"]]
    metadata["persisted_expert_ids"] = [
        list(selection.get(layer, [])) for layer in metadata_layers
    ]
    metadata.setdefault("checkpointed_expert_ids", [
        list(selection.get(layer, [])) for layer in metadata_layers
    ])
    metadata.setdefault("snapshot_expert_ids", list(
        metadata.get("checkpointed_expert_ids") or []))
    metadata.setdefault("experts_per_layer", {
        str(layer): int(index.experts_per_layer.get(layer, 0))
        for layer in layer_ids
    })
    metadata.setdefault(
        "num_experts", int(max(index.experts_per_layer.values() or [1])))
    metadata["sharding_strategy"] = getattr(plan, "strategy", "none")
    metadata["zero3_shards"] = zero3_shards

    payload: Dict[str, Any] = {
        "iteration": buf.iteration,
        "model": tensors,
        "optimizer": getattr(buf, "optimizer_state", {}),
        "client_state": getattr(buf, "client_state", {}),
        "moc_metadata": metadata,
        "dp_rank": pstate.dp_rank,
        "tp_rank": pstate.tp_rank,
        "pp_rank": pstate.pp_rank,
        "zero3": bool(zero3),
        "zero3_shards": zero3_shards,
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)
    buf.persist_path = path

    index_entry = {
        "iteration": buf.iteration,
        "file": os.path.basename(path),
        "dp_rank": pstate.dp_rank,
        "tp_rank": pstate.tp_rank,
        "pp_rank": pstate.pp_rank,
        "selection": {str(k): list(v) for k, v in selection.items()},
        "keys": sorted(tensors.keys()),
        "k_persist": getattr(buf, "k_persist", None),
    }
    index_path = os.path.join(
        directory,
        "persist_index_dp{:04d}_tp{:04d}_pp{:04d}.json".format(
            pstate.dp_rank, pstate.tp_rank, pstate.pp_rank))
    tmp_index = index_path + ".tmp"
    with open(tmp_index, "w") as handle:
        json.dump(index_entry, handle)
    os.replace(tmp_index, index_path)
    get_telemetry().record("diff_save_time", time.perf_counter() - _t0)
    return path
