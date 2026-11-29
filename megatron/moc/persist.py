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
                           selection: Dict[int, List[int]]
                           ) -> Dict[str, torch.Tensor]:
    """Keep only this rank's tensors that belong to the K_persist selection."""
    keep = _selection_set(selection)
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
    tensors = filter_persist_tensors(
        buf.tensors, plan, pstate, index, selection)

    path = os.path.join(
        directory,
        "persist_dp{:04d}_iter{:07d}.pt".format(
            pstate.dp_rank, buf.iteration),
    )
    tmp = path + ".tmp"
    layer_ids = sorted(int(layer) for layer in selection.keys())
    payload: Dict[str, Any] = {
        "iteration": buf.iteration,
        "model": tensors,
        "optimizer": getattr(buf, "optimizer_state", {}),
        "client_state": getattr(buf, "client_state", {}),
        "moc_metadata": {
            "schema": 2,
            "iteration": buf.iteration,
            "k_persist": getattr(buf, "k_persist", None),
            "k_snapshot": getattr(buf, "k_snapshot", None),
            "moe_layer_indices": layer_ids,
            "experts_per_layer": {
                str(layer): int(index.experts_per_layer.get(layer, 0))
                for layer in layer_ids
            },
            "num_experts": int(max(index.experts_per_layer.values() or [1])),
            "persisted_expert_ids": [
                list(selection.get(layer, [])) for layer in layer_ids
            ],
            "checkpointed_expert_ids": [
                list(selection.get(layer, [])) for layer in layer_ids
            ],
            "snapshot_expert_ids": [
                list(snapshot_selection.get(layer, [])) for layer in layer_ids
            ],
            "sharding_strategy": getattr(plan, "strategy", "none"),
        },
        "dp_rank": pstate.dp_rank,
    }
    torch.save(payload, tmp)
    os.replace(tmp, path)
    buf.persist_path = path

    index_entry = {
        "iteration": buf.iteration,
        "file": os.path.basename(path),
        "dp_rank": pstate.dp_rank,
        "selection": {str(k): list(v) for k, v in selection.items()},
        "keys": sorted(tensors.keys()),
        "k_persist": getattr(buf, "k_persist", None),
    }
    index_path = os.path.join(
        directory, "persist_index_dp{:04d}.json".format(pstate.dp_rank))
    tmp_index = index_path + ".tmp"
    with open(tmp_index, "w") as handle:
        json.dump(index_entry, handle)
    os.replace(tmp_index, index_path)
    get_telemetry().record("diff_save_time", time.perf_counter() - _t0)
    return path
