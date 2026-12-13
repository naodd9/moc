"""Two-level partial checkpoint recovery for MoC.

This module supports:

- per-layer detection of experts missing from a checkpoint;
- healthy-node recovery from node-local ``/dev/shm`` snapshots;
- storage fallback plus older persisted versions for restarted nodes;
- DP broadcast of non-expert weights and EP all-gather of expert slices.
"""

import os
from typing import Any, Dict, List, Optional, Set, Tuple

import torch

from .autoep import autoep_expert_key, load_autoep_grouped_experts
from .index import MoCIndex
from .parallel_state import MoCParallelState, unwrap_model
from .sharding import ShardingPlan, build_sharding_plan
from .zero3 import (
    load_local_shards,
    payload_is_zero3,
    validate_shard_metadata,
    zero3_enabled,
)


class MoCCheckpointFormatError(RuntimeError):
    """Checkpoint storage format does not match the live ZeRO stage."""


def _expert_ids(value) -> List[int]:
    """Normalize an expert id field (scalar or sequence) to a list of ints."""
    if value is None:
        return []
    if isinstance(value, (list, tuple, set)):
        result = []
        for item in value:
            try:
                result.append(int(item))
            except (TypeError, ValueError):
                continue
        return result
    try:
        return [int(value)]
    except (TypeError, ValueError):
        return []


def _is_expert_param(key: str) -> bool:
    try:
        from .pec import is_expert_param
        return is_expert_param(key)
    except Exception:
        low = (key or "").lower()
        return "expert" in low and "moe.gate.wg.weight" not in low


def missing_expert_ids_from_metadata(metadata: Any) -> Set[int]:
    """Return the union of expert ids missing from ``metadata``.

    Kept for backward compatibility; new code should use
    :func:`missing_experts_per_layer`.
    """
    missing = missing_experts_per_layer(metadata)
    result: Set[int] = set()
    for ids in missing.values():
        result.update(ids)
    return result


def missing_experts_per_layer(metadata: Any) -> Dict[int, Set[int]]:
    """Return ``{layer_id: {expert ids absent from this checkpoint}}``.

    Supports both schema-v2 metadata (``moe_layer_indices`` +
    ``experts_per_layer``) and the older flat ``num_moe_layers`` /
    ``num_experts`` form.
    """
    if metadata is None:
        return {}
    if not isinstance(metadata, dict):
        try:
            metadata = metadata.to_dict()
        except Exception:
            return {}
    if not isinstance(metadata, dict):
        return {}

    layers = metadata.get("moe_layer_indices")
    if layers:
        try:
            layers = [int(x) for x in layers]
        except (TypeError, ValueError):
            layers = []
    else:
        try:
            num_layers = int(metadata.get("num_moe_layers", 0) or 0)
        except (TypeError, ValueError):
            num_layers = 0
        layers = list(range(num_layers)) if num_layers > 0 else []

    experts_per_layer = metadata.get("experts_per_layer") or {}
    num_experts = metadata.get("num_experts", 0)
    if isinstance(num_experts, (list, tuple)):
        num_experts = max(num_experts) if num_experts else 0
    try:
        num_experts = int(num_experts)
    except (TypeError, ValueError):
        num_experts = 0

    saved_raw = metadata.get("checkpointed_expert_ids", [])
    saved_by_layer: Dict[int, Set[int]] = {}
    if isinstance(saved_raw, dict):
        for layer, ids in saved_raw.items():
            try:
                layer_id = int(layer)
            except (TypeError, ValueError):
                continue
            saved_by_layer[layer_id] = set(_expert_ids(ids))
    else:
        saved_list = saved_raw if isinstance(saved_raw, (list, tuple)) else []
        for ordinal, layer in enumerate(layers):
            ids = saved_list[ordinal] if ordinal < len(saved_list) else []
            saved_by_layer[int(layer)] = set(_expert_ids(ids))

    if not layers and saved_by_layer:
        layers = sorted(saved_by_layer)

    result: Dict[int, Set[int]] = {}
    for layer in layers:
        layer_id = int(layer)
        layer_count = experts_per_layer.get(layer_id)
        if layer_count is None:
            layer_count = experts_per_layer.get(str(layer_id))
        if layer_count is None:
            layer_count = num_experts
        try:
            layer_count = int(layer_count)
        except (TypeError, ValueError):
            layer_count = 0
        saved = saved_by_layer.get(layer_id, set())
        result[layer_id] = set(range(max(0, layer_count))) - saved
    return result


def missing_expert_ids_from_state(state_dict: Any) -> Set[int]:
    if not isinstance(state_dict, dict):
        return set()
    return missing_expert_ids_from_metadata(state_dict.get("moc_metadata", None))


# ---------------------------------------------------------------------------
# Priority 3: two-level recovery
# ---------------------------------------------------------------------------
def _selection_from_metadata(metadata: Dict[str, Any]) -> Dict[int, List[int]]:
    if not isinstance(metadata, dict):
        return {}
    saved = metadata.get("checkpointed_expert_ids", [])
    if isinstance(saved, dict):
        result = {}
        for layer, ids in saved.items():
            try:
                layer_id = int(layer)
            except (TypeError, ValueError):
                continue
            result[layer_id] = _expert_ids(ids)
        return result

    layers = metadata.get("moe_layer_indices")
    if layers:
        try:
            layers = [int(x) for x in layers]
        except (TypeError, ValueError):
            layers = []
    else:
        try:
            num_layers = int(metadata.get("num_moe_layers", 0) or 0)
        except (TypeError, ValueError):
            num_layers = 0
        layers = list(range(num_layers)) if num_layers > 0 else []

    saved_list = saved if isinstance(saved, (list, tuple)) else []
    result: Dict[int, List[int]] = {}
    for ordinal, layer in enumerate(layers):
        ids = saved_list[ordinal] if ordinal < len(saved_list) else []
        result[int(layer)] = _expert_ids(ids)
    return result


def _metadata_from_selection(selection: Dict[int, List[int]], index) -> Dict[str, Any]:
    selection = selection or {}
    layers = sorted(int(layer) for layer in selection.keys())
    if not layers and index is not None:
        layers = list(index.moe_layer_indices)
    saved = [
        _expert_ids(selection.get(layer, selection.get(str(layer), [])))
        for layer in layers
    ]
    if index is not None:
        experts_per_layer = {
            str(layer): int(index.experts_per_layer.get(layer, 0))
            for layer in layers
        }
        num_experts = int(max(index.experts_per_layer.values() or [1]))
    else:
        experts_per_layer = {
            str(layer): (max(saved[ordinal]) + 1 if saved[ordinal] else 0)
            for ordinal, layer in enumerate(layers)
        }
        num_experts = max([v for v in experts_per_layer.values()] or [1])
    return {
        "schema": 2,
        "moe_layer_indices": layers,
        "experts_per_layer": experts_per_layer,
        "checkpointed_expert_ids": saved,
        "num_experts": num_experts,
    }


def _infer_storage_root(storage_dir: Optional[str]) -> Optional[str]:
    if not storage_dir:
        return storage_dir
    normalized = os.path.normpath(storage_dir)
    if os.path.basename(normalized) == "moc":
        return os.path.dirname(os.path.dirname(normalized))
    return normalized


def _load_tmpfs_snapshot(shm_root: Optional[str],
                         pstate: MoCParallelState,
                         iteration: int,
                         index=None) -> Optional[Dict[str, Any]]:
    if not shm_root or not os.path.isdir(shm_root):
        return None
    prefixes = ["snapshot_dp{:04d}_tp{:04d}_pp{:04d}_".format(
        pstate.dp_rank, pstate.tp_rank, pstate.pp_rank)]
    if pstate.tp_rank == 0 and pstate.pp_rank == 0:
        # Legacy tmpfs snapshots have no TP/PP fields and are unambiguous only
        # for rank (0, 0).
        prefixes.append("snapshot_dp{:04d}_".format(pstate.dp_rank))
    candidates = [
        os.path.join(shm_root, name)
        for name in os.listdir(shm_root)
        if name.endswith(".pt")
        and any(name.startswith(prefix) for prefix in prefixes)
    ]
    if not candidates:
        return None
    exact = [
        path for path in candidates
        if "iter{:07d}".format(iteration) in os.path.basename(path)
    ]
    pool = exact or candidates
    pool.sort(key=os.path.getmtime, reverse=True)
    for path in pool:
        try:
            data = torch.load(
                path, map_location="cpu", weights_only=False)
        except Exception:
            continue
        if not isinstance(data, dict):
            continue
        if data.get("dp_rank", pstate.dp_rank) != pstate.dp_rank:
            continue
        if data.get("tp_rank", pstate.tp_rank) != pstate.tp_rank:
            continue
        if data.get("pp_rank", pstate.pp_rank) != pstate.pp_rank:
            continue
        metadata = data.get("moc_metadata")
        if not isinstance(metadata, dict) or not metadata:
            selection = data.get("selection") or {}
            metadata = _metadata_from_selection(selection, index)
        return {
            "model": data.get("tensors", {}),
            "optimizer": data.get("optimizer", {}),
            "client_state": data.get("client_state", {}),
            "moc_metadata": metadata,
            "snapshot_path": path,
            "_loaded_path": path,
            "zero3": bool(data.get("zero3", False)),
            "zero3_shards": data.get("zero3_shards", {}) or {},
            "autoep_experts": data.get("autoep_experts", {}) or {},
            "autoep_expert_slices": data.get("autoep_expert_slices", {}) or {},
        }
    return None


def _load_storage_payload(iteration: int,
                          pstate: MoCParallelState,
                          storage_dir: Optional[str]) -> Optional[Dict[str, Any]]:
    if not storage_dir:
        return None

    def _load(path: str) -> Optional[Dict[str, Any]]:
        try:
            data = torch.load(path, map_location="cpu", weights_only=False)
        except Exception:
            return None
        if isinstance(data, dict):
            data.setdefault("_loaded_path", path)
            return data
        return None

    if os.path.isdir(storage_dir):
        shard_names = [
            "shard_dp{:04d}_tp{:04d}_pp{:04d}_iter{:07d}.pt".format(
                pstate.dp_rank, pstate.tp_rank, pstate.pp_rank, iteration),
            "shard_dp{:04d}_tp{:04d}_pp{:04d}.pt".format(
                pstate.dp_rank, pstate.tp_rank, pstate.pp_rank),
            "shard_dp{:04d}_tp{:02d}_pp{:02d}.pt".format(
                pstate.dp_rank, pstate.tp_rank, pstate.pp_rank),
        ]
        persist_names = [
            "persist_dp{:04d}_tp{:04d}_pp{:04d}_iter{:07d}.pt".format(
                pstate.dp_rank, pstate.tp_rank, pstate.pp_rank, iteration),
        ]
        if pstate.tp_rank == 0 and pstate.pp_rank == 0:
            persist_names.append("persist_dp{:04d}_iter{:07d}.pt".format(
                pstate.dp_rank, iteration))
        # The complete shard is the primary format.  Persist is only a
        # fallback when this rank's shard is absent or unreadable.
        for name in shard_names + persist_names:
            path = os.path.join(storage_dir, name)
            if not os.path.exists(path):
                continue
            data = _load(path)
            if data is not None:
                return data

        # Any persist file for this exact rank in the iteration directory.
        prefixes = ["persist_dp{:04d}_tp{:04d}_pp{:04d}_".format(
            pstate.dp_rank, pstate.tp_rank, pstate.pp_rank)]
        if pstate.tp_rank == 0 and pstate.pp_rank == 0:
            prefixes.append("persist_dp{:04d}_".format(pstate.dp_rank))
        for name in sorted(os.listdir(storage_dir)):
            if not name.endswith(".pt"):
                continue
            if not any(name.startswith(prefix) for prefix in prefixes):
                continue
            data = _load(os.path.join(storage_dir, name))
            if data is not None:
                return data

    # A restarted rank may have lost its current shard.  Walk older
    # iterations, preferring a complete shard over a persist subset within the
    # same iteration.
    root = _infer_storage_root(storage_dir)
    if root and os.path.isdir(root):
        candidates = []
        for name in os.listdir(root):
            if not name.startswith("iter_"):
                continue
            try:
                iter_id = int(name[len("iter_"):])
            except ValueError:
                continue
            if iter_id > iteration:
                continue
            moc = os.path.join(root, name, "moc")
            if not os.path.isdir(moc):
                continue
            shard_names = [
                "shard_dp{:04d}_tp{:04d}_pp{:04d}_iter{:07d}.pt".format(
                    pstate.dp_rank, pstate.tp_rank, pstate.pp_rank, iter_id),
                "shard_dp{:04d}_tp{:04d}_pp{:04d}.pt".format(
                    pstate.dp_rank, pstate.tp_rank, pstate.pp_rank),
                "shard_dp{:04d}_tp{:02d}_pp{:02d}.pt".format(
                    pstate.dp_rank, pstate.tp_rank, pstate.pp_rank),
            ]
            persist_names = [
                "persist_dp{:04d}_tp{:04d}_pp{:04d}_iter{:07d}.pt".format(
                    pstate.dp_rank, pstate.tp_rank, pstate.pp_rank, iter_id),
            ]
            if pstate.tp_rank == 0 and pstate.pp_rank == 0:
                persist_names.append("persist_dp{:04d}_iter{:07d}.pt".format(
                    pstate.dp_rank, iter_id))
            for priority, candidate in enumerate(shard_names + persist_names):
                path = os.path.join(moc, candidate)
                if os.path.exists(path):
                    candidates.append((-iter_id, priority, path))
        candidates.sort()
        for _negative_iteration, _priority, path in candidates:
            data = _load(path)
            if data is not None:
                return data
    return None


def _fill_from_older_versions(payload: Dict[str, Any],
                              missing: Dict[int, Set[int]],
                              index,
                              storage_root: Optional[str],
                              pstate: MoCParallelState,
                              current_iteration: int,
                              plan: Optional[ShardingPlan] = None,
                              zero3: bool = False,
                              model=None) -> int:
    """Fill missing local keys from this rank's newest older persist/shard."""
    if index is None or not storage_root:
        return 0
    entries = MoCIndex(storage_root).all_entries(
        dp_rank=pstate.dp_rank, tp_rank=pstate.tp_rank,
        pp_rank=pstate.pp_rank)
    if not entries:
        return 0
    from .parallel_state import unwrap_model
    params = (dict(unwrap_model(model).named_parameters())
              if model is not None else {})
    model_state = payload.get("model") or {}
    payload["model"] = model_state
    cache: Dict[str, Any] = {}
    zero3_shards = payload.get("zero3_shards") or {}
    payload["zero3_shards"] = zero3_shards
    autoep_experts = payload.get("autoep_experts") or {}
    payload["autoep_experts"] = autoep_experts
    autoep_slices = payload.get("autoep_expert_slices") or {}
    payload["autoep_expert_slices"] = autoep_slices
    autoep_sources = payload.get("autoep_expert_sources") or {}
    payload["autoep_expert_sources"] = autoep_sources
    sources = payload.get("zero3_shard_sources") or {}
    payload["zero3_shard_sources"] = sources
    incompatible = payload.get("zero3_incompatible_shards") or []
    payload["zero3_incompatible_shards"] = incompatible
    copied = 0

    def _old_metadata(old: Dict[str, Any], key: str) -> Optional[Dict[str, Any]]:
        shards = old.get("zero3_shards") or {}
        metadata = shards.get(key)
        if isinstance(metadata, dict) and metadata:
            return metadata
        moc_metadata = old.get("moc_metadata")
        if isinstance(moc_metadata, dict):
            shards = moc_metadata.get("zero3_shards") or {}
            metadata = shards.get(key)
            if isinstance(metadata, dict) and metadata:
                return metadata
        return None

    def _validate_old_shard(key: str, tensor: Any,
                            metadata: Dict[str, Any]) -> None:
        if not torch.is_tensor(tensor):
            raise ValueError("older shard is not a tensor")
        saved_shape = metadata.get("shard_shape")
        if saved_shape is not None:
            saved_shape = tuple(int(x) for x in saved_shape)
            if saved_shape != tuple(int(x) for x in tensor.shape):
                raise ValueError(
                    "saved shard_shape does not match stored tensor")
        saved_numel = metadata.get("shard_numel")
        if saved_numel is not None and int(saved_numel) != int(tensor.numel()):
            raise ValueError(
                "saved shard_numel does not match stored tensor")
        param = params.get(key)
        if param is not None:
            validate_shard_metadata(
                param, metadata, name=key,
                fallback_rank=pstate.dp_rank,
                fallback_world=pstate.dp_size)
            return
        spec = index.specs.get(key)
        if spec is None:
            raise ValueError("key is not present in the live parameter index")
        saved_param_shape = metadata.get("param_shape")
        if saved_param_shape is None or tuple(
                int(x) for x in saved_param_shape) != tuple(spec.shape):
            raise ValueError("saved param_shape does not match live index")
        saved_rank = metadata.get("partition_rank")
        saved_world = metadata.get("partition_world_size")
        if saved_rank is None or saved_world is None:
            raise ValueError("missing partition rank/world metadata")
        if int(saved_rank) != int(pstate.dp_rank):
            raise ValueError("partition_rank does not match this rank")
        if int(saved_world) != int(pstate.dp_size):
            raise ValueError("partition_world_size does not match DP size")

    def _try_fill(key: str) -> int:
        if key in model_state:
            return 0
        candidates = [
            entry for entry in entries
            if entry.key == key
            and (current_iteration <= 0
                 or entry.iteration < current_iteration)
        ]
        candidates.sort(key=lambda e: (
            -int(e.iteration), 0 if e.kind == "shard" else 1))
        for entry in candidates:
            path = entry.path
            if not path or not os.path.exists(path):
                continue
            if path not in cache:
                try:
                    cache[path] = torch.load(
                        path, map_location="cpu", weights_only=False)
                except Exception:
                    cache[path] = None
            old = cache[path]
            if not isinstance(old, dict):
                continue
            old_model = old.get("model") or {}
            if key not in old_model:
                continue
            if zero3:
                if not payload_is_zero3(old):
                    continue
                metadata = _old_metadata(old, key)
                if metadata is None:
                    continue
                try:
                    _validate_old_shard(key, old_model[key], metadata)
                except Exception as exc:
                    incompatible.append({
                        "key": key,
                        "iteration": int(entry.iteration),
                        "path": path,
                        "reason": str(exc),
                    })
                    continue
                model_state[key] = old_model[key]
                zero3_shards[key] = metadata
                sources[key] = {
                    "iteration": int(entry.iteration),
                    "path": path,
                    "kind": entry.kind,
                }
            else:
                model_state[key] = old_model[key]
            return 1
        return 0

    def _try_fill_autoep(key: str, expected_shape) -> int:
        """Fill one logical AutoEP expert slice from an older checkpoint."""
        if key in autoep_experts:
            return 0
        candidates = [
            entry for entry in entries
            if entry.key == key
            and (current_iteration <= 0
                 or entry.iteration < current_iteration)
        ]
        candidates.sort(key=lambda e: (
            -int(e.iteration), 0 if e.kind == "shard" else 1))
        for entry in candidates:
            path = entry.path
            if not path or not os.path.exists(path):
                continue
            if path not in cache:
                try:
                    cache[path] = torch.load(
                        path, map_location="cpu", weights_only=False)
                except Exception:
                    cache[path] = None
            old = cache[path]
            if not isinstance(old, dict):
                continue
            old_autoep = old.get("autoep_experts") or {}
            tensor = old_autoep.get(key)
            if not torch.is_tensor(tensor):
                continue
            if expected_shape and tuple(tensor.shape) != tuple(
                    int(x) for x in expected_shape):
                continue
            autoep_experts[key] = tensor
            old_meta = old.get("autoep_expert_slices") or {}
            metadata = old_meta.get(key)
            if isinstance(metadata, dict):
                autoep_slices[key] = metadata
            autoep_sources[key] = {
                "iteration": int(entry.iteration),
                "path": path,
                "kind": entry.kind,
            }
            return 1
        return 0

    for layer, expert_ids in (missing or {}).items():
        for expert_id in expert_ids:
            for key in index.expert_keys(layer, expert_id):
                copied += _try_fill(key)
            # AutoEP grouped experts: search older checkpoints for the
            # logical ``param::expert::id`` slices that were intentionally
            # not selected in the latest checkpoint.
            if getattr(index, "autoep_layouts", None):
                layout = index.autoep_layouts.get(int(layer))
                if layout is not None and layout.owns(int(expert_id)):
                    for proj, name in layout.projection_names.items():
                        key = autoep_expert_key(name, int(expert_id))
                        copied += _try_fill_autoep(
                            key, layout.expert_shapes.get(proj))

    # Restarted nodes may also be missing a non-expert bucket they own in the
    # canonical snapshot plan.
    if zero3:
        # Under ZeRO-3 every rank owns a partition of every non-expert
        # parameter, so fill any missing local non-expert shard.
        for bucket in index.non_expert_buckets():
            for key in bucket.keys:
                copied += _try_fill(key)
    elif plan is not None:
        for bucket in index.non_expert_buckets():
            if plan.bucket_owner.get(bucket.name) != pstate.dp_rank:
                continue
            for key in bucket.keys:
                copied += _try_fill(key)
    if zero3 and isinstance(payload.get("moc_metadata"), dict):
        payload["moc_metadata"]["zero3_shards"] = zero3_shards
    return copied


def broadcast_non_expert(model, index, plan: Optional[ShardingPlan],
                         pstate: MoCParallelState,
                         local_payload: Dict[str, Any],
                         dp_group=None) -> None:
    """Reconstruct full non-expert parameters from their bucket owners."""
    if payload_is_zero3(local_payload):
        # ZeRO-3 payloads hold local partitions; there is nothing to gather.
        return
    params = dict(unwrap_model(model).named_parameters())
    local_model = (local_payload or {}).get("model", {})

    if not torch.distributed.is_initialized():
        # Single-process/tool path: copy the local non-expert tensors directly.
        for bucket in index.non_expert_buckets():
            for key in bucket.keys:
                param = params.get(key)
                tensor = local_model.get(key)
                if param is not None and tensor is not None:
                    param.data.copy_(tensor.to(param.device))
        return

    if plan is None or not getattr(plan, "bucket_owner", None):
        return
    if dp_group is None:
        from megatron.core import mpu
        dp_group = mpu.get_data_parallel_group()

    for bucket in index.non_expert_buckets():
        owner = plan.bucket_owner.get(bucket.name, 0)
        src = torch.distributed.get_global_rank(dp_group, owner)
        for key in bucket.keys:
            param = params.get(key)
            if param is None:
                continue
            tensor = local_model.get(key)
            if tensor is None:
                tensor = torch.zeros_like(
                    param.detach(), device=param.device)
            else:
                tensor = tensor.to(param.device)
            torch.distributed.broadcast(
                tensor, src=src, group=dp_group)
            param.data.copy_(tensor)


def _all_ranks_have_payload(has_payload: bool) -> bool:
    """Collectively require every rank to have a local payload."""
    if not torch.distributed.is_initialized():
        return has_payload
    try:
        backend = torch.distributed.get_backend()
    except Exception:
        backend = None
    if backend == "nccl" and torch.cuda.is_available():
        device = torch.cuda.current_device()
    else:
        device = "cpu"
    flag = torch.tensor(
        [1 if has_payload else 0], dtype=torch.int32, device=device)
    torch.distributed.all_reduce(
        flag, op=torch.distributed.ReduceOp.MIN)
    return bool(flag.item())


def gather_expert_slices(model, index, plan: Optional[ShardingPlan],
                         pstate: MoCParallelState,
                         local_payload: Dict[str, Any],
                         ep_groups=None) -> None:
    """Reassemble EE tensor slices across the EP replica groups."""
    if plan is None or payload_is_zero3(local_payload):
        return
    params = dict(unwrap_model(model).named_parameters())
    local_model = (local_payload or {}).get("model", {})

    for _layer, _expert_id, key in index.iter_expert_keys():
        shard = plan.owns(pstate.dp_rank, key)
        if shard is None:
            continue
        param = params.get(key)
        if param is None:
            continue
        tensor = local_model.get(key)
        if param.dim() == 0:
            if tensor is not None:
                param.data.copy_(tensor.to(param.device))
            continue
        if (not torch.distributed.is_initialized()
                or ep_groups is None or pstate.ep_groups <= 1):
            if tensor is not None:
                param.data.narrow(
                    shard.dim, shard.start, shard.end - shard.start
                ).copy_(tensor.to(param.device))
            continue

        if tensor is None:
            shape = list(param.shape)
            shape[shard.dim] = shard.end - shard.start
            tensor = torch.zeros(
                shape, dtype=param.dtype, device=param.device)
        else:
            tensor = tensor.to(param.device)
        group = ep_groups[pstate.ep_rank]
        # The EE slices can have different lengths (uneven chunking), so
        # all_gather would require padding. Each replica instead contributes
        # its slice into a full-size zero tensor and the group sums them.
        full = torch.zeros_like(param.detach(), device=param.device)
        full.narrow(
            shard.dim, shard.start, shard.end - shard.start
        ).copy_(tensor)
        torch.distributed.all_reduce(
            full, op=torch.distributed.ReduceOp.SUM, group=group)
        param.data.copy_(full)


def load_two_level(model, optimizer, index, plan: Optional[ShardingPlan],
                   pstate: MoCParallelState, ep_groups,
                   iteration: int, healthy: bool,
                   shm_root: Optional[str], storage_dir: Optional[str],
                   storage_root: Optional[str] = None
                   ) -> Tuple[Dict[str, Any], Optional[Dict[str, Any]]]:
    """Load a MoC checkpoint for a healthy or restarted rank.

    Returns ``(payload, client_state)``. ``payload['model']`` contains the
    local tensors after reconstruction. Returns ``({}, None)`` when no MoC
    checkpoint is available and the caller should fall back to the standard
    loader.
    """
    payload = None
    if healthy:
        payload = _load_tmpfs_snapshot(
            shm_root, pstate, iteration, index)
    if payload is None:
        payload = _load_storage_payload(
            iteration, pstate, storage_dir)
    if not _all_ranks_have_payload(payload is not None):
        # Partial availability: fall back on every rank so the collectives
        # below are never entered by only a subset of ranks.
        return {}, None
    if payload is None:
        return {}, None

    local_metadata = payload.get("moc_metadata")
    if not isinstance(local_metadata, dict):
        local_metadata = _metadata_from_selection(
            payload.get("selection") or {}, index)
    payload["moc_metadata"] = local_metadata
    metadata = local_metadata

    # Use rank 0's metadata as the canonical selection/sharding plan so every
    # rank enters the reconstruction collectives with the same layout. Keep
    # the local metadata separately: a restarted rank may have persisted only
    # K_persist experts and must fill its K_snapshot-only experts from older
    # versions.
    if torch.distributed.is_initialized():
        metadata_box = [metadata]
        torch.distributed.broadcast_object_list(metadata_box, src=0)
        metadata = metadata_box[0]
        payload["moc_metadata"] = metadata

    selection = _selection_from_metadata(metadata)
    if not selection and isinstance(payload.get("selection"), dict):
        selection = {
            int(layer): _expert_ids(ids)
            for layer, ids in payload["selection"].items()
        }

    metadata.setdefault(
        "sharding_strategy", getattr(plan, "strategy", "none"))
    strategy = metadata.get("sharding_strategy", "none")

    # The non-expert bucket ownership and EE slice layout are defined by the
    # full K_snapshot selection, not the smaller K_persist subset. Use the
    # persisted snapshot selection when it is available.
    plan_metadata = dict(metadata)
    if metadata.get("snapshot_expert_ids"):
        plan_metadata["checkpointed_expert_ids"] = \
            metadata["snapshot_expert_ids"]
    plan_selection = _selection_from_metadata(plan_metadata)
    if not plan_selection:
        plan_selection = selection
    if plan_selection and index is not None and pstate is not None:
        try:
            plan = build_sharding_plan(
                index, pstate, plan_selection, strategy=strategy)
        except Exception:
            pass

    missing_metadata = local_metadata
    if isinstance(local_metadata, dict) and local_metadata.get(
            "persisted_expert_ids"):
        # A persist payload contains only its local K_persist subset even
        # though its metadata carries the canonical K_snapshot union.  Empty
        # ``persisted_expert_ids`` means the field was not populated.
        missing_metadata = dict(local_metadata)
        missing_metadata["checkpointed_expert_ids"] = \
            local_metadata["persisted_expert_ids"]
    missing = missing_experts_per_layer(missing_metadata)
    root = storage_root or _infer_storage_root(storage_dir)
    payload_zero3 = payload_is_zero3(payload)
    model_zero3 = zero3_enabled(model)
    if model_zero3 and not payload_zero3:
        raise MoCCheckpointFormatError(
            "Cannot load ZeRO-2 full-tensor checkpoint into ZeRO-3 model "
            "without conversion")
    if payload_zero3 and not model_zero3:
        raise MoCCheckpointFormatError(
            "Cannot load ZeRO-3 shard checkpoint into a non-ZeRO-3 model "
            "without conversion")
    zero3 = payload_zero3
    if zero3:
        # Keep the ZeRO-3 shard metadata attached to the payload so the
        # caller and older-version fallback can validate partition shapes.
        payload["zero3"] = True
        payload["zero3_shards"] = payload.get("zero3_shards") or {}
    if index is not None and root:
        _fill_from_older_versions(
            payload, missing, index, root, pstate, int(iteration), plan,
            zero3=zero3, model=model)

    if zero3:
        # Option A recovery: copy rank-local `ds_tensor` shards back into the
        # local partition buffers. No broadcast/all-gather, so ZeRO-3 shards
        # are never combined across different EP groups.
        load_local_shards(model, payload, index=index, pstate=pstate)
        load_autoep_grouped_experts(
            model, payload, index=index, pstate=pstate)
    else:
        broadcast_non_expert(model, index, plan, pstate, payload)
        gather_expert_slices(model, index, plan, pstate, payload, ep_groups)

    if optimizer is not None and payload.get("optimizer"):
        try:
            optimizer.load_state_dict(payload["optimizer"])
        except Exception as exc:
            payload["optimizer_error"] = str(exc)

    # Megatron DistributedOptimizer keeps a separate sharded parameter state.
    if optimizer is not None:
        loaded_path = payload.get("_loaded_path")
        if loaded_path and os.path.basename(loaded_path).startswith(
                ("persist_dp", "shard_dp")):
            optimizer_dir = os.path.dirname(loaded_path)
        else:
            optimizer_dir = storage_dir
        from .dist_optimizer import load_parameter_state
        if load_parameter_state(optimizer, optimizer_dir):
            payload["distributed_optimizer_loaded"] = True

    return payload, payload.get("client_state")


def merge_expert_state_dicts(target: Any, source: Any) -> Any:
    """Copy expert params for missing experts from ``source`` into ``target``.

    Only keys that are expert parameters whose parsed expert id is in the set of
    ids missing from ``target``'s metadata are copied. Non-expert parameters are
    left untouched (latest checkpoint wins).
    """
    if not isinstance(target, dict) or not isinstance(source, dict):
        return target
    missing = missing_expert_ids_from_state(target)
    if not missing:
        return target

    def _expert_id(key: str):
        try:
            from .pec import expert_id_from_key
            return expert_id_from_key(key)
        except Exception:
            import re
            m = re.search(r"expert[s]?[._-]?(\d+)", str(key), re.IGNORECASE)
            return int(m.group(1)) if m else None

    def _merge_one(tgt, src):
        if not isinstance(tgt, dict) or not isinstance(src, dict):
            return
        for key in list(tgt.keys()):
            val = tgt[key]
            if isinstance(val, dict) and key in src and isinstance(src[key], dict):
                _merge_one(val, src[key])
                continue
            if not (isinstance(key, str) and _is_expert_param(key)):
                continue
            eid = _expert_id(key)
            if eid is None or eid not in missing:
                continue
            if key in src:
                tgt[key] = src[key]

    _merge_one(target, source)
    return target


def run_two_level_checkpoint(state_dict, k_snapshot=1, k_persist=1, num_buffers=3):
    """Run a synchronous two-level (snapshot + persist) checkpoint.

    Returns a tuple ``(manager, buffer)`` where ``manager`` is the
    ``TwoLevelCheckpointManager`` and ``buffer`` is the persisted
    ``CheckpointBuffer`` (recovery buffer).
    """
    from .two_level_manager import TwoLevelCheckpointManager
    mgr = TwoLevelCheckpointManager(
        k_snapshot=k_snapshot, k_persist=k_persist, enabled=True,
        num_buffers=num_buffers)
    buf = mgr.snapshot(state_dict, buffer_id=0)
    mgr.persist(buf)
    return mgr, buf


def recover_from_two_level(manager):
    """Return the latest recovery data from a two-level manager, if any."""
    if manager is None:
        return None
    try:
        return manager.get_recovery_data()
    except Exception:
        try:
            return manager.recover()
        except Exception:
            return None


def is_moc_checkpoint(state_dict: Any) -> bool:
    """Return True if ``state_dict`` carries valid MoC metadata."""
    if not isinstance(state_dict, dict):
        return False
    metadata = state_dict.get("moc_metadata", None)
    if metadata is None:
        return False
    if not isinstance(metadata, dict):
        try:
            metadata = metadata.to_dict()
        except Exception:
            return False
    required = ("checkpointed_expert_ids", "k_pec", "num_experts")
    return isinstance(metadata, dict) and all(k in metadata for k in required)


def shard_state_dict_for_rank(state_dict, rank, world_size, tp_size=1, pp_size=1):
    """Filter ``state_dict`` to the expert shard owned by ``rank``.

    Sharding is applied across DP/EP ranks only (not TP/PP). Non-expert params
    are retained on every rank.
    """
    if not isinstance(state_dict, dict):
        return state_dict
    if world_size is None or world_size < 1:
        world_size = 1
    tp_size = max(1, tp_size or 1)
    pp_size = max(1, pp_size or 1)
    shard_world = max(1, world_size // (tp_size * pp_size))
    shard_rank = (rank // (tp_size * pp_size)) % shard_world
    result = {}
    for key, value in state_dict.items():
        if not (isinstance(key, str) and _is_expert_param(key)):
            result[key] = value
            continue
        eid = None
        try:
            from .pec import expert_id_from_key
            eid = expert_id_from_key(key)
        except Exception:
            import re
            m = re.search(r"expert[s]?[._-]?(\d+)", key, re.IGNORECASE)
            eid = int(m.group(1)) if m else None
        if eid is None or (eid % shard_world) == shard_rank:
            result[key] = value
    return result


def bottleneck_expert_count(num_experts, world_size, tp_size=1, pp_size=1):
    """Return the max number of experts assigned to any shard rank."""
    tp_size = max(1, tp_size or 1)
    pp_size = max(1, pp_size or 1)
    shard_world = max(1, (world_size or 1) // (tp_size * pp_size))
    base = num_experts // shard_world
    rem = num_experts % shard_world
    return base + (1 if rem > 0 else 0)


class ExpertUpdateCounter:
    """Tracks per-expert unsaved update counts for load-aware selection (G4)."""

    def __init__(self, num_experts):
        self.num_experts = num_experts
        self.counts = [0] * num_experts

    def record(self, expert_id):
        if 0 <= expert_id < self.num_experts:
            self.counts[expert_id] += 1

    def as_dict(self):
        return {i: self.counts[i] for i in range(self.num_experts)}

    def reset(self):
        self.counts = [0] * self.num_experts


class TokenCounter:
    """Tracks tokens routed to non-checkpointed experts for PLT (G3)."""

    def __init__(self):
        self.lost_tokens = 0
        self.total_tokens = 0

    def record(self, lost, total):
        self.lost_tokens += max(0, lost)
        self.total_tokens += max(1, total)

    def plt(self):
        if self.total_tokens <= 0:
            return 0.0
        return self.lost_tokens / self.total_tokens

    def reset(self):
        self.lost_tokens = 0
        self.total_tokens = 0


def recover_missing_experts_deepspeed(model, load_dir, current_iteration):
    """Best-effort recovery of missing experts in DeepSpeed path (G10).

    Handles ZeRO-2 (direct state_dict) and ZeRO-3 (rank-local ds_tensor
    shards) without gathering the full model.
    """
    try:
        m = model
        while hasattr(m, "module"):
            m = m.module
        if not hasattr(m, "state_dict"):
            return False
        try:
            from megatron.checkpointing import _find_previous_checkpoint, _load_base_checkpoint
        except Exception:
            return False
        prev_dir = _find_previous_checkpoint(load_dir, current_iteration)
        if prev_dir is None:
            return False
        if zero3_enabled(m):
            # Copy only the missing experts' rank-local ds_tensor partitions
            # from the previous checkpoint; never gather the full model.
            try:
                from megatron.global_vars import get_args
                from .integration import ensure_moc_runtime
                args = get_args()
                ensure_moc_runtime(args, m)
                index = getattr(args, "moc_index", None)
                pstate = getattr(args, "moc_pstate", None)
                metadata = getattr(args, "moc_loaded_metadata", None)
                missing = missing_experts_per_layer(metadata)
                if not missing or index is None or pstate is None:
                    return False
                try:
                    prev_iteration = int(
                        os.path.basename(prev_dir).split("_")[-1])
                except (TypeError, ValueError):
                    prev_iteration = int(current_iteration or 1)
                storage_dir = os.path.join(prev_dir, "moc")
                payload = _load_storage_payload(
                    prev_iteration, pstate, storage_dir)
                if not payload or not payload_is_zero3(payload):
                    return False
                fill_before = int(current_iteration or prev_iteration + 1)
                _fill_from_older_versions(
                    payload, missing, index, load_dir, pstate, fill_before,
                    plan=None, zero3=True, model=m)
                wanted = set()
                for layer, expert_ids in missing.items():
                    for expert_id in expert_ids:
                        wanted.update(index.expert_keys(layer, expert_id))
                payload["model"] = {
                    key: tensor for key, tensor in
                    (payload.get("model") or {}).items()
                    if key in wanted
                }
                payload["zero3_shards"] = {
                    key: info for key, info in
                    (payload.get("zero3_shards") or {}).items()
                    if key in wanted
                }
                if not payload["model"]:
                    return False
                return load_local_shards(
                    m, payload, index=index, pstate=pstate) > 0
            except Exception:
                return False
        prev_state, _ = _load_base_checkpoint(prev_dir, rank0=False)
        if not isinstance(prev_state, dict):
            return False
        # ZeRO-2 / non-partitioned fallback
        cur_sd = m.state_dict()
        merge_expert_state_dicts(cur_sd, prev_state)
        m.load_state_dict(cur_sd, strict=False)
        return True
    except Exception:
        return False


def collect_expert_token_counts(model):
    """Aggregate per-expert token counts from SwitchMLP modules in ``model``."""
    counts = {}
    try:
        for mod in (getattr(model, "modules", lambda: [])()):
            if hasattr(mod, "get_token_counts"):
                gc = mod.get_token_counts()
                for i, c in enumerate(gc):
                    counts[i] = counts.get(i, 0) + int(c)
    except Exception:
        pass
    return counts


def reset_expert_token_counts(model):
    """Reset token counts on all SwitchMLP modules in ``model``."""
    try:
        for mod in (getattr(model, "modules", lambda: [])()):
            if hasattr(mod, "reset_token_counts"):
                mod.reset_token_counts()
    except Exception:
        pass


def update_token_counter_from_model(token_counter, model, missing_experts):
    """Feed real token counts into a TokenCounter for missing experts."""
    if token_counter is None:
        return
    counts = collect_expert_token_counts(model)
    lost = sum(v for k, v in counts.items() if k in (missing_experts or set()))
    total = sum(counts.values()) if counts else 0
    if total <= 0:
        total = 1
    token_counter.record(lost, total)


def update_expert_counter_from_model(expert_counter, model):
    """Feed per-expert counts into an ExpertUpdateCounter."""
    if expert_counter is None:
        return
    counts = collect_expert_token_counts(model)
    for eid, c in counts.items():
        for _ in range(c):
            expert_counter.record(eid)


def gather_sharded_checkpoint(state_dict, load_dir, iteration):
    """Aggregate expert params from all ranks' shards into ``state_dict`` (G5)."""
    if not isinstance(state_dict, dict):
        return state_dict
    meta = state_dict.get('moc_metadata', None)
    if not (isinstance(meta, dict) and meta.get('sharded')):
        return state_dict
    try:
        import os, re
        from megatron.checkpointing import get_checkpoint_name
        world_size = 1
        try:
            import torch.distributed as _dist
            if _dist.is_initialized():
                world_size = _dist.get_world_size()
        except Exception:
            world_size = 1
        if world_size <= 1:
            return state_dict
        for r in range(world_size):
            try:
                cname = get_checkpoint_name(load_dir, iteration, False)
            except Exception:
                break
            cname_r = re.sub(r'mp_rank_\d+', 'mp_rank_{:02d}'.format(r), cname)
            if not os.path.exists(cname_r):
                continue
            try:
                import torch
                other = torch.load(
                    cname_r, map_location='cpu', weights_only=False)
            except Exception:
                other = None
            if not isinstance(other, dict):
                continue
            for key in ('model',):
                if key in state_dict and key in other and isinstance(state_dict[key], dict) and isinstance(other[key], dict):
                    for k, v in other[key].items():
                        if isinstance(k, str) and 'expert' in k.lower():
                            state_dict[key][k] = v
            for i in range(10):
                key = 'model%d' % i
                if key in state_dict and key in other and isinstance(state_dict[key], dict) and isinstance(other[key], dict):
                    for k, v in other[key].items():
                        if isinstance(k, str) and 'expert' in k.lower():
                            state_dict[key][k] = v
    except Exception:
        pass
    return state_dict


def has_missing_experts(state_dict: Any) -> bool:
    return bool(missing_expert_ids_from_state(state_dict))


def apply_fault_to_plt(tracker, missing_count, num_experts, lost_tokens=None,
                      total_tokens=None, topk=1, layer_idx=0):
    """Record a fault in ``tracker`` and return the resulting PLT.

    ``missing_count`` experts were stale/recovered, used as a proxy for lost
    updates when explicit token counts are unavailable.
    """
    if tracker is None:
        return 0.0
    if lost_tokens is None:
        lost_tokens = max(0, int(missing_count))
    if total_tokens is None:
        total_tokens = max(1, int(num_experts))
    try:
        tracker.record_fault(layer_idx=layer_idx, lost_tokens=lost_tokens,
                            total_tokens=total_tokens, topk=topk)
    except Exception:
        try:
            tracker.record(layer_idx, lost_tokens, total_tokens, topk)
        except Exception:
            return getattr(tracker, "plt", lambda: 0.0)() if callable(getattr(tracker, "plt", None)) else 0.0
    try:
        return tracker.plt()
    except Exception:
        try:
            return tracker.compute_plt()
        except Exception:
            return 0.0


def adjust_dynamic_k(dynamic_k, plt_value, history=None):
    """Adjust ``dynamic_k`` based on ``plt_value``; record changes in ``history``."""
    if dynamic_k is None:
        return None
    try:
        before = dynamic_k.current_k()
    except Exception:
        before = getattr(dynamic_k, "k", None)
    try:
        dynamic_k.adjust(plt_value)
    except Exception:
        try:
            dynamic_k.adjust_for_fault(plt_value)
        except Exception:
            return before
    try:
        after = dynamic_k.current_k()
    except Exception:
        after = getattr(dynamic_k, "k", before)
    if history is not None and after != before:
        try:
            history.append(after)
        except Exception:
            pass
    return after