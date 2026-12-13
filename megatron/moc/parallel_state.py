"""Parallel-state helpers for MoC (DP / EP / TP / PP).

``megatron.core.mpu`` has no expert-parallel (EP) API in this tree, so EP
state is read from the DeepSpeed MoE modules. DeepSpeed's MoE keeps
``ep_size``, ``ep_rank``, ``num_local_experts`` and ``local_expert_indices``
on the expert container (``module.deepspeed_moe.experts``), not on ``mpu``.
"""

from dataclasses import dataclass
from typing import Any, Iterable, List, Optional

import torch.distributed as dist


@dataclass(frozen=True)
class MoCParallelState:
    dp_rank: int
    dp_size: int
    ep_rank: int
    ep_size: int
    tp_rank: int
    tp_size: int
    pp_rank: int
    pp_size: int
    global_rank: int
    global_size: int

    @property
    def ep_groups(self) -> int:
        """Number of replica EP groups (DP_size / EP_size)."""
        return max(1, self.dp_size // max(1, self.ep_size))

    @property
    def ep_replica_rank(self) -> int:
        """Index of this rank's EP group in ``[0, ep_groups)``."""
        return max(0, self.dp_rank // max(1, self.ep_size))


def unwrap_model(model: Any) -> Any:
    """Accept a list of pipeline modules, an engine, or a plain module."""
    if isinstance(model, (list, tuple)):
        if not model:
            return model
        model = model[0]
    while hasattr(model, "module"):
        model = model.module
    return model


def _attr_chain(module: Any, name: str, default: Any = None) -> Any:
    """Look for ``name`` on the module, its deepspeed_moe and expert containers."""
    candidates = [
        module,
        getattr(module, "deepspeed_moe", None),
        getattr(getattr(module, "deepspeed_moe", None), "experts", None),
        getattr(module, "experts", None),
    ]
    for obj in candidates:
        if obj is not None and hasattr(obj, name):
            return getattr(obj, name)
    return default


def _expert_container_size(module: Any) -> Optional[int]:
    """Return the number of experts for SwitchMLP/DeepSpeed MoE containers."""
    experts = getattr(module, "experts", None)
    if experts is None:
        experts = getattr(getattr(module, "deepspeed_moe", None), "experts", None)
    if experts is None:
        return None
    try:
        return len(experts)
    except TypeError:
        return None


def _is_autoep_module(module: Any) -> bool:
    """Structural AutoEP detection without importing the adapter (cycle-free)."""
    if getattr(module, "_is_autoep_layer", False):
        return True
    experts = getattr(module, "experts", None)
    return (experts is not None
            and getattr(module, "num_local_experts", None) is not None
            and all(hasattr(experts, name) for name in ("w1", "w2", "w3")))


def _is_moe_module(module: Any) -> bool:
    if _is_autoep_module(module):
        return True
    n_local = _attr_chain(module, "num_local_experts", None)
    local_ids = _attr_chain(module, "local_expert_indices", None)
    if n_local is not None and local_ids is not None:
        return True
    n_experts = _attr_chain(module, "num_experts", None)
    if isinstance(n_experts, (list, tuple)):
        n_experts = max(n_experts) if n_experts else 0
    if n_experts is not None and n_experts > 1 and \
            _attr_chain(module, "ep_size", None) is not None:
        return True
    if _expert_container_size(module) is not None and \
            (getattr(module, "router", None) is not None or
             getattr(module, "gate", None) is not None):
        return True
    return False


def iter_moe_modules(model: Any) -> Iterable[Any]:
    """Yield the outermost DeepSpeed/Switch MoE modules that own experts.

    DeepSpeed nests ``MOELayer``/``Experts`` inside the ``MoE`` wrapper; both
    pass the attribute checks, so keep only the outermost candidate to avoid
    duplicate expert indexing and duplicate token-accounting hooks.
    """
    root = unwrap_model(model)
    if not hasattr(root, "named_modules"):
        return
    named = [(name, module) for name, module in root.named_modules()
             if _is_moe_module(module)]
    for name, module in named:
        if any(name != other and name.startswith(other + ".")
               for other, _ in named):
            continue
        yield module


def get_num_experts(module: Any) -> int:
    """Best-effort number of experts in a MoE module."""
    n_experts = _attr_chain(module, "num_experts", None)
    if n_experts is not None:
        if isinstance(n_experts, (list, tuple)):
            n_experts = max(n_experts) if n_experts else 1
        return int(n_experts)
    size = _expert_container_size(module)
    return int(size) if size is not None else 1


def local_to_global_expert_indices(num_experts: int, ep_rank: int = 0,
                                   ep_size: int = 1) -> List[int]:
    """Map consecutive local expert slots to global ids.

    DeepSpeed's ``MOELayer`` reshapes the all-to-all output as
    ``(ep_size, num_local_experts, ...)`` and ``DeepSpeedEngine`` uses
    ``global_expert_id = ep_rank * num_local_experts + local_expert_id`` for
    saving/loading.  The MoC index and PEC schedule must use the same
    contiguous mapping.
    """
    num_experts = int(num_experts)
    ep_size = max(1, int(ep_size))
    if ep_size == 1 or num_experts <= 0:
        return list(range(max(0, num_experts)))
    num_local = num_experts // ep_size
    start = max(0, int(ep_rank)) * num_local
    return list(range(start, min(num_experts, start + num_local)))


def get_local_expert_indices(module: Any) -> List[int]:
    """Map local expert slots to global expert ids.

    DeepSpeed's ``MoE`` wrapper exposes ``num_local_experts``/``ep_size`` but
    no ``local_expert_indices``.  We derive the EP rank from the DeepSpeed
    expert-parallel process group (never the global rank) and use the
    contiguous layout used by DeepSpeed's dispatch and checkpoint engine.
    """
    local_ids = _attr_chain(module, "local_expert_indices", None)
    if local_ids is not None:
        return [int(x) for x in local_ids]

    num_experts = get_num_experts(module)
    ep_size = int(_attr_chain(module, "ep_size", 1) or 1)
    if ep_size <= 1 or num_experts <= 0:
        return list(range(num_experts))

    ep_rank = None
    ds_moe = getattr(module, "deepspeed_moe", None)
    group = getattr(ds_moe, "ep_group", None)
    if group is not None:
        try:
            if dist.is_initialized():
                ep_rank = int(dist.get_rank(group=group))
        except Exception:
            ep_rank = None
    if ep_rank is None:
        ep_rank = _attr_chain(module, "ep_rank", None)
    if ep_rank is None:
        try:
            from megatron.core import mpu
            ep_rank = int(mpu.get_data_parallel_rank()) % ep_size
        except Exception:
            ep_rank = 0

    return local_to_global_expert_indices(
        num_experts, ep_rank=ep_rank, ep_size=ep_size)


def get_parallel_state(model: Any = None, args: Any = None) -> MoCParallelState:
    """Return the DP/EP/TP/PP tuple used by the sharding plan."""
    # Imported lazily so unit tests can import this module without a full
    # Megatron/DeepSpeed initialization.
    from megatron.core import mpu

    dp_size = mpu.get_data_parallel_world_size()
    dp_rank = mpu.get_data_parallel_rank()
    tp_rank = mpu.get_tensor_model_parallel_rank()
    tp_size = mpu.get_tensor_model_parallel_world_size()
    pp_rank = mpu.get_pipeline_model_parallel_rank()
    pp_size = mpu.get_pipeline_model_parallel_world_size()

    ep_size = 1
    ep_rank = 0
    if model is not None:
        for module in iter_moe_modules(model):
            ep_size = int(_attr_chain(module, "ep_size", 1) or 1)
            ds_moe = getattr(module, "deepspeed_moe", None)
            group = getattr(ds_moe, "ep_group", None)
            if group is not None and dist.is_initialized():
                try:
                    ep_rank = int(dist.get_rank(group=group))
                except Exception:
                    ep_rank = int(dp_rank % max(1, ep_size))
            else:
                ep_rank = int(_attr_chain(module, "ep_rank", 0) or 0)
            break

    # Fallback: DeepSpeed assigns EP across the DP dimension.
    if ep_size <= 1 and args is not None:
        ep_size = max(1, int(getattr(args, "moe_expert_parallel_size", 1) or 1))
        ep_rank = dp_rank % ep_size

    global_rank = dist.get_rank() if dist.is_initialized() else 0
    global_size = dist.get_world_size() if dist.is_initialized() else 1
    return MoCParallelState(
        dp_rank=dp_rank, dp_size=dp_size,
        ep_rank=ep_rank, ep_size=ep_size,
        tp_rank=tp_rank, tp_size=tp_size,
        pp_rank=pp_rank, pp_size=pp_size,
        global_rank=global_rank, global_size=global_size,
    )


def get_ep_replica_groups(pstate: MoCParallelState) -> Optional[List[Any]]:
    """Create one process group per EP rank containing that expert's replicas.

    Experts are assigned to EP ranks in contiguous blocks.  For a replica
    rank ``ep_rank``, the replicas live on
    ``[g * ep_size + ep_rank for g in range(ep_groups)]``. Recovery uses these
    groups to all-gather the EE tensor slices without touching storage.

    Must be called collectively at initialization.
    """
    if not dist.is_initialized() or pstate.ep_groups <= 1:
        return None
    if pstate.tp_size != 1 or pstate.pp_size != 1:
        # The simple global-rank arithmetic below assumes DP rank == global
        # rank. With TP/PP the rank layout differs; fall back to the storage
        # path instead of creating an incorrect process group.
        return None
    groups = [None] * pstate.ep_size
    for ep_rank in range(pstate.ep_size):
        ranks = [g * pstate.ep_size + ep_rank for g in range(pstate.ep_groups)]
        groups[ep_rank] = dist.new_group(ranks)
    return groups
