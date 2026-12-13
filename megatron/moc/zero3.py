"""ZeRO-3 helpers for MoC snapshot, sharded save, and recovery.

Under ZeRO-3 a model parameter is no longer whole on every DP rank.  Its local
storage is the 1D partition ``param.ds_tensor`` (the legacy ``param.data`` is
empty while the parameter is partitioned).  MoC follows Option A from
``zero2_to_zero3_migration.md``: snapshot/save the local ``ds_tensor`` of every
parameter this rank owns a partition of, filter experts by the PEC selection,
and record the ZeRO-3 shard metadata so recovery can copy shards back into the
same local partition.

Every saved shard carries identity metadata (``ds_id``, full parameter shape,
partition rank/world size); loading strictly validates it against the live
partition and rejects offloaded or empty local shards.  The helpers in this
module must not run any collective.  Saving and loading a rank-local shard is
independent of the world size and therefore cannot conflict with the
Expert-Parallel process groups.  ``GatheredParameters`` is
intentionally *not* used for the full model (see the migration guide); it is
only exposed as a narrow helper for callers that need a full tensor for a
pre-agreed, small parameter set.
"""

import contextlib
from typing import Any, Dict, Iterable, Optional, Tuple

import torch


def _deepspeed_zero_module():
    """Return ``deepspeed.zero`` without importing the non-module path."""
    try:
        import deepspeed
    except Exception:
        return None
    return getattr(deepspeed, "zero", None)


def zero3_enabled(model: Any = None, args: Any = None) -> bool:
    """Best-effort detection of ZeRO-3 parameter partitioning.

    Detection order:
    1. ``args.zero_stage == 3`` (the Megatron CLI argument).
    2. Any parameter carrying DeepSpeed ZeRO-3 partition attributes.
    3. The active DeepSpeed config (when global args are available).
    """
    if args is None:
        try:
            from megatron.global_vars import get_args
            args = get_args()
        except Exception:
            args = None
    if args is not None and int(getattr(args, "zero_stage", 0) or 0) == 3:
        return True

    if model is not None:
        try:
            from .parallel_state import unwrap_model
            root = unwrap_model(model)
            for param in root.parameters():
                if is_partitioned_param(param):
                    return True
            # No parameters (empty model) still may be ZeRO-3 from config.
        except Exception:
            pass
    return False


def is_partitioned_param(param: Any) -> bool:
    """True when ``param`` is a DeepSpeed ZeRO-3 partitioned parameter."""
    if getattr(param, "ds_tensor", None) is not None:
        return True
    ds_numel = getattr(param, "ds_numel", None)
    ds_shape = getattr(param, "ds_shape", None)
    return ds_numel is not None and ds_shape is not None


def param_full_shape(param: Any):
    """Shape of the unpartitioned parameter (``ds_shape`` under ZeRO-3)."""
    ds_shape = getattr(param, "ds_shape", None)
    if ds_shape is not None:
        return tuple(int(x) for x in ds_shape)
    return tuple(int(x) for x in param.shape)


def param_full_numel(param: Any) -> int:
    """Number of elements of the unpartitioned parameter."""
    ds_numel = getattr(param, "ds_numel", None)
    if ds_numel is not None:
        return int(ds_numel)
    return int(param.numel())


def local_shard_tensor(param: Any) -> Optional[torch.Tensor]:
    """Return this rank's local partition tensor (detached, not copied).

    Small parameters covered by ``stage3_param_persistence_threshold`` may be
    replicated; in that case ``ds_tensor`` can be absent while ``param.data``
    still holds the whole tensor, so fall back to it.
    """
    ds_tensor = getattr(param, "ds_tensor", None)
    if ds_tensor is not None:
        if hasattr(ds_tensor, "data"):
            return ds_tensor.data
        return ds_tensor
    data = getattr(param, "data", None)
    if (data is not None and data.numel() > 0
            and data.numel() == param_full_numel(param)):
        # Replicated small parameter or a parameter outside zero.Init.
        return data
    return None


def _status_name(status: Any) -> str:
    if status is None:
        return ""
    return str(getattr(status, "name", None) or status).upper()


def is_param_offloaded(param: Any) -> bool:
    """True when the *local shard* itself is swapped out of memory.

    ``param.ds_status`` is ``NOT_AVAILABLE`` for every normal ZeRO-3 parameter
    between forwards (the full tensor is not gathered), while ``ds_tensor`` is
    still the live local partition.  Offload is indicated by the shard's
    ``status``/``final_location``, not by the full-parameter status alone.
    """
    ds_tensor = getattr(param, "ds_tensor", None)
    if ds_tensor is not None:
        status_name = _status_name(getattr(ds_tensor, "status", None))
        # A shard already swapped back in is readable even when its
        # ``final_location`` remains NVMe.
        return status_name in ("NOT_AVAILABLE", "INFLIGHT")

    # No shard object: only treat an empty, not-available partitioned parameter
    # as offloaded.  A replicated parameter keeps its full data instead.
    data = getattr(param, "data", None)
    if not is_partitioned_param(param):
        return False
    if data is not None and data.numel() > 0:
        return False
    return _status_name(getattr(param, "ds_status", None)) == "NOT_AVAILABLE"


def local_shard_unavailable_reason(param: Any) -> Optional[str]:
    """Return why a partitioned parameter has no readable local shard."""
    if is_param_offloaded(param):
        return "parameter is offloaded (ds_status=NOT_AVAILABLE)"
    shard = local_shard_tensor(param)
    if shard is None:
        if is_partitioned_param(param):
            return "param.ds_tensor is None and param.data is empty"
        return "parameter is not partitioned"
    if shard.numel() == 0 and param_full_numel(param) > 0:
        return "local shard is empty"
    return None


def require_local_shard(param: Any, name: str = "<parameter>") -> torch.Tensor:
    """Return a readable local shard or raise a descriptive RuntimeError."""
    reason = local_shard_unavailable_reason(param)
    if reason is not None:
        raise RuntimeError(
            "Cannot access ZeRO-3 local shard for {}: {}".format(name, reason))
    shard = local_shard_tensor(param)
    if shard is None:
        raise RuntimeError(
            "Cannot access ZeRO-3 local shard for {}: shard is unavailable"
            .format(name))
    return shard


def _param_partition_rank(param: Any, fallback_rank: int = 0) -> int:
    group = getattr(param, "ds_process_group", None)
    if group is not None:
        try:
            import torch.distributed as dist
            if dist.is_initialized():
                return int(dist.get_rank(group=group))
        except Exception:
            pass
    return int(fallback_rank)


def _param_partition_world_size(param: Any, fallback_world: int = 1) -> int:
    group = getattr(param, "ds_process_group", None)
    if group is not None:
        try:
            import torch.distributed as dist
            if dist.is_initialized():
                return int(dist.get_world_size(group=group))
        except Exception:
            pass
    return int(fallback_world)


def shard_metadata(param: Any, fallback_rank: int = 0,
                   fallback_world: int = 1,
                   shard: Optional[torch.Tensor] = None) -> Dict[str, Any]:
    """Describe how a ZeRO-3 local shard maps back to its full parameter."""
    if shard is None:
        shard = local_shard_tensor(param)
    if shard is None:
        return {}
    ds_id = getattr(param, "ds_id", None)
    return {
        "format": "zero3",
        "ds_id": int(ds_id) if ds_id is not None else -1,
        "param_shape": list(param_full_shape(param)),
        "param_numel": param_full_numel(param),
        "shard_shape": list(shard.shape),
        "shard_numel": int(shard.numel()),
        "shard_dtype": str(shard.dtype).replace("torch.", ""),
        "partition_rank": _param_partition_rank(param, fallback_rank),
        "partition_world_size": _param_partition_world_size(
            param, fallback_world),
    }


def _validate_shard_metadata(param: Any, metadata: Dict[str, Any],
                             name: str, fallback_rank: int,
                             fallback_world: int) -> None:
    """Strictly compare saved ZeRO-3 shard identity with the live partition."""
    if not isinstance(metadata, dict) or not metadata:
        raise ValueError(
            "Missing ZeRO-3 shard metadata for parameter {!r}; refusing to "
            "load an unidentifiable shard".format(name))

    saved_shape = metadata.get("param_shape")
    if saved_shape is None:
        raise ValueError(
            "ZeRO-3 shard metadata for {!r} has no param_shape".format(name))
    try:
        saved_shape = tuple(int(x) for x in saved_shape)
    except (TypeError, ValueError):
        raise ValueError(
            "Invalid ZeRO-3 param_shape for {!r}: {!r}"
            .format(name, metadata.get("param_shape")))
    live_shape = tuple(int(x) for x in param_full_shape(param))
    if saved_shape != live_shape:
        raise ValueError(
            "ZeRO-3 param_shape mismatch for {!r}: checkpoint {} != live {}"
            .format(name, list(saved_shape), list(live_shape)))

    saved_rank = metadata.get("partition_rank")
    saved_world = metadata.get("partition_world_size")
    if saved_rank is None or saved_world is None:
        raise ValueError(
            "ZeRO-3 shard metadata for {!r} is missing partition rank/world "
            "size".format(name))
    live_rank = _param_partition_rank(param, fallback_rank)
    live_world = _param_partition_world_size(param, fallback_world)
    if int(saved_rank) != live_rank:
        raise ValueError(
            "ZeRO-3 partition_rank mismatch for {!r}: checkpoint {} != live {}"
            .format(name, int(saved_rank), live_rank))
    if int(saved_world) != live_world:
        raise ValueError(
            "ZeRO-3 partition_world_size mismatch for {!r}: checkpoint {} != "
            "live {}".format(name, int(saved_world), live_world))

    saved_id = metadata.get("ds_id")
    live_id = getattr(param, "ds_id", None)
    if saved_id not in (None, -1) and live_id not in (None, -1):
        if int(saved_id) != int(live_id):
            raise ValueError(
                "ZeRO-3 ds_id mismatch for {!r}: checkpoint {} != live {}"
                .format(name, int(saved_id), int(live_id)))

    saved_shard_shape = metadata.get("shard_shape")
    if saved_shard_shape is not None:
        try:
            saved_shard_shape = tuple(int(x) for x in saved_shard_shape)
        except (TypeError, ValueError):
            raise ValueError(
                "Invalid ZeRO-3 shard_shape for {!r}: {!r}"
                .format(name, metadata.get("shard_shape")))
        live_shard = local_shard_tensor(param)
        if live_shard is not None and saved_shard_shape != tuple(
                int(x) for x in live_shard.shape):
            raise ValueError(
                "ZeRO-3 shard_shape mismatch for {!r}: checkpoint {} != live {}"
                .format(name, list(saved_shard_shape),
                        list(live_shard.shape)))


def validate_shard_metadata(param: Any, metadata: Dict[str, Any],
                           name: str = "<parameter>",
                           fallback_rank: int = 0,
                           fallback_world: int = 1) -> None:
    """Validate saved ZeRO-3 identity metadata against the live parameter."""
    _validate_shard_metadata(
        param, metadata or {}, name, fallback_rank, fallback_world)


def load_local_shard(param: Any, tensor: torch.Tensor,
                     which_rank: int = 0,
                     metadata: Optional[Dict[str, Any]] = None,
                     name: str = "<parameter>",
                     fallback_rank: int = 0,
                     fallback_world: int = 1) -> bool:
    """Copy a saved shard into the local ZeRO-3 partition buffer.

    Raises ``ValueError`` on identity/metadata mismatch and ``RuntimeError``
    when the live shard is offloaded or empty.  Silent copies are intentionally
    not allowed: a shard is only valid for the exact partition that produced
    it.
    """
    if tensor is None:
        return False
    if not torch.is_tensor(tensor):
        return False

    if is_param_offloaded(param):
        raise RuntimeError(
            "Cannot load ZeRO-3 shard for {!r}: parameter is offloaded "
            "(ds_status=NOT_AVAILABLE)".format(name))
    dst = local_shard_tensor(param)
    if (dst is not None and dst.numel() == 0
            and param_full_numel(param) > 0):
        raise RuntimeError(
            "Cannot load ZeRO-3 shard for {!r}: local shard is empty"
            .format(name))

    _validate_shard_metadata(
        param, metadata or {}, name, fallback_rank, fallback_world)
    if dst is None:
        # Not partitioned (or persistence disabled): copy into ``param.data``
        # only when the full shapes agree.
        full_shape = param_full_shape(param)
        if tuple(tensor.shape) != tuple(full_shape):
            raise ValueError(
                "ZeRO-3 full tensor shape mismatch for {!r}: checkpoint {} != "
                "live {}".format(name, list(tensor.shape), list(full_shape)))
        data = getattr(param, "data", None)
        if data is None or data.numel() != param_full_numel(param):
            raise RuntimeError(
                "Cannot load ZeRO-3 shard for {!r}: local parameter storage "
                "is empty or offloaded".format(name))
        param.data.copy_(tensor.to(param.data.device))
        return True

    if tuple(tensor.shape) != tuple(dst.shape):
        raise ValueError(
            "ZeRO-3 local shard shape mismatch for {!r}: checkpoint {} != "
            "live {}".format(name, list(tensor.shape), list(dst.shape)))
    dst.copy_(tensor.to(dst.device))
    return True


def collect_local_shards(model: Any, selection: Optional[Dict[int, list]] = None,
                         index: Any = None, pstate: Any = None
                         ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, Any]]]:
    """Collect this rank's ZeRO-3 shards for the given PEC selection.

    Returns ``(tensors, metadata)``.  Expert parameters are filtered by the
    ``(layer, expert_id)`` selection; every non-expert parameter is kept.
    No collective is performed and no full tensor is gathered.
    """
    from .parallel_state import unwrap_model

    keep = set()
    for layer, ids in (selection or {}).items():
        for eid in ids:
            keep.add((int(layer), int(eid)))

    fallback_rank = getattr(pstate, "dp_rank", 0) if pstate is not None else 0
    fallback_world = getattr(pstate, "dp_size", 1) if pstate is not None else 1

    root = unwrap_model(model)
    tensors: Dict[str, torch.Tensor] = {}
    metadata: Dict[str, Dict[str, Any]] = {}
    for name, param in root.named_parameters():
        spec = index.specs.get(name) if index is not None else None
        if spec is not None and getattr(spec, "is_grouped_expert", False):
            # Grouped AutoEP experts are saved as logical slices by
            # ``collect_autoep_grouped_experts``; never store the whole
            # grouped ds_tensor here.
            continue
        if spec is not None and spec.is_expert:
            if (spec.layer_idx, spec.expert_id) not in keep:
                continue
        if is_param_offloaded(param):
            raise RuntimeError(
                "Cannot collect ZeRO-3 shard for {!r}: parameter is offloaded "
                "(ds_status=NOT_AVAILABLE)".format(name))
        shard = local_shard_tensor(param)
        if shard is None:
            if is_partitioned_param(param):
                raise RuntimeError(
                    "Cannot collect ZeRO-3 shard for {!r}: param.ds_tensor is "
                    "None and param.data is empty".format(name))
            data = getattr(param, "data", None)
            if data is None or data.numel() == 0:
                continue
            shard = data
        elif shard.numel() == 0 and param_full_numel(param) > 0:
            raise RuntimeError(
                "Cannot collect ZeRO-3 shard for {!r}: local shard is empty"
                .format(name))
        tensors[name] = shard.detach().to("cpu").clone().contiguous()
        metadata[name] = shard_metadata(
            param, fallback_rank=fallback_rank, fallback_world=fallback_world,
            shard=shard)
    return tensors, metadata


def load_local_shards(model: Any, payload: Dict[str, Any],
                      index: Any = None, pstate: Any = None,
                      strict: bool = True) -> int:
    """Copy every saved ZeRO-3 shard into this rank's local partitions.

    ``payload['zero3_shards']`` is mandatory for each saved parameter.  The
    saved ``ds_id``/``param_shape``/``partition_rank``/``partition_world_size``
    must match the live partition or a descriptive error is raised.  Offloaded
    or empty local shards are rejected rather than silently overwritten.
    """
    from .parallel_state import unwrap_model

    payload = payload or {}
    model_state = payload.get("model", {}) or {}
    if not model_state:
        return 0
    metadata_map: Dict[str, Any] = {}
    moc_metadata = payload.get("moc_metadata")
    if isinstance(moc_metadata, dict):
        metadata_map.update(moc_metadata.get("zero3_shards") or {})
    metadata_map.update(payload.get("zero3_shards") or {})
    if not isinstance(metadata_map, dict) or not metadata_map:
        raise ValueError(
            "ZeRO-3 payload has model shards but no zero3_shards metadata; "
            "refusing to load without shard identity")

    fallback_rank = getattr(pstate, "dp_rank", 0) if pstate is not None else 0
    fallback_world = getattr(pstate, "dp_size", 1) if pstate is not None else 1
    params = dict(unwrap_model(model).named_parameters())
    restored = 0
    for name, tensor in model_state.items():
        param = params.get(name)
        if param is None or not torch.is_tensor(tensor):
            continue
        metadata = metadata_map.get(name)
        if metadata is None:
            if strict:
                raise ValueError(
                    "ZeRO-3 payload is missing metadata for parameter {!r}"
                    .format(name))
            continue
        if load_local_shard(
                param, tensor, metadata=metadata, name=name,
                fallback_rank=fallback_rank,
                fallback_world=fallback_world):
            restored += 1
    return restored


def deepspeed_moe_stage3_supported() -> bool:
    """Return True when DeepSpeed can run this repo's MoE with ZeRO-3.

    The native ``deepspeed.moe`` path is still rejected by the engine at
    stage 3, but this repository routes MoE blocks through AutoEP when
    ``zero_stage == 3``.  AutoEP is the supported path: it is detected and
    replaced during ``deepspeed.initialize`` and then partitioned by ZeRO-3.
    The presence of ``AutoEPMoELayer`` is therefore sufficient; the native
    MoE rejection message is no longer a blocker.
    """
    try:
        from deepspeed.module_inject.auto_ep_layer import AutoEPMoELayer  # noqa: F401
        return True
    except Exception:
        return False


def payload_is_zero3(payload: Dict[str, Any]) -> bool:
    """True when a MoC payload stores ZeRO-3 shards rather than full tensors."""
    if not isinstance(payload, dict):
        return False
    if payload.get("zero3_shards"):
        return True
    metadata = payload.get("moc_metadata")
    if isinstance(metadata, dict) and metadata.get("zero3_shards"):
        return True
    return bool(payload.get("zero3"))


@contextlib.contextmanager
def override_zero_init_group(group):
    """Temporarily partition newly-created parameters across ``group``.

    ``deepspeed.zero.Init`` installs a single top-level partitioning context
    for the whole model.  Nested ``Init`` contexts do not change the group used
    by the already-patched module constructors, so MoE construction uses this
    helper to swap the active context's partition group while the expert
    modules are created.  The previous context is restored on exit.

    This is intentionally only used for expert construction; non-expert
    parameters continue to use the model's normal data-parallel group.
    """
    if group is None:
        yield
        return
    try:
        from deepspeed.runtime.zero import partition_parameters as pp
    except Exception:
        yield
        return

    ctx = getattr(pp, "top_level_context", None)
    if ctx is None:
        yield
        return

    import torch.distributed as dist

    if getattr(ctx, "zero_param_process_group", None) is not None:
        raise RuntimeError(
            "ZeRO-3 EDP expert initialization is not supported with "
            "zero_hpz_partition_size > 1.")

    attrs = (
        "ds_process_group", "rank", "dp_world_size", "rank_in_group",
        "num_ranks_in_param_group", "num_param_groups",
        "zero_param_process_group",
    )
    saved = {attr: getattr(ctx, attr) for attr in attrs if hasattr(ctx, attr)}
    try:
        rank = dist.get_rank(group=group) if dist.is_initialized() else 0
        world = dist.get_world_size(group=group) if dist.is_initialized() else 1
        ctx.ds_process_group = group
        ctx.rank = rank
        ctx.dp_world_size = world
        ctx.rank_in_group = rank
        ctx.num_ranks_in_param_group = world
        ctx.num_param_groups = 1
        ctx.zero_param_process_group = None
        yield
    finally:
        for attr, value in saved.items():
            setattr(ctx, attr, value)


@contextlib.contextmanager
def gathered_params(params: Iterable[Any], modifier_rank: Optional[int] = None):
    """Narrow ``GatheredParameters`` helper for small, agreed parameter sets.

    Callers must pass the *same* parameter set on every rank in the ZeRO
    process group; this is a collective.  MoC's normal snapshot/save path uses
    :func:`collect_local_shards` instead and never calls this helper.
    """
    params = list(params)
    zero = _deepspeed_zero_module()
    gather_cls = getattr(zero, "GatheredParameters", None) if zero else None
    if gather_cls is None:
        yield
        return
    with gather_cls(params, modifier_rank=modifier_rank):
        yield
