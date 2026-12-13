"""Integration glue for the MoC runtime.

Everything that needs both ``args`` and the live model/optimizer is initialized
once and looked up from ``args`` afterwards. The functions are idempotent so
they can be called from ``checkpointing.save_checkpoint`` before the trainer's
own initialization.
"""

import copy
import json
from typing import Any, Dict, Optional

from .ds_checkpoint import moc_checkpoint_dir, save_moc_sharded
from .param_index import ModelParamIndex
from .parallel_state import (
    get_ep_replica_groups,
    get_parallel_state,
)
from .pec import PartialExpertsCheckpointer, canonical_union_selection
from .sharding import build_sharding_plan, plan_is_adaptive_needed
from .snapshot import SnapshotEngine, default_shm_root
from .zero3 import zero3_enabled

_MOC_RUNTIME_ATTRS = (
    'moc_index', 'moc_plan', 'moc_pstate', 'moc_pec', 'moc_ep_groups',
    'moc_snapshot_engine', 'moc_token_accounting', 'moc_two_level_manager',
    'moc_fault_detector', 'moc_plt_tracker', 'moc_dynamic_k_manager',
    'moc_token_counter', 'moc_expert_update_counter',
)


def sanitize_client_args(args):
    """Copy args without live runtime objects (model/threads/process groups)."""
    client_args = copy.copy(args)
    for attr in _MOC_RUNTIME_ATTRS:
        if hasattr(client_args, attr):
            setattr(client_args, attr, None)
    return client_args


def _resolve_strategy(args, k_snapshot: int, num_moe_layers: int,
                      dp_size: int, ep_size: int) -> str:
    strategy = getattr(args, 'moc_sharding_strategy', 'none')
    if getattr(args, 'moc_shard', False) and strategy == 'none':
        strategy = 'ee_en'
    if strategy == 'ee_an' and not plan_is_adaptive_needed(
            k_snapshot, num_moe_layers, dp_size, ep_size):
        strategy = 'ee_en'
    return strategy


def _load_layer_sizes(args) -> Optional[Dict[str, float]]:
    path = getattr(args, 'moc_layer_sizes', None)
    if not path:
        return None
    with open(path) as handle:
        return json.load(handle)


def _update_counts(args):
    counter = getattr(args, 'moc_expert_update_counter', None)
    if counter is None:
        return None
    try:
        return counter.as_dict()
    except Exception:
        return None


def ensure_moc_runtime(args, model, optimizer=None) -> bool:
    """Create index/plan/runtime state early enough for save and load.

    Idempotent. Only requires the model; the optimizer is used by the save path.
    """
    if not getattr(args, 'moc_enable', False):
        return False
    if getattr(args, 'moc_index', None) is not None and \
            getattr(args, 'moc_pstate', None) is not None:
        return True

    args.moc_index = ModelParamIndex(model, args)
    args.moc_pstate = get_parallel_state(model, args)

    num_experts = max(args.moc_index.experts_per_layer.values() or [1])
    k_snapshot = int(getattr(args, 'moc_ksnapshot', None)
                     or getattr(args, 'moc_pec_k', 1))
    k_persist = int(getattr(args, 'moc_kpersist', None)
                    or getattr(args, 'moc_pec_k', 1))
    k_snapshot = min(k_snapshot, num_experts)
    k_persist = min(k_persist, k_snapshot)

    pec = PartialExpertsCheckpointer(
        k=k_snapshot,
        strategy=getattr(args, 'moc_selection', 'sequential'),
        num_experts=num_experts,
        num_moe_layers=len(args.moc_index.moe_layer_indices),
        k_snapshot=k_snapshot,
        k_persist=k_persist,
        moe_layer_indices=args.moc_index.moe_layer_indices,
        ep_rank=args.moc_pstate.ep_rank,
        ep_size=args.moc_pstate.ep_size,
    )
    args.moc_pec = pec
    checkpoint_idx = int(getattr(args, 'moc_generation', 0))
    update_counts = _update_counts(args)
    selection = pec.select_for_all_layers(
        checkpoint_idx=checkpoint_idx,
        rank=args.moc_pstate.ep_rank,
        update_counts=update_counts,
    )
    canonical = canonical_union_selection(
        pec, checkpoint_idx=checkpoint_idx,
        update_counts=update_counts)
    args.moc_current_selection = selection
    args.moc_canonical_selection = canonical
    strategy = _resolve_strategy(
        args, k_snapshot, len(args.moc_index.moe_layer_indices),
        args.moc_pstate.dp_size, args.moc_pstate.ep_size,
    )
    args.moc_resolved_strategy = strategy
    if (strategy != 'none'
            and getattr(args, 'moc_ep_groups', None) is None
            and not zero3_enabled(model, args)):
        # ZeRO-3 recovery copies rank-local ds_tensor shards directly; the EP
        # replica groups are only needed by the ZeRO-2 full-tensor path.
        args.moc_ep_groups = get_ep_replica_groups(args.moc_pstate)
    args.moc_plan = build_sharding_plan(
        args.moc_index, args.moc_pstate, canonical, strategy=strategy,
    )
    return True


def initialize_moc(args, model, optimizer) -> None:
    """Finalize the plan using the resolved strategy and optional layer sizes."""
    if not ensure_moc_runtime(args, model, optimizer):
        return
    layouts = getattr(getattr(args, "moc_index", None), "autoep_layouts", {})
    if layouts:
        try:
            import torch.distributed as dist
            rank = dist.get_rank() if dist.is_initialized() else 0
        except Exception:
            rank = 0
        if rank == 0:
            print(
                "[MoC-AutoEP] MoC runtime initialized for {} AutoEP layers "
                "(grouped dim 0); PEC uses gathered expert slices.".format(
                    len(layouts)), flush=True)

    pec = args.moc_pec
    selection = args.moc_current_selection
    canonical = getattr(args, 'moc_canonical_selection', None)
    if not canonical:
        canonical = canonical_union_selection(
            pec, checkpoint_idx=int(getattr(args, 'moc_generation', 0)),
            update_counts=_update_counts(args))
        args.moc_canonical_selection = canonical
    strategy = getattr(args, 'moc_resolved_strategy', None)
    if strategy is None:
        strategy = _resolve_strategy(
            args, pec.k_snapshot, len(args.moc_index.moe_layer_indices),
            args.moc_pstate.dp_size, args.moc_pstate.ep_size,
        )
        args.moc_resolved_strategy = strategy
    layer_sizes = _load_layer_sizes(args)
    args.moc_layer_sizes_data = layer_sizes
    args.moc_plan = build_sharding_plan(
        args.moc_index, args.moc_pstate, canonical,
        strategy=strategy, layer_sizes=layer_sizes,
    )
    metadata = pec.make_metadata(
        canonical, plt=getattr(args, 'moc_plt', 0.0), advance=False)
    metadata.experts_per_layer = dict(args.moc_index.experts_per_layer)
    metadata.sharding_strategy = strategy
    metadata.sharding_plan = args.moc_plan.to_metadata()
    args.moc_metadata = metadata.to_dict()
    args.moc_generation = metadata.generation


def prepare_moc_save(args, model, iteration: int) -> None:
    """Recompute the selection for this checkpoint (sequential schedule)."""
    ensure_moc_runtime(args, model)
    pec = args.moc_pec
    checkpoint_idx = int(getattr(args, 'moc_generation', 0))
    update_counts = _update_counts(args)
    selection = pec.select_for_all_layers(
        checkpoint_idx=checkpoint_idx,
        rank=args.moc_pstate.ep_rank,
        update_counts=update_counts,
    )
    canonical = canonical_union_selection(
        pec, checkpoint_idx=checkpoint_idx,
        update_counts=update_counts)
    metadata = pec.make_metadata(
        canonical, plt=getattr(args, 'moc_plt', 0.0))
    metadata.iteration = iteration
    metadata.experts_per_layer = dict(args.moc_index.experts_per_layer)
    strategy = getattr(args, 'moc_resolved_strategy', None)
    if strategy is None:
        strategy = _resolve_strategy(
            args, pec.k_snapshot, len(args.moc_index.moe_layer_indices),
            args.moc_pstate.dp_size, args.moc_pstate.ep_size,
        )
        args.moc_resolved_strategy = strategy
    args.moc_plan = build_sharding_plan(
        args.moc_index, args.moc_pstate, canonical,
        strategy=strategy,
        layer_sizes=getattr(args, 'moc_layer_sizes_data', None),
    )
    metadata.sharding_strategy = strategy
    metadata.sharding_plan = args.moc_plan.to_metadata()
    args.moc_metadata = metadata.to_dict()
    args.moc_generation = metadata.generation
    args.moc_current_selection = selection
    args.moc_canonical_selection = canonical


def save_moc_now(args, model, optimizer, iteration: int,
                 client_state: Dict[str, Any]) -> None:
    """Save the per-rank MoC shard."""
    save_moc_sharded(
        iteration=iteration,
        model=model,
        optimizer=optimizer,
        client_state=client_state,
        index=args.moc_index,
        plan=args.moc_plan,
        pstate=args.moc_pstate,
        selected_by_layer=args.moc_current_selection,
        metadata=args.moc_metadata,
    )


# ---------------------------------------------------------------------------
# Priority 2: asynchronous two-level checkpointing
# ---------------------------------------------------------------------------
def _moc_client_state(args, iteration: int) -> Dict[str, Any]:
    state: Dict[str, Any] = {
        'args': sanitize_client_args(args),
        'checkpoint_version': 3.0,
        'iteration': iteration,
        'tokens': getattr(args, 'consumed_train_tokens', 0),
    }
    if not getattr(args, 'no_save_rng', False):
        try:
            from megatron.checkpointing import get_rng_state
            state['rng_state'] = get_rng_state()
        except Exception:
            pass
    return state


def _persist_subset(pec: PartialExpertsCheckpointer,
                    selection: Dict[int, list],
                    generation: int) -> Dict[int, list]:
    """Rotate a K_persist subset out of each layer's K_snapshot selection."""
    result: Dict[int, list] = {}
    for layer in pec.moe_layer_indices:
        ids = list(selection.get(layer, []))
        kp = min(int(pec.k_persist), len(ids))
        if kp <= 0:
            result[layer] = []
            continue
        start = (int(generation) * kp) % max(1, len(ids))
        result[layer] = sorted(
            ids[(start + i) % len(ids)] for i in range(kp))
    return result


def ensure_snapshot_engine(args, model, optimizer=None) -> SnapshotEngine:
    engine = getattr(args, 'moc_snapshot_engine', None)
    save_optimizer = not getattr(args, 'no_save_optim', False)
    if engine is not None:
        if optimizer is not None:
            engine.optimizer = optimizer
        engine.save_optimizer = save_optimizer
        return engine
    ensure_moc_runtime(args, model)
    shm_root = getattr(args, 'moc_shm_root', None) or default_shm_root()
    args.moc_shm_root = shm_root
    engine = SnapshotEngine(
        model=model,
        index=args.moc_index,
        plan=args.moc_plan,
        pstate=args.moc_pstate,
        save_dir=getattr(args, 'save', None),
        shm_root=shm_root,
        k_snapshot=max(1, int(getattr(args, 'moc_ksnapshot', 1) or 1)),
        k_persist=max(0, int(getattr(args, 'moc_kpersist', 0) or 0)),
        optimizer=optimizer,
        save_optimizer=save_optimizer,
    )
    args.moc_snapshot_engine = engine
    return engine


def moc_start_snapshot(args, model, optimizer, iteration: int,
                       opt_param_scheduler=None):
    """Start an async snapshot at a checkpoint interval.

    The GPU->CPU copy runs on a side stream and overlaps the next iteration's
    forward/backward pass. ``train_step`` calls ``moc_wait_before_update``
    before the next optimizer step.
    """
    if not getattr(args, 'moc_enable', False):
        return None
    layouts = getattr(getattr(args, 'moc_index', None), 'autoep_layouts', {})
    if layouts:
        # Async snapshots copy rank-local ds_tensor shards and cannot express
        # partial grouped experts.  Fall back to the synchronous sharded save,
        # which stores gathered per-expert slices.
        try:
            import torch.distributed as dist
            rank = dist.get_rank() if dist.is_initialized() else 0
        except Exception:
            rank = 0
        if rank == 0:
            print("[MoC-AutoEP] async snapshot disabled for grouped experts; "
                  "using synchronous sharded save", flush=True)
        from megatron.checkpointing import save_checkpoint
        save_checkpoint(iteration, model, optimizer, opt_param_scheduler)
        return None

    prepare_moc_save(args, model, iteration)
    engine = ensure_snapshot_engine(args, model, optimizer)
    engine.index = args.moc_index
    engine.plan = args.moc_plan
    engine.pstate = args.moc_pstate
    engine.optimizer = optimizer
    engine.save_optimizer = not getattr(args, 'no_save_optim', False)
    engine.save_dir = getattr(args, 'save', engine.save_dir)
    engine.k_snapshot = max(1, int(args.moc_pec.k_snapshot))
    engine.k_persist = max(0, int(args.moc_pec.k_persist))

    snapshot_selection = dict(
        getattr(args, 'moc_current_selection', {}) or {})
    generation = int(getattr(args, 'moc_generation', 0))
    persist_selection = _persist_subset(
        args.moc_pec, snapshot_selection, generation)

    client_state = _moc_client_state(args, iteration)
    if opt_param_scheduler is not None and \
            not getattr(args, 'no_save_optim', False):
        try:
            client_state['opt_param_scheduler'] = \
                opt_param_scheduler.state_dict()
        except Exception:
            pass

    if getattr(args, 'use_distributed_optimizer', False) and \
            not getattr(args, 'no_save_optim', False) and \
            optimizer is not None and getattr(args, 'save', None):
        try:
            from .dist_optimizer import save_parameter_state
            save_parameter_state(
                optimizer, moc_checkpoint_dir(args.save, iteration))
        except Exception:
            pass

    buf = engine.begin_snapshot(
        iteration=iteration,
        snapshot_selection=snapshot_selection,
        persist_selection=persist_selection,
        client_state=client_state,
        optimizer=optimizer,
        moc_metadata=getattr(args, 'moc_metadata', None),
    )

    accounting = getattr(args, 'moc_token_accounting', None)
    if accounting is not None:
        try:
            accounting.reset()
        except Exception:
            pass
    return buf


def moc_wait_before_update(args) -> None:
    """Wait for the previous snapshot's GPU->CPU copies before optimizer.step."""
    engine = getattr(args, 'moc_snapshot_engine', None)
    if engine is not None:
        engine.wait_before_update()


def moc_flush(args, timeout: Optional[float] = None) -> None:
    """Wait for any in-flight snapshot/persist and stop the persist thread."""
    engine = getattr(args, 'moc_snapshot_engine', None)
    if engine is None:
        return
    engine.flush(timeout=timeout)
    args.moc_snapshot_engine = None

