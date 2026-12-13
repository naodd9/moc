# Copyright (c) 2023, NVIDIA CORPORATION. All rights reserved.

"""Input/output checkpointing."""

import os
import random
import sys
import numpy as np
from deepspeed.accelerator import get_accelerator
import torch

from megatron import update_num_microbatches, get_tokenizer
from megatron.core import mpu, tensor_parallel

try:
    from megatron.moc.pec import (
        PartialExpertsCheckpointer,
        filter_state_dict_for_pec,
        expert_id_from_key,
    )
    from megatron.moc.plt_tracker import PLTTracker
    from megatron.moc.dynamic_k import DynamicKManager
    from megatron.moc.two_level_manager import TwoLevelCheckpointManager
    _MOC_AVAILABLE = True
except Exception:  # pragma: no cover - optional dependency safety
    _MOC_AVAILABLE = False
from .global_vars import get_args
from .utils import (unwrap_model,
                    print_rank_0,
                    is_rank_0)

from deepspeed.checkpoint import (
    ORIGINAL_VOCAB_SIZE,
    PADDED_VOCAB_SIZE,
    UNIVERSAL_CHECKPOINT_INFO,
    UNIVERSAL_CHECKPOINT_VERSION_KEY,
    UNIVERSAL_CHECKPOINT_VERSION_VALUE,
)

_CHECKPOINT_VERSION = None


def set_checkpoint_version(value):
    global _CHECKPOINT_VERSION
    if _CHECKPOINT_VERSION is not None:
        assert _CHECKPOINT_VERSION == value, \
            "checkpoint versions do not match"
    _CHECKPOINT_VERSION = value


def get_checkpoint_version():
    global _CHECKPOINT_VERSION
    return _CHECKPOINT_VERSION


def check_checkpoint_args(checkpoint_args):
    """Ensure fixed arguments for a model are the same for the input
    arguments and the one retrieved from checkpoint."""
    args = get_args()

    def _compare(arg_name, old_arg_name=None, default=None):
        if old_arg_name is not None:
            ckpt_arg_name = old_arg_name
        else:
            ckpt_arg_name = arg_name
        if default is not None:
            checkpoint_value = getattr(checkpoint_args, ckpt_arg_name, default)
        else:
            checkpoint_value = getattr(checkpoint_args, ckpt_arg_name)
        args_value = getattr(args, arg_name)
        error_message = '{} value from checkpoint ({}) is not equal to the ' \
                        'input argument value ({}).'.format(
                            arg_name, checkpoint_value, args_value)
        assert checkpoint_value == args_value, error_message

    if not args.mos and not args.kd:
        _compare('num_layers')
    _compare('hidden_size')
    _compare('num_attention_heads')
    _compare('num_key_value_heads')
    _compare('add_position_embedding', default=True)
    if args.vocab_file:
        _compare('max_position_embeddings')
        if not args.universal_checkpoint:
            _compare('make_vocab_size_divisible_by')
            _compare('padded_vocab_size')
        _compare('tokenizer_type')
    if args.data_parallel_random_init:
        _compare('data_parallel_random_init')
    if get_checkpoint_version() < 3.0 and not args.universal_checkpoint:
        _compare('tensor_model_parallel_size',      
                 old_arg_name='model_parallel_size')
    if get_checkpoint_version() >= 3.0 and not args.universal_checkpoint:
        _compare('tensor_model_parallel_size')
        _compare('pipeline_model_parallel_size')


def ensure_directory_exists(filename):
    """Build filename's path if it does not already exists."""
    dirname = os.path.dirname(filename)
    os.makedirs(dirname, exist_ok = True)


def get_checkpoint_name(checkpoints_path, iteration, release=False,
                        pipeline_parallel=None,
                        tensor_rank=None, pipeline_rank=None):
    """Determine the directory name for this rank's checkpoint."""
    if release:
        directory = 'release'
    else:
        directory = 'iter_{:07d}'.format(iteration)

    # Use both the tensor and pipeline MP rank.
    if pipeline_parallel is None:
        pipeline_parallel = (mpu.get_pipeline_model_parallel_world_size() > 1)
    if tensor_rank is None:
        tensor_rank = mpu.get_tensor_model_parallel_rank()
    if pipeline_rank is None:
        pipeline_rank = mpu.get_pipeline_model_parallel_rank()

    # Use both the tensor and pipeline MP rank. If using the distributed
    # optimizer, then the optimizer's path must additionally include the
    # data parallel rank.
    if not pipeline_parallel:
        common_path = os.path.join(checkpoints_path, directory,
                            f'mp_rank_{tensor_rank:02d}')
    else:
        common_path = os.path.join(checkpoints_path, directory,
                        f'mp_rank_{tensor_rank:02d}_{pipeline_rank:03d}')

    return os.path.join(common_path, "model_optim_rng.pt")


def get_distributed_optimizer_checkpoint_name(model_checkpoint_name):
    return os.path.join(os.path.dirname(model_checkpoint_name),
                        "distrib_optim.pt")


def find_checkpoint_rank_0(checkpoints_path, iteration, release=False):
    """Finds the checkpoint for rank 0 without knowing if we are using
    pipeline parallelism or not.

    Since the checkpoint naming scheme changes if pipeline parallelism
    is present, we need to look for both naming schemes if we don't
    know if the checkpoint has pipeline parallelism.
    """

    # Look for checkpoint with no pipelining
    filename = get_checkpoint_name(checkpoints_path, iteration, release,
                                   pipeline_parallel=False,
                                   tensor_rank=0, pipeline_rank=0)
    if os.path.isfile(filename):
        return filename

    # Look for checkpoint with pipelining
    filename = get_checkpoint_name(checkpoints_path, iteration, release,
                                   pipeline_parallel=True,
                                   tensor_rank=0, pipeline_rank=0)
    if os.path.isfile(filename):
        return filename

    return None, None


def get_checkpoint_tracker_filename(checkpoints_path):

    """Tracker file rescords the latest chckpoint during
    training to restart from."""
    return os.path.join(checkpoints_path, 'latest_checkpointed_iteration.txt')


def read_metadata(tracker_filename):
    # Read the tracker file and either set the iteration or
    # mark it as a release checkpoint.
    iteration = 0
    release = False
    with open(tracker_filename, 'r') as f:
        metastring = f.read().strip()
        try:
            iteration = int(metastring)
        except ValueError:
            release = metastring == 'release'
            if not release:
                print_rank_0('ERROR: Invalid metadata file {}. Exiting'.format(
                    tracker_filename))
                sys.exit()
    assert iteration > 0 or release, 'error parsing metadata file {}'.format(
        tracker_filename)

    # Get the max iteration retrieved across the ranks.
    if torch.distributed.is_initialized():
        iters_cuda = get_accelerator().LongTensor([iteration])
        torch.distributed.all_reduce(iters_cuda, op=torch.distributed.ReduceOp.MAX)
        max_iter = iters_cuda[0].item()

        # We should now have all the same iteration.
        # If not, print a warning and chose the maximum
        # iteration across all ranks.
        if iteration != max_iter:
            print('WARNING: on rank {} found iteration {} in the '
                  'metadata while max iteration across the ranks '
                  'is {}, replacing it with max iteration.'.format(
                      torch.distributed.get_rank(), iteration, max_iter), flush=True)
    else:
        # When loading a checkpoint outside of training (for example,
        # when editing it), we might not have torch distributed
        # initialized, in this case, just assume we have the latest
        max_iter = iteration
    return max_iter, release


def get_rng_state():
    """ collect rng state across data parallel ranks """
    args = get_args()
    rng_state = {
        'random_rng_state': random.getstate(),
        'np_rng_state': np.random.get_state(),
        'torch_rng_state': torch.get_rng_state(),
        'cuda_rng_state': get_accelerator().get_rng_state(),
        'rng_tracker_states': tensor_parallel.get_cuda_rng_tracker().get_states()}

    rng_state_list = None
    if torch.distributed.is_initialized() and \
            mpu.get_data_parallel_world_size() > 1 and \
            args.data_parallel_random_init:
        rng_state_list = \
            [None for i in range(mpu.get_data_parallel_world_size())]
        torch.distributed.all_gather_object(
            rng_state_list,
            rng_state,
            group=mpu.get_data_parallel_group())
    else:
        rng_state_list = [rng_state]

    return rng_state_list


def _moc_num_moe_layers(args):
    try:
        from megatron.model.transformer import get_num_experts_per_layer
        experts_per_layer = get_num_experts_per_layer(
            args.num_experts, args.num_layers, args.expert_interval)
        return sum(1 for n in experts_per_layer if n > 1), experts_per_layer
    except Exception:
        n = args.num_experts[0] if isinstance(args.num_experts, (list, tuple)) else args.num_experts
        return 0, [n] * args.num_layers


def _moc_max_experts(args):
    if isinstance(args.num_experts, (list, tuple)):
        return max(args.num_experts) if args.num_experts else 1
    return args.num_experts or 1


def _find_previous_checkpoint(load_dir, current_iteration):
    if not load_dir or not os.path.isdir(load_dir):
        return None
    candidates = []
    for name in os.listdir(load_dir):
        if name.startswith('iter_'):
            try:
                it = int(name.split('_')[1])
            except (ValueError, IndexError):
                continue
            if current_iteration is None or it < current_iteration:
                candidates.append(it)
    if not candidates:
        return None
    prev_iter = max(candidates)
    return os.path.join(load_dir, 'iter_{:07d}'.format(prev_iter))


def _moc_recover_missing_experts(state_dict, load_dir, current_iteration):
    """Best-effort recovery of experts absent from ``state_dict``.

    If MoC metadata indicates that some experts were not checkpointed in the
    latest checkpoint, attempt to load them from the most recent prior
    checkpoint and merge them into ``state_dict``. Falls back silently (keeping
    initialized weights) when no prior checkpoint or data is available.
    """
    args = get_args()
    if not getattr(args, 'moc_enable', False) or not _MOC_AVAILABLE:
        return state_dict
    if not isinstance(state_dict, dict):
        return state_dict
    if not validate_moc_metadata(state_dict.get('moc_metadata', None)):
        return state_dict
    try:
        from megatron.moc.recovery import (
            missing_expert_ids_from_state,
            merge_expert_state_dicts,
        )
        missing = missing_expert_ids_from_state(state_dict)
    except Exception:
        missing = set()
    if not missing:
        return state_dict
    prev_dir = _find_previous_checkpoint(load_dir, current_iteration)
    if prev_dir is None:
        return state_dict
    try:
        prev_state, _ = _load_base_checkpoint(prev_dir, rank0=False)
    except Exception:
        return state_dict
    if not prev_state or not isinstance(prev_state, dict):
        return state_dict
    try:
        merge_expert_state_dicts(state_dict, prev_state)
        print_rank_0('MoC recovery: merged missing experts {} from {}'.format(
            sorted(missing), prev_dir))
        # Connect PLT tracking + Dynamic-K to this recovery (fault) event.
        try:
            from megatron.moc.recovery import apply_fault_to_plt, adjust_dynamic_k
            args = get_args()
            tracker = getattr(args, 'moc_plt_tracker', None)
            num_experts = state_dict.get('moc_metadata', {}).get('num_experts', 0)
            if isinstance(num_experts, (list, tuple)):
                num_experts = max(num_experts) if num_experts else 0
            plt_value = apply_fault_to_plt(tracker, len(missing), num_experts or 1)
            args.moc_plt = plt_value
            dynamic_k = getattr(args, 'moc_dynamic_k_manager', None)
            history = getattr(args, 'moc_dynamic_k_history', None)
            if history is None:
                history = []
                args.moc_dynamic_k_history = history
            new_k = adjust_dynamic_k(dynamic_k, plt_value, history)
            if new_k is not None:
                args.moc_pec_k = new_k
        except Exception as e:
            print_rank_0('MoC recovery: PLT/Dynamic-K update failed: {}'.format(e))
    except Exception as e:
        print_rank_0('MoC recovery: failed to merge missing experts: {}'.format(e))
    return state_dict


def _prepare_moc_metadata(args):
    if not getattr(args, 'moc_enable', False) or not _MOC_AVAILABLE:
        return getattr(args, 'moc_metadata', None)

    num_moe_layers, experts_per_layer = _moc_num_moe_layers(args)
    num_experts = _moc_max_experts(args)
    moe_layer_indices = None
    if getattr(args, 'moc_index', None) is not None:
        moe_layer_indices = list(args.moc_index.moe_layer_indices)
        if moe_layer_indices:
            num_moe_layers = len(moe_layer_indices)
        if args.moc_index.experts_per_layer:
            num_experts = max(args.moc_index.experts_per_layer.values())

    k = getattr(args, 'moc_pec_k', 1) or 1
    if k > num_experts:
        k = num_experts
        args.moc_pec_k = k
    if getattr(args, 'moc_ksnapshot', None) is None:
        args.moc_ksnapshot = k
    if getattr(args, 'moc_kpersist', None) is None:
        args.moc_kpersist = k

    plt_value = getattr(args, 'moc_plt', 0.0)
    tracker = getattr(args, 'moc_plt_tracker', None)
    if tracker is None and getattr(args, 'moc_enable', False) and _MOC_AVAILABLE:
        tracker = PLTTracker(threshold=getattr(args, 'moc_plt_threshold', 0.0375))
        args.moc_plt_tracker = tracker
    token_counter = getattr(args, 'moc_token_counter', None)
    if tracker is not None:
        try:
            plt_value = tracker.plt()
        except Exception:
            pass
    elif token_counter is not None:
        try:
            plt_value = token_counter.plt()
        except Exception:
            pass

    dynamic_k = getattr(args, 'moc_dynamic_k_manager', None)
    if dynamic_k is None and getattr(args, 'moc_dynamic_k', False) and _MOC_AVAILABLE:
        dynamic_k = DynamicKManager(
            initial_k=k,
            max_k=num_experts,
            threshold=getattr(args, 'moc_plt_threshold', 0.0375),
            plt_tracker=tracker,
        )
        args.moc_dynamic_k_manager = dynamic_k
    # K is increased only by FaultDetector.record_fault() on actual recovery.

    # Adaptive Ksnapshot/Kpersist (G8). Use measured values when the caller
    # provides them; never silently substitute placeholder timings.
    if getattr(args, 'moc_adaptive_k', False) and getattr(args, 'moc_two_level', False) and _MOC_AVAILABLE:
        try:
            from megatron.moc.adaptive_k import choose_ksnapshot, choose_kpersist
            fnb_ms = float(getattr(args, 'moc_fnb_time_ms', 0.0) or 0.0)
            pcie_bw = float(getattr(args, 'moc_pcie_bw_mbps', 0.0) or 0.0)
            storage_bw = float(getattr(args, 'moc_storage_bw_mbps', 0.0) or 0.0)
            ickpt_ms = float(getattr(args, 'moc_ickpt_target_ms', 0.0) or 0.0)
            state_mb = 0.0
            idx = getattr(args, 'moc_index', None)
            if idx is not None:
                state_mb = (
                    idx.expert_numel() + idx.non_expert_numel()) * 2 / 1e6
            if fnb_ms > 0 and pcie_bw > 0 and state_mb > 0:
                ks = choose_ksnapshot(fnb_ms, pcie_bw, state_mb)
                args.moc_ksnapshot = max(1, min(num_experts, ks))
            if storage_bw > 0 and ickpt_ms > 0 and state_mb > 0:
                kp = choose_kpersist(storage_bw, ickpt_ms, state_mb)
                args.moc_kpersist = max(
                    0, min(args.moc_ksnapshot, kp))
        except Exception:
            pass

    update_counts = None
    expert_counter = getattr(args, 'moc_expert_update_counter', None)
    if expert_counter is not None:
        try:
            update_counts = expert_counter.as_dict()
        except Exception:
            update_counts = None

    pec = PartialExpertsCheckpointer(
        k=k,
        strategy=getattr(args, 'moc_selection', 'sequential'),
        num_experts=num_experts,
        num_moe_layers=num_moe_layers,
        k_snapshot=getattr(args, 'moc_ksnapshot', k),
        k_persist=getattr(args, 'moc_kpersist', k),
        moe_layer_indices=moe_layer_indices,
        ep_rank=getattr(getattr(args, 'moc_pstate', None), 'ep_rank', 0),
        ep_size=getattr(getattr(args, 'moc_pstate', None), 'ep_size', 1),
    )
    checkpoint_idx = getattr(args, 'moc_generation', 0)
    selected = pec.select_for_all_layers(checkpoint_idx=checkpoint_idx,
                                        rank=getattr(getattr(args, 'moc_pstate', None), 'ep_rank', 0),
                                        num_layers=num_moe_layers,
                                        update_counts=update_counts)
    from megatron.moc.pec import canonical_union_selection
    canonical = canonical_union_selection(
        pec, checkpoint_idx=checkpoint_idx,
        update_counts=update_counts)
    metadata = pec.make_metadata(canonical, plt=plt_value)
    if moe_layer_indices is not None:
        metadata.experts_per_layer = dict(
            getattr(args.moc_index, 'experts_per_layer', {}))
    history = getattr(args, 'moc_dynamic_k_history', [])
    dynamic_k = getattr(args, 'moc_dynamic_k_manager', None)
    if dynamic_k is not None:
        history = list(getattr(dynamic_k, 'history', history))
    metadata.dynamic_k_history = history
    if getattr(args, 'moc_index', None) is not None:
        try:
            from megatron.moc.sharding import build_sharding_plan
            strategy = getattr(args, 'moc_resolved_strategy', None) or \
                getattr(args, 'moc_sharding_strategy', 'none')
            args.moc_plan = build_sharding_plan(
                args.moc_index, args.moc_pstate, canonical,
                strategy=strategy)
            metadata.sharding_strategy = strategy
            metadata.sharding_plan = args.moc_plan.to_metadata()
        except Exception:
            pass
    args.moc_metadata = metadata.to_dict()
    args.moc_generation = metadata.generation
    args.moc_plt = metadata.plt
    args.moc_current_selection = selected
    args.moc_canonical_selection = canonical

    try:
        print_rank_0('MoC checkpointing selected experts: {}'.format(
            args.moc_metadata.get('checkpointed_expert_ids')))
    except Exception:
        pass
    return args.moc_metadata


def _moc_selected_map(selected, args=None):
    """Normalize a PEC selection (dict keyed by layer or list) to a dict of sets.

    Metadata list entries are aligned with ``moe_layer_indices``; map ordinals
    to the actual transformer layer ids so layer-aware filtering is exact.
    """
    if isinstance(selected, dict):
        return {int(k): set(v) for k, v in selected.items()}
    selected = selected or []
    layers = None
    if args is not None:
        index = getattr(args, 'moc_index', None)
        if index is not None and getattr(index, 'moe_layer_indices', None):
            layers = list(index.moe_layer_indices)
        else:
            metadata = getattr(args, 'moc_metadata', None)
            if isinstance(metadata, dict) and metadata.get('moe_layer_indices'):
                layers = list(metadata['moe_layer_indices'])
    if layers is not None and len(layers) == len(selected):
        return {int(layer): set(ids) for layer, ids in zip(layers, selected)}
    return {i: set(ids) for i, ids in enumerate(selected)}


def _moc_zero3_active(args, model=None):
    """Return True when the live model is ZeRO-3 partitioned."""
    try:
        from megatron.moc.zero3 import zero3_enabled
        return zero3_enabled(model, args)
    except Exception:
        return int(getattr(args, 'zero_stage', 0) or 0) == 3


def _moc_should_use_sharded_save(args, model=None):
    if not getattr(args, 'moc_enable', False) or not _MOC_AVAILABLE:
        return False
    # ZeRO-3 parameters only exist as local ds_tensor partitions.  The
    # standard full-tensor state_dict/PEC filter is invalid, so always use the
    # shard-aware MoC saver.
    if _moc_zero3_active(args, model):
        return True
    strategy = getattr(args, 'moc_sharding_strategy', 'none')
    if getattr(args, 'moc_shard', False) and strategy == 'none':
        strategy = 'ee_en'
        args.moc_sharding_strategy = strategy
    return strategy != 'none'


def _moc_client_args(args):
    """Copy args without live runtime objects (model/threads/managers)."""
    from megatron.moc.integration import sanitize_client_args
    return sanitize_client_args(args)


def _save_checkpoint_moc_sharded(iteration, model, optimizer,
                                 opt_param_scheduler):
    """Save one MoC shard per DP/TP/PP rank for Megatron and DeepSpeed."""
    from megatron.moc.integration import (
        ensure_moc_runtime,
        prepare_moc_save,
        save_moc_now,
    )

    args = get_args()
    ensure_moc_runtime(args, model, optimizer)
    prepare_moc_save(args, model, iteration)

    rng_state = None
    if not getattr(args, 'no_save_rng', False):
        rng_state = get_rng_state()
    client_state = {
        'args': _moc_client_args(args),
        'checkpoint_version': 3.0,
        'iteration': iteration,
        'tokens': getattr(args, 'consumed_train_tokens', 0),
    }
    if rng_state is not None:
        client_state['rng_state'] = rng_state
    if opt_param_scheduler is not None and \
            not getattr(args, 'no_save_optim', False):
        try:
            client_state['opt_param_scheduler'] = \
                opt_param_scheduler.state_dict()
        except Exception:
            pass

    save_moc_now(args, model, optimizer, iteration, client_state)

    if getattr(args, 'use_distributed_optimizer', False) and \
            not getattr(args, 'no_save_optim', False) and \
            optimizer is not None:
        try:
            from megatron.moc.dist_optimizer import save_parameter_state
            from megatron.moc.ds_checkpoint import moc_checkpoint_dir
            save_parameter_state(
                optimizer, moc_checkpoint_dir(args.save, iteration))
        except Exception:
            pass

    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    if is_rank_0():
        tracker_filename = get_checkpoint_tracker_filename(args.save)
        ensure_directory_exists(tracker_filename)
        with open(tracker_filename, 'w') as f:
            f.write(str(iteration))
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    print_rank_0('  successfully saved MoC sharded checkpoint at iteration '
                 '{:7d} to {}'.format(iteration, args.save))


def save_checkpoint(iteration, model, optimizer, opt_param_scheduler):
    """Save a model checkpoint."""
    args = get_args()

    if getattr(args, 'moc_enable', False):
        if _moc_should_use_sharded_save(args, model):
            _save_checkpoint_moc_sharded(
                iteration, model, optimizer, opt_param_scheduler)
            return
        try:
            from megatron.moc.integration import ensure_moc_runtime
            ensure_moc_runtime(args, model, optimizer)
        except Exception:
            pass
        _prepare_moc_metadata(args)
    if not args.deepspeed:
        model = unwrap_model(model)

    print_rank_0('saving checkpoint at iteration {:7d} to {}'.format(
        iteration, args.save))

    # Collect rng state across data parallel ranks.
    rng_state = get_rng_state()

    # Checkpoint name.
    checkpoint_name = get_checkpoint_name(args.save, iteration)

    # Save distributed optimizer's custom parameter state.
    if args.use_distributed_optimizer:
        optim_checkpoint_name = \
            get_distributed_optimizer_checkpoint_name(checkpoint_name)
        ensure_directory_exists(optim_checkpoint_name)
        optimizer.save_parameter_state(optim_checkpoint_name)

    # Collect args, model, RNG.
    if not torch.distributed.is_initialized() \
       or mpu.get_data_parallel_rank() == 0 or args.deepspeed:

        # Arguments, iteration, and model.
        state_dict = {}
        try:
            state_dict['args'] = _moc_client_args(args)
        except Exception:
            state_dict['args'] = args
        state_dict['checkpoint_version'] = 3.0
        state_dict['iteration'] = iteration
        state_dict['tokens'] = args.consumed_train_tokens
        if not getattr(args, 'deepspeed', False):
            state_dict[UNIVERSAL_CHECKPOINT_INFO] = _universal_checkpoint_info(model)

        # DeepSpeed saves the model/optimizer/scheduler
        if not args.deepspeed:
            if len(model) == 1:
                state_dict['model'] = model[0].state_dict_for_save_checkpoint()
            else:
                for i in range(len(model)):
                    mpu.set_virtual_pipeline_model_parallel_rank(i)
                    state_dict['model%d' % i] = \
                        model[i].state_dict_for_save_checkpoint()

            # Optimizer stuff.
            if not args.no_save_optim:
                if optimizer is not None:
                    state_dict['optimizer'] = optimizer.state_dict()
                if opt_param_scheduler is not None:
                    state_dict['opt_param_scheduler'] = \
                        opt_param_scheduler.state_dict()

        # RNG states.
        if not args.no_save_rng:
            state_dict["rng_state"] = rng_state

        # MoC metadata (optional).
        moc_metadata = getattr(args, 'moc_metadata', None)
        if moc_metadata is not None:
            state_dict['moc_metadata'] = moc_metadata

        # MoC PEC filtering for non-DeepSpeed, non-ZeRO-3 checkpoints.
        if getattr(args, 'moc_enable', False) and moc_metadata is not None \
                and not args.deepspeed and _MOC_AVAILABLE \
                and not _moc_zero3_active(args, model):
            selected = moc_metadata.get('checkpointed_expert_ids', []) if isinstance(moc_metadata, dict) else getattr(moc_metadata, 'checkpointed_expert_ids', [])
            selected_map = _moc_selected_map(selected, args)
            moc_index = getattr(args, 'moc_index', None)
            if len(model) == 1:
                if 'model' in state_dict:
                    state_dict['model'] = filter_state_dict_for_pec(
                        state_dict['model'], selected_map, index=moc_index)
            else:
                for i in range(len(model)):
                    key = 'model%d' % i
                    if key in state_dict:
                        state_dict[key] = filter_state_dict_for_pec(
                            state_dict[key], selected_map, index=moc_index)

        # Two-level snapshot/persist. Async mode is driven by the trainer
        # (`moc_start_snapshot`/`moc_wait_before_update`); this synchronous
        # fallback runs a snapshot and waits for its disk persist.
        if getattr(args, 'moc_two_level', False) and _MOC_AVAILABLE and \
                not getattr(args, 'moc_async', False):
            try:
                from megatron.moc.integration import (
                    _moc_client_state,
                    _persist_subset,
                    ensure_snapshot_engine,
                )
                engine = ensure_snapshot_engine(args, model, optimizer)
                engine.index = args.moc_index
                engine.plan = args.moc_plan
                engine.pstate = args.moc_pstate
                engine.optimizer = optimizer
                engine.save_optimizer = not getattr(
                    args, 'no_save_optim', False)
                engine.save_dir = getattr(args, 'save', engine.save_dir)
                engine.k_snapshot = max(
                    1, int(getattr(args, 'moc_ksnapshot', 1) or 1))
                engine.k_persist = max(
                    0, int(getattr(args, 'moc_kpersist', 0) or 0))
                selection = getattr(args, 'moc_current_selection', {}) or {}
                persist_selection = _persist_subset(
                    args.moc_pec, selection,
                    int(getattr(args, 'moc_generation', 0)))
                client_state = _moc_client_state(args, iteration)
                if opt_param_scheduler is not None and \
                        not getattr(args, 'no_save_optim', False):
                    try:
                        client_state['opt_param_scheduler'] = \
                            opt_param_scheduler.state_dict()
                    except Exception:
                        pass
                engine.begin_snapshot(
                    iteration, selection, persist_selection, client_state,
                    optimizer=optimizer,
                    moc_metadata=getattr(args, 'moc_metadata', None))
                engine.flush()
                if getattr(args, 'use_distributed_optimizer', False) and \
                        not getattr(args, 'no_save_optim', False) and \
                        optimizer is not None:
                    try:
                        from megatron.moc.dist_optimizer import (
                            save_parameter_state,
                        )
                        from megatron.moc.ds_checkpoint import (
                            moc_checkpoint_dir,
                        )
                        save_parameter_state(
                            optimizer,
                            moc_checkpoint_dir(args.save, iteration))
                    except Exception:
                        pass
                args.moc_snapshot_engine = None
                args.moc_recovery_buffer = engine.recovery_buffer_id
            except Exception:
                pass

        # Save.
        if not args.deepspeed:
            ensure_directory_exists(checkpoint_name)
            torch.save(state_dict, checkpoint_name)

    if args.deepspeed:
         #megatron model uses state_dict_for_save_checkpointing instead of the standard state_dict
        #state_dict is used by deepspeed for module saving so it needs to point to the right function
        if args.no_pipeline_parallel:
            original_state_dict = model[0].module.state_dict
            def state_dict_for_save_checkpoint_deepspeed(destination=None, prefix='', keep_vars=False):
                sd = model[0].module.state_dict_for_save_checkpoint(prefix=prefix, keep_vars=keep_vars)
                if getattr(args, 'moc_enable', False) and getattr(args, 'moc_metadata', None) is not None and _MOC_AVAILABLE and not _moc_zero3_active(args, model):
                    moc_metadata = args.moc_metadata
                    selected = moc_metadata.get('checkpointed_expert_ids', []) if isinstance(moc_metadata, dict) else getattr(moc_metadata, 'checkpointed_expert_ids', [])
                    selected_map = _moc_selected_map(selected, args)
                    sd = filter_state_dict_for_pec(
                        sd, selected_map, index=getattr(args, 'moc_index', None))
                return sd
            model[0].module.state_dict = state_dict_for_save_checkpoint_deepspeed

        # Saving is a collective communication
        checkpoint_name = get_checkpoint_name(args.save, iteration)

        # Trim off the filename and mp_rank_* directory.
        for _ in range(3):
            checkpoint_name = os.path.dirname(checkpoint_name)
        model[0].save_checkpoint(checkpoint_name, client_state=state_dict)

        if args.no_pipeline_parallel:
            model[0].module.state_dict = original_state_dict

    # Wait so everyone is done (necessary)
    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    print_rank_0('  successfully saved checkpoint at iteration {:7d} to {}' \
                 .format(iteration, args.save))

    # And update the latest iteration
    if is_rank_0():
        tracker_filename = get_checkpoint_tracker_filename(args.save)
        with open(tracker_filename, 'w') as f:
            f.write(str(iteration))

    # Wait so everyone is done (not necessary)
    if torch.distributed.is_initialized():
        torch.distributed.barrier()


def _transpose_first_dim(t, num_splits, num_splits_first, model):
    input_shape = t.size()
    # We use a self_attention module but the values extracted aren't
    # specific to self attention so should work for cross attention as well
    while hasattr(model, 'module'):
        model = model.module
    attention_module = model.language_model.encoder.layers[0].self_attention
    #attention_module = model.language_model.encoder.layers[0].attention
    hidden_size_per_attention_head = attention_module.hidden_size_per_attention_head
    num_attention_heads_per_partition = attention_module.num_attention_heads_per_partition
    if num_splits_first:
        """[num_splits * np * hn, h]
        -->(view) [num_splits, np, hn, h]
        -->(tranpose) [np, num_splits, hn, h]
        -->(view) [np * num_splits * hn, h] """

        intermediate_shape = \
            (num_splits, num_attention_heads_per_partition,
             hidden_size_per_attention_head) + input_shape[1:]

        t = t.view(*intermediate_shape)
        t = t.transpose(0, 1).contiguous()
    else:
        """[np * hn * num_splits, h]
        -->(view) [np, hn, num_splits, h]
        -->(tranpose) [np, num_splits, hn, h]
        -->(view) [np * num_splits * hn, h] """

        intermediate_shape = \
            (num_attention_heads_per_partition,
             hidden_size_per_attention_head, num_splits) +\
             input_shape[1:]

        t = t.view(*intermediate_shape)
        t = t.transpose(1, 2).contiguous()
    t = t.view(*input_shape)

    return t

def fix_query_key_value_ordering(model, checkpoint_version):
    """Fix up query/key/value matrix ordering if checkpoint
    version is smaller than 2.0
    """
    if checkpoint_version >= 2.0:
        return
    if isinstance(model, list):
        assert len(model) == 1
        model = model[0]
    def _qkv_kind(name):
        if name.endswith(('query_key_value.weight',
                          'query_key_value.bias')):
            return 'qkv'
        if name.endswith(('.key_value.weight', '.key_value.bias')) or \
                name.endswith(('key_value.weight', 'key_value.bias')):
            return 'kv'
        return None

    target_params = [
        (name, param) for name, param in model.named_parameters()
        if _qkv_kind(name) is not None
    ]
    try:
        from megatron.moc.zero3 import zero3_enabled
        zero3 = zero3_enabled(model)
    except Exception:
        zero3 = False

    def _apply():
        for name, param in target_params:
            kind = _qkv_kind(name)
            if kind == 'qkv':
                if checkpoint_version == 0:
                    fixed_param = _transpose_first_dim(
                        param.data, 3, True, model)
                elif checkpoint_version == 1.0:
                    fixed_param = _transpose_first_dim(
                        param.data, 3, False, model)
                else:
                    print_rank_0(
                        f"Invalid checkpoint version {checkpoint_version}.")
                    sys.exit()
                param.data.copy_(fixed_param)
            elif kind == 'kv':
                if checkpoint_version == 0:
                    fixed_param = _transpose_first_dim(
                        param.data, 2, True, model)
                elif checkpoint_version == 1.0:
                    fixed_param = _transpose_first_dim(
                        param.data, 2, False, model)
                else:
                    print_rank_0(
                        f"Invalid checkpoint version {checkpoint_version}.")
                    sys.exit()
                param.data.copy_(fixed_param)
        print_rank_0(" succesfully fixed query-key-values ordering for"
                     " checkpoint version {}".format(checkpoint_version))

    if zero3 and target_params:
        if not torch.distributed.is_initialized():
            raise RuntimeError(
                "Cannot load a pre-2.0 checkpoint under ZeRO-3 without "
                "initialized distributed state")
        try:
            GatheredParameters = None
            try:
                import deepspeed
                zero_module = getattr(deepspeed, "zero", None)
                GatheredParameters = getattr(
                    zero_module, "GatheredParameters", None)
            except Exception:
                GatheredParameters = None
            if GatheredParameters is None:
                from deepspeed.runtime.zero.partition_parameters import (
                    GatheredParameters,
                )
        except Exception as exc:
            raise RuntimeError(
                "Cannot load a pre-2.0 checkpoint under ZeRO-3: "
                "GatheredParameters is unavailable ({})".format(exc))
        with GatheredParameters(
                [param for _name, param in target_params],
                modifier_rank=0):
            _apply()
    else:
        _apply()


def _load_base_checkpoint(load_dir, rank0=False):
    """ Load the base state_dict from the given directory

    If rank0 is true, just loads rank 0 checkpoint, ignoring arguments.
    """

    # Read the tracker file and set the iteration.
    tracker_filename = get_checkpoint_tracker_filename(load_dir)

    # If no tracker file, return nothing
    if not os.path.isfile(tracker_filename):
        if not rank0:
            print_rank_0('WARNING: could not find the metadata file {} '.format(
                tracker_filename))
            print_rank_0('    will not load any checkpoints and will start from '
                         'random')
        return None, False

    # Otherwise, read the tracker file and either set the iteration or
    # mark it as a release checkpoint.
    iteration, release = read_metadata(tracker_filename)

    # Checkpoint.
    if rank0:
        checkpoint_name = find_checkpoint_rank_0(load_dir, iteration, release)
    else:
        checkpoint_name = get_checkpoint_name(load_dir, iteration, release)
        if release:
            print_rank_0(f' loading release checkpoint from {load_dir}')
        else:
            print_rank_0(f' loading checkpoint from {load_dir} at iteration {iteration}')

    # Load the checkpoint.
    try:
        state_dict = torch.load(checkpoint_name, map_location='cpu')
    except ModuleNotFoundError:
        from megatron.fp16_deprecated import loss_scaler
        # For backward compatibility.
        if not rank0:
            print_rank_0(' > deserializing using the old code structure ...')
        sys.modules['fp16.loss_scaler'] = sys.modules[
            'megatron.fp16_deprecated.loss_scaler']
        sys.modules['megatron.fp16.loss_scaler'] = sys.modules[
            'megatron.fp16_deprecated.loss_scaler']
        state_dict = torch.load(checkpoint_name, map_location='cpu')
        sys.modules.pop('fp16.loss_scaler', None)
        sys.modules.pop('megatron.fp16.loss_scaler', None)
    except BaseException as e:
        print_rank_0('could not load the checkpoint')
        print_rank_0(e)
        sys.exit()

    return state_dict, release


def load_args_from_checkpoint(args, load_arg='load'):
    """Set required arguments from the checkpoint specified in the
    arguments.

    Will overwrite arguments that have a non-None default value, but
    will leave any arguments that default to None as set.

    Returns the same args NameSpace with the new values added/updated.

    If no checkpoint is specified in args, or if the checkpoint is
    there but invalid, the arguments will not be modified

    """
    load_dir = getattr(args, load_arg)

    if load_dir is None:
        print_rank_0('No load directory specified, using provided arguments.')
        return args

    state_dict, release = _load_base_checkpoint(load_dir, rank0=True)

    # Args.
    if not state_dict:
        print_rank_0('Checkpoint not found to provide arguments, using provided arguments.')
        return args

    if 'args' not in state_dict:
        print_rank_0('Checkpoint provided does not have arguments saved, using provided arguments.')
        return args

    checkpoint_args = state_dict['args']
    checkpoint_version = state_dict.get('checkpoint_version', 0)
    args.iteration = state_dict['iteration']

    # One-off conversion for foundation models
    if hasattr(checkpoint_args, 'disable_bias_linear'):
        setattr(checkpoint_args, 'add_bias_linear', not getattr(checkpoint_args, 'disable_bias_linear'))

    def _set_arg(arg_name, old_arg_name=None, force=False):
        if not force and getattr(args, arg_name, None) is not None:
            return

        if old_arg_name is not None:
            checkpoint_value = getattr(checkpoint_args, old_arg_name, None)
        else:
            checkpoint_value = getattr(checkpoint_args, arg_name, None)

        if checkpoint_value is not None:
            print_rank_0(f"Setting {arg_name} to {checkpoint_value} from checkpoint")
            setattr(args, arg_name, checkpoint_value)
        else:
            print_rank_0(f"Checkpoint did not provide arguments {arg_name}")

    _set_arg('num_layers')
    _set_arg('hidden_size')
    _set_arg('ffn_hidden_size')
    _set_arg('seq_length')
    _set_arg('num_attention_heads')
    _set_arg('num_key_value_heads')
    _set_arg('kv_channels')
    _set_arg('max_position_embeddings')
    _set_arg('add_position_embedding', force=True)
    _set_arg('use_rotary_position_embeddings', force=True)
    _set_arg('rotary_percent', force=True)
    _set_arg('add_bias_linear', force=True)
    _set_arg('swiglu', force=True)
    _set_arg('untie_embeddings_and_output_weights', force=True)
    _set_arg('apply_layernorm_1p', force=True)
    _set_arg('tokenizer_type')
    _set_arg('padded_vocab_size')
    if checkpoint_version < 3.0:
        _set_arg('tensor_model_parallel_size',
                 'model_parallel_size')
    else:
        _set_arg('tensor_model_parallel_size', force=True)
        _set_arg('pipeline_model_parallel_size', force=True)
        _set_arg('virtual_pipeline_model_parallel_size', force=True)
        _set_arg('num_layers_per_virtual_pipeline_stage')
    return args, checkpoint_args


def _moc_read_iteration(load_dir, args=None):
    """Read the tracker, or infer the newest iteration that has MoC files."""
    iteration = 0
    if load_dir:
        tracker = get_checkpoint_tracker_filename(load_dir)
        if os.path.isfile(tracker):
            try:
                with open(tracker) as handle:
                    iteration = int(handle.read().strip())
            except Exception:
                iteration = 0
        if os.path.isdir(load_dir):
            best = 0
            for name in os.listdir(load_dir):
                if not name.startswith("iter_"):
                    continue
                try:
                    iter_id = int(name[len("iter_"):])
                except ValueError:
                    continue
                moc_dir = os.path.join(load_dir, name, "moc")
                if not os.path.isdir(moc_dir):
                    continue
                if any(f.startswith(("persist_dp", "shard_dp"))
                       for f in os.listdir(moc_dir)):
                    best = max(best, iter_id)
            iteration = max(iteration, best)
    if iteration <= 0 and args is not None:
        try:
            iteration = int(getattr(args, "iteration", 0) or 0)
        except (TypeError, ValueError):
            iteration = 0
    return iteration


def _moc_node_is_healthy(args):
    """Return False when this node is listed in ``MOC_FAILED_NODES``."""
    failed = os.environ.get("MOC_FAILED_NODES", "")
    nodes = {node.strip() for node in failed.split(",") if node.strip()}
    if not nodes:
        return True
    node = os.environ.get("MOC_NODE_ID")
    if node is None:
        node = str(getattr(getattr(args, "moc_pstate", None),
                           "global_rank", ""))
    return node not in nodes


def _moc_try_load_two_level(args, model, optimizer, load_dir):
    """Attempt a MoC two-level load; return a client state dict or None."""
    from megatron.moc.integration import ensure_moc_runtime
    from megatron.moc.recovery import load_two_level
    try:
        from megatron.moc.snapshot import default_shm_root
    except Exception:
        default_shm_root = lambda: None

    ensure_moc_runtime(args, model, optimizer)
    iteration = _moc_read_iteration(load_dir, args)
    storage_dir = os.path.join(
        load_dir, "iter_{:07d}".format(iteration), "moc")
    shm_root = getattr(args, "moc_shm_root", None) or default_shm_root()
    payload, client = load_two_level(
        model=model,
        optimizer=optimizer,
        index=getattr(args, "moc_index", None),
        plan=getattr(args, "moc_plan", None),
        pstate=getattr(args, "moc_pstate", None),
        ep_groups=getattr(args, "moc_ep_groups", None),
        iteration=iteration,
        healthy=_moc_node_is_healthy(args),
        shm_root=shm_root,
        storage_dir=storage_dir,
        storage_root=load_dir,
    )
    if not payload:
        return None
    state = dict(client or {})
    state["iteration"] = iteration
    state["moc_metadata"] = payload.get("moc_metadata", {})
    args.moc_loaded_metadata = state["moc_metadata"]

    # Align the in-memory selection/plan/K with the recovered checkpoint so
    # the first post-load checkpoint and fault record use the right layout.
    metadata = state["moc_metadata"] if isinstance(
        state["moc_metadata"], dict) else {}
    try:
        from megatron.moc.recovery import _selection_from_metadata
        from megatron.moc.sharding import build_sharding_plan
        selection = _selection_from_metadata(metadata)
        if selection:
            args.moc_current_selection = selection
            args.moc_canonical_selection = selection
            args.moc_resolved_strategy = metadata.get(
                "sharding_strategy",
                getattr(args, "moc_resolved_strategy", "none"))
            args.moc_plan = build_sharding_plan(
                args.moc_index, args.moc_pstate, selection,
                strategy=args.moc_resolved_strategy)
            args.moc_generation = int(
                metadata.get("generation", getattr(args, "moc_generation", 0)))
        pec = getattr(args, "moc_pec", None)
        if pec is not None:
            k_snapshot = metadata.get("k_snapshot") or metadata.get("k_pec")
            k_persist = metadata.get("k_persist")
            if k_snapshot is not None:
                pec.k = int(k_snapshot)
                pec.k_snapshot = int(k_snapshot)
            if k_persist is not None:
                pec.k_persist = min(
                    int(k_persist), getattr(pec, "k_snapshot", pec.k))
    except Exception:
        pass
    return state


def load_checkpoint(model, optimizer, opt_param_scheduler, load_arg='load', strict=True, load_only_weights=False):
    """Load a model checkpoint and return the iteration.
    strict (bool): whether to strictly enforce that the keys in
        :attr:`state_dict` of the checkpoint match the names of
        parameters and buffers in model.
    """
    args = get_args()
    load_dir = getattr(args, load_arg)
    moc_loaded = False

    if args.deepspeed:
        if getattr(args, 'moc_enable', False):
            try:
                moc_state = _moc_try_load_two_level(
                    args, model, getattr(model[0], 'optimizer', None),
                    load_dir)
                if moc_state:
                    state_dict = moc_state
                    release = False
                    loaded_dir = load_dir
                    moc_loaded = True
            except Exception as exc:
                from megatron.moc.recovery import MoCCheckpointFormatError
                if isinstance(exc, MoCCheckpointFormatError):
                    raise
                print_rank_0(
                    'MoC two-level load failed ({}); falling back'.format(exc))
        if not moc_loaded:
            if args.finetune:
                loaded_dir, state_dict = model[0].load_checkpoint(load_dir,
                    load_module_strict=strict, load_optimizer_states=False,
                    load_lr_scheduler_states=False, load_module_only=True,
                    tag=args.load_tag)
            else:
                loaded_dir, state_dict = model[0].load_checkpoint(load_dir,
                    load_module_strict=strict, tag=args.load_tag)
            if loaded_dir is None:
                print_rank_0('WARNING: could not find the metadata file {} '.format(
                    load_dir))
                print_rank_0('    will not load any checkpoints and will start from '
                            'random')
                return 0
            release = False
    else:
        model = unwrap_model(model)

        state_dict = None
        release = False
        if getattr(args, 'moc_enable', False):
            try:
                moc_state = _moc_try_load_two_level(
                    args, model, optimizer, load_dir)
                if moc_state:
                    state_dict = moc_state
                    moc_loaded = True
            except Exception as exc:
                from megatron.moc.recovery import MoCCheckpointFormatError
                if isinstance(exc, MoCCheckpointFormatError):
                    raise
                print_rank_0(
                    'MoC two-level load failed ({}); falling back'.format(exc))
        if state_dict is None:
            state_dict, release = _load_base_checkpoint(load_dir, rank0=False)

        # Checkpoint not loaded.
        if state_dict is None:

            # Conditionally exit at this point.
            if args.exit_on_missing_checkpoint:
                print_rank_0(">> '--exit-on-missing-checkpoint' set ... exiting. <<")
                torch.distributed.barrier()
                sys.exit()

            # Iteration defaults to 0.
            return 0
    # MoC partial-expert recovery: merge experts missing from the latest
    # checkpoint from the most recent prior checkpoint (best-effort).
    if not args.deepspeed and state_dict is not None and not moc_loaded and \
            not getattr(args, 'moc_two_level', False):
        _moc_recover_missing_experts(state_dict, load_dir, state_dict.get('iteration'))

    checkpoint_name = get_checkpoint_name(load_dir, state_dict['iteration'], release)

    # Set checkpoint version.
    set_checkpoint_version(state_dict.get('checkpoint_version', 0))

    # MoC metadata (optional).
    args.moc_loaded_metadata = state_dict.get('moc_metadata', None)

    # Shard aggregation for sharded checkpoints (G5).
    if state_dict is not None and getattr(args, 'moc_enable', False) and \
            not moc_loaded and not getattr(args, 'moc_two_level', False):
        try:
            from megatron.moc.recovery import gather_sharded_checkpoint
            state_dict = gather_sharded_checkpoint(state_dict, load_dir, state_dict.get('iteration'))
        except Exception:
            pass

    # DeepSpeed-path recovery fallback (G10, best-effort).
    if getattr(args, 'deepspeed', False) and getattr(args, 'moc_enable', False) and \
            not moc_loaded and not getattr(args, 'moc_two_level', False):
        try:
            from megatron.moc.recovery import recover_missing_experts_deepspeed
            recover_missing_experts_deepspeed(model, load_dir, state_dict.get('iteration'))
        except Exception:
            pass

    # Dynamic-K adjustment after an actual restarted-node recovery.
    if getattr(args, 'moc_enable', False) and \
            getattr(args, 'moc_dynamic_k', False) and \
            not _moc_node_is_healthy(args):
        try:
            meta = args.moc_loaded_metadata
            plt_val = 0.0
            if isinstance(meta, dict):
                plt_val = meta.get('plt', 0.0)
            elif hasattr(meta, 'plt'):
                plt_val = meta.plt
            mgr = getattr(args, 'moc_dynamic_k_manager', None)
            if mgr is not None:
                new_k = mgr.on_fault(
                    int(state_dict.get('iteration', 0)),
                    cumulative_plt=float(plt_val))
                args.moc_pec_k = new_k
                args.moc_ksnapshot = new_k
                args.moc_kpersist = min(
                    int(getattr(args, 'moc_kpersist', 1) or 1), new_k)
                pec = getattr(args, 'moc_pec', None)
                if pec is not None:
                    pec.k = new_k
                    pec.k_snapshot = new_k
                    pec.k_persist = min(
                        int(getattr(pec, 'k_persist', 1) or 1), new_k)
        except Exception:
            pass

    # Set iteration.
    if args.finetune or release or args.reset_iteration or load_only_weights:
        iteration = 0
        # Make DeepSpeed engine aware of this reset of iteration
        model[0].global_steps = 0
    else:
        try:
            iteration = state_dict['iteration']
            if 'tokens' in state_dict:
                args.consumed_train_tokens = state_dict['tokens']
        except KeyError:
            try:  # Backward compatible with older checkpoints
                iteration = state_dict['total_iters']
            except KeyError:
                print_rank_0('A metadata file exists but unable to load '
                             'iteration from checkpoint {}, exiting'.format(
                                 checkpoint_name))
                sys.exit()

    if args.deepspeed and moc_loaded:
        try:
            model[0].global_steps = iteration
            model[0].global_samples = getattr(
                args, 'consumed_train_samples', 0)
        except Exception:
            pass

    # Check arguments.
    reset_train_valid_samples = args.reset_iteration
    if not load_only_weights and not reset_train_valid_samples:
        assert args.consumed_train_samples == 0
        assert args.consumed_valid_samples == 0
        if 'args' in state_dict and not args.finetune:
            checkpoint_args = state_dict['args']
            check_checkpoint_args(checkpoint_args)
            args.consumed_train_samples = getattr(checkpoint_args,
                                                'consumed_train_samples', 0)
            update_num_microbatches(consumed_samples=args.consumed_train_samples)
            args.consumed_valid_samples = getattr(checkpoint_args,
                                                'consumed_valid_samples', 0)
        else:
            print_rank_0('could not find arguments in the checkpoint ...')

    # Model.
    if not args.deepspeed and not moc_loaded:
        if len(model) == 1:
            model[0].load_state_dict(state_dict['model'], strict=strict)
        else:
            for i in range(len(model)):
                mpu.set_virtual_pipeline_model_parallel_rank(i)
                model[i].load_state_dict(state_dict['model%d' % i], strict=strict)

    # Fix up query/key/value matrix ordering if needed.
    checkpoint_version = get_checkpoint_version()
    print_rank_0(f' checkpoint version {checkpoint_version}')
    fix_query_key_value_ordering(model, checkpoint_version)

    # Optimizer.
    if not args.deepspeed and not moc_loaded:
        if not release and not args.finetune and not args.no_load_optim:
            try:
                # Load state dict.
                if optimizer is not None:
                    optimizer.load_state_dict(state_dict['optimizer'])

                # Load distributed optimizer's custom parameter state.
                if args.use_distributed_optimizer:
                    tracker_filename = get_checkpoint_tracker_filename(load_dir)
                    iteration, release = read_metadata(tracker_filename)
                    model_checkpoint_name = \
                        get_checkpoint_name(load_dir, iteration, release)
                    optim_checkpoint_name = \
                        get_distributed_optimizer_checkpoint_name(
                            model_checkpoint_name)
                    optimizer.load_parameter_state(optim_checkpoint_name)

                # Load scheduler.
                if opt_param_scheduler is not None:
                    if 'lr_scheduler' in state_dict: # backward compatbility
                        opt_param_scheduler.load_state_dict(state_dict['lr_scheduler'])
                    else:
                        opt_param_scheduler.load_state_dict(state_dict['opt_param_scheduler'])
            except KeyError:
                print_rank_0('Unable to load optimizer from checkpoint {}. '
                            'Specify --no-load-optim or --finetune to prevent '
                            'attempting to load the optimizer state, '
                            'exiting ...'.format(checkpoint_name))
                sys.exit()
        else:
            if (args.fp16 or args.bf16) and optimizer is not None:
                optimizer.reload_model_params()

    # MoC two-level load already restored model/optimizer; restore the
    # scheduler from the persisted client state.
    if moc_loaded and 'opt_param_scheduler' in state_dict:
        schedulers = [opt_param_scheduler]
        if args.deepspeed:
            schedulers.append(getattr(model[0], 'lr_scheduler', None))
        for scheduler in schedulers:
            if scheduler is None:
                continue
            try:
                scheduler.load_state_dict(
                    state_dict['opt_param_scheduler'])
            except Exception:
                pass

    # rng states.
    if not release and not args.finetune and not args.no_load_rng and \
            not (moc_loaded and 'rng_state' not in state_dict):
        try:
            if 'rng_state' in state_dict:
                # access rng_state for data parallel rank
                if args.data_parallel_random_init:
                    rng_state = state_dict['rng_state'][mpu.get_data_parallel_rank()]
                else:
                    rng_state = state_dict['rng_state'][0]
                random.setstate(rng_state['random_rng_state'])
                np.random.set_state(rng_state['np_rng_state'])
                torch.set_rng_state(rng_state['torch_rng_state'])
                get_accelerator().set_rng_state(rng_state['cuda_rng_state'])
                # Check for empty states array
                if not rng_state['rng_tracker_states']:
                    raise KeyError
                tensor_parallel.get_cuda_rng_tracker().set_states(
                    rng_state['rng_tracker_states'])
            else:  # backward compatability
                random.setstate(state_dict['random_rng_state'])
                np.random.set_state(state_dict['np_rng_state'])
                torch.set_rng_state(state_dict['torch_rng_state'])
                get_accelerator().set_rng_state(state_dict['cuda_rng_state'])
                # Check for empty states array
                if not state_dict['rng_tracker_states']:
                    raise KeyError
                tensor_parallel.get_cuda_rng_tracker().set_states(
                    state_dict['rng_tracker_states'])
        except KeyError:
            print_rank_0('Unable to load rng state from checkpoint {}. '
                         'Specify --no-load-rng or --finetune to prevent '
                         'attempting to load the rng state, '
                         'exiting ...'.format(checkpoint_name))
            sys.exit()

        if args.universal_checkpoint:
            # TLDR: unique rng is needed for dropout to be really random on TP ranks
            #
            # Each tp-rank stores its model-parallel-rng states info.
            # This is required to e.g. have different dropout patterns on different tp ranks that operate on
            # slices of attention_probs tensor.
            #
            # When loading from universal checkpoint, we use mp_rank_<mp>_model_states.pt checkpoint files
            # to restore the model-parallel-rng (<mp> is {tp-rank, pp-rank} combination).
            # However, if the loaded checkpoint mp configuration does not match the current mp configuration,
            # we can not use it to restore model-parallel-rng info.
            #
            # In the case of mp configuration change, we reconfigure the model-parallel-rng states s.t. each
            # tp-rank will have a unique state. In order to ensure that subsequent loads from universal will
            # not cause the model-parallel-rng states to be repeated, we add the iteration number to the base seed.
            ckp_args = state_dict['args']
            if ((args.tensor_model_parallel_size != ckp_args.tensor_model_parallel_size)
                    or (args.pipeline_model_parallel_size != ckp_args.pipeline_model_parallel_size)):
                print_rank_0(' loading universal checkpoint with modified mp configuration '
                             '-> reconfigure tp seed')
                tensor_parallel.model_parallel_reconfigure_tp_seed(args.seed + iteration)

    # Some utilities want to load a checkpoint without distributed being initialized
    if torch.distributed.is_initialized():
        torch.distributed.barrier()

    print_rank_0(f'  successfully loaded checkpoint from {args.load} '
                 f'at iteration {iteration}')

    # from .utils import dump_weights, dump_position_embed_weights
    # dump_weights(f'{args.universal_checkpoint=}', iteration, model, optimizer)
    # dump_position_embed_weights("init", 0, model)

    return iteration


def load_biencoder_checkpoint(model, only_query_model=False,
        only_context_model=False, custom_load_path=None):
    """
    selectively load retrieval models for indexing/retrieving
    from saved checkpoints
    """

    args = get_args()

    model = unwrap_model(model)

    load_path = custom_load_path if custom_load_path is not None else args.load

    tracker_filename = get_checkpoint_tracker_filename(load_path)
    with open(tracker_filename, 'r') as f:
        iteration = int(f.read().strip())

    checkpoint_name = get_checkpoint_name(load_path, iteration,
                                          args.use_distributed_optimizer,
                                          release=False)

    if mpu.get_data_parallel_rank() == 0:
        print('global rank {} is loading checkpoint {}'.format(
            torch.distributed.get_rank(), checkpoint_name))

    state_dict = torch.load(checkpoint_name, map_location='cpu')
    ret_state_dict = state_dict['model']

    if only_query_model:
        ret_state_dict.pop('context_model')
    if only_context_model:
        ret_state_dict.pop('query_model')

    assert len(model) == 1
    model[0].load_state_dict(ret_state_dict)
    torch.distributed.barrier()

    if mpu.get_data_parallel_rank() == 0:
        print(' successfully loaded {}'.format(checkpoint_name))

    return model


def _universal_checkpoint_info(model):
    args = get_args()
    tokenizer = get_tokenizer()
    info = dict()
    info[UNIVERSAL_CHECKPOINT_VERSION_KEY] = UNIVERSAL_CHECKPOINT_VERSION_VALUE
    info[ORIGINAL_VOCAB_SIZE] = tokenizer.vocab_size
    info[PADDED_VOCAB_SIZE] = args.padded_vocab_size
    info.update(model[0].universal_checkpoint_info)
    return info

def is_moc_checkpoint(state_dict):
    """Return True if ``state_dict`` represents a MoC (partial) checkpoint."""
    if not isinstance(state_dict, dict):
        return False
    return validate_moc_metadata(state_dict.get('moc_metadata', None))


def save_moc_checkpoint(iteration, model, optimizer, opt_param_scheduler,
                        moc_metadata=None, **kwargs):
    """Save a checkpoint in MoC mode.

    Enables MoC, prepares partial-expert metadata (unless provided), and
    delegates to ``save_checkpoint`` so that PEC filtering and two-level
    management are applied.
    """
    args = get_args()
    args.moc_enable = True
    if moc_metadata is not None:
        args.moc_metadata = moc_metadata
    else:
        try:
            _prepare_moc_metadata(args)
        except Exception:
            pass
    return save_checkpoint(iteration, model, optimizer, opt_param_scheduler)


def load_moc_checkpoint(model, optimizer, opt_param_scheduler, load_arg='load',
                        strict=True, load_only_weights=False, **kwargs):
    """Load a checkpoint in MoC mode.

    Returns ``(iteration, metadata)`` where ``metadata`` is the MoC metadata
    (validated when possible). Missing experts are recovered from prior
    checkpoints via the standard load path.
    """
    iteration = load_checkpoint(model, optimizer, opt_param_scheduler,
                               load_arg=load_arg, strict=strict,
                               load_only_weights=load_only_weights)
    args = get_args()
    metadata = getattr(args, 'moc_loaded_metadata', None)
    if metadata is None:
        try:
            # Try to read from the loaded state via load_arg dir.
            pass
        except Exception:
            pass
    try:
        if not validate_moc_metadata(metadata):
            print_rank_0('MoC checkpoint metadata missing or invalid; '
                        'falling back to full-checkpoint semantics.')
    except Exception:
        pass
    return iteration, metadata


def validate_moc_metadata(metadata):
    """Best-effort validation of MoC checkpoint metadata."""
    if metadata is None:
        return False
    if not isinstance(metadata, dict):
        try:
            metadata = metadata.to_dict()
        except Exception:
            return False
    required = ['checkpointed_expert_ids', 'k_pec', 'num_experts']
    return all(k in metadata for k in required)
