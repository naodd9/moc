"""Mixture-of-Checkpoint (MoC) system for Megatron-DeepSpeed.

This package implements Partial Experts Checkpointing (PEC), expert selection
strategies, fully sharded checkpointing, two-level (snapshot/persist) checkpoint
management, PLT tracking, Dynamic-K adjustment and partial recovery helpers.
"""

from .expert_selection import (
    ExpertSelector,
    SequentialExpertSelector,
    LoadAwareExpertSelector,
    ep_local_experts,
    select_experts,
    sequential_select,
    load_aware_select,
)
from .parallel_state import (
    MoCParallelState,
    get_local_expert_indices,
    get_parallel_state,
    iter_moe_modules,
    local_to_global_expert_indices,
    unwrap_model,
)
from .param_index import ModelParamIndex, ParamSpec, ShardBucket
from .pec import (
    PartialExpertsCheckpointer,
    PECMetadata,
    canonical_union_selection,
    compute_checkpoint_size,
    filter_state_dict_for_pec,
    is_expert_param,
    pec_checkpoint_size,
)
from .optimizer_state import (
    build_index_to_name,
    filter_optimizer_state_dict,
)
from .sharding import (
    AdaptiveNonExpertSharder,
    ExpertSharder,
    NonExpertSharder,
    ShardingPlan,
    TensorShard,
    adaptive_shard_non_expert,
    bottleneck_rank,
    build_sharding_plan,
    plan_is_adaptive_needed,
    shard_experts,
    shard_non_expert_layers,
)
from .dist_optimizer import load_parameter_state, save_parameter_state
from .index import IndexEntry, MoCIndex
from .two_level_manager import (
    BufferStatus,
    CheckpointBuffer,
    TripleBufferManager,
    TwoLevelCheckpointManager,
)
from .snapshot import SnapshotEngine, default_shm_root
from .persist import write_persist
from .plt_tracker import PLTTracker
from .dynamic_k import DynamicKManager
from .token_accounting import TokenAccounting
from .adaptive_k import choose_ksnapshot, choose_kpersist
from .recovery import (
    MoCCheckpointFormatError,
    missing_expert_ids_from_metadata,
    missing_expert_ids_from_state,
    missing_experts_per_layer,
    merge_expert_state_dicts,
    broadcast_non_expert,
    gather_expert_slices,
    load_two_level,
    has_missing_experts,
    apply_fault_to_plt,
    adjust_dynamic_k,
    run_two_level_checkpoint,
    recover_from_two_level,
    is_moc_checkpoint,
    shard_state_dict_for_rank,
    bottleneck_expert_count,
    ExpertUpdateCounter,
    TokenCounter,
    collect_expert_token_counts,
    reset_expert_token_counts,
    update_token_counter_from_model,
    update_expert_counter_from_model,
    recover_missing_experts_deepspeed,
    gather_sharded_checkpoint,
)
from .rank_selection import select_experts_for_rank
from .async_checkpoint import AsyncCheckpointManager
from .fault_detector import FaultDetector

__all__ = [
    "ExpertSelector",
    "SequentialExpertSelector",
    "LoadAwareExpertSelector",
    "ep_local_experts",
    "select_experts",
    "sequential_select",
    "load_aware_select",
    "MoCParallelState",
    "get_local_expert_indices",
    "local_to_global_expert_indices",
    "get_parallel_state",
    "iter_moe_modules",
    "unwrap_model",
    "ModelParamIndex",
    "ParamSpec",
    "ShardBucket",
    "PartialExpertsCheckpointer",
    "PECMetadata",
    "canonical_union_selection",
    "compute_checkpoint_size",
    "filter_state_dict_for_pec",
    "is_expert_param",
    "pec_checkpoint_size",
    "build_index_to_name",
    "filter_optimizer_state_dict",
    "ExpertSharder",
    "NonExpertSharder",
    "AdaptiveNonExpertSharder",
    "ShardingPlan",
    "TensorShard",
    "adaptive_shard_non_expert",
    "bottleneck_rank",
    "build_sharding_plan",
    "plan_is_adaptive_needed",
    "shard_experts",
    "shard_non_expert_layers",
    "IndexEntry",
    "MoCIndex",
    "save_parameter_state",
    "load_parameter_state",
    "BufferStatus",
    "CheckpointBuffer",
    "TripleBufferManager",
    "TwoLevelCheckpointManager",
    "SnapshotEngine",
    "default_shm_root",
    "write_persist",
    "PLTTracker",
    "DynamicKManager",
    "TokenAccounting",
    "MoCCheckpointFormatError",
    "missing_expert_ids_from_metadata",
    "missing_expert_ids_from_state",
    "missing_experts_per_layer",
    "broadcast_non_expert",
    "gather_expert_slices",
    "load_two_level",
    "merge_expert_state_dicts",
    "has_missing_experts",
    "apply_fault_to_plt",
    "adjust_dynamic_k",
    "run_two_level_checkpoint",
    "recover_from_two_level",
    "is_moc_checkpoint",
    "shard_state_dict_for_rank",
    "bottleneck_expert_count",
    "ExpertUpdateCounter",
    "TokenCounter",
    "collect_expert_token_counts",
    "reset_expert_token_counts",
    "update_token_counter_from_model",
    "update_expert_counter_from_model",
    "recover_missing_experts_deepspeed",
    "gather_sharded_checkpoint",
    "select_experts_for_rank",
    "AsyncCheckpointManager",
    "choose_ksnapshot",
    "choose_kpersist",
    "FaultDetector",
]