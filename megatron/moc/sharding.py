"""Fully sharded checkpointing plans for MoE models (EE / EN / AN)."""

from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .param_index import ModelParamIndex, ShardBucket
from .parallel_state import MoCParallelState


# ---------------------------------------------------------------------------
# Legacy helpers kept for backward compatibility (used by old unit tests).
# ---------------------------------------------------------------------------
@dataclass
class ShardAssignment:
    rank: int
    items: List[Any]


def shard_experts(num_experts: int, ep_groups: int = 1,
                  experts_per_group: Optional[int] = None) -> List[ShardAssignment]:
    """Equal sharding of whole experts across EP groups (legacy helper)."""
    if ep_groups < 1:
        ep_groups = 1
    assignments = [ShardAssignment(rank=r, items=[]) for r in range(ep_groups)]
    for eid in range(num_experts):
        assignments[eid % ep_groups].items.append(eid)
    return assignments


def shard_non_expert_layers(layers: List[Any], dp_ranks: int) -> List[ShardAssignment]:
    """Coarse-grained equal sharding of non-expert layers across DP ranks."""
    if dp_ranks < 1:
        dp_ranks = 1
    assignments = [ShardAssignment(rank=r, items=[]) for r in range(dp_ranks)]
    loads = [0] * dp_ranks
    for layer in layers:
        rank = min(range(dp_ranks), key=lambda r: loads[r])
        assignments[rank].items.append(layer)
        loads[rank] += 1
    return assignments


def adaptive_shard_non_expert(selected_experts_by_layer: Dict[int, List[int]],
                              layers: List[Any],
                              ranks: int,
                              layer_sizes: Optional[Dict[Any, float]] = None
                              ) -> List[ShardAssignment]:
    """Adaptive sharding that offsets non-expert work by PEC expert counts."""
    if ranks < 1:
        ranks = 1
    if layer_sizes is None:
        layer_sizes = {layer: 1.0 for layer in layers}

    expert_load = [0] * ranks
    for _layer, ids in selected_experts_by_layer.items():
        for eid in ids:
            expert_load[eid % ranks] += 1

    assignments = [ShardAssignment(rank=r, items=[]) for r in range(ranks)]
    loads = list(expert_load)
    ordered = sorted(layers, key=lambda layer: layer_sizes.get(layer, 1.0),
                     reverse=True)
    for layer in ordered:
        rank = min(range(ranks), key=lambda r: loads[r])
        assignments[rank].items.append(layer)
        loads[rank] += layer_sizes.get(layer, 1.0)
    return assignments


class ExpertSharder:
    def __init__(self, ep_groups: int = 1):
        self.ep_groups = ep_groups

    def shard(self, num_experts: int) -> List[ShardAssignment]:
        return shard_experts(num_experts, self.ep_groups)


class NonExpertSharder:
    def __init__(self, dp_ranks: int = 1):
        self.dp_ranks = dp_ranks

    def shard(self, layers: List[Any]) -> List[ShardAssignment]:
        return shard_non_expert_layers(layers, self.dp_ranks)


class AdaptiveNonExpertSharder(NonExpertSharder):
    def shard_adaptive(self, selected_experts_by_layer, layers, layer_sizes=None):
        return adaptive_shard_non_expert(selected_experts_by_layer, layers,
                                         self.dp_ranks, layer_sizes)


# ---------------------------------------------------------------------------
# New plan types
# ---------------------------------------------------------------------------
@dataclass(frozen=True)
class TensorShard:
    """A contiguous slice of a parameter tensor owned by one DP rank."""
    dim: int
    start: int
    end: int
    numel: int
    is_expert: bool = False
    replica_group: int = 0

    def slice(self, tensor):
        if tensor.dim() == 0:
            return tensor
        return tensor.narrow(self.dim, self.start, self.end - self.start)


@dataclass
class ShardingPlan:
    strategy: str
    assignments: Dict[int, Dict[str, TensorShard]] = field(default_factory=dict)
    expert_load: Dict[int, int] = field(default_factory=dict)
    non_expert_load: Dict[int, int] = field(default_factory=dict)
    bucket_owner: Dict[str, int] = field(default_factory=dict)

    def owns(self, dp_rank: int, key: str) -> Optional[TensorShard]:
        return self.assignments.get(dp_rank, {}).get(key)

    def keys(self, dp_rank: int) -> Iterable[str]:
        return self.assignments.get(dp_rank, {}).keys()

    def to_metadata(self) -> Dict[str, Dict[str, List[int]]]:
        return {
            str(rank): {
                key: [shard.dim, shard.start, shard.end]
                for key, shard in sorted(items.items())
            }
            for rank, items in sorted(self.assignments.items())
        }

    def budget_bytes(self, bw_bytes: int = 2) -> Dict[int, int]:
        return {
            rank: sum(shard.numel for shard in items.values()) * bw_bytes
            for rank, items in self.assignments.items()
        }


# ---------------------------------------------------------------- helpers
def _slice_numel(shape: Tuple[int, ...], dim: int, start: int, end: int) -> int:
    if not shape:
        return 1
    numel = 1
    for i, size in enumerate(shape):
        numel *= (end - start) if i == dim else size
    return max(0, numel)


def _expert_replica_rank(pstate: MoCParallelState, expert_id: int,
                         num_experts: int) -> int:
    if pstate.ep_size <= 1:
        return pstate.ep_rank
    num_local = max(1, int(num_experts) // int(pstate.ep_size))
    return min(pstate.ep_size - 1, int(expert_id) // num_local)


def _rank_for_group(pstate: MoCParallelState, group: int, expert_id: int,
                    num_experts: int) -> int:
    ep_rank = _expert_replica_rank(pstate, expert_id, num_experts)
    return group * pstate.ep_size + ep_rank


def _chunk_bounds(size: int, parts: int, index: int) -> Tuple[int, int]:
    if parts <= 1:
        return 0, size
    base = size // parts
    rem = size % parts
    start = index * base + min(index, rem)
    length = base + (1 if index < rem else 0)
    return start, start + length


def _global_expert_load(index: ModelParamIndex,
                        pstate: MoCParallelState,
                        selected_by_layer: Dict[int, Iterable[int]]
                        ) -> Dict[int, int]:
    """Compute rank loads from the canonical global PEC selection.

    The live index only contains this EP rank's local expert parameters.  Use
    a representative expert shape per layer so the load can still be computed
    identically on every rank from the canonical union selection.
    """
    loads = {rank: 0 for rank in range(pstate.dp_size)}
    ep_size = max(1, int(pstate.ep_size))
    ep_groups = max(1, int(pstate.ep_groups))
    expert_counts = getattr(index, "experts_per_layer", {}) or {}
    for layer, ids in (selected_by_layer or {}).items():
        layer = int(layer)
        specs = [
            spec for spec in index.specs.values()
            if spec.is_expert and spec.layer_idx == layer
        ]
        if not specs:
            continue
        spec0 = specs[0]
        if getattr(spec0, "is_grouped_expert", False):
            # One grouped AutoEP tensor represents several experts; load is
            # computed per logical expert, not per grouped tensor.
            shape = tuple(int(x) for x in spec0.expert_shape)
            numel = (int(spec0.numel) // int(spec0.grouped_num_local)
                     if spec0.grouped_num_local else int(spec0.numel))
        else:
            shape = tuple(int(x) for x in spec0.shape)
            numel = int(spec0.numel)
        num_experts = expert_counts.get(layer)
        if num_experts is None:
            num_experts = expert_counts.get(str(layer), 0)
        num_experts = int(num_experts or 0)
        num_local = max(1, num_experts // ep_size) if num_experts else 1
        for eid in ids:
            eid = int(eid)
            ep_rank = (min(ep_size - 1, eid // num_local)
                       if ep_size > 1 else pstate.ep_rank)
            split_size = shape[0] if shape else numel
            for group in range(ep_groups):
                start, end = _chunk_bounds(split_size, ep_groups, group)
                if end <= start:
                    continue
                if shape:
                    chunk = _slice_numel(shape, 0, start, end)
                else:
                    chunk = end - start
                rank = group * ep_size + ep_rank
                if 0 <= rank < pstate.dp_size:
                    loads[rank] += chunk
    return loads


# ---------------------------------------------------------------- plan builder
def build_sharding_plan(index: ModelParamIndex,
                        pstate: MoCParallelState,
                        selected_by_layer: Dict[int, Iterable[int]],
                        strategy: str = "ee_an",
                        layer_sizes: Optional[Dict[str, float]] = None,
                        bw_bytes: int = 2) -> ShardingPlan:
    """Build the static sharding plan.

    ``strategy`` is one of ``none``, ``ee``, ``ee_en``, ``ee_an``. ``ee`` alone
    shards experts and stores non-expert modules on rank 0 (baseline EN).
    """
    strategy = (strategy or "none").lower()
    if strategy in ("en", "an"):
        strategy = "ee_" + strategy
    plan = ShardingPlan(
        strategy=strategy,
        assignments={r: {} for r in range(pstate.dp_size)},
        expert_load={r: 0 for r in range(pstate.dp_size)},
        non_expert_load={r: 0 for r in range(pstate.dp_size)},
    )
    if strategy == "none":
        return plan

    keep = {(int(layer), int(eid))
            for layer, ids in selected_by_layer.items() for eid in ids}
    expert_counts = getattr(index, "experts_per_layer", {}) or {}
    num_experts = max([int(v) for v in expert_counts.values()] or [1])

    # -------------------------------------------------------------- EE part
    if "ee" in strategy:
        ep_groups = pstate.ep_groups
        for layer_idx, expert_id, name in index.iter_expert_keys():
            if (layer_idx, expert_id) not in keep:
                continue
            spec = index.specs[name]
            shape = spec.shape
            dim = 0
            size = shape[dim] if shape else 1
            for group in range(ep_groups):
                start, end = _chunk_bounds(size, ep_groups, group)
                if end <= start:
                    continue
                layer_num_experts = expert_counts.get(layer_idx)
                if layer_num_experts is None:
                    layer_num_experts = expert_counts.get(
                        str(layer_idx), num_experts)
                layer_num_experts = int(layer_num_experts)
                rank = _rank_for_group(
                    pstate, group, expert_id, layer_num_experts)
                shard = TensorShard(
                    dim=dim, start=start, end=end,
                    numel=_slice_numel(shape, dim, start, end),
                    is_expert=True, replica_group=group,
                )
                plan.assignments[rank][name] = shard

        plan.expert_load = _global_expert_load(
            index, pstate, selected_by_layer)

    # -------------------------------------------------------------- EN / AN
    if strategy in ("ee_en", "ee_an"):
        buckets = index.non_expert_buckets()

        def bucket_size(bucket: ShardBucket) -> float:
            if layer_sizes:
                return float(layer_sizes.get(bucket.name, bucket.numel))
            return float(bucket.numel)

        ordered = sorted(buckets, key=bucket_size, reverse=True)
        # ``selected_by_layer`` must be the canonical union across all EP
        # ranks so this starting load is identical on every rank.  Recovery
        # then broadcasts buckets from the same deterministic owner.
        if strategy == "ee_an":
            loads = [
                int(plan.expert_load.get(rank, 0))
                for rank in range(pstate.dp_size)
            ]
        else:
            loads = [0] * pstate.dp_size
        for bucket in ordered:
            rank = min(range(pstate.dp_size), key=lambda r: loads[r])
            plan.bucket_owner[bucket.name] = rank
            for name in bucket.keys:
                spec = index.specs[name]
                size = spec.shape[0] if spec.shape else 1
                shard = TensorShard(
                    dim=0, start=0, end=size, numel=spec.numel,
                    is_expert=False,
                )
                plan.assignments[rank][name] = shard
                plan.non_expert_load[rank] += shard.numel
                loads[rank] += shard.numel
    elif strategy == "ee":
        # Baseline EN disabled: keep non-expert modules on rank 0.
        for bucket in index.non_expert_buckets():
            plan.bucket_owner[bucket.name] = 0
            for name in bucket.keys:
                spec = index.specs[name]
                size = spec.shape[0] if spec.shape else 1
                shard = TensorShard(
                    dim=0, start=0, end=size, numel=spec.numel,
                    is_expert=False,
                )
                plan.assignments[0][name] = shard
                plan.non_expert_load[0] += shard.numel

    return plan


def plan_is_adaptive_needed(k_snapshot: int, num_moe_layers: int,
                            dp_size: int, ep_size: int) -> bool:
    """Paper Section 4.3 imbalance condition.

    ``(K_pec * N_moe) mod D_ep != 0`` or
    ``((K_pec * N_moe) / D_ep) mod D_dp != 0``.
    """
    total = int(k_snapshot) * int(num_moe_layers)
    if ep_size > 0 and total % ep_size != 0:
        return True
    per_ep = total // max(1, ep_size)
    return dp_size > 0 and per_ep % dp_size != 0


def bottleneck_rank(plan: ShardingPlan, bw_bytes: int = 2) -> Tuple[int, int]:
    budgets = plan.budget_bytes(bw_bytes=bw_bytes)
    if not budgets:
        return 0, 0
    rank = max(budgets, key=lambda r: budgets[r])
    return rank, budgets[rank]
