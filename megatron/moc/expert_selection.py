"""Expert selection strategies for Partial Experts Checkpointing (PEC)."""

from typing import Dict, Iterable, List, Optional


def ep_local_experts(num_experts: int, ep_rank: int = 0, ep_size: int = 1) -> List[int]:
    """Global expert ids hosted by this EP rank.

    DeepSpeed assigns a contiguous block of global experts to each EP rank
    (``global = ep_rank * num_local + local``); its checkpoint code uses the
    same mapping in ``DeepSpeedEngine``.
    """
    if ep_size <= 1:
        return list(range(num_experts))
    num_local = max(0, int(num_experts) // int(ep_size))
    start = int(ep_rank) * num_local
    return list(range(start, min(num_experts, start + num_local)))


def sequential_select(num_experts: int,
                      k: int,
                      layer_idx: int = 0,
                      checkpoint_idx: int = 0,
                      rank: int = 0,
                      num_layers: int = 1,
                      ep_rank: int = 0,
                      ep_size: int = 1) -> List[int]:
    """Select ``k`` EP-local experts with an interleaved sequential schedule.

    - ``start = (checkpoint_idx * k + layer_idx + rank) % len(local)`` advances
      by exactly ``k`` on the next checkpoint, satisfying ``(e + K) % N``.
    - ``layer_idx`` and ``rank`` stagger layers/ranks so one rank does not hold
      every selected expert at a single checkpoint.
    - ``ep_rank``/``ep_size`` restrict the choice to experts this rank owns.
    """
    if num_experts <= 0:
        return []
    local = ep_local_experts(num_experts, ep_rank=ep_rank, ep_size=ep_size)
    if not local:
        return []
    k = max(0, min(int(k), len(local)))
    if k == 0:
        return []

    n = len(local)
    start = (int(checkpoint_idx) * k + int(layer_idx) + int(rank)) % n
    selected = [local[(start + i) % n] for i in range(k)]
    return sorted(set(selected))


def load_aware_select(update_counts: Dict[int, int], k: int,
                      allowed: Optional[Iterable[int]] = None) -> List[int]:
    """Select the ``k`` experts with the most unsaved updates."""
    if not update_counts or k <= 0:
        return []
    allowed_set = set(allowed) if allowed is not None else None
    items = [
        (eid, count) for eid, count in update_counts.items()
        if allowed_set is None or eid in allowed_set
    ]
    items.sort(key=lambda kv: (-kv[1], kv[0]))
    k = min(k, len(items))
    return sorted(eid for eid, _ in items[:k])


def select_experts(num_experts: int,
                   k: int,
                   strategy: str = "sequential",
                   layer_idx: int = 0,
                   checkpoint_idx: int = 0,
                   rank: int = 0,
                   update_counts: Optional[Dict[int, int]] = None,
                   ep_rank: int = 0,
                   ep_size: int = 1,
                   **kwargs) -> List[int]:
    """Dispatch to the requested selection strategy."""
    strategy = (strategy or "sequential").lower()
    if strategy in ("sequential", "seq"):
        return sequential_select(
            num_experts, k, layer_idx=layer_idx,
            checkpoint_idx=checkpoint_idx, rank=rank,
            ep_rank=ep_rank, ep_size=ep_size,
            num_layers=kwargs.get("num_layers", 1),
        )
    if strategy in ("load-aware", "load_aware", "loadaware"):
        if update_counts is None:
            update_counts = {i: 0 for i in range(num_experts)}
        return load_aware_select(
            update_counts, k,
            allowed=ep_local_experts(num_experts, ep_rank=ep_rank, ep_size=ep_size),
        )
    raise ValueError(f"Unknown selection strategy: {strategy}")


class ExpertSelector:
    """Stateful wrapper around the selection strategies."""

    def __init__(self, strategy: str = "sequential", num_experts: int = 1,
                 ep_rank: int = 0, ep_size: int = 1):
        self.strategy = strategy
        self.num_experts = num_experts
        self.ep_rank = ep_rank
        self.ep_size = ep_size
        self._checkpoint_idx = 0

    def select(self, k: int, layer_idx: int = 0, rank: int = 0,
               update_counts: Optional[Dict[int, int]] = None) -> List[int]:
        return select_experts(
            self.num_experts, k, strategy=self.strategy,
            layer_idx=layer_idx, checkpoint_idx=self._checkpoint_idx,
            rank=rank, update_counts=update_counts,
            ep_rank=self.ep_rank, ep_size=self.ep_size,
        )

    def advance(self) -> None:
        self._checkpoint_idx += 1

    @property
    def checkpoint_idx(self) -> int:
        return self._checkpoint_idx


class SequentialExpertSelector(ExpertSelector):
    def __init__(self, num_experts: int = 1, ep_rank: int = 0, ep_size: int = 1):
        super().__init__(strategy="sequential", num_experts=num_experts,
                         ep_rank=ep_rank, ep_size=ep_size)


class LoadAwareExpertSelector(ExpertSelector):
    def __init__(self, num_experts: int = 1, ep_rank: int = 0, ep_size: int = 1):
        super().__init__(strategy="load-aware", num_experts=num_experts,
                         ep_rank=ep_rank, ep_size=ep_size)
