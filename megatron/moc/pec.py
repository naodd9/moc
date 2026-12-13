"""Partial Experts Checkpointing (PEC) for MoE models."""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Set, Tuple

from .expert_selection import select_experts
from .param_index import ModelParamIndex

_EXPERT_INDEX_RE = re.compile(r"expert[s]?[._-]?(\d+)", re.IGNORECASE)


@dataclass
class PECMetadata:
    checkpointed_expert_ids: List[List[int]] = field(default_factory=list)
    persisted_expert_ids: List[List[int]] = field(default_factory=list)
    k_pec: int = 1
    k_snapshot: Optional[int] = None
    k_persist: Optional[int] = None
    num_experts: int = 1
    num_moe_layers: int = 0
    moe_layer_indices: List[int] = field(default_factory=list)
    experts_per_layer: Dict[int, int] = field(default_factory=dict)
    generation: int = 0
    iteration: int = 0
    strategy: str = "sequential"
    sharding_strategy: str = "none"
    sharding_plan: Dict[str, Dict[str, List[int]]] = field(default_factory=dict)
    plt: float = 0.0
    dynamic_k_history: List[int] = field(default_factory=list)

    def to_dict(self) -> Dict[str, Any]:
        return {
            "schema": 2,
            "checkpointed_expert_ids": self.checkpointed_expert_ids,
            "persisted_expert_ids": self.persisted_expert_ids,
            "k_pec": self.k_pec,
            "k_snapshot": self.k_snapshot,
            "k_persist": self.k_persist,
            "num_experts": self.num_experts,
            "num_moe_layers": self.num_moe_layers,
            "moe_layer_indices": self.moe_layer_indices,
            "experts_per_layer": {str(k): v for k, v in self.experts_per_layer.items()},
            "generation": self.generation,
            "iteration": self.iteration,
            "strategy": self.strategy,
            "sharding_strategy": self.sharding_strategy,
            "sharding_plan": self.sharding_plan,
            "plt": self.plt,
            "dynamic_k_history": self.dynamic_k_history,
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "PECMetadata":
        return cls(
            checkpointed_expert_ids=data.get("checkpointed_expert_ids", []),
            persisted_expert_ids=data.get("persisted_expert_ids", []),
            k_pec=data.get("k_pec", 1),
            k_snapshot=data.get("k_snapshot", None),
            k_persist=data.get("k_persist", None),
            num_experts=data.get("num_experts", 1),
            num_moe_layers=data.get("num_moe_layers", 0),
            moe_layer_indices=data.get("moe_layer_indices", []),
            experts_per_layer={
                int(k): int(v)
                for k, v in (data.get("experts_per_layer") or {}).items()
            },
            generation=data.get("generation", 0),
            iteration=data.get("iteration", 0),
            strategy=data.get("strategy", "sequential"),
            sharding_strategy=data.get("sharding_strategy", "none"),
            sharding_plan=data.get("sharding_plan", {}),
            plt=data.get("plt", 0.0),
            dynamic_k_history=data.get("dynamic_k_history", []),
        )


# --------------------------------------------------------------------------
# Layer-aware filtering
# --------------------------------------------------------------------------
def _selected_set(selected_by_layer: Dict[int, Iterable[int]]) -> Set[Tuple[int, int]]:
    keep: Set[Tuple[int, int]] = set()
    for layer, ids in selected_by_layer.items():
        for eid in ids:
            keep.add((int(layer), int(eid)))
    return keep


def _lookup_spec(index: ModelParamIndex, key: str):
    spec = index.specs.get(key)
    if spec is not None:
        return spec
    # GPTModel.state_dict_for_save_checkpoint() lifts MoE keys out of the
    # ``language_model`` submodule, so ``encoder.layers...`` may correspond to
    # ``language_model.encoder.layers...`` in the parameter index.
    if key.startswith("encoder."):
        spec = index.specs.get("language_model." + key)
        if spec is not None:
            return spec
    if key.startswith("language_model."):
        return index.specs.get(key[len("language_model."):])
    return None


def _filter_nested_for_pec(state_dict: Dict[str, Any],
                           keep: Set[Tuple[int, int]],
                           index: ModelParamIndex,
                           prefix: str = "") -> Dict[str, Any]:
    result: Dict[str, Any] = {}
    for key, value in state_dict.items():
        full = "{}.{}".format(prefix, key) if prefix else key
        if isinstance(value, dict):
            filtered = _filter_nested_for_pec(
                value, keep, index, prefix=full)
            if filtered:
                result[key] = filtered
            continue
        spec = _lookup_spec(index, full)
        if spec is None or not spec.is_expert:
            result[key] = value
        elif getattr(spec, "is_grouped_expert", False):
            if any((spec.layer_idx, int(eid)) in keep
                   for eid in spec.grouped_expert_ids):
                result[key] = value
        elif (spec.layer_idx, spec.expert_id) in keep:
            result[key] = value
    return result


def filter_state_dict_for_pec(state_dict: Dict[str, Any],
                              selected_by_layer: Dict[int, Iterable[int]],
                              index: Optional[ModelParamIndex] = None) -> Dict[str, Any]:
    """Return a copy keeping all non-expert params and only selected experts.

    When ``index`` is provided the filter is exact: a key is kept iff its
    ``(layer_idx, global_expert_id)`` is in ``selected_by_layer``. Nested
    checkpoint dictionaries produced by
    ``state_dict_for_save_checkpoint()`` are filtered recursively. Without an
    index the legacy global-union fallback is used for flat dictionaries.
    """
    if not selected_by_layer:
        return dict(state_dict)
    if index is not None and any(
            isinstance(value, dict) for value in state_dict.values()):
        keep = _selected_set(selected_by_layer)
        return _filter_nested_for_pec(state_dict, keep, index)
    if index is None:
        allowed: Set[int] = set()
        for ids in selected_by_layer.values():
            allowed.update(int(x) for x in ids)
        result: Dict[str, Any] = {}
        for key, value in state_dict.items():
            if not is_expert_param(key):
                result[key] = value
                continue
            eid = expert_id_from_key(key)
            if eid is None or eid in allowed:
                result[key] = value
        return result

    keep = _selected_set(selected_by_layer)
    result = {}
    for key, value in state_dict.items():
        spec = index.specs.get(key)
        if spec is None or not spec.is_expert:
            result[key] = value
        elif getattr(spec, "is_grouped_expert", False):
            # A grouped AutoEP tensor holds several experts.  Keep it if any
            # local expert is selected; partial slicing is handled by the
            # zero3/AutoEP checkpoint path, not by this state_dict filter.
            if any(spec.layer_idx is not None
                   and (spec.layer_idx, eid) in keep
                   for eid in spec.grouped_expert_ids):
                result[key] = value
        elif (spec.layer_idx, spec.expert_id) in keep:
            result[key] = value
    return result


def is_expert_param(key: str) -> bool:
    low = (key or "").lower()
    if "expert" not in low:
        return False
    if "moe.gate.wg.weight" in low or ".gate." in low or ".router." in low:
        return False
    return True


def expert_id_from_key(key: str) -> Optional[int]:
    match = _EXPERT_INDEX_RE.search(key or "")
    if not match:
        return None
    try:
        return int(match.group(1))
    except ValueError:
        return None


# --------------------------------------------------------------------------
# Checkpoint size: C_pec = (P_ne + K/N * P_e) * (B_w + B_o)
# --------------------------------------------------------------------------
def compute_checkpoint_size(index: ModelParamIndex,
                            selected_by_layer: Dict[int, Iterable[int]],
                            bw_bytes: int = 2,
                            bo_bytes: int = 12,
                            optimizer_shard: int = 1) -> Dict[str, float]:
    """Return per-rank weight/optimizer/total bytes for a PEC selection."""
    keep = _selected_set(selected_by_layer)
    p_ne = 0
    p_e_kept = 0
    p_e_total = 0
    for spec in index.specs.values():
        if spec.is_expert:
            p_e_total += spec.numel
            if getattr(spec, "is_grouped_expert", False):
                per_expert = 0
                if spec.expert_shape:
                    per_expert = 1
                    for dim in spec.expert_shape:
                        per_expert *= int(dim)
                elif spec.grouped_num_local:
                    per_expert = int(spec.numel) // int(spec.grouped_num_local)
                kept = sum(
                    1 for eid in spec.grouped_expert_ids
                    if (spec.layer_idx, int(eid)) in keep)
                p_e_kept += kept * per_expert
            elif (spec.layer_idx, spec.expert_id) in keep:
                p_e_kept += spec.numel
        else:
            p_ne += spec.numel
    weights = (p_ne + p_e_kept) * bw_bytes
    optimizer = (p_ne + p_e_kept) * bo_bytes / max(1, optimizer_shard)
    return {
        "P_ne": float(p_ne),
        "P_e_total": float(p_e_total),
        "P_e_kept": float(p_e_kept),
        "weights_bytes": float(weights),
        "optimizer_bytes": float(optimizer),
        "total_bytes": float(weights + optimizer),
    }


def filter_optimizer_state_for_pec(optimizer, model, index, selected_by_layer):
    """Convenience alias; implementation lives in ``optimizer_state``."""
    from .optimizer_state import filter_optimizer_state_dict
    return filter_optimizer_state_dict(optimizer, model, index, selected_by_layer)


# Keep `pec_checkpoint_size` for backward compatibility with the old unit tests.
def pec_checkpoint_size(full_size: float, k_pec: int, num_experts: int,
                        expert_fraction: float = 0.86) -> float:
    if num_experts <= 0:
        return full_size
    ratio = (1.0 - expert_fraction) + expert_fraction * (k_pec / num_experts)
    return full_size * ratio


def canonical_union_selection(pec: "PartialExpertsCheckpointer",
                             checkpoint_idx: int = 0,
                             update_counts=None) -> Dict[int, List[int]]:
    """Return the deterministic union of every EP rank's PEC selection.

    The sequential schedule is shared by all ranks.  Expanding every EP rank's
    local selection gives a rank-independent global map that can be persisted
    and used for ``ee_an`` load balancing without a recovery collective.
    """
    union: Dict[int, set] = {}
    for ep_rank in range(max(1, int(pec.ep_size))):
        selected = pec.select_for_all_layers(
            checkpoint_idx=checkpoint_idx, rank=ep_rank,
            update_counts=update_counts, ep_rank=ep_rank)
        for layer, ids in selected.items():
            union.setdefault(int(layer), set()).update(
                int(eid) for eid in ids)
    return {layer: sorted(ids) for layer, ids in sorted(union.items())}


class PartialExpertsCheckpointer:
    """Coordinates partial expert selection and metadata for PEC."""

    def __init__(self, k: int = 1, strategy: str = "sequential",
                 num_experts: int = 1, num_moe_layers: int = 0,
                 k_snapshot: Optional[int] = None,
                 k_persist: Optional[int] = None,
                 moe_layer_indices: Optional[List[int]] = None,
                 ep_rank: int = 0, ep_size: int = 1):
        self.k = k
        self.strategy = strategy
        self.num_experts = num_experts
        self.num_moe_layers = num_moe_layers
        self.moe_layer_indices = list(
            moe_layer_indices if moe_layer_indices is not None
            else range(num_moe_layers)
        )
        self.num_moe_layers = len(self.moe_layer_indices)
        self.k_snapshot = k_snapshot if k_snapshot is not None else k
        self.k_persist = min(
            k_persist if k_persist is not None else k, self.k_snapshot)
        self.ep_rank = ep_rank
        self.ep_size = ep_size
        self.generation = 0

    @property
    def k_pec(self) -> int:
        return self.k

    def select_experts(self, layer_idx: int = 0, checkpoint_idx: int = 0,
                       rank: int = 0, update_counts=None,
                       num_layers: Optional[int] = None,
                       ep_rank: Optional[int] = None) -> List[int]:
        effective_ep_rank = self.ep_rank if ep_rank is None else int(ep_rank)
        return select_experts(
            self.num_experts, self.k_snapshot, strategy=self.strategy,
            layer_idx=layer_idx, checkpoint_idx=checkpoint_idx, rank=rank,
            update_counts=update_counts,
            ep_rank=effective_ep_rank, ep_size=self.ep_size,
        )

    def select_for_all_layers(self, checkpoint_idx: int = 0, rank: int = 0,
                              update_counts=None,
                              num_layers: Optional[int] = None,
                              ep_rank: Optional[int] = None
                              ) -> Dict[int, List[int]]:
        result = {}
        for ordinal, layer_idx in enumerate(self.moe_layer_indices):
            result[layer_idx] = self.select_experts(
                layer_idx=ordinal, checkpoint_idx=checkpoint_idx, rank=rank,
                update_counts=update_counts, num_layers=num_layers,
                ep_rank=ep_rank,
            )
        return result

    def make_metadata(self, selected_by_layer: Dict[int, List[int]],
                      plt: float = 0.0, advance: bool = True) -> PECMetadata:
        if advance:
            self.generation += 1
        ids = [selected_by_layer.get(i, []) for i in self.moe_layer_indices]
        return PECMetadata(
            checkpointed_expert_ids=ids,
            k_pec=self.k_snapshot,
            k_snapshot=self.k_snapshot,
            k_persist=self.k_persist,
            num_experts=self.num_experts,
            num_moe_layers=self.num_moe_layers,
            moe_layer_indices=list(self.moe_layer_indices),
            generation=self.generation,
            strategy=self.strategy,
            plt=plt,
        )

    def filter_state_dict(self, state_dict, selected_by_layer,
                          index: Optional[ModelParamIndex] = None):
        return filter_state_dict_for_pec(state_dict, selected_by_layer, index)
