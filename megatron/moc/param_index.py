"""Build a name -> (layer, global expert id) index from the live model.

Never rely on a regex alone for the global expert id. DeepSpeed stores a
*local* index and keeps the local -> global map in ``local_expert_indices``;
Megatron-LM's ``SwitchMLP`` uses local == global.
"""

import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

from .autoep import collect_autoep_layouts
from .parallel_state import (
    get_local_expert_indices,
    get_num_experts,
    iter_moe_modules,
    unwrap_model,
)
from .zero3 import param_full_numel, param_full_shape

_LAYER_RE = re.compile(r"(?:layers?|layer)[._-]?(\d+)", re.IGNORECASE)
_LOCAL_EXPERT_RE = re.compile(
    r"(?:deepspeed_experts|experts?)[._-]?(\d+)", re.IGNORECASE
)


@dataclass
class ParamSpec:
    name: str
    layer_idx: Optional[int]
    expert_id: Optional[int]          # global expert id
    local_expert_id: Optional[int]
    is_expert: bool
    numel: int
    shape: Tuple[int, ...]
    # AutoEP stores local experts in one grouped tensor whose dim 0 is the
    # expert dimension.  ``expert_id``/``local_expert_id`` stay None for such
    # a spec because it represents several logical experts at once.
    is_grouped_expert: bool = False
    grouped_dim: Optional[int] = None
    grouped_num_local: Optional[int] = None
    grouped_expert_ids: List[int] = field(default_factory=list)
    expert_shape: Tuple[int, ...] = ()


@dataclass
class ShardBucket:
    name: str
    kind: str                         # embedding | attention | dense_ffn | layernorm | router | other
    layer_idx: Optional[int]
    keys: List[str] = field(default_factory=list)
    numel: int = 0


class ModelParamIndex:
    """Static, deterministic view of model parameters."""

    def __init__(self, model: Any, args: Any = None):
        self.model = unwrap_model(model)
        self.args = args
        self.specs: Dict[str, ParamSpec] = {}
        self.moe_layer_indices: List[int] = []
        self.experts_per_layer: Dict[int, int] = {}
        self._names_by_layer_expert: Dict[Tuple[int, int], List[str]] = {}
        self._buckets: List[ShardBucket] = []
        self._moe_module_names: List[str] = []
        self.autoep_layouts = collect_autoep_layouts(self.model)
        self._grouped_specs: Dict[str, ParamSpec] = {}
        self._build()

    # ------------------------------------------------------------------ build
    def _build(self) -> None:
        named_params = dict(self.model.named_parameters())
        module_names = {id(m): n for n, m in self.model.named_modules()}

        moe_prefix: Dict[str, Tuple[int, int, List[int]]] = {}
        for module in iter_moe_modules(self.model):
            name = module_names.get(id(module))
            if name is None:
                continue
            layer_idx = self._layer_of(name)
            if layer_idx is None:
                continue
            n_experts = get_num_experts(module)
            local_ids = get_local_expert_indices(module)
            moe_prefix[name] = (layer_idx, n_experts, local_ids)
            self._moe_module_names.append(name)
            self.moe_layer_indices.append(layer_idx)
            self.experts_per_layer[layer_idx] = n_experts

        self.moe_layer_indices = sorted(set(self.moe_layer_indices))

        # AutoEP grouped expert tensors: one parameter serves several logical
        # experts, so build the layer/expert map from the adapter rather than
        # from ``experts.<id>`` names.
        grouped_by_name: Dict[str, Tuple[Any, str]] = {}
        for layer_idx, layout in self.autoep_layouts.items():
            self.moe_layer_indices.append(layer_idx)
            self.experts_per_layer[layer_idx] = int(layout.num_experts)
            for proj, param_name in layout.projection_names.items():
                grouped_by_name[param_name] = (layout, proj)
        self.moe_layer_indices = sorted(set(self.moe_layer_indices))

        for name, param in named_params.items():
            layer_idx = self._layer_of(name)
            is_expert = False
            expert_id = None
            local_id = None

            grouped = grouped_by_name.get(name)
            if grouped is not None:
                layout, projection = grouped
                spec = ParamSpec(
                    name=name, layer_idx=layout.layer_idx, expert_id=None,
                    local_expert_id=None, is_expert=True,
                    numel=param_full_numel(param),
                    shape=param_full_shape(param),
                    is_grouped_expert=True,
                    grouped_dim=layout.grouped_dim,
                    grouped_num_local=layout.num_local_experts,
                    grouped_expert_ids=list(layout.local_expert_indices),
                    expert_shape=tuple(
                        layout.expert_shapes.get(projection, ())),
                )
                self.specs[name] = spec
                self._grouped_specs[name] = spec
                for eid in layout.local_expert_indices:
                    self._names_by_layer_expert.setdefault(
                        (layout.layer_idx, eid), []).append(name)
                continue

            for prefix, (moe_layer, _n_experts, local_ids) in moe_prefix.items():
                if name != prefix and not name.startswith(prefix + "."):
                    continue
                sub = name[len(prefix):].lstrip(".")
                match = _LOCAL_EXPERT_RE.search(sub)
                if match is None:
                    break                      # gate / router / shared params
                cand = int(match.group(1))
                if cand >= len(local_ids):
                    break
                is_expert = True
                local_id = cand
                expert_id = local_ids[cand]
                layer_idx = moe_layer
                break

            spec = ParamSpec(
                name=name, layer_idx=layer_idx, expert_id=expert_id,
                local_expert_id=local_id, is_expert=is_expert,
                numel=param_full_numel(param),
                shape=param_full_shape(param),
            )
            self.specs[name] = spec
            if is_expert:
                self._names_by_layer_expert.setdefault(
                    (layer_idx, expert_id), []
                ).append(name)

        self._buckets = self._build_buckets()

    @staticmethod
    def _layer_of(name: str) -> Optional[int]:
        match = _LAYER_RE.search(name)
        return int(match.group(1)) if match else None

    @staticmethod
    def _kind_of(name: str) -> str:
        low = name.lower()
        if "embedding" in low or "lm_head" in low or "word_embeddings" in low:
            return "embedding"
        if "attention" in low or "self_attention" in low:
            return "attention"
        if "gate" in low or "router" in low:
            return "router"
        if "norm" in low:
            return "layernorm"
        if ".mlp." in low or low.endswith(".mlp"):
            return "dense_ffn"
        return "other"

    def _build_buckets(self) -> List[ShardBucket]:
        by_key: Dict[Tuple[Optional[int], str], ShardBucket] = {}
        for spec in self.specs.values():
            if spec.is_expert:
                continue
            kind = self._kind_of(spec.name)
            key = (spec.layer_idx, kind)
            bucket = by_key.get(key)
            if bucket is None:
                bucket = ShardBucket(
                    name="layer{}_{}".format(
                        "global" if spec.layer_idx is None else spec.layer_idx,
                        kind),
                    kind=kind, layer_idx=spec.layer_idx,
                )
                by_key[key] = bucket
            bucket.keys.append(spec.name)
            bucket.numel += spec.numel
        return sorted(
            by_key.values(),
            key=lambda b: (b.layer_idx is not None, b.layer_idx or 0, b.kind),
        )

    # ---------------------------------------------------------------- queries
    def expert_keys(self, layer_idx: int, expert_id: int) -> List[str]:
        return list(self._names_by_layer_expert.get((layer_idx, expert_id), []))

    def is_grouped_expert_key(self, name: str) -> bool:
        return name in self._grouped_specs

    def grouped_expert_specs(self) -> List[ParamSpec]:
        return list(self._grouped_specs.values())

    def autoep_layout(self, layer_idx: int):
        return self.autoep_layouts.get(int(layer_idx))

    def autoep_expert_keys(self, layer_idx: int, expert_id: int) -> List[str]:
        """Payload keys (``param::expert::id``) for an AutoEP expert."""
        layout = self.autoep_layout(layer_idx)
        if layout is None or not layout.owns(int(expert_id)):
            return []
        from .autoep import autoep_expert_key
        return [autoep_expert_key(name, int(expert_id))
                for name in layout.projection_names.values()]

    def iter_expert_keys(self) -> Iterable[Tuple[int, int, str]]:
        for (layer_idx, expert_id), names in self._names_by_layer_expert.items():
            for name in names:
                yield layer_idx, expert_id, name

    def non_expert_buckets(self) -> List[ShardBucket]:
        return list(self._buckets)

    def module_layers(self):
        """Yield ``(moe_module, layer_idx)`` for token-accounting hooks."""
        module_names = {n: m for n, m in self.model.named_modules()}
        for name in self._moe_module_names:
            module = module_names.get(name)
            if module is not None:
                yield module, self._layer_of(name)

    def expert_numel(self) -> int:
        return sum(s.numel for s in self.specs.values() if s.is_expert)

    def non_expert_numel(self) -> int:
        return sum(s.numel for s in self.specs.values() if not s.is_expert)
