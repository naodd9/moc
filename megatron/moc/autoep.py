"""AutoEP adapter for MoC partial-expert checkpointing.

DeepSpeed 0.20.3 AutoEP replaces a MoE source module with an
``AutoEPMoELayer`` whose local experts are *not* stored as one module per
expert.  They live in a single ``GroupedExperts`` container::

    experts.w1 : [num_local_experts, ffn_hidden, hidden]
    experts.w2 : [num_local_experts, hidden, ffn_hidden]
    experts.w3 : [num_local_experts, ffn_hidden, hidden]

The expert dimension is dimension 0.  The adapter in this module turns those
grouped tensors into logical per-expert views so the rest of MoC can keep
working with ``(layer_idx, global_expert_id)`` keys.

Checkpointing note
------------------
The initial implementation gathers a grouped tensor across its ZeRO-3
partition group, slices the selected experts, and stores the slices on CPU.
This is correct but does not yet persist the rank-local ``ds_tensor`` shard
byte-for-byte.  See ``docs`` in the final report for the limitation and for the
planned shard-level design.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Tuple

import torch

from .parallel_state import unwrap_model
from .zero3 import gathered_params, param_full_shape

_PROJECTIONS = ("w1", "w2", "w3")
_AUTOEP_CLASS_NAMES = {"AutoEPMoELayer", "_MegatronAutoEPZero3MoE"}


def _rank0() -> bool:
    try:
        import torch.distributed as dist
        return not dist.is_initialized() or dist.get_rank() == 0
    except Exception:
        return True


def _info(message: str) -> None:
    if _rank0():
        print("[MoC-AutoEP] {}".format(message), flush=True)


def is_autoep_module(module: Any) -> bool:
    """Return True for a DeepSpeed AutoEP MoE layer.

    Detection is structural as well as class-name based: AutoEP marks its layer
    with ``_is_autoep_layer`` and exposes a ``GroupedExperts`` container with
    ``w1``/``w2``/``w3`` parameters.
    """
    if module is None:
        return False
    if getattr(module, "_is_autoep_layer", False):
        return True
    if type(module).__name__ in _AUTOEP_CLASS_NAMES:
        return True
    experts = getattr(module, "experts", None)
    if experts is None:
        return False
    return all(hasattr(experts, name) for name in _PROJECTIONS)


def _layer_of(name: str) -> Optional[int]:
    import re
    match = re.search(r"(?:layers?|layer)[._-]?(\d+)", name or "", re.IGNORECASE)
    return int(match.group(1)) if match else None


@dataclass
class AutoEPExpertLayout:
    """Logical view of one AutoEPMoELayer's grouped expert weights."""

    module_name: str
    layer_idx: int
    num_experts: int
    num_local_experts: int
    ep_rank: int
    ep_size: int
    local_expert_indices: Tuple[int, ...]
    projection_names: Dict[str, str] = field(default_factory=dict)
    projection_shapes: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    expert_shapes: Dict[str, Tuple[int, ...]] = field(default_factory=dict)
    grouped_dim: int = 0

    # ---------------------------------------------------------------- indexing
    def owns(self, expert_id: int) -> bool:
        return int(expert_id) in self.local_expert_indices

    def local_slot(self, expert_id: int) -> int:
        try:
            return self.local_expert_indices.index(int(expert_id))
        except ValueError:
            raise KeyError(
                "expert {} is not local to layer {} (local={})".format(
                    expert_id, self.layer_idx, list(self.local_expert_indices)))

    def global_id(self, slot: int) -> int:
        return int(self.local_expert_indices[int(slot)])

    def expert_numel(self, projection: str) -> int:
        shape = self.expert_shapes.get(projection)
        if not shape:
            return 0
        return int(math.prod(shape))

    def projection_param(self, projection: str) -> Optional[str]:
        return self.projection_names.get(projection)

    def selected_local(self, selected_ids: Iterable[int]) -> List[Tuple[int, int]]:
        """Return ``[(local_slot, global_id)]`` for members owned by this rank."""
        out = []
        for eid in sorted({int(x) for x in selected_ids}):
            if self.owns(eid):
                out.append((self.local_slot(eid), eid))
        return out

    def describe(self) -> str:
        return (
            "layer={} module={} experts={} local={} ep_rank={} ep_size={} "
            "local_ids={} shapes={}".format(
                self.layer_idx, self.module_name, self.num_experts,
                self.num_local_experts, self.ep_rank, self.ep_size,
                list(self.local_expert_indices),
                {k: list(v) for k, v in self.projection_shapes.items()}))


def _local_expert_ids_from_param(experts: Any) -> Optional[Tuple[int, ...]]:
    """Read the placement metadata DeepSpeed attaches to grouped experts.

    AutoEP publishes the EP-local expert ids on ``w1``/``w2``/``w3`` via
    ``DS_AUTOEP_UC_META``.  Reading that metadata is more robust than assuming
    a contiguous block, although the current AutoEP placement is contiguous.
    """
    try:
        from deepspeed.checkpoint.constants import (
            AUTOEP_PARAM_LOCAL_EXPERTS,
            DS_AUTOEP_UC_META,
        )
    except Exception:
        return None
    for name in _PROJECTIONS:
        param = getattr(experts, name, None)
        meta = getattr(param, DS_AUTOEP_UC_META, None)
        if not isinstance(meta, dict):
            continue
        ids = meta.get(AUTOEP_PARAM_LOCAL_EXPERTS)
        if ids is None:
            continue
        try:
            return tuple(int(x) for x in ids)
        except (TypeError, ValueError):
            continue
    return None


def _local_expert_ids(module: Any, num_experts: int, num_local: int,
                      ep_rank: int, ep_size: int) -> Tuple[int, ...]:
    experts = getattr(module, "experts", None)
    if experts is not None:
        ids = _local_expert_ids_from_param(experts)
        if ids is not None:
            return ids
    ids = getattr(module, "local_expert_indices", None)
    if ids is not None:
        try:
            return tuple(int(x) for x in ids)
        except TypeError:
            pass
    start = int(ep_rank) * int(num_local)
    return tuple(range(start, min(int(num_experts), start + int(num_local))))


def collect_autoep_layouts(model: Any) -> Dict[int, AutoEPExpertLayout]:
    """Detect AutoEP layers and return ``layer_idx -> layout``."""
    root = unwrap_model(model)
    if root is None or not hasattr(root, "named_modules"):
        return {}
    module_names = {id(module): name for name, module in root.named_modules()}
    layouts: Dict[int, AutoEPExpertLayout] = {}
    for module in root.modules():
        if not is_autoep_module(module):
            continue
        name = module_names.get(id(module))
        if name is None:
            continue
        layer_idx = _layer_of(name)
        if layer_idx is None:
            continue
        experts = getattr(module, "experts", None)
        if experts is None:
            continue
        ep_size = int(getattr(module, "ep_size", 1) or 1)
        ep_rank = int(getattr(module, "ep_rank", 0) or 0)
        num_experts = int(getattr(module, "num_experts", 0) or 0)
        num_local = int(getattr(module, "num_local_experts", 0) or 0)
        if num_local <= 0:
            num_local = max(1, num_experts // max(1, ep_size))
        if num_experts <= 0:
            num_experts = num_local * max(1, ep_size)
        local_ids = _local_expert_ids(
            module, num_experts, num_local, ep_rank, ep_size)
        projection_names: Dict[str, str] = {}
        projection_shapes: Dict[str, Tuple[int, ...]] = {}
        expert_shapes: Dict[str, Tuple[int, ...]] = {}
        for proj in _PROJECTIONS:
            param = getattr(experts, proj, None)
            if param is None:
                continue
            shape = tuple(int(x) for x in param_full_shape(param))
            projection_names[proj] = "{}.experts.{}".format(name, proj)
            projection_shapes[proj] = shape
            expert_shapes[proj] = tuple(shape[1:]) if len(shape) > 1 else ()
        if not projection_names:
            continue
        layout = AutoEPExpertLayout(
            module_name=name,
            layer_idx=layer_idx,
            num_experts=num_experts,
            num_local_experts=num_local,
            ep_rank=ep_rank,
            ep_size=ep_size,
            local_expert_indices=local_ids,
            projection_names=projection_names,
            projection_shapes=projection_shapes,
            expert_shapes=expert_shapes,
            grouped_dim=0,
        )
        layouts[layer_idx] = layout
        _info("detected {}. grouped_dim={} local_experts={}".format(
            layout.describe(), layout.grouped_dim, layout.num_local_experts))
    if layouts:
        _info("detected {} AutoEP MoE layers: {}".format(
            len(layouts), sorted(layouts)))
    return layouts


def autoep_expert_key(param_name: str, expert_id: int) -> str:
    """Stable payload key for one logical expert slice of a grouped tensor."""
    return "{}::expert::{}".format(param_name, int(expert_id))


def parse_autoep_expert_key(key: str) -> Tuple[str, int]:
    param, _, eid = str(key).rpartition("::expert::")
    if not _ or not eid:
        raise ValueError("not an AutoEP expert key: {!r}".format(key))
    return param, int(eid)


def autoep_expert_keys(layout: AutoEPExpertLayout,
                       projection: Optional[str] = None) -> List[str]:
    """Return every payload key this rank can produce for ``layout``."""
    projections = [projection] if projection else list(layout.projection_names)
    keys = []
    for proj in projections:
        name = layout.projection_param(proj)
        if name is None:
            continue
        for eid in layout.local_expert_indices:
            keys.append(autoep_expert_key(name, eid))
    return keys


def autoep_slice_metadata(layout: AutoEPExpertLayout, projection: str,
                          expert_id: int) -> Dict[str, Any]:
    name = layout.projection_param(projection)
    return {
        "format": "autoep_grouped",
        "param": name,
        "projection": projection,
        "expert_id": int(expert_id),
        "local_index": layout.local_slot(expert_id),
        "grouped_dim": layout.grouped_dim,
        "num_local_experts": layout.num_local_experts,
        "expert_shape": list(layout.expert_shapes.get(projection, ())),
        "grouped_shape": list(layout.projection_shapes.get(projection, ())),
        "source": "gathered",
    }


def _gathered_full_shape(param: Any) -> Tuple[int, ...]:
    return tuple(int(x) for x in param_full_shape(param))


def collect_autoep_grouped_experts(model: Any, index: Any,
                                   selected_by_layer: Dict[int, Iterable[int]],
                                   pstate: Any = None
                                   ) -> Tuple[Dict[str, torch.Tensor], Dict[str, Dict[str, Any]]]:
    """Gather grouped expert tensors and save only the selected expert slices.

    This is a collective over each grouped parameter's ZeRO-3 partition group.
    Every rank in that group must select the same ``(layer, expert)`` set; the
    PEC schedule is a function of ``ep_rank``, which is shared by all EDP
    replicas, so this holds for the sequential strategy.
    """
    layouts = getattr(index, "autoep_layouts", {}) or {}
    if not layouts:
        return {}, {}

    params = dict(unwrap_model(model).named_parameters())
    tensors: Dict[str, torch.Tensor] = {}
    metadata: Dict[str, Dict[str, Any]] = {}

    for layer_idx in sorted(layouts):
        layout = layouts[layer_idx]
        selected = layout.selected_local(selected_by_layer.get(layer_idx, ()))
        if not selected:
            continue
        for proj in _PROJECTIONS:
            name = layout.projection_param(proj)
            if name is None:
                continue
            param = params.get(name)
            if param is None:
                raise RuntimeError(
                    "AutoEP grouped parameter {!r} is missing from the live "
                    "model".format(name))
            with gathered_params([param]):
                full = param.data
                expected = _gathered_full_shape(param)
                if tuple(int(x) for x in full.shape) != expected:
                    raise RuntimeError(
                        "AutoEP gather for {!r} produced shape {}, expected "
                        "{}; refusing to slice a partially gathered tensor"
                        .format(name, list(full.shape), list(expected)))
                if full.shape[0] < layout.num_local_experts:
                    raise RuntimeError(
                        "AutoEP grouped tensor {!r} has leading dimension {}, "
                        "smaller than num_local_experts={}".format(
                            name, full.shape[0], layout.num_local_experts))
                for slot, expert_id in selected:
                    slice_t = full.narrow(0, slot, 1).squeeze(0)
                    key = autoep_expert_key(name, expert_id)
                    tensors[key] = (
                        slice_t.detach().to("cpu").contiguous().clone())
                    metadata[key] = autoep_slice_metadata(
                        layout, proj, expert_id)
        _info("PEC selected layer {} experts {} (local slots {})".format(
            layer_idx, [eid for _, eid in selected],
            [slot for slot, _ in selected]))
    return tensors, metadata


def load_autoep_grouped_experts(model: Any, payload: Dict[str, Any],
                                index: Any, pstate: Any = None) -> int:
    """Scatter saved logical expert slices back into grouped AutoEP tensors.

    Only layers that have saved slices are gathered, so ranks with no payload
    for a layer (which are all replicas of the same EP rank) agree on the
    collective.
    """
    if not isinstance(payload, dict):
        return 0
    saved = payload.get("autoep_experts") or {}
    saved = {str(k): v for k, v in saved.items() if torch.is_tensor(v)}
    if not saved:
        return 0
    layouts = getattr(index, "autoep_layouts", {}) or {}
    if not layouts:
        return 0

    params = dict(unwrap_model(model).named_parameters())
    by_layer: Dict[int, Dict[str, Tuple[str, torch.Tensor]]] = {}
    for key, tensor in saved.items():
        try:
            name, expert_id = parse_autoep_expert_key(key)
        except ValueError:
            continue
        for layer_idx, layout in layouts.items():
            if not layout.owns(expert_id):
                continue
            proj = next(
                (p for p, n in layout.projection_names.items() if n == name),
                None)
            if proj is None:
                continue
            by_layer.setdefault(layer_idx, {})[key] = (proj, tensor)
            break

    restored = 0
    for layer_idx in sorted(by_layer):
        layout = layouts[layer_idx]
        entries = by_layer[layer_idx]
        for proj in _PROJECTIONS:
            name = layout.projection_param(proj)
            if name is None:
                continue
            proj_keys = [
                (key, tensor) for key, (p, tensor) in entries.items()
                if p == proj
            ]
            if not proj_keys:
                continue
            param = params.get(name)
            if param is None:
                continue
            with gathered_params([param]):
                full = param.data
                expected = _gathered_full_shape(param)
                if tuple(int(x) for x in full.shape) != expected:
                    raise RuntimeError(
                        "AutoEP recovery gather for {!r} produced shape {}, "
                        "expected {}".format(
                            name, list(full.shape), list(expected)))
                for key, tensor in proj_keys:
                    _, expert_id = parse_autoep_expert_key(key)
                    slot = layout.local_slot(expert_id)
                    expected_slice = layout.expert_shapes.get(proj)
                    if expected_slice and tuple(tensor.shape) != tuple(
                            expected_slice):
                        raise ValueError(
                            "AutoEP expert slice shape mismatch for {!r}: "
                            "checkpoint {} != live {}".format(
                                key, list(tensor.shape),
                                list(expected_slice)))
                    full.narrow(0, slot, 1).squeeze(0).copy_(
                        tensor.to(device=full.device, dtype=full.dtype))
                    restored += 1
        missing = []
        for eid in layout.local_expert_indices:
            for proj, name in layout.projection_names.items():
                if autoep_expert_key(name, eid) not in saved:
                    missing.append(int(eid))
                    break
        if missing:
            _info("WARNING layer {} has no checkpoint slice for local "
                  "experts {}; those parameters keep their live values".format(
                      layer_idx, sorted(set(missing))))
        _info("recovery restored {} slices for layer {}".format(
            len(entries), layer_idx))
    return restored


def autoep_checkpoint_summary(index: Any, selected_by_layer: Dict[int, List[int]]
                              ) -> Dict[str, Any]:
    """Describe the AutoEP selection for logs/metadata."""
    layouts = getattr(index, "autoep_layouts", {}) or {}
    summary = {}
    for layer_idx, layout in sorted(layouts.items()):
        selected = [int(e) for e in selected_by_layer.get(layer_idx, [])
                    if layout.owns(int(e))]
        if not selected:
            continue
        summary[str(layer_idx)] = {
            "num_experts": layout.num_experts,
            "num_local_experts": layout.num_local_experts,
            "local_expert_indices": list(layout.local_expert_indices),
            "selected": selected,
            "grouped_dim": layout.grouped_dim,
            "projections": {
                proj: list(shape)
                for proj, shape in layout.expert_shapes.items()
            },
        }
    return summary
