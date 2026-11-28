"""PEC filtering for optimizer state (Adam / ZeRO-1 / ZeRO-2).

DeepSpeed ZeRO-2 partitions optimizer state across DP ranks. We keep the
param-group structure intact and drop only the ``state[param_id]`` entries of
unsaved experts. PyTorch's ``Optimizer.load_state_dict`` tolerates missing
state for a parameter and re-initializes it on the next step, which is exactly
the loss-of-updates PEC permits.
"""

import copy
from typing import Dict, Set, Tuple


def build_index_to_name(model, optimizer) -> Dict[int, str]:
    """Reproduce PyTorch's state_dict index order and map it to param names.

    PyTorch's ``Optimizer.state_dict()`` assigns indices by walking
    ``param_groups`` in order and de-duplicating by ``id(param)``.
    """
    id_to_name = {id(p): n for n, p in model.named_parameters()}
    index_to_name: Dict[int, str] = {}
    seen = set()
    index = 0
    for group in optimizer.param_groups:
        for param in group["params"]:
            if id(param) in seen:
                continue
            seen.add(id(param))
            name = id_to_name.get(id(param))
            if name is not None:
                index_to_name[index] = name
            index += 1
    return index_to_name


def _deepspeed_group_filter(optimizer, model, index, keep):
    """Filter ZeRO-2 optimizer state using per-expert param groups.

    ``--create-moe-param-group`` makes one optimizer param group per expert and
    DeepSpeed keeps ``bit16_groups`` (the original fp16 params per group). When
    each group maps to exactly one ``(layer, expert)``, the ZeRO state entries
    can be dropped by group id without knowing the flat fp32 layout.
    """
    bit16_groups = getattr(optimizer, "bit16_groups", None)
    if not bit16_groups:
        return None

    id_to_spec = {
        id(param): index.specs.get(name)
        for name, param in model.named_parameters()
    }
    group_expert = {}
    for group_idx, params in enumerate(bit16_groups):
        experts = set()
        for param in params:
            spec = id_to_spec.get(id(param))
            if spec is not None and spec.is_expert:
                experts.add((spec.layer_idx, spec.expert_id))
        if len(experts) == 1:
            group_expert[group_idx] = next(iter(experts))
    if not group_expert:
        return None

    state_dict = optimizer.state_dict()
    state = state_dict.get("state", {})
    if not state:
        return None
    # The group-id mapping is only safe when state keys are group indices.
    try:
        keys = sorted(int(key) for key in state.keys())
    except (TypeError, ValueError):
        return None
    if keys[-1] >= len(bit16_groups):
        return None

    filtered = copy.copy(state_dict)
    filtered["state"] = {}
    dropped = 0
    for key, value in state.items():
        expert = group_expert.get(int(key))
        if expert is not None and expert not in keep:
            dropped += 1
            continue
        filtered["state"][key] = value
    return filtered, dropped


def filter_optimizer_state_dict(optimizer, model, index, selected_by_layer):
    """Return ``(filtered_state_dict, dropped_count)`` for a PEC selection.

    ``index`` is a :class:`megatron.moc.param_index.ModelParamIndex`.
    ``selected_by_layer`` maps actual transformer layer id -> selected global
    expert ids.
    """
    keep: Set[Tuple[int, int]] = set()
    for layer, ids in selected_by_layer.items():
        for eid in ids:
            keep.add((int(layer), int(eid)))

    deepspeed_result = _deepspeed_group_filter(
        optimizer, model, index, keep)
    if deepspeed_result is not None:
        return deepspeed_result

    index_to_name = build_index_to_name(model, optimizer)
    state_dict = optimizer.state_dict()
    filtered = copy.copy(state_dict)
    filtered["state"] = {}

    dropped = 0
    for param_index, state in state_dict.get("state", {}).items():
        name = index_to_name.get(int(param_index))
        spec = index.specs.get(name) if name is not None else None
        if spec is not None and spec.is_expert:
            if (spec.layer_idx, spec.expert_id) not in keep:
                dropped += 1
                continue
        filtered["state"][param_index] = state
    # param_groups are intentionally unchanged so load has the same structure.
    return filtered, dropped
