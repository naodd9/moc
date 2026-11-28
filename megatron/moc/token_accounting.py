"""Per-layer, per-expert routed-token accounting for MoC PLT.

DeepSpeed's ``TopKGate`` returns per-local-expert token counts as the last
element of its forward output. This module hooks those gates and accumulates
counts on the gate's device, avoiding a GPU->CPU sync on every iteration.
Counts are read only when a checkpoint is taken or a fault is recorded.
"""

from typing import Any, Dict, Iterable, List, Optional

import torch

from .parallel_state import _attr_chain, iter_moe_modules, unwrap_model


class TokenAccounting:
    """Accumulate routed tokens per transformer layer and global expert id."""

    def __init__(self, num_experts: Optional[int] = None):
        self.num_experts = int(num_experts or 1)
        self._layer_num_experts: Dict[int, int] = {}
        self._gpu_counts: Dict[int, torch.Tensor] = {}
        self._last_module_counts: Dict[int, List[int]] = {}
        self._handles: List[Any] = []
        self._attached = False

    # ------------------------------------------------------------------ attach
    def attach(self, model, layer_lookup: Optional[Dict[int, int]] = None) -> None:
        """Attach forward hooks to every MoE gate/module in ``model``."""
        if self._attached:
            return
        self._attached = True
        self._layer_num_experts.clear()
        self._gpu_counts.clear()
        self._last_module_counts.clear()

        modules = list(iter_moe_modules(model))
        definitions = []
        for ordinal, module in enumerate(modules):
            layer_idx = None
            if layer_lookup is not None:
                layer_idx = layer_lookup.get(id(module))
            if layer_idx is None:
                layer_idx = ordinal

            local_ids = _attr_chain(module, "local_expert_indices", None)
            if local_ids is None:
                n_local = int(_attr_chain(module, "num_local_experts", 0) or 0)
                local_ids = list(range(n_local))
            local_ids = [int(x) for x in local_ids]
            n_experts = int(_attr_chain(module, "num_experts", 0) or 0)
            if n_experts <= 0:
                experts = getattr(module, "experts", None)
                if experts is not None:
                    try:
                        n_experts = len(experts)
                    except TypeError:
                        n_experts = 0
            if n_experts <= 0:
                n_experts = max(local_ids) + 1 if local_ids else 1
            if not local_ids:
                local_ids = list(range(n_experts))
            self.num_experts = max(self.num_experts, n_experts)
            self._layer_num_experts[int(layer_idx)] = n_experts

            gate = _attr_chain(module, "gate", None)
            if gate is None:
                gate = getattr(
                    getattr(module, "deepspeed_moe", None), "gate", None)
            definitions.append((int(layer_idx), local_ids, gate, module))

        # Allocate per-layer counters after num_experts is finalized.
        for layer_idx, _local_ids, _gate, _module in definitions:
            self._gpu_counts[layer_idx] = torch.zeros(
                self._layer_num_experts[layer_idx], dtype=torch.long)

        for layer_idx, local_ids, gate, module in definitions:
            if gate is not None:
                self._handles.append(gate.register_forward_hook(
                    self._make_gate_hook(layer_idx, local_ids)))
            elif hasattr(module, "get_token_counts"):
                self._handles.append(module.register_forward_hook(
                    self._make_module_hook(layer_idx)))

    def _make_gate_hook(self, layer_idx: int, local_ids: List[int]):
        def hook(module, inputs, outputs):
            exp_counts = None
            if isinstance(outputs, tuple) and outputs:
                exp_counts = outputs[-1]
            elif torch.is_tensor(outputs):
                exp_counts = outputs
            if not torch.is_tensor(exp_counts):
                return
            if exp_counts.numel() != len(local_ids):
                return
            self._accumulate(layer_idx, exp_counts, local_ids)
        return hook

    def _make_module_hook(self, layer_idx: int):
        def hook(module, inputs, outputs):
            try:
                values = module.get_token_counts()
            except Exception:
                return
            if not values:
                return
            values = [int(v) for v in values]
            previous = self._last_module_counts.get(layer_idx)
            if previous is None or len(previous) != len(values):
                delta = values
            else:
                # SwitchMLP exposes cumulative counts; accumulate deltas and
                # treat a decrease as an external reset.
                delta = [
                    value - prev if value >= prev else value
                    for value, prev in zip(values, previous)
                ]
            self._last_module_counts[layer_idx] = values
            tensor = torch.as_tensor(delta, dtype=torch.long)
            self._accumulate(
                layer_idx, tensor, list(range(tensor.numel())))
        return hook

    def _accumulate(self, layer_idx: int, exp_counts: torch.Tensor,
                    local_ids: List[int]) -> None:
        values = exp_counts.detach().reshape(-1)
        if values.numel() < len(local_ids):
            return
        size = self._layer_num_experts.get(
            layer_idx, max(len(local_ids), 1))
        counts = self._gpu_counts.get(layer_idx)
        if counts is None or counts.device != values.device or \
                counts.numel() < size:
            new_counts = torch.zeros(
                size, dtype=torch.long, device=values.device)
            if counts is not None:
                new_counts[:min(counts.numel(), size)] = \
                    counts[:min(counts.numel(), size)].to(values.device)
            counts = new_counts
            self._gpu_counts[layer_idx] = counts
        for local, expert_id in enumerate(local_ids):
            if local >= values.numel():
                break
            if 0 <= expert_id < counts.numel():
                counts[expert_id] += values[local].to(torch.long)

    # ------------------------------------------------------------------ reads
    def snapshot(self) -> Dict[int, Dict[int, int]]:
        """Return ``{layer: {global_expert: routed_tokens}}`` on the CPU."""
        result: Dict[int, Dict[int, int]] = {}
        for layer, counts in self._gpu_counts.items():
            values = counts.detach().to("cpu").tolist()
            layer_counts = {
                expert_id: int(value)
                for expert_id, value in enumerate(values) if value
            }
            if layer_counts:
                result[int(layer)] = layer_counts
        return result

    def snapshot_global(self, reduce_group=None) -> Dict[int, Dict[int, int]]:
        """Return routed-token counts summed across the DP group."""
        if not torch.distributed.is_initialized():
            return self.snapshot()
        if reduce_group is None:
            from megatron.core import mpu
            reduce_group = mpu.get_data_parallel_group()
        try:
            backend = torch.distributed.get_backend(reduce_group)
        except Exception:
            backend = torch.distributed.get_backend()
        use_cuda = backend == "nccl" and torch.cuda.is_available()
        result: Dict[int, Dict[int, int]] = {}
        for layer, counts in self._gpu_counts.items():
            size = self._layer_num_experts.get(layer, counts.numel())
            if use_cuda:
                device = torch.cuda.current_device()
            else:
                device = "cpu"
            tensor = torch.zeros(size, dtype=torch.long, device=device)
            n = min(size, counts.numel())
            tensor[:n] = counts[:n].to(tensor.device)
            torch.distributed.all_reduce(
                tensor, op=torch.distributed.ReduceOp.SUM,
                group=reduce_group)
            values = tensor.detach().to("cpu").tolist()
            layer_counts = {
                expert_id: int(value)
                for expert_id, value in enumerate(values) if value
            }
            if layer_counts:
                result[int(layer)] = layer_counts
        return result

    def drain(self) -> Dict[int, Dict[int, int]]:
        """Return the current counts and reset the accumulators."""
        snapshot = self.snapshot()
        self.reset()
        return snapshot

    def reset(self) -> None:
        for counts in self._gpu_counts.values():
            counts.zero_()

    def detach(self) -> None:
        for handle in self._handles:
            try:
                handle.remove()
            except Exception:
                pass
        self._handles.clear()
        self._attached = False

    @property
    def counts(self) -> Dict[int, Dict[int, int]]:
        return self.snapshot()
