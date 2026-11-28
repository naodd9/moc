"""PLT (Proportion of Lost Tokens) tracking for PEC.

The paper defines PLT as the average over MoE layers of the fraction of routed
tokens whose expert updates were lost::

    PLT = (1/N_moe) * sum_i [ sum_j L_ij / (T_i * TopK_i) ]

``record_from_counts`` consumes real routed-token counts from
``TokenAccounting``; the total routed tokens already equal ``T_i * TopK_i``.
"""

from dataclasses import dataclass, field
from typing import Dict, List, Optional


@dataclass
class FaultRecord:
    layer_idx: int
    lost_tokens: int
    total_tokens: int
    topk: int = 1


class PLTTracker:
    """Tracks lost tokens and computes the paper's per-layer PLT."""

    def __init__(self, threshold: float = 0.0375):
        self.threshold = threshold
        self.records: List[FaultRecord] = []
        self._fault_means: List[float] = []

    # ------------------------------------------------------------------ record
    def record_fault(self, layer_idx: int, lost_tokens: int,
                     total_tokens: int, topk: int = 1) -> None:
        self.records.append(FaultRecord(
            layer_idx=int(layer_idx),
            lost_tokens=max(0, int(lost_tokens)),
            total_tokens=max(1, int(total_tokens)),
            topk=max(1, int(topk)),
        ))

    def record(self, *args, **kwargs) -> None:
        # Flexible alias.
        if len(args) >= 3:
            self.record_fault(
                args[0], args[1], args[2],
                topk=kwargs.get("topk", args[3] if len(args) > 3 else 1))
        else:
            self.record_fault(
                kwargs["layer_idx"], kwargs["lost_tokens"],
                kwargs["total_tokens"], kwargs.get("topk", 1))

    def record_from_counts(self, counts: Dict[int, Dict[int, int]],
                           saved_by_layer: Dict[int, List[int]],
                           topk: int = 1) -> float:
        """Record one fault from measured routed-token counts.

        ``counts`` is ``{layer: {global_expert: routed_tokens}}``. Missing
        experts are those not in ``saved_by_layer[layer]``. The denominator is
        the total routed tokens for the layer (``T_i * TopK_i``); ``topk`` is
        accepted for API compatibility.
        """
        if isinstance(saved_by_layer, (list, tuple)):
            saved_by_layer = {
                i: list(ids) for i, ids in enumerate(saved_by_layer)
            }
        per_layer: List[float] = []
        for layer, values in (counts or {}).items():
            try:
                layer_id = int(layer)
            except (TypeError, ValueError):
                continue
            total = sum(int(v) for v in values.values())
            if total <= 0:
                continue
            saved_ids = saved_by_layer.get(
                layer_id, saved_by_layer.get(str(layer_id), []))
            saved = set(int(x) for x in saved_ids)
            lost = sum(int(v) for eid, v in values.items()
                       if int(eid) not in saved)
            self.records.append(FaultRecord(
                layer_idx=layer_id, lost_tokens=lost,
                total_tokens=total, topk=1))
            per_layer.append(lost / total)
        if not per_layer:
            return self.plt()
        mean = sum(per_layer) / len(per_layer)
        self._fault_means.append(mean)
        return mean

    # -------------------------------------------------------------------- read
    def plt(self) -> float:
        if self._fault_means:
            return sum(self._fault_means) / len(self._fault_means)
        per_layer = self.per_layer_plt()
        if not per_layer:
            return 0.0
        return sum(per_layer.values()) / len(per_layer)

    def compute_plt(self) -> float:
        return self.plt()

    def aggregate_plt(self) -> float:
        return self.plt()

    def exceeds_threshold(self) -> bool:
        return self.plt() > self.threshold

    def per_layer_plt(self) -> Dict[int, float]:
        result: Dict[int, float] = {}
        agg_lost: Dict[int, int] = {}
        agg_proc: Dict[int, int] = {}
        for record in self.records:
            agg_lost[record.layer_idx] = \
                agg_lost.get(record.layer_idx, 0) + record.lost_tokens
            agg_proc[record.layer_idx] = \
                agg_proc.get(record.layer_idx, 0) + max(
                    1, record.total_tokens * max(1, record.topk))
        for layer in agg_lost:
            result[layer] = agg_lost[layer] / max(
                1, agg_proc.get(layer, 1))
        return result

    def reset(self) -> None:
        self.records.clear()
        self._fault_means.clear()
