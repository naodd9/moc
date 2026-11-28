"""Dynamic-K adjustment for fault accumulation in PEC.

K is doubled at most once per fault recovery, and only when the cumulative PLT
exceeds the configured threshold. ``on_fault(fault_index, ...)`` is idempotent
for a repeated fault index.
"""

from typing import List, Optional


class DynamicKManager:
    """Adjusts Kpec in response to accumulated PLT."""

    def __init__(self, initial_k: int = 1, max_k: int = 1,
                 threshold: float = 0.0375, plt_tracker=None):
        self.max_k = max(int(max_k), int(initial_k), 1)
        self.k = max(1, min(int(initial_k), self.max_k))
        self.threshold = float(threshold)
        self.plt_tracker = plt_tracker
        self.history: List[int] = [self.k]
        self.last_fault = -1

    def current_k(self) -> int:
        return self.k

    @property
    def kpec(self) -> int:
        return self.k

    def should_increase(self, plt_value: Optional[float] = None) -> bool:
        if plt_value is None and self.plt_tracker is not None:
            plt_value = self.plt_tracker.plt()
        if plt_value is None:
            return False
        return plt_value > self.threshold and self.k < self.max_k

    def increase(self) -> int:
        if self.k >= self.max_k:
            return self.k
        new_k = self.k * 2 if self.k > 0 else 1
        new_k = min(self.max_k, new_k)
        if new_k <= self.k:
            new_k = min(self.max_k, self.k + 1)
        self.k = new_k
        self.history.append(self.k)
        return self.k

    def on_fault(self, fault_index: int,
                 cumulative_plt: Optional[float] = None,
                 projected_plt: Optional[float] = None) -> int:
        """Double K once for a new fault when cumulative PLT is too high."""
        fault_index = int(fault_index)
        if fault_index == self.last_fault:
            return self.k
        self.last_fault = fault_index

        if cumulative_plt is None and self.plt_tracker is not None:
            cumulative_plt = self.plt_tracker.plt()
        if cumulative_plt is None:
            cumulative_plt = projected_plt
        if cumulative_plt is None:
            return self.k

        if cumulative_plt > self.threshold and self.k < self.max_k:
            self.increase()
        return self.k

    # Backwards-compatible aliases used by the existing scaffold/tests.
    def adjust(self, plt_value: Optional[float] = None) -> int:
        if plt_value is None and self.plt_tracker is not None:
            plt_value = self.plt_tracker.plt()
        return self.on_fault(self.last_fault + 1, cumulative_plt=plt_value)

    def adjust_for_fault(self, plt_value: Optional[float] = None) -> int:
        return self.adjust(plt_value)
