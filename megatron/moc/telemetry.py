"""Thread-safe telemetry store for MoC timing and accuracy metrics."""

import threading
import time
from typing import Dict


# Metrics that are per-iteration deltas and must be reset at the start of every
# step so no stale value carries across iterations or early returns.
_STEP_METRICS = (
    "compute_time",
    "train_time",
    "tick_time",
    "total_time",
    "checkpoint_time",
    "acc",
    "diff_capture_time",
    "diff_save_time",
)


class MoCTelemetry:
    def __init__(self):
        self._lock = threading.Lock()
        self.start_time = time.perf_counter()
        self.metrics: Dict[str, float] = {
            "compute_time": 0.0,
            "diff_capture_time": 0.0,
            "diff_save_time": 0.0,
            "checkpoint_time": 0.0,
            "train_time": 0.0,
            "tick_time": 0.0,
            "total_time": 0.0,
            "acc": 0.0,
        }

    def record(self, key: str, value: float) -> None:
        with self._lock:
            self.metrics[key] = float(value)

    def begin_step(self) -> None:
        """Reset per-iteration deltas at the start of a step.

        """
        with self._lock:
            for key in _STEP_METRICS:
                self.metrics[key] = 0.0

    def snapshot_and_reset_step(self) -> Dict[str, float]:
        with self._lock:
            out = dict(self.metrics)
            # Reset the transient per-checkpoint timer.
            self.metrics["checkpoint_time"] = 0.0
            return out


_GLOBAL_TELEMETRY = MoCTelemetry()


def get_telemetry() -> MoCTelemetry:
    return _GLOBAL_TELEMETRY
