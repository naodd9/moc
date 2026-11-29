"""Thread-safe telemetry store for MoC timing and accuracy metrics."""

import threading
import time
from typing import Dict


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

    def snapshot_and_reset_step(self) -> Dict[str, float]:
        with self._lock:
            self.metrics["total_time"] = time.perf_counter() - self.start_time
            out = dict(self.metrics)
            self.metrics["checkpoint_time"] = 0.0
            return out


_GLOBAL_TELEMETRY = MoCTelemetry()


def get_telemetry() -> MoCTelemetry:
    return _GLOBAL_TELEMETRY
