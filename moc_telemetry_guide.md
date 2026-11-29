# MoC-System Telemetry & Timing Instrumentation Guide

This guide explains how to instrument the missing performance and accuracy metrics (`compute_time`, `diff_capture_time`, `diff_save_time`, `checkpoint_time`, `train_time`, `tick_time`, `total_time`, and `acc`) in your `Megatron-DeepSpeed` codebase so they align with the **MoC-System** paper (*ASPLOS '25*) and export cleanly to your training CSV logs.

## 1. Metric Mapping to MoC-System Paper

| CSV Field | Paper Equivalent | What It Measures | Where to Instrument |
| :--- | :--- | :--- | :--- |
| `compute_time` | $T_{\text{F\&B}}$ | Forward and backward pass duration per step (overlaps with snapshot). | `megatron/training.py` (`train_step`) |
| `diff_capture_time` | $T_{\text{snapshot}}$ | Phase 1: Async GPU $\rightarrow$ CPU pinned-memory copy duration. | `megatron/moc/snapshot.py` (`SnapshotEngine`) |
| `diff_save_time` | $T_{\text{persist}}$ | Phase 2: Background thread CPU $\rightarrow$ storage persist duration. | `megatron/moc/persist.py` (`write_persist`) |
| `checkpoint_time` | $O_{\text{save}}$ | Main-thread stall / save initiation overhead per checkpoint. | `megatron/training.py` (`train`) & `checkpointing.py` |
| `train_time` / `tick_time` | $T_{\text{iter}}$ | Total wall-clock time for a single training iteration (`F&B + U + O_save`). | `megatron/training.py` (`train_step`) |
| `total_time` | Cumulative Runtime | Cumulative elapsed training time since start (used for ETTR). | `megatron/training.py` (`train`) |
| `acc` | Token Accuracy | Top-1 next-token prediction accuracy during forward pass. | `train.py` (`forward_step` / `loss_func`) |

## 2. Step-by-Step Code Implementation

### Step A: Create a Lightweight Telemetry Tracker (`megatron/moc/telemetry.py`)

Create a thread-safe store so background persist threads (`diff_save_time`) and CUDA snapshot monitors (`diff_capture_time`) can record timings without race conditions.

```python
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
            # Reset transient per-checkpoint timer
            self.metrics["checkpoint_time"] = 0.0
            return out


_GLOBAL_TELEMETRY = MoCTelemetry()


def get_telemetry() -> MoCTelemetry:
    return _GLOBAL_TELEMETRY
```

### Step B: Instrument Snapshot & Persist Timers (`snapshot.py` & `persist.py`)

1. **In `megatron/moc/snapshot.py` (`begin_snapshot` & `_on_snapshot_complete`)**:
   Measure the time from `begin_snapshot` until `buf.event.synchronize()` finishes and the tmpfs spill completes:

   ```python
   import time
   from .telemetry import get_telemetry

   # Inside begin_snapshot:
   buf._t0 = time.perf_counter()

   # Inside _on_snapshot_complete (after os.replace(tmp, path)):
   capture_dt = time.perf_counter() - getattr(buf, "_t0", time.perf_counter())
   get_telemetry().record("diff_capture_time", capture_dt)
   ```

2. **In `megatron/moc/persist.py` (`write_persist`)**:
   Wrap the storage serialization and atomic replace:

   ```python
   import time
   from .telemetry import get_telemetry

   t0 = time.perf_counter()
   # ... existing torch.save and os.replace logic ...
   get_telemetry().record("diff_save_time", time.perf_counter() - t0)
   ```

### Step C: Instrument Step Compute, Train Time & Checkpoint Stall (`megatron/training.py`)

1. **Inside `train_step(...)`**:
   Wrap the forward-backward pass (`compute_time`) and the full step (`train_time` / `tick_time`):

   ```python
   import time
   from megatron.moc.telemetry import get_telemetry

   t_step_start = time.perf_counter()
   t_fb_start = time.perf_counter()
   # ... forward_backward_func(...) ...
   if torch.cuda.is_available():
       torch.cuda.synchronize()
   get_telemetry().record("compute_time", time.perf_counter() - t_fb_start)

   # ... wait_before_update() and optimizer.step() ...

   step_dt = time.perf_counter() - t_step_start
   get_telemetry().record("train_time", step_dt)
   get_telemetry().record("tick_time", step_dt)
   ```

2. **Inside `train(...)` around checkpointing**:
   Measure main-thread stall overhead (`checkpoint_time`):

   ```python
   t_ckpt = time.perf_counter()
   # ... moc_start_snapshot(...) or save_checkpoint_and_time(...) ...
   get_telemetry().record("checkpoint_time", time.perf_counter() - t_ckpt)
   ```

3. **Inside `training_log(...)` (at step log emission)**:
   Pull the metrics via `get_telemetry().snapshot_and_reset_step()` and include them in the log string so your CSV parser extracts them alongside `lm_loss` and `moe_loss`.

### Step D: Compute Token Accuracy (`acc`) in `train.py`

In your `forward_step` / `loss_func` inside `train.py` (where logits and target labels are accessible):

```python
with torch.no_grad():
    preds = torch.argmax(logits, dim=-1)
    correct = ((preds == labels).float() * loss_mask).sum()
    acc = correct / loss_mask.sum().clamp(min=1.0)
    torch.distributed.all_reduce(
        acc,
        op=torch.distributed.ReduceOp.AVG,
        group=mpu.get_data_parallel_group(),
    )
    from megatron.moc.telemetry import get_telemetry
    get_telemetry().record("acc", acc.item())
```

### Step E: Update Log-to-CSV Converter

Update your CSV conversion script's regex/column definitions to parse the newly emitted fields (`acc`, `compute_time`, `diff_capture_time`, `diff_save_time`, `checkpoint_time`, `train_time`, `tick_time`, `total_time`) from the training log lines.