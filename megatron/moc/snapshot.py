"""Asynchronous GPU->CPU snapshot engine for MoC two-level checkpointing.

A snapshot copies only the tensors assigned to this DP rank by the static
``ShardingPlan``. Copies run on a dedicated CUDA stream with pinned CPU
buffers and non-blocking transfers, so they overlap with the next iteration's
forward/backward pass. A monitor thread marks the buffer complete and spills
the ``K_snapshot`` tensors to node-local tmpfs for fast recovery. The persist
thread then writes the ``K_persist`` subset to distributed storage.
"""

import contextlib
import glob
import os
import tempfile
import threading
import time
import uuid
from typing import Any, Callable, Dict, List, Optional, Set, Tuple

import torch

from .parallel_state import MoCParallelState, unwrap_model
from .sharding import ShardingPlan
from .telemetry import get_telemetry
from .two_level_manager import (
    BufferStatus,
    CheckpointBuffer,
    TripleBufferManager,
)
from .zero3 import (
    require_local_shard,
    shard_metadata,
    zero3_enabled,
)


class _CpuEvent:
    """Event-compatible fallback for CPU-only environments/tests."""

    def __init__(self):
        self._event = threading.Event()

    def record(self, stream=None) -> None:
        self._event.set()

    def synchronize(self) -> None:
        self._event.wait()

    def wait(self, timeout: Optional[float] = None) -> bool:
        return self._event.wait(timeout)

    def query(self) -> bool:
        return self._event.is_set()


def default_shm_root() -> str:
    """Return a writable node-local tmpfs directory (``/dev/shm`` when present)."""
    explicit = os.environ.get("MOC_SHM_ROOT")
    if explicit:
        try:
            os.makedirs(explicit, exist_ok=True)
            return explicit
        except OSError:
            pass
    job_id = os.environ.get("MOC_JOB_ID") or os.environ.get("MOC_SHM_ID")
    job_id = job_id or str(os.getpid())
    if os.path.isdir("/dev/shm") and os.access("/dev/shm", os.W_OK):
        return os.path.join("/dev/shm", "moc_{}".format(job_id))
    return os.path.join(tempfile.gettempdir(), "moc_{}".format(job_id))


def _selection_set(selection: Dict[int, List[int]]) -> Set[Tuple[int, int]]:
    return {(int(layer), int(eid))
            for layer, ids in (selection or {}).items() for eid in ids}


class SnapshotEngine:
    """Coordinate GPU->CPU snapshots, tmpfs spills, and async persistence."""

    def __init__(self, model, index, plan: ShardingPlan,
                 pstate: MoCParallelState, save_dir: Optional[str],
                 shm_root: Optional[str] = None,
                 k_snapshot: int = 1, k_persist: int = 1,
                 num_buffers: int = 3,
                 start_persist_thread: bool = True,
                 persist_fn: Optional[Callable] = None,
                 optimizer=None, save_optimizer: bool = True):
        self.model = unwrap_model(model)
        self.index = index
        self.plan = plan
        self.pstate = pstate
        self.save_dir = save_dir
        self.shm_root = shm_root or default_shm_root()
        self.k_snapshot = k_snapshot
        self.k_persist = k_persist
        self.optimizer = optimizer
        self.save_optimizer = bool(save_optimizer)
        self.buffers = TripleBufferManager(num_buffers=num_buffers)
        self._stop = threading.Event()
        self._persist_fn = persist_fn
        self._persist_thread: Optional[threading.Thread] = None
        self._stream = self._new_stream()
        os.makedirs(self.shm_root, exist_ok=True)
        if start_persist_thread:
            self._persist_thread = threading.Thread(
                target=self._persist_loop, name="moc-persist", daemon=True)
            self._persist_thread.start()

    # --------------------------------------------------------------- factories
    def _cuda_enabled(self) -> bool:
        return torch.cuda.is_available()

    def _new_stream(self):
        if self._cuda_enabled():
            return torch.cuda.Stream()
        return None

    def _new_event(self):
        if self._cuda_enabled():
            return torch.cuda.Event()
        return _CpuEvent()

    def _stream_context(self, stream):
        if stream is None:
            return contextlib.nullcontext()
        return torch.cuda.stream(stream)

    def _allocate_pinned(self, tensor: torch.Tensor) -> torch.Tensor:
        use_pin = self._cuda_enabled()
        try:
            return torch.empty(
                tensor.shape, dtype=tensor.dtype, device="cpu",
                pin_memory=use_pin,
            )
        except RuntimeError:
            # CPU-only builds and some sandboxes cannot pin memory.
            return torch.empty(
                tensor.shape, dtype=tensor.dtype, device="cpu")

    @staticmethod
    def _copy_async(src: torch.Tensor, dst: torch.Tensor) -> None:
        dst.copy_(src, non_blocking=True)

    # --------------------------------------------------------------- snapshot
    def begin_snapshot(self, iteration: int,
                       snapshot_selection: Dict[int, List[int]],
                       persist_selection: Dict[int, List[int]],
                       client_state: Dict[str, Any],
                       optimizer=None,
                       moc_metadata: Optional[Dict[str, Any]] = None
                       ) -> CheckpointBuffer:
        """Start the async GPU->CPU copy and return the reserved buffer."""
        buf = self.buffers.acquire_snapshot_buffer(block=True)
        buf.iteration = iteration
        buf.snapshot_selection = snapshot_selection
        buf.persist_selection = persist_selection
        buf.client_state = dict(client_state or {})
        if moc_metadata is None:
            moc_metadata = buf.client_state.get("moc_metadata")
        buf.moc_metadata = dict(moc_metadata or {})
        buf.k_snapshot = self.k_snapshot
        buf.k_persist = self.k_persist
        buf._t0 = time.perf_counter()

        optimizer = optimizer if optimizer is not None else self.optimizer
        if self.save_optimizer and optimizer is not None:
            try:
                from .optimizer_state import filter_optimizer_state_dict
                state, dropped = filter_optimizer_state_dict(
                    optimizer, self.model, self.index,
                    persist_selection or snapshot_selection)
                buf.optimizer_state = state
                buf.optimizer_dropped = dropped
            except Exception as exc:
                # Model snapshot can still proceed, but record the failure.
                buf.optimizer_state = {}
                buf.optimizer_dropped = 0
                buf.error = str(exc)

        selected = _selection_set(snapshot_selection)
        zero3 = zero3_enabled(self.model)
        buf.zero3 = bool(zero3)
        stream = self._stream
        try:
            with self._stream_context(stream):
                if zero3:
                    # Option A: snapshot the rank-local ZeRO-3 `ds_tensor`
                    # partition. No collective and no full-model gather, so
                    # this is safe with Expert Parallelism and cannot OOM.
                    for name, param in self.model.named_parameters():
                        if not self._selected(name, selected):
                            continue
                        src = require_local_shard(param, name)
                        dst = self._allocate_pinned(src)
                        self._copy_async(src, dst)
                        buf.tensors[name] = dst
                        buf.pinned[name] = dst
                        buf.zero3_shards[name] = shard_metadata(
                            param,
                            fallback_rank=self.pstate.dp_rank,
                            fallback_world=self.pstate.dp_size,
                        )
                else:
                    for name, param in self.model.named_parameters():
                        shard = self.plan.owns(self.pstate.dp_rank, name)
                        if shard is None or not self._selected(name, selected):
                            continue
                        src = shard.slice(param.detach())
                        dst = self._allocate_pinned(src)
                        self._copy_async(src, dst)
                        buf.tensors[name] = dst
                        buf.pinned[name] = dst

            event = self._new_event()
            event.record(stream)
        except Exception as exc:
            buf.error = str(exc)
            self.buffers.persist_finished(buf, success=False)
            raise
        buf.event = event
        threading.Thread(
            target=self._on_snapshot_complete, args=(buf,),
            name="moc-snapshot-done", daemon=True,
        ).start()
        return buf

    def _selected(self, name: str, selected: Set[Tuple[int, int]]) -> bool:
        spec = self.index.specs.get(name)
        if spec is None or not spec.is_expert:
            return True
        return (spec.layer_idx, spec.expert_id) in selected

    def _on_snapshot_complete(self, buf: CheckpointBuffer) -> None:
        try:
            if buf.event is not None:
                buf.event.synchronize()
        except Exception as exc:
            buf.error = str(exc)
            self.buffers.persist_finished(buf, success=False)
            return
        try:
            self._spill_to_shm(buf)
        except Exception as exc:  # keep the CPU copy for persistence anyway
            buf.error = str(exc)
        t0 = getattr(buf, "_t0", None)
        if t0 is not None:
            get_telemetry().record(
                "diff_capture_time", time.perf_counter() - t0)
        self.buffers.snapshot_finished(buf)

    def _spill_to_shm(self, buf: CheckpointBuffer) -> None:
        """Write the K_snapshot set to node-local tmpfs atomically."""
        path = os.path.join(
            self.shm_root,
            "snapshot_dp{:04d}_tp{:04d}_pp{:04d}_iter{:07d}_{}.pt".format(
                self.pstate.dp_rank, self.pstate.tp_rank,
                self.pstate.pp_rank, buf.iteration,
                uuid.uuid4().hex[:8]),
        )
        tmp = path + ".tmp"
        torch.save({
            "iteration": buf.iteration,
            "selection": buf.snapshot_selection,
            "tensors": buf.tensors,
            "optimizer": buf.optimizer_state,
            "client_state": buf.client_state,
            "moc_metadata": dict(getattr(buf, "moc_metadata", {}) or {}),
            "dp_rank": self.pstate.dp_rank,
            "tp_rank": self.pstate.tp_rank,
            "pp_rank": self.pstate.pp_rank,
            "zero3": bool(getattr(buf, "zero3", False)),
            "zero3_shards": getattr(buf, "zero3_shards", {}),
        }, tmp)
        os.replace(tmp, path)
        buf.snapshot_path = path
        self._cleanup_shm()

    def _cleanup_shm(self) -> None:
        """Keep only recent tmpfs snapshots for this (dp, tp, pp) rank."""
        pattern = os.path.join(
            self.shm_root,
            "snapshot_dp{:04d}_tp{:04d}_pp{:04d}_*.pt".format(
                self.pstate.dp_rank, self.pstate.tp_rank,
                self.pstate.pp_rank),
        )
        files = sorted(glob.glob(pattern), key=os.path.getmtime)
        keep = max(3, self.buffers.num_buffers)
        for old in files[:-keep]:
            try:
                os.remove(old)
            except OSError:
                pass

    def wait_before_update(self, timeout: Optional[float] = None) -> None:
        """Wait only for outstanding GPU->CPU copies, not for persistence."""
        for buf in self.buffers.buffers:
            if buf.event is None:
                continue
            if buf.status in (BufferStatus.SNAPSHOT,
                              BufferStatus.SNAPSHOT_DONE,
                              BufferStatus.PERSIST):
                try:
                    if isinstance(buf.event, _CpuEvent):
                        buf.event.wait(timeout)
                    else:
                        buf.event.synchronize()
                except Exception:
                    pass

    # ---------------------------------------------------------------- persist
    def _persist_loop(self) -> None:
        while not self._stop.is_set():
            buf = self.buffers.wait_for_persist(
                stop_event=self._stop)
            if buf is None:
                break
            try:
                if self._persist_fn is not None:
                    self._persist_fn(
                        buf, self.plan, self.pstate, self.index, self.save_dir)
                else:
                    from .persist import write_persist
                    write_persist(
                        buf, self.plan, self.pstate, self.index, self.save_dir)
                self.buffers.persist_finished(buf, success=True)
            except Exception as exc:
                buf.error = str(exc)
                self.buffers.persist_finished(buf, success=False)

    def flush(self, timeout: Optional[float] = None) -> None:
        """Wait for the latest snapshot/persist and stop the persist thread."""
        self.wait_before_update(timeout=timeout)
        if self._persist_thread is None:
            self._stop.set()
            return
        if self.buffers.has_pending_persist() or \
                self.buffers.has_snapshot_in_flight():
            self.buffers.wait_until_recovery(timeout=timeout)
        self._stop.set()
        self.buffers.wake_persist()
        if self._persist_thread is not None:
            self._persist_thread.join(timeout=timeout)
            self._persist_thread = None

    def shutdown(self) -> None:
        self.flush()

    # ---------------------------------------------------------------- queries
    def get_recovery_buffer(self) -> Optional[CheckpointBuffer]:
        return self.buffers.get_recovery_buffer()

    @property
    def recovery_buffer_id(self) -> Optional[int]:
        buf = self.buffers.get_recovery_buffer()
        return buf.buffer_id if buf is not None else None
