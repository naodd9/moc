"""Triple-buffered two-level checkpoint management.

State machine per buffer::

    SNAPSHOT -> SNAPSHOT_DONE -> PERSIST -> RECOVERY

Only one buffer may be in ``PERSIST`` at a time. A completed snapshot waits in
``SNAPSHOT_DONE`` until the previous persist finishes. The current ``RECOVERY``
buffer is kept as the latest valid restore point and is not reused until a
newer persist replaces it. With three buffers this gives the paper's
snapshot/persist/recovery overlap without overwriting the recovery point.
"""

import threading
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Dict, List, Optional


class BufferStatus(Enum):
    SNAPSHOT = "snapshot"
    SNAPSHOT_DONE = "snapshot_done"
    PERSIST = "persist"
    RECOVERY = "recovery"


@dataclass
class CheckpointBuffer:
    buffer_id: int
    status: BufferStatus = BufferStatus.SNAPSHOT
    iteration: int = 0
    tensors: Dict[str, Any] = field(default_factory=dict)
    pinned: Dict[str, Any] = field(default_factory=dict)
    snapshot_selection: Dict[int, List[int]] = field(default_factory=dict)
    persist_selection: Dict[int, List[int]] = field(default_factory=dict)
    client_state: Dict[str, Any] = field(default_factory=dict)
    moc_metadata: Dict[str, Any] = field(default_factory=dict)
    event: Any = None
    snapshot_path: Optional[str] = None
    persist_path: Optional[str] = None
    error: Optional[str] = None
    optimizer_state: Dict[str, Any] = field(default_factory=dict)
    optimizer_dropped: int = 0
    zero3: bool = False
    zero3_shards: Dict[str, Any] = field(default_factory=dict)
    k_snapshot: Optional[int] = None
    k_persist: Optional[int] = None
    in_progress: bool = False
    # Legacy fields used by the older in-memory two-level helpers.
    data: Any = None
    snapshot_finished: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)


class TripleBufferManager:
    """Manage the three checkpoint buffers and their transitions."""

    def __init__(self, num_buffers: int = 3,
                 stall_callback: Optional[Callable[[], None]] = None):
        if num_buffers < 3:
            raise ValueError("MoC triple buffering requires at least 3 buffers")
        self.num_buffers = num_buffers
        self.buffers: List[CheckpointBuffer] = [
            CheckpointBuffer(buffer_id=i) for i in range(num_buffers)
        ]
        self._cond = threading.Condition()
        self._persist_buffer_id: Optional[int] = None
        self._recovery_buffer_id: Optional[int] = None
        self._stall_callback = stall_callback
        self.stalls = 0

    # ------------------------------------------------------------------ legacy
    def get_buffer(self, buffer_id: int) -> CheckpointBuffer:
        return self.buffers[buffer_id]

    def available_snapshot_buffers(self) -> List[CheckpointBuffer]:
        return [b for b in self.buffers
                if b.status == BufferStatus.SNAPSHOT and not b.in_progress]

    # --------------------------------------------------------------- snapshot
    def acquire_snapshot_buffer(self, block: bool = True
                                ) -> Optional[CheckpointBuffer]:
        """Reserve a buffer for a GPU->CPU snapshot.

        Prefer a completely free buffer. If none is free, a non-current
        ``RECOVERY`` buffer may be reused because a newer recovery point
        already exists. Otherwise block (or return ``None``) and count a
        checkpoint stall.
        """
        with self._cond:
            while True:
                for buf in self.buffers:
                    if buf.status == BufferStatus.SNAPSHOT and not buf.in_progress:
                        self._reset_buffer(buf)
                        buf.in_progress = True
                        return buf
                for buf in self.buffers:
                    if (buf.status == BufferStatus.RECOVERY
                            and buf.buffer_id != self._recovery_buffer_id
                            and not buf.in_progress):
                        self._reset_buffer(buf)
                        buf.in_progress = True
                        return buf
                if not block:
                    return None
                self.stalls += 1
                if self._stall_callback is not None:
                    self._stall_callback()
                self._cond.wait()

    @staticmethod
    def _reset_buffer(buf: CheckpointBuffer) -> None:
        buf.status = BufferStatus.SNAPSHOT
        buf.tensors.clear()
        buf.pinned.clear()
        buf.snapshot_selection = {}
        buf.persist_selection = {}
        buf.client_state = {}
        buf.moc_metadata = {}
        buf.event = None
        buf.snapshot_path = None
        buf.persist_path = None
        buf.error = None
        buf.optimizer_state = {}
        buf.optimizer_dropped = 0
        buf.zero3 = False
        buf.zero3_shards = {}
        buf.data = None
        buf.snapshot_finished = False
        buf.metadata = {}

    def snapshot_finished(self, buffer: CheckpointBuffer) -> None:
        """Mark a snapshot complete and queue it for persistence."""
        with self._cond:
            buffer.in_progress = False
            buffer.snapshot_finished = True
            buffer.status = BufferStatus.SNAPSHOT_DONE
            self._promote_persist_locked()
            self._cond.notify_all()

    def _promote_persist_locked(self) -> None:
        if self._persist_buffer_id is not None:
            return
        for buf in self.buffers:
            if buf.status == BufferStatus.SNAPSHOT_DONE:
                buf.status = BufferStatus.PERSIST
                self._persist_buffer_id = buf.buffer_id
                return

    # ---------------------------------------------------------------- persist
    def wait_for_persist(self, timeout: Optional[float] = None,
                         stop_event: Optional[threading.Event] = None
                         ) -> Optional[CheckpointBuffer]:
        with self._cond:
            while self._persist_buffer_id is None:
                if stop_event is not None and stop_event.is_set():
                    return None
                self._cond.wait(timeout)
                if (stop_event is not None and stop_event.is_set()
                        and self._persist_buffer_id is None):
                    return None
            return self.buffers[self._persist_buffer_id]

    def persist_finished(self, buffer: CheckpointBuffer,
                         success: bool = True) -> None:
        with self._cond:
            buffer.in_progress = False
            if success:
                buffer.status = BufferStatus.RECOVERY
                self._recovery_buffer_id = buffer.buffer_id
            else:
                buffer.status = BufferStatus.SNAPSHOT
                buffer.snapshot_finished = False
            if self._persist_buffer_id == buffer.buffer_id:
                self._persist_buffer_id = None
            self._promote_persist_locked()
            self._cond.notify_all()

    def get_recovery_buffer(self) -> Optional[CheckpointBuffer]:
        with self._cond:
            if self._recovery_buffer_id is None:
                return None
            return self.buffers[self._recovery_buffer_id]

    def wait_until_recovery(self, timeout: Optional[float] = None) -> bool:
        with self._cond:
            return self._cond.wait_for(
                lambda: self._recovery_buffer_id is not None, timeout=timeout)

    def has_pending_persist(self) -> bool:
        with self._cond:
            return self._persist_buffer_id is not None

    def has_snapshot_in_flight(self) -> bool:
        with self._cond:
            return any(
                buf.status in (BufferStatus.SNAPSHOT, BufferStatus.SNAPSHOT_DONE)
                and (buf.in_progress or buf.status == BufferStatus.SNAPSHOT_DONE)
                for buf in self.buffers
            )

    def has_recovery(self) -> bool:
        with self._cond:
            return self._recovery_buffer_id is not None

    def wake_persist(self) -> None:
        with self._cond:
            self._cond.notify_all()

    # ---------------------------------------------------------------- legacy
    def finish_snapshot(self, buffer: CheckpointBuffer,
                        data: Any = None) -> None:
        if data is not None:
            buffer.data = data
        self.snapshot_finished(buffer)

    def finish_persist(self, buffer: CheckpointBuffer) -> None:
        self.persist_finished(buffer, success=True)

    def mark_snapshot_complete(self, buffer: CheckpointBuffer,
                               data: Any = None) -> None:
        self.finish_snapshot(buffer, data)

    def mark_persist_complete(self, buffer: CheckpointBuffer) -> None:
        self.finish_persist(buffer)


class TwoLevelCheckpointManager:
    """In-memory compatibility wrapper for older MoC callers/tests."""

    def __init__(self, k_snapshot: int = 1, k_persist: int = 1,
                 enabled: bool = False, num_buffers: int = 3):
        self.enabled = enabled
        self.k_snapshot = k_snapshot
        self.k_persist = k_persist
        self.buffers = TripleBufferManager(num_buffers=num_buffers)
        self._persisted: Dict[int, Any] = {}
        self._latest_recovery_id: Optional[int] = None

    def snapshot(self, data: Any, buffer_id: int = 0) -> CheckpointBuffer:
        buf = self.buffers.get_buffer(buffer_id)
        buf.status = BufferStatus.SNAPSHOT
        buf.data = data
        self.buffers.finish_snapshot(buf, data)
        return buf

    def persist(self, buffer: CheckpointBuffer) -> None:
        self._persisted[buffer.buffer_id] = buffer.data
        self.buffers.finish_persist(buffer)
        self._latest_recovery_id = buffer.buffer_id

    def recover(self, buffer_id: Optional[int] = None) -> Any:
        if buffer_id is None:
            buf = self.buffers.get_recovery_buffer()
            if buf is not None:
                return buf.data
            if self._latest_recovery_id is not None:
                return self._persisted.get(self._latest_recovery_id)
            return None
        return self.buffers.get_buffer(buffer_id).data

    def get_recovery_data(self) -> Any:
        return self.recover()
