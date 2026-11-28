"""Asynchronous two-level checkpointing helpers for MoC-System."""

import threading
from typing import Any, Optional

from .two_level_manager import TwoLevelCheckpointManager


class AsyncCheckpointManager:
    """Wraps TwoLevelCheckpointManager with background snapshot/persist."""

    def __init__(self, k_snapshot: int = 1, k_persist: int = 1,
                 num_buffers: int = 3):
        self.mgr = TwoLevelCheckpointManager(
            k_snapshot=k_snapshot, k_persist=k_persist, enabled=True,
            num_buffers=num_buffers)
        self._snap_thread: Optional[threading.Thread] = None
        self._persist_thread: Optional[threading.Thread] = None
        self._buffer = None
        self._stalled = False

    def start_snapshot(self, state_dict, buffer_id: int = 0):
        """Take exactly one snapshot; persistence is started later."""
        self._buffer = self.mgr.snapshot(state_dict, buffer_id=buffer_id)
        self._snap_thread = None

    def finish_before_update(self, timeout: Optional[float] = None):
        """The snapshot is already complete; start persistence in the background."""
        if self._buffer is not None:
            self.persist_async()

    def persist_async(self):
        buf = self._buffer
        if buf is None or self._persist_thread is not None:
            return

        def _run():
            try:
                self.mgr.persist(buf)
            except Exception:
                pass

        self._persist_thread = threading.Thread(target=_run, daemon=True)
        self._persist_thread.start()

    def wait_persist(self, timeout: Optional[float] = None):
        if self._persist_thread is not None:
            self._persist_thread.join(timeout=timeout)

    @property
    def recovery_buffer_id(self):
        try:
            return self._buffer.buffer_id if self._buffer is not None else None
        except Exception:
            return None