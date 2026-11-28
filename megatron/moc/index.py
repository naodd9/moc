"""Key/value version index for MoC checkpoint modules.

The index reads the per-rank JSON files written by the sharded saver
(``index_dp*.json``) and the async persist writer
(``persist_index_dp*.json``). Both formats are supported:

- ``keys`` as a list (persist files)
- ``keys`` as a dict of ``{key: {dim, start, end}}`` (shard files)

Files may live in a single checkpoint directory or under
``<root>/iter_*/moc/``. ``load()`` resolves the newest iteration for every
module key; ``all_entries()`` keeps every version so recovery can fetch an
older expert slice.
"""

import json
import os
import re
from dataclasses import dataclass
from typing import Any, Dict, Iterator, List, Optional


@dataclass
class IndexEntry:
    key: str
    iteration: int
    file: str
    path: str
    dp_rank: int
    dim: int = 0
    start: int = 0
    end: int = 0
    kind: str = "persist"


class MoCIndex:
    """Resolve the newest checkpoint version for each module key."""

    def __init__(self, root: str):
        self.root = root

    # ---------------------------------------------------------------- files
    @staticmethod
    def _is_index_file(name: str) -> bool:
        return name.endswith(".json") and "index" in name

    def _iter_index_files(self) -> Iterator[str]:
        if not self.root or not os.path.isdir(self.root):
            return
        for name in sorted(os.listdir(self.root)):
            path = os.path.join(self.root, name)
            if os.path.isdir(path):
                if name.startswith("iter_"):
                    moc = os.path.join(path, "moc")
                    if os.path.isdir(moc):
                        for child in sorted(os.listdir(moc)):
                            if self._is_index_file(child):
                                yield os.path.join(moc, child)
                continue
            if self._is_index_file(name):
                yield path

    @staticmethod
    def _iteration_from_path(path: str) -> int:
        match = re.search(r"iter_(\d+)", path or "")
        return int(match.group(1)) if match else 0

    @staticmethod
    def _read_json(path: str) -> Optional[Dict[str, Any]]:
        try:
            with open(path) as handle:
                data = json.load(handle)
        except Exception:
            return None
        return data if isinstance(data, dict) else None

    # --------------------------------------------------------------- entries
    def _iter_entries(self) -> Iterator[IndexEntry]:
        for index_path in self._iter_index_files():
            data = self._read_json(index_path)
            if data is None:
                continue
            try:
                iteration = int(
                    data.get("iteration")
                    or self._iteration_from_path(index_path))
            except (TypeError, ValueError):
                iteration = self._iteration_from_path(index_path)
            try:
                dp_rank = int(data.get("dp_rank", -1))
            except (TypeError, ValueError):
                dp_rank = -1
            file_name = data.get("file") or ""
            base = os.path.dirname(index_path)
            if file_name and not os.path.isabs(file_name):
                file_path = os.path.join(base, file_name)
            else:
                file_path = file_name
            kind = "persist" if "persist" in os.path.basename(index_path) else "shard"

            keys = data.get("keys", [])
            if isinstance(keys, dict):
                items = keys.items()
            else:
                items = ((key, None) for key in keys)

            for key, shard in items:
                if not isinstance(key, str):
                    continue
                shard = shard if isinstance(shard, dict) else {}
                try:
                    dim = int(shard.get("dim", 0))
                    start = int(shard.get("start", 0))
                    end = int(shard.get("end", 0))
                except (TypeError, ValueError):
                    dim, start, end = 0, 0, 0
                yield IndexEntry(
                    key=key, iteration=iteration, file=file_name,
                    path=file_path, dp_rank=dp_rank,
                    dim=dim, start=start, end=end, kind=kind)

    def all_entries(self) -> List[IndexEntry]:
        return list(self._iter_entries())

    def entries_for_key(self, key: str) -> List[IndexEntry]:
        return [entry for entry in self._iter_entries() if entry.key == key]

    def load(self) -> Dict[str, IndexEntry]:
        """Return the newest entry for every module key."""
        latest: Dict[str, IndexEntry] = {}
        for entry in self._iter_entries():
            current = latest.get(entry.key)
            if current is None or entry.iteration >= current.iteration:
                latest[entry.key] = entry
        return latest

    # -------------------------------------------------------------- selection
    def latest_selection(self) -> Dict[int, List[int]]:
        """Merge the newest per-rank selection maps into ``{layer: [ids]}``."""
        best: Dict[int, tuple] = {}
        for index_path in self._iter_index_files():
            data = self._read_json(index_path)
            if data is None:
                continue
            try:
                dp_rank = int(data.get("dp_rank", -1))
                iteration = int(
                    data.get("iteration")
                    or self._iteration_from_path(index_path))
            except (TypeError, ValueError):
                continue
            if dp_rank < 0:
                continue
            current = best.get(dp_rank)
            if current is not None and iteration < current[0]:
                continue
            selection = data.get("selection") or {}
            if not isinstance(selection, dict):
                continue
            merged: Dict[int, set] = {}
            for layer, ids in selection.items():
                try:
                    layer_id = int(layer)
                except (TypeError, ValueError):
                    continue
                merged.setdefault(layer_id, set())
                if isinstance(ids, (list, tuple, set)):
                    for eid in ids:
                        try:
                            merged[layer_id].add(int(eid))
                        except (TypeError, ValueError):
                            pass
            best[dp_rank] = (iteration, merged)
        result: Dict[int, set] = {}
        for _iteration, merged in best.values():
            for layer, ids in merged.items():
                result.setdefault(layer, set()).update(ids)
        return {layer: sorted(ids) for layer, ids in result.items()}
