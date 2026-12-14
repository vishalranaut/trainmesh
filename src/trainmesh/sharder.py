"""Consistent-hash deterministic dataset sharder."""
from __future__ import annotations

import hashlib
from bisect import bisect_right


class ConsistentShardAssigner:
    """Maps sample/shard IDs deterministically to active worker IDs via virtual nodes."""

    def __init__(self, workers: list[str], *, virtual_nodes: int = 64) -> None:
        if not workers:
            raise ValueError("workers must be non-empty")
        self.virtual_nodes = virtual_nodes
        self._ring: list[tuple[int, str]] = []
        for w in sorted(set(workers)):
            for vn in range(virtual_nodes):
                h = self._hash(f"{w}#{vn}")
                self._ring.append((h, w))
        self._ring.sort(key=lambda x: x[0])
        self._keys = [k for k, _ in self._ring]

    @staticmethod
    def _hash(key: str) -> int:
        return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "big")

    def assign(self, shard_id: str) -> str:
        h = self._hash(shard_id)
        idx = bisect_right(self._keys, h)
        if idx == len(self._ring):
            idx = 0
        return self._ring[idx][1]

    def partition(self, shard_ids: list[str]) -> dict[str, list[str]]:
        out: dict[str, list[str]] = {}
        for sid in shard_ids:
            w = self.assign(sid)
            out.setdefault(w, []).append(sid)
        return out
