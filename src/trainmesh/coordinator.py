"""Fault-tolerant distributed ML training coordinator with barriers, allreduce, and checkpoints."""
from __future__ import annotations

import json
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable


@dataclass(frozen=True)
class StepCheckpoint:
    epoch: int
    step: int
    weights: list[float]
    loss: float
    timestamp: float


class CheckpointStore:
    """SQLite-backed barrier checkpoint store."""

    def __init__(self, db_path: str | Path = ":memory:") -> None:
        self._conn = sqlite3.connect(str(db_path))
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS checkpoints (
                epoch INTEGER NOT NULL,
                step INTEGER NOT NULL,
                weights_json TEXT NOT NULL,
                loss REAL NOT NULL,
                timestamp REAL NOT NULL,
                PRIMARY KEY (epoch, step)
            )
            """
        )
        self._conn.commit()

    def save(self, ckpt: StepCheckpoint) -> None:
        self._conn.execute(
            "INSERT OR REPLACE INTO checkpoints VALUES (?, ?, ?, ?, ?)",
            (ckpt.epoch, ckpt.step, json.dumps(ckpt.weights), ckpt.loss, ckpt.timestamp),
        )
        self._conn.commit()

    def latest(self) -> StepCheckpoint | None:
        row = self._conn.execute(
            "SELECT epoch, step, weights_json, loss, timestamp FROM checkpoints ORDER BY epoch DESC, step DESC LIMIT 1"
        ).fetchone()
        if not row:
            return None
        return StepCheckpoint(row[0], row[1], json.loads(row[2]), row[3], row[4])

    def close(self) -> None:
        self._conn.close()


def ring_allreduce_average(gradients: list[list[float]]) -> list[float]:
    """Simulate ring-allreduce gradient averaging across workers."""
    if not gradients:
        raise ValueError("gradients must be non-empty")
    dim = len(gradients[0])
    n = len(gradients)
    acc = [0.0] * dim
    for g in gradients:
        if len(g) != dim:
            raise ValueError("Mismatched gradient dimensions")
        for i in range(dim):
            acc[i] += g[i]
    return [x / n for x in acc]


class TrainingCoordinator:
    """Coordinates multi-worker training steps with straggler reassignment and barrier checkpoints."""

    def __init__(
        self,
        workers: list[str],
        *,
        checkpoint_store: CheckpointStore | None = None,
        lr: float = 0.05,
    ) -> None:
        if not workers:
            raise ValueError("workers must be non-empty")
        self.workers = list(workers)
        self.store = checkpoint_store or CheckpointStore(":memory:")
        self.lr = lr
        self.reassigned_tasks = 0

    def run_training(
        self,
        initial_weights: list[float],
        shard_batches: list[list[str]],
        worker_grad_fn: Callable[[str, list[str], list[float]], tuple[list[float], float]],
        *,
        epoch: int = 0,
    ) -> StepCheckpoint:
        latest = self.store.latest()
        start_step = 0
        weights = list(initial_weights)
        if latest and latest.epoch == epoch:
            start_step = latest.step + 1
            weights = list(latest.weights)

        last_ckpt = latest
        for step_idx in range(start_step, len(shard_batches)):
            shards = shard_batches[step_idx]
            grads: list[list[float]] = []
            losses: list[float] = []

            for i, shard in enumerate(shards):
                primary = self.workers[i % len(self.workers)]
                try:
                    g, loss = worker_grad_fn(primary, [shard], weights)
                except Exception:
                    # Speculative reassignment to healthy backup worker
                    backup = self.workers[(i + 1) % len(self.workers)]
                    if backup == primary:
                        raise
                    self.reassigned_tasks += 1
                    g, loss = worker_grad_fn(backup, [shard], weights)
                grads.append(g)
                losses.append(loss)

            avg_grad = ring_allreduce_average(grads)
            weights = [w - self.lr * g for w, g in zip(weights, avg_grad)]
            avg_loss = sum(losses) / max(1, len(losses))
            ckpt = StepCheckpoint(epoch, step_idx, weights, avg_loss, time.time())
            self.store.save(ckpt)
            last_ckpt = ckpt

        assert last_ckpt is not None
        return last_ckpt
