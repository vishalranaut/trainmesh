"""Tests for TrainMesh consistent sharding, straggler reassignment, and checkpoint recovery."""
import tempfile
import unittest
from pathlib import Path

from trainmesh import CheckpointStore, ConsistentShardAssigner, TrainingCoordinator


class TestTrainMesh(unittest.TestCase):
    def test_consistent_shard_stability(self) -> None:
        a1 = ConsistentShardAssigner(["w0", "w1", "w2", "w3"])
        a2 = ConsistentShardAssigner(["w0", "w1", "w2"])  # w3 removed
        shards = [f"s{i}" for i in range(200)]
        moved = sum(1 for s in shards if a1.assign(s) != a2.assign(s))
        self.assertLess(moved, 80, f"Too many shards moved on single worker removal: {moved}")

    def test_straggler_reassignment_and_checkpoint_resume(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            db = Path(tmp) / "ckpt.db"
            store = CheckpointStore(db)
            coord = TrainingCoordinator(["w0", "w1"], checkpoint_store=store, lr=0.1)

            calls = {"step": 0}
            def worker_fn(worker: str, shards: list[str], weights: list[float]):
                calls["step"] += 1
                if worker == "w0" and shards == ["s0"]:
                    raise RuntimeError("worker w0 crashed")
                if shards == ["s2"] and calls["step"] <= 4:
                    raise SystemExit("simulated coordinator crash")
                return [w * 0.5 for w in weights], sum(w * w for w in weights)

            with self.assertRaises(SystemExit):
                coord.run_training([2.0, 2.0], [["s0", "s1"], ["s2", "s3"]], worker_fn)
            self.assertEqual(coord.reassigned_tasks, 1)
            self.assertEqual(store.latest().step, 0)
            store.close()

            # Resume from SQLite checkpoint after crash
            store2 = CheckpointStore(db)
            coord2 = TrainingCoordinator(["w0", "w1"], checkpoint_store=store2, lr=0.1)
            final = coord2.run_training(
                [2.0, 2.0],
                [["s0", "s1"], ["s2", "s3"]],
                lambda w, s, weights: ([x * 0.5 for x in weights], sum(x * x for x in weights)),
            )
            self.assertEqual(final.step, 1)
            self.assertLess(final.weights[0], 2.0)
            store2.close()


if __name__ == "__main__":
    unittest.main()
