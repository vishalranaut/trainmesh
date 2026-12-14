"""Benchmark TrainMesh sharding and barrier step coordination."""
import time

from trainmesh import ConsistentShardAssigner, TrainingCoordinator


def main() -> None:
    workers = [f"w{i}" for i in range(8)]
    assigner = ConsistentShardAssigner(workers)
    t0 = time.perf_counter()
    parts = assigner.partition([f"shard-{i}" for i in range(10000)])
    t1 = time.perf_counter()

    coord = TrainingCoordinator(workers, lr=0.01)
    batches = [[f"s-{i}-{j}" for j in range(8)] for i in range(200)]
    t2 = time.perf_counter()
    coord.run_training([1.0] * 16, batches, lambda w, s, weights: ([x * 0.1 for x in weights], 0.5))
    t3 = time.perf_counter()
    print(f"Sharded 10k items in {(t1-t0)*1000:.2f} ms ({len(parts)} workers) | 200 barrier steps in {(t3-t2)*1000:.2f} ms ({200/(t3-t2):.0f} steps/s)")


if __name__ == "__main__":
    main()
