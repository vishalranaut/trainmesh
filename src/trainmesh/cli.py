"""CLI for TrainMesh."""
from __future__ import annotations

import argparse
import json
import sys

from .coordinator import TrainingCoordinator
from .sharder import ConsistentShardAssigner


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="trainmesh")
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("health")
    sub.add_parser("demo")
    args = parser.parse_args(argv)
    if args.cmd == "health":
        print(json.dumps({"status": "ok", "service": "trainmesh"}))
        return 0
    if args.cmd == "demo":
        workers = ["w0", "w1", "w2"]
        assigner = ConsistentShardAssigner(workers)
        parts = assigner.partition([f"shard-{i}" for i in range(9)])
        coord = TrainingCoordinator(workers, lr=0.1)
        ckpt = coord.run_training(
            [1.0, -1.0],
            [["s0", "s1", "s2"], ["s3", "s4", "s5"]],
            lambda w, s, weights: ([weights[0] * 0.5, weights[1] * 0.5], sum(x * x for x in weights)),
        )
        print(json.dumps({"partitions": {k: len(v) for k, v in parts.items()}, "final_weights": [round(x, 4) for x in ckpt.weights], "step": ckpt.step}, indent=2))
        return 0
    return 1


if __name__ == "__main__":
    sys.exit(main())
