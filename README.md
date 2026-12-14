# trainmesh

Fault-tolerant distributed ML training coordinator with deterministic sharding and barrier checkpoints.

## Problem Statement

Distributed ML training pipelines fail silently on straggler workers, non-deterministic dataset sharding when worker counts change, or uncoordinated checkpoints after mid-epoch crashes.

## Why This Project Exists

`trainmesh` provides a clean coordination kernel combining BLAKE2b virtual-node consistent-hash sharding, ring-allreduce gradient averaging, speculative backup-worker reassignment on failure, and SQLite step-barrier checkpoints.

## Key Features

- **Consistent-Hash Sharding**: Virtual-node ring minimizes shard movement when workers join or leave.
- **Speculative Reassignment**: Automatically re-routes failed/straggling shard tasks to healthy backup workers.
- **Barrier Checkpointing**: Persists `(epoch, step, weights, loss)` in SQLite so crashed runs resume from the exact next step.

## Architecture Diagram

```mermaid
flowchart LR
    Shards[Dataset Shards] --> Hash[ConsistentShardAssigner]
    Hash --> Coord[TrainingCoordinator]
    Coord --> Workers[Worker Pool + Speculative Reassignment]
    Workers --> AllReduce[Ring-AllReduce Gradient Averaging]
    AllReduce --> Ckpt[(SQLite Barrier CheckpointStore)]
```

## How It Works Internally

1. `ConsistentShardAssigner` hashes virtual nodes (`worker#i`) onto a sorted 64-bit ring.
2. `TrainingCoordinator.run_training()` checks `CheckpointStore.latest()` to resume from `last_step + 1`.
3. Each step dispatches shards to workers with backup reassignment on exception, averages gradients via `ring_allreduce_average()`, updates weights, and commits a `StepCheckpoint`.

## Technology Stack

- Python 3.12+ (zero external runtime dependencies)

## Quick Start

```bash
PYTHONPATH=src python -m trainmesh.cli demo
```

## Installation

```bash
pip install -e .
```

## Configuration

See [`.env.example`](.env.example).

## Usage Examples

```python
from trainmesh import ConsistentShardAssigner, TrainingCoordinator

assigner = ConsistentShardAssigner(["w0", "w1"])
coord = TrainingCoordinator(["w0", "w1"], lr=0.1)
ckpt = coord.run_training([1.0, -1.0], [["s0", "s1"]], lambda w, s, wt: ([x * 0.5 for x in wt], 0.5))
```

## API Reference

- `ConsistentShardAssigner(workers, virtual_nodes=64)`
- `TrainingCoordinator(workers, checkpoint_store=None, lr=0.05).run_training(...)`
- `CheckpointStore(db_path=":memory:")`

## Testing Instructions

```bash
PYTHONPATH=src python -m unittest discover -s tests -v
```

## Performance Benchmarks

Measured locally on Python 3.12 (`benchmarks/bench_trainmesh.py`):

- **10,000-item consistent-hash partitioning (8 workers)**: `13.64 ms`
- **200 barrier-synchronized steps**: `6.91 ms` (`28,944 steps/s`)

## Design Decisions & Engineering Trade-offs

- **Consistent hashing + step barriers** ([ADR 0001](docs/adr/0001-consistent-sharding.md)): Minimizes shard churn and guarantees exact-step crash recovery.

## Known Limitations

- Single-process coordinator simulation; multi-host gRPC/NCCL transport is planned.

## Roadmap

- Async TCP/gRPC worker transport
- PyTorch DDP hook adapter

## Contributing

See [CONTRIBUTING.md](CONTRIBUTING.md).

## License

[MIT](LICENSE)
