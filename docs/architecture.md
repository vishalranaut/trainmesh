# Architecture Overview

```mermaid
flowchart LR
    Shards[Dataset Shards] --> Hash[ConsistentShardAssigner]
    Hash --> Coord[TrainingCoordinator]
    Coord --> Workers[Worker Pool + Speculative Reassignment]
    Workers --> AllReduce[Ring-AllReduce Gradient Averaging]
    AllReduce --> Ckpt[(SQLite Barrier CheckpointStore)]
```
