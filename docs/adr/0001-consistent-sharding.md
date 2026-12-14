# ADR 0001: Consistent-Hash Sharding + Step-Barrier Checkpoints

## Status
Accepted

## Context
Modulo sharding reshuffles nearly 100% of dataset assignments when a worker joins or crashes.

## Decision
Use BLAKE2b virtual-node consistent hashing for shard assignment and persist weights atomically at each step barrier in SQLite.

## Consequences
Worker churn minimizes shard movement and training resumes from the exact last committed step.
