# @confluence/rl-core

Reinforcement-learning teaching kernels: the gridworld MDP
(`gridworld.ts` — validated configs, exact transition outcomes with
slip probabilities, value iteration, TD updates, tabular
Q-learning/SARSA training, greedy evaluation, paired algorithm
comparison) and bounded deep RL over the same grid (`deep-rl.ts` —
seeded DQN with replay/target sync and a PPO-style policy gradient,
both deterministic under a fixed seed with honest measured success
rates).

## Boundary

- **Owns**: `src/gridworld.ts`, `src/deep-rl.ts` — pure seeded
  computation, no imports beyond the package itself.
- **Does not own**: the RL lab page/worker transport or grid
  rendering (frontend-side).

## Consumption

This package is the source of truth and the only copy: the frontend
imports it via `@confluence/rl-core` workspace specifiers (pnpm
Phase 3 retired the transitional sync-copy machinery — copies,
sync scripts, and parity tests — for this package).
