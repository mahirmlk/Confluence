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

## Consumption (transition mechanism)

Same gradual pattern as the other extracted packages: this package
is the source of truth; `scripts/sync-rl-core.cjs` copies sources
into `frontend/src/lib/rl/` (wired into the frontend
`predev`/`prebuild`/`prestart` hooks). Parity is enforced by tests
in this package and in the frontend suite. When the pnpm workspace
migration lands, imports switch to package specifiers and the sync
copies are deleted.
