# RL-01: Reinforcement Learning Lab slice

## Implementation status

| Requirement | Progress | Evidence |
|---|---|---|
| RL-01 seeded gridworld / explicit MDP | Implemented in this slice | Local transition model, stochastic slip, obstacle/boundary semantics, reward and terminal rules; transition probability invariant and blocked move tests |
| RL-01 Bellman planning | Implemented in this slice | Value iteration reports residual, sweeps, convergence, state values and greedy policy; 2×2 analytic Bellman fixture |
| RL-01 tabular Q-learning and SARSA | Implemented in this slice | Separate max-Q and sampled-action update functions; exact TD tests include terminal target |
| RL-01 reproduce, evaluate and compare | Implemented in this slice | Seeded stochastic repeatability test; greedy evaluation has zero exploratory actions; paired 4-seed comparison asserts equal environment transitions |
| RL-01 educational/trajectory context | Partial | Formula, on/off-policy explanation, actual final-episode replay with state/action/reward/cumulative return, success and shaped return separated |
| RL-01 route discoverability | Implemented in this follow-up | Command palette links to `/labs/reinforcement`; route-existence contract test passes |
| RL-01 deep / modern methods and broader integration | Deferred | DQN, policy gradients/PPO and LLM post-training are explicitly listed below; no placeholder or fabricated result is shown |

Focused validation on Node v24: `node --experimental-strip-types --test tests/rl/gridworld.test.mjs` passed 9/9, including recorded-action fidelity and evaluation horizon bounds; `node --test tests/search-palette-contract.test.cjs` passed 2/2; `npm run typecheck -- --pretty false` passed. The production route build exited 0 and prerendered `/labs/reinforcement`, but emitted a tracing warning because this validation worktree temporarily linked shared `node_modules`; repeat a clean standalone-output build with a local dependency install before release. `git diff --check` passed.

## Implemented

- A seeded, local gridworld with configurable start, goal, obstacles, step and goal rewards, discount, and stochastic slip.
- An explicit transition model. An intended action is taken with probability `1 - slip`; the remaining probability is shared across other cardinal actions. Walls and boundaries are self-transitions. Rewards are assigned by arrival state. Entering the goal ends the episode; terminal value and TD bootstrap are zero.
- Synchronous value iteration with a convergence residual, tolerance and maximum sweep count; a greedy policy is derived from the same Bellman model.
- Tabular Q-learning and SARSA with seeded ε-greedy behavior, exact one-step targets, an environment-transition budget, and a per-episode horizon.
- Greedy evaluation (`ε = 0`) reports goal success rate separately from mean shaped return. Paired comparisons run both algorithms for identical interaction budgets across four seeds. The UI labels these as descriptive results, not a general superiority claim.
- A bounded final-episode transition trace, selectable grid cells, Q-table row, reset, and MDP editing. Editing the MDP clears learned output.

## Numerical conventions

For nonterminal transitions, value iteration uses `r + γV(s′)`. For terminal transitions it uses `r`. Q-learning uses `r + γ max_a′ Q(s′,a′)`; SARSA uses `r + γQ(s′,a′)` for the next action sampled by the same ε-greedy behavior policy. Both omit the bootstrap on terminal transitions. Update is `Q ← Q + α(target − Q)`.

`stepReward` is paid for every non-goal arrival, including a blocked self-transition. `goalReward` replaces the step reward on goal entry and is paid once. The `shapedReturn` displayed by the lab is the undiscounted sum of these configured rewards; it is distinct from task success (whether the goal was reached).

## Limits and deferred work

This first P5 slice covers RL-01's gridworld, MDP, Bellman planning, tabular Q-learning/SARSA, reward design controls, traces, reproducibility, and equal-budget multi-seed comparison. The route is discoverable through the command palette; it is not yet in a shared sidebar lab index. It does not yet implement policy iteration, a charted learning curve/return distribution, editable grid dimensions, arbitrary transition tables, DQN, policy gradients, actor-critic/PPO, modern post-training demonstrations, Gymnasium notebook export, or common implementation-status integration. These are not represented as shipped functionality. There is no backend or hosted compute call and no dependency was added.

## Validation

Run the numeric suite from `frontend/`:

```powershell
node --experimental-strip-types --test tests/rl/gridworld.test.mjs
```

Run the frontend typecheck/build from `frontend/` when dependencies are installed:

```powershell
npm run typecheck
npm run build
```
