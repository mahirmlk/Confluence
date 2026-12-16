const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("reinforcement learning lab meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const page = read("frontend/src/app/labs/reinforcement/page.tsx");

  // §4.1.5 math rendered with KaTeX (Bellman backup, Q-learning, SARSA)
  assert.match(page, /from "katex"/u);
  assert.match(page, /katex\.renderToString\(BELLMAN_TEX/u);
  assert.match(page, /katex\.renderToString\(QLEARN_TEX/u);
  assert.match(page, /katex\.renderToString\(SARSA_TEX/u);
  assert.match(page, /role="math"/u);

  // §4.1.3 success-band prediction graded vs measured greedy evaluation
  assert.match(page, /Predict before you train/u);
  assert.match(page, /Greedy success prediction/u);
  assert.match(page, /Check prediction/u);
  assert.match(page, /actualSuccessBand/u);
  assert.match(page, /taskSuccessRate >= 0\.8/u);

  // §4.1.4 step-by-step strip mirroring sections 01-03
  assert.match(page, /Edit the MDP/u);
  assert.match(page, /Plan exactly/u);
  assert.match(page, /Learn from samples/u);

  // §4.1.5 expandable derivation (return -> Bellman backup -> TD targets)
  assert.match(page, /Derivation \(expandable\): from discounted return/u);
  assert.match(page, /γ-contraction/u);

  // §4.1.5 grid layer highlighting toggles with dimming
  assert.match(page, /aria-pressed=\{showValues\}/u);
  assert.match(page, /aria-pressed=\{showPolicy\}/u);
  assert.match(page, /!showPolicy \? \{ opacity: 0\.12 \}/u);
  assert.match(page, /!showValues \? \{ opacity: 0\.12 \}|showValues \? undefined : \{ opacity: 0\.12 \}/u);

  // §4.1.8/9 exports + next + version; honest tabular framing retained
  assert.match(page, /Export Python/u);
  assert.match(page, /rl-value-iteration-recompute\.py/u);
  assert.match(page, /Export completed run JSON/u);
  assert.match(page, /Next: agents that act with tools/u);
  assert.match(page, /\/labs\/agents/u);
  assert.match(page, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(page, /small tabular teaching environment/u);
  assert.doesNotMatch(page, /fetch\(/u, "lab stays worker-local without network calls");
});
