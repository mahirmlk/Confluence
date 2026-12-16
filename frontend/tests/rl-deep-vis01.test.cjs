const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("deep RL subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/reinforcement/DeepRlSection.tsx");

  // §4.1.5 math rendered with KaTeX (DQN target, PPO clipped surrogate)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(DQN_TEX/u);
  assert.match(component, /katex\.renderToString\(PPO_TEX/u);
  assert.match(component, /role="math"/u);
  assert.match(component, /Q_\{\\\\mathrm\{target\}\}/u);

  // §4.1.3 best-learner prediction graded vs measured final successes (all three required)
  assert.match(component, /Predict before you train all three/u);
  assert.match(component, /Best learner prediction/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualBest/u);
  assert.match(component, /summary\.tabular\.final/u);
  assert.match(component, /setPredictionChecked\(false\); \}, \[config\]/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Match the budget/u);
  assert.match(component, /Train each learner/u);
  assert.match(component, /Compare honestly/u);

  // §4.1.5 expandable derivation (frozen target + replay; clip trust region)
  assert.match(component, /Derivation \(expandable\): why DQN needs a frozen target/u);
  assert.match(component, /deadly triad/u);

  // §4.1.5 success-chart highlighting chips with dimming
  assert.match(component, /aria-pressed=\{activeLabel === entry\.label\}/u);
  assert.match(component, /activeLabel === entry\.label \? 1 : 0\.15/u);

  // §4.1.8/9 exports + next + version; matched-budget framing retained
  assert.match(component, /Export Python/u);
  assert.match(component, /deep-rl-recompute\.py/u);
  assert.match(component, /Export figure SVG/u);
  assert.match(component, /deep-rl-success-chart\.svg/u);
  assert.match(component, /\/labs\/agents/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(component, /honestly hard to beat/u);
  assert.doesNotMatch(component, /fetch\(/u, "deep RL section stays local without network calls");
});
