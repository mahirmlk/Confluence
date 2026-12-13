const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("neural builder subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/neural/NeuralBuilderSection.tsx");

  // §4.1.5 math rendered with KaTeX (parameter count, LR schedules)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(PARAMS_TEX/u);
  assert.match(component, /katex\.renderToString\(SCHEDULE_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 accuracy-band prediction graded vs measured final validation accuracy
  assert.match(component, /Predict before you train/u);
  assert.match(component, /Validation accuracy prediction/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualAccuracyBand/u);
  assert.match(component, /result\.final\.validation_accuracy >= 0\.9/u);
  assert.match(component, /setPredictionChecked\(false\); \}, \[layers, epochs/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Assemble and validate/u);
  assert.match(component, /Train or race/u);
  assert.match(component, /Read the evidence/u);

  // §4.1.5 expandable derivation (counting, dropout, schedules, symmetry)
  assert.match(component, /Derivation \(expandable\): parameter counting/u);
  assert.match(component, /zeros initialization is a symmetry trap/u);

  // §4.1.5 chart highlighting: LossChart legend toggles + RaceChart buttons
  assert.match(component, /aria-pressed=\{activeLine === "train"\}/u);
  assert.match(component, /activeLine === "validation" \? 1 : 0\.15/u);
  assert.match(component, /aria-pressed=\{highlighted === entry\.optimizer\}/u);

  // §4.1.8/9 exports + next + version; honest single-seed framing retained
  assert.match(component, /Export Python/u);
  assert.match(component, /builder-architecture-recompute\.py/u);
  assert.match(component, /Export figure SVG/u);
  assert.match(component, /builder-loss-chart\.svg/u);
  assert.match(component, /\/labs\/transformer/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(component, /single-seed ranking is descriptive/u);
  assert.doesNotMatch(component, /fetch\(/u, "builder stays worker-local without network calls");
});
