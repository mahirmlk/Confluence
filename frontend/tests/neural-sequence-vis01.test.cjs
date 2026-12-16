const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("neural sequence subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/neural/NeuralSequenceSection.tsx");

  // §4.1.5 math rendered with KaTeX (recurrent step, BPTT Jacobian product)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(RNN_TEX/u);
  assert.match(component, /katex\.renderToString\(JACOBIAN_TEX/u);
  assert.match(component, /role="math"/u);
  assert.match(component, /prod_\{k=t\+1\}/u);

  // §4.1.3 accuracy-band prediction graded vs measured final validation accuracy
  assert.match(component, /Predict before you train/u);
  assert.match(component, /Sequence accuracy prediction/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualAccuracyBand/u);
  assert.match(component, /validation_accuracy >= 0\.9/u);
  assert.match(component, /setPredictionChecked\(false\); \}, \[cellType, units/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Pick cell and length/u);
  assert.match(component, /Train recall/u);
  assert.match(component, /Inspect BPTT evidence/u);

  // §4.1.5 expandable derivation (Jacobian product -> vanishing; forget gate carousel)
  assert.match(component, /Derivation \(expandable\): why simple-RNN gradients vanish/u);
  assert.match(component, /constant error carousel/u);

  // §4.1.5 loss-chart legend highlighting with dimming
  assert.match(component, /aria-pressed=\{activeLine === "train"\}/u);
  assert.match(component, /activeLine === "validation" \? 1 : 0\.15/u);

  // §4.1.8/9 exports + next + version; honest gated-cell limitation retained
  assert.match(component, /Export Python/u);
  assert.match(component, /sequence-gradient-decay-recompute\.py/u);
  assert.match(component, /Export figure SVG/u);
  assert.match(component, /sequence-loss-chart\.svg/u);
  assert.match(component, /\/labs\/transformer/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(component, /gate-level state inspection/u);
  assert.doesNotMatch(component, /fetch\(/u, "sequence lab stays worker-local without network calls");
});
