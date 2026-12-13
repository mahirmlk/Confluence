const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");
const manifest = require("../src/app/labs/neural/xor-lesson-manifest.cjs");

test("neural XOR lesson meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/neural/NeuralLab.tsx");

  // §4.1.5 math rendered with KaTeX from the typed manifest field
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(lesson\.math\.equationTex/u);
  assert.match(component, /role="math"/u);
  assert.match(manifest.math.equationTex, /\\tanh\(xW_1\+b_1\)/u);
  assert.match(manifest.math.equationTex, /\\hat\{y\}=\\sigma\(z\)/u);
  assert.equal(manifest.version, "1.1.0");
  assert.equal(manifest.reviewedOn, "2026-12-13");

  // §4.1.3 prediction graded against the measured latest epoch
  assert.match(component, /Predict the final validation accuracy band/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /latest\.validation_accuracy/u);
  assert.match(component, /Run the network first/u);

  // §4.1.4 step-by-step temporal sequence (authored manifest steps rendered)
  assert.match(component, /lesson\.steps\.items\.map/u);
  assert.match(component, /Actual training sequence/u);
  assert.equal(manifest.steps.items[0].title, "Generate and split");

  // §4.1.5 expandable derivation
  assert.match(component, /Derivation \(expandable\)/u);
  assert.match(component, /lesson\.math\.derivation/u);

  // §4.1.5 element highlighting via symbol toggles + anchors
  assert.match(component, /SYMBOL_TARGETS/u);
  assert.match(component, /aria-pressed=\{isActive\}/u);
  assert.match(component, /#representation-debugger/u);

  // §4.1.8/9 challenge + exports + next concept
  assert.match(component, /Try a contrast/u);
  assert.match(component, /Export PyTorch reference \+ checkpoint/u);
  assert.match(component, /Export measured run JSON/u);
  assert.match(component, /Export figure SVG/u);
  assert.equal(manifest.nextConcept.href, "/labs/transformer");
  assert.match(component, /lesson\.nextConcept\.href/u);
  assert.match(component, /aria-label="Next concept"/u);
});
