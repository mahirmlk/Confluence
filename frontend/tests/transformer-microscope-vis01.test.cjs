const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("transformer microscope meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/transformer/TransformerMicroscope.tsx");

  // §4.1.5 math rendered with KaTeX (positional, attention, LoRA)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(POSITIONAL_TEX/u);
  assert.match(component, /katex\.renderToString\(ATTENTION_TEX/u);
  assert.match(component, /katex\.renderToString\(LORA_TEX/u);
  assert.match(component, /role="math"/u);
  assert.match(component, /sqrt\{d_k\}/u);

  // §4.1.3 main-pass prediction graded against the measured top token
  assert.match(component, /Predict before you run/u);
  assert.match(component, /Top next-token prediction/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /topTokenIndex/u);
  assert.match(component, /setTopPredictionChecked\(false\)/u);

  // §4.1.4 step-by-step strip mirroring sections 1-5
  assert.match(component, /Embed and project/u);
  assert.match(component, /Attend causally/u);
  assert.match(component, /Predict and adapt/u);

  // §4.1.5 expandable derivation (scaling variance + causal masking)
  assert.match(component, /Derivation \(expandable\): why scores are scaled/u);
  assert.match(component, /variance d_k/u);

  // §4.1.5 key-column highlighting via token chips with dimming
  assert.match(component, /Highlight key column/u);
  assert.match(component, /aria-pressed=\{activeToken === index\}/u);
  assert.match(component, /colIndex !== activeToken \? \{ opacity: 0\.35 \}/u);

  // §4.1.8/9 pre-existing LoRA challenge retained + exports + next + version
  assert.match(component, /Prediction check · zero scaling/u);
  assert.match(component, /Export Python/u);
  assert.match(component, /transformer-attention-recompute\.py/u);
  assert.match(component, /Next: sampling from the distribution/u);
  assert.match(component, /\/labs\/text-generation/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.doesNotMatch(component, /fetch\(/u, "microscope stays worker-local without network calls");
});
