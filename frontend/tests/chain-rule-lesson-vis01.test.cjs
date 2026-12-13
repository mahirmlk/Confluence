const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("chain-rule lesson meets VIS-01 items: KaTeX math, gradient prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/components/math/ChainRuleLesson.tsx");

  // §4.1.5 math rendered with KaTeX
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(FORWARD_TEX/u);
  assert.match(component, /BACKWARD_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 prediction graded against the measured dL/dw sign
  assert.match(component, /Predict before you drag/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualGradSign/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Set the chain/u);
  assert.match(component, /Read right to left/u);
  assert.match(component, /Inspect and challenge/u);

  // §4.1.5 expandable derivation (composing local slopes)
  assert.match(component, /Derivation \(expandable\): composing the local slopes/u);
  assert.match(component, /single zero \(dead ReLU, saturated sigmoid\) visibly blocks/u);

  // §4.1.5 diagram node highlighting via toggle buttons
  assert.match(component, /aria-pressed=\{activeNode === node\.id\}/u);
  assert.match(component, /opacityFor\(node\.id\)/u);

  // §4.1.8/9 challenge + export + next concept + version/review date
  assert.match(component, /Revive the dead ReLU/u);
  assert.match(component, /Export Python/u);
  assert.match(component, /Next: backpropagation training a real network/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.doesNotMatch(component, /fetch\(/u, "lesson stays worker-local without network calls");
});
