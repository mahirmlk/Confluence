const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("SFT/DPO subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/transformer/SftDpoSection.tsx");

  // §4.1.5 math rendered with KaTeX (SFT loss, DPO loss with log-ratios)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(SFT_TEX/u);
  assert.match(component, /katex\.renderToString\(DPO_TEX/u);
  assert.match(component, /role="math"/u);
  assert.match(component, /pi_\{\\\\mathrm\{ref\}\}/u);

  // §4.1.3 held-out-direction prediction graded vs measured held-out change
  assert.match(component, /Predict before you train SFT/u);
  assert.match(component, /Held-out direction prediction/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualHeldDirection/u);
  assert.match(component, /heldAfter > sftSummary\.heldBefore/u);
  assert.match(component, /setPredictionChecked\(false\)/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /SFT on pairs/u);
  assert.match(component, /DPO on the triple/u);
  assert.match(component, /Compare movements/u);

  // §4.1.5 expandable derivation (DPO init ln2 identity + finite differences)
  assert.match(component, /Derivation \(expandable\): why DPO starts at ln 2/u);
  assert.match(component, /central finite differences/u);

  // §4.1.5 prediction-linked held-out card highlighting
  assert.match(component, /prediction === actualHeldDirection \? "border-emerald-600" : "border-amber-500"/u);

  // §4.1.8/9 exports + next + version; honest W1-only framing retained
  assert.match(component, /Export Python/u);
  assert.match(component, /sft-dpo-recompute\.py/u);
  assert.match(component, /Export figure SVG/u);
  assert.match(component, /\/labs\/text-generation/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(component, /Only the 16 entries of the MLP input matrix W1 are trainable/u);
  assert.doesNotMatch(component, /fetch\(/u, "SFT/DPO section stays local without network calls");
});
