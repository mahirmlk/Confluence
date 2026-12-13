const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("vision multimodal subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/vision/MultimodalSection.tsx");

  // §4.1.5 math rendered with KaTeX (cross-modal cosine)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(COSINE_TEX/u);
  assert.match(component, /role="math"/u);
  assert.match(component, /u_\{\\\\mathrm\{text\}\}/u);

  // §4.1.3 top-1 class prediction graded vs measured nearest neighbor label
  assert.match(component, /Predict before you search/u);
  assert.match(component, /Top-1 class prediction/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualTopLabel/u);
  assert.match(component, /prediction === actualTopLabel/u);
  assert.match(component, /setPredictionChecked\(false\); \}, \[query, k\]/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Embed the text/u);
  assert.match(component, /Embed the images/u);
  assert.match(component, /Cosine-rank top-k/u);

  // §4.1.5 expandable derivation (shared authored space + failure mode)
  assert.match(component, /Derivation \(expandable\): why a shared authored space works/u);
  assert.match(component, /partial overlap/u);

  // §4.1.5 result class highlighting with dimming
  assert.match(component, /aria-pressed=\{activeClass === index\}/u);
  assert.match(component, /item\.label !== activeClass \? \{ opacity: 0\.15 \}/u);

  // §4.1.8/9 exports + next + version; honest authored-alignment framing retained
  assert.match(component, /Export Python/u);
  assert.match(component, /multimodal-retrieval-recompute\.py/u);
  assert.match(component, /\/labs\/generative/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(component, /not<\/strong> a trained dual encoder/u);
  assert.doesNotMatch(component, /fetch\(/u, "multimodal section stays local without network calls");
});
