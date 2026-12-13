const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("embedding explorer subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/transformer/EmbeddingExplorerSection.tsx");

  // §4.1.5 math rendered with KaTeX (cosine, dot identity, euclidean)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(COS_TEX/u);
  assert.match(component, /katex\.renderToString\(DOT_TEX/u);
  assert.match(component, /katex\.renderToString\(EUCLID_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 top-neighbor prediction graded vs measured result.neighbors[0]
  assert.match(component, /Predict before you query/u);
  assert.match(component, /Top neighbor will be/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualTopWord/u);
  assert.match(component, /prediction === actualTopWord/u);
  assert.match(component, /setPredictionChecked\(false\); \}, \[word, metric, k\]/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Pick query and metric/u);
  assert.match(component, /Read the exact ranking/u);
  assert.match(component, /Locate in the scatter/u);

  // §4.1.5 expandable derivation (dot factorization + PCA distortion)
  assert.match(component, /Derivation \(expandable\): one identity behind all three rankings/u);
  assert.match(component, /law of cosines in vector form/u);

  // §4.1.5 scatter group highlighting with dimming
  assert.match(component, /aria-pressed=\{activeGroup === "neighbors"\}/u);
  assert.match(component, /activeGroup === null \|\| activeGroup === group \? 1 : 0\.15/u);

  // §4.1.8/9 exports + next + version; honest authored-vectors framing retained
  assert.match(component, /Export Python/u);
  assert.match(component, /embedding-neighbors-recompute\.py/u);
  assert.match(component, /Export figure SVG/u);
  assert.match(component, /embedding-pca-scatter\.svg/u);
  assert.match(component, /#sft-dpo-title/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(component, /not pretrained embeddings/u);
  assert.doesNotMatch(component, /fetch\(/u, "explorer stays local without network calls");
});
