const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("rerank/answer subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/components/retrieval/RerankAnswerSection.tsx");

  // §4.1.5 math rendered with KaTeX (blend weights, proximity)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(RERANK_TEX/u);
  assert.match(component, /katex\.renderToString\(PROXIMITY_TEX/u);
  assert.match(component, /role="math"/u);
  assert.match(component, /0\.65/u);

  // §4.1.3 nDCG-delta prediction graded vs measured before/after evaluation
  assert.match(component, /Predict before you rerank/u);
  assert.match(component, /nDCG prediction/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualNdcgBand/u);
  assert.match(component, /evaluation\.after\.ndcgAtK - evaluation\.before\.ndcgAtK/u);
  assert.match(component, /setPredictionChecked\(false\); \}, \[activeQuery\]/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Retrieve top-6 by BM25/u);
  assert.match(component, /Rerank lexically/u);
  assert.match(component, /Compose or refuse/u);

  // §4.1.5 expandable derivation (signal roles + 34% refusal floor)
  assert.match(component, /Derivation \(expandable\): what each rerank signal adds/u);
  assert.match(component, /under 34% of query terms/u);

  // §4.1.5 moved-only highlighting toggle with dimming
  assert.match(component, /aria-pressed=\{showMovedOnly\}/u);
  assert.match(component, /showMovedOnly && row\.rankBefore === row\.rankAfter \? \{ opacity: 0\.35 \}/u);

  // §4.1.8/9 exports + next + version; honest lexical framing retained
  assert.match(component, /Export Python/u);
  assert.match(component, /rerank-recompute\.py/u);
  assert.match(component, /\/labs\/retrieval\/ingestion/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(component, /No neural cross-encoder and no generative model run here/u);
  assert.doesNotMatch(component, /fetch\(/u, "rerank section stays local without network calls");
});
