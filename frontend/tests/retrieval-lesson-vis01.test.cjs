const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("retrieval lab meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/components/retrieval/RetrievalLab.tsx");

  // §4.1.5 math rendered with KaTeX (BM25, IDF, RRF)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(BM25_TEX/u);
  assert.match(component, /katex\.renderToString\(IDF_TEX/u);
  assert.match(component, /katex\.renderToString\(RRF_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 prediction graded against the measured Precision@k band
  assert.match(component, /Predict before you tune/u);
  assert.match(component, /Precision prediction/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualPrecisionBand/u);
  assert.match(component, /setPredictionChecked\(false\); \}, \[requestKey\]/u);

  // §4.1.4 step-by-step strip mirroring stages 1-4
  assert.match(component, /Chunk and rank/u);
  assert.match(component, /Evaluate and cite/u);
  assert.match(component, /Assemble context/u);

  // §4.1.5 expandable BM25 derivation (saturation, length norm, IDF log-odds)
  assert.match(component, /Derivation \(expandable\): saturation, length normalization/u);
  assert.match(component, /Robertson–Walker log-odds weight/u);

  // §4.1.5 excerpt highlighting toggles (query terms / chunk span)
  assert.match(component, /aria-pressed=\{showTerms\}/u);
  assert.match(component, /aria-pressed=\{showChunk\}/u);
  assert.match(component, /showTerms=\{showTerms\} showChunk=\{showChunk\}/u);

  // §4.1.8/9 overlap challenge retained + exports + next + version
  assert.match(component, /Can overlap rescue a boundary phrase\?/u);
  assert.match(component, /Export Python/u);
  assert.match(component, /retrieval-bm25-recompute\.py/u);
  assert.match(component, /Next: ingest your own documents/u);
  assert.match(component, /\/labs\/retrieval\/ingestion/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.doesNotMatch(component, /fetch\(/u, "lab stays worker-local without network calls");
});
