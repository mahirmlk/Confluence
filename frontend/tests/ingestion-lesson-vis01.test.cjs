const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("retrieval ingestion subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/components/retrieval/UserCorpusIngestion.tsx");

  // §4.1.5 math rendered with KaTeX (BM25, cosine, RRF selected by mode)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(BM25_TEX/u);
  assert.match(component, /katex\.renderToString\(COSINE_TEX/u);
  assert.match(component, /katex\.renderToString\(RRF_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 deletion prediction graded vs rebuilt-index outcome
  assert.match(component, /Predict before you delete/u);
  assert.match(component, /Deletion prediction/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualDeletionOutcome/u);
  assert.match(component, /entry\.title === deletedDocTitle/u);
  assert.match(component, /setDeletedDocTitle\(target\?\.title/u);

  // §4.1.4 step-by-step strip mirroring sections 1-2
  assert.match(component, /Add documents/u);
  assert.match(component, /Chunk and search/u);
  assert.match(component, /Delete and verify/u);

  // §4.1.5 expandable derivation (rebuild invariant + hashing limits)
  assert.match(component, /Derivation \(expandable\): why deletion cannot linger/u);
  assert.match(component, /pure function of the current corpus/u);

  // §4.1.5 query-term highlighting toggle in result entries
  assert.match(component, /aria-pressed=\{highlightTerms\}/u);
  assert.match(component, /<HighlightedText text=\{entry\.text\} terms=\{outcome\.queryTerms\}/u);

  // §4.1.8/9 exports + next + version; honest local-only framing retained
  assert.match(component, /Export Python/u);
  assert.match(component, /ingestion-index-recompute\.py/u);
  assert.match(component, /lexical reranking and cited answers on the fixed corpus/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(component, /nothing is uploaded, persisted, or sent to a model provider/u);
  assert.doesNotMatch(component, /fetch\(/u, "ingestion stays page-local without network calls");
});
