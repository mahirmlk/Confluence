const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("span lesson meets VIS-01 items: KaTeX math, determinant prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/components/math/SpanLesson.tsx");

  // §4.1.5 math rendered with KaTeX
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(COMBO_TEX/u);
  assert.match(component, /DET_TEX/u);
  assert.match(component, /CRAMER_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 prediction graded against the measured determinant sign
  assert.match(component, /Predict before you drag/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualDetSign/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Set the basis/u);
  assert.match(component, /Read the span/u);
  assert.match(component, /Inspect and challenge/u);

  // §4.1.5 expandable derivation (Cramer by elimination)
  assert.match(component, /Derivation \(expandable\): Cramer/u);
  assert.match(component, /the . terms cancel/u);

  // §4.1.5 element highlighting via legend toggles
  assert.match(component, /aria-pressed=\{activeElement === "span"\}/u);
  assert.match(component, /opacityFor\("combination"\)/u);

  // §4.1.8/9 challenge + exports + next concept + version/review date
  assert.match(component, /Hit the target exactly/u);
  assert.match(component, /Export figure \(SVG\)/u);
  assert.match(component, /Export Python/u);
  assert.match(component, /Next: vectors as embeddings in retrieval/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.doesNotMatch(component, /fetch\(/u, "lesson stays worker-local without network calls");
});
