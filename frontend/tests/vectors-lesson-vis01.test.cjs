const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("vectors lesson meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/components/math/VectorsLesson.tsx");

  // §4.1.5 math rendered with KaTeX (plain-text fallback removed for these formulas)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(DOT_TEX/u);
  assert.match(component, /COS_TEX/u);
  assert.match(component, /PROJ_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 prediction prompt before dragging, graded against the measured sign
  assert.match(component, /Predict before you drag/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualSign/u);

  // §4.1.4 step-by-step strip for the static linked concept
  assert.match(component, /Set coordinates/u);
  assert.match(component, /Read the geometry/u);
  assert.match(component, /Inspect and challenge/u);

  // §4.1.5 expandable derivation (remainder orthogonality)
  assert.match(component, /Derivation \(expandable\): why the remainder is perpendicular/u);
  assert.match(component, /Cauchy.Schwarz/u);

  // §4.1.5 symbol/element clicking highlights diagram elements
  assert.match(component, /aria-pressed=\{activeElement === "a"\}/u);
  assert.match(component, /opacityFor\("projection"\)/u);

  // §4.1.8/9 challenge + reset + exports + next concept + version/review date
  assert.match(component, /Make a and b perpendicular/u);
  assert.match(component, /Export figure \(SVG\)/u);
  assert.match(component, /Export Python/u);
  assert.match(component, /Next: inspect vectors in a local retrieval pipeline/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.doesNotMatch(component, /fetch\(/u, "lesson stays worker-local without network calls");
});
