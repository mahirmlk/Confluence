const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("matrices lesson meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/components/math/MatricesLesson.tsx");

  // §4.1.5 math rendered with KaTeX
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(MV_TEX/u);
  assert.match(component, /DET_TEX/u);
  assert.match(component, /INV_TEX/u);
  assert.match(component, /CHAR_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 prediction prompt graded against the computed determinant shift (ad)
  assert.match(component, /Predict before you drag/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /doubledDetDelta/u);
  assert.match(component, /actualDetDirection/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Set the matrix/u);
  assert.match(component, /Read the deformation/u);
  assert.match(component, /Inspect and challenge/u);

  // §4.1.5 expandable derivation (signed area + adjugate + characteristic)
  assert.match(component, /Derivation \(expandable\): why det\(M\) = ad − bc/u);
  assert.match(component, /signed area of the parallelogram/u);

  // §4.1.5 element highlighting via legend toggles
  assert.match(component, /aria-pressed=\{activeElement === "axis-x"\}/u);
  assert.match(component, /opacityFor\("eigen"\)/u);

  // §4.1.8/9 challenge + exports + next concept + version/review date
  assert.match(component, /Make the matrix singular/u);
  assert.match(component, /Export figure \(SVG\)/u);
  assert.match(component, /Export Python/u);
  assert.match(component, /Next: see matrices at work in the classical ML lab/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.doesNotMatch(component, /fetch\(/u, "lesson stays worker-local without network calls");
});
