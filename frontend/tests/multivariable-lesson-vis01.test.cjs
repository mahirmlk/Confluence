const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("multivariable lesson meets VIS-01 items: KaTeX math, classification prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/components/math/MultivariableLesson.tsx");

  // §4.1.5 math rendered with KaTeX
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(POLY2_TEX/u);
  assert.match(component, /GRAD_TEX/u);
  assert.match(component, /HESS_TEX/u);
  assert.match(component, /TAYLOR_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 prediction graded against the computed Hessian classification
  assert.match(component, /Predict before you drag/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /predictionPassed/u);
  assert.match(component, /result\.classification/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Set the surface and point/u);
  assert.match(component, /Read gradient vs Hessian/u);
  assert.match(component, /Inspect and challenge/u);

  // §4.1.5 expandable derivation (steepest ascent + Taylor verdict)
  assert.match(component, /Derivation \(expandable\): steepest ascent and the Hessian verdict/u);
  assert.match(component, /Cauchy.Schwarz/u);

  // §4.1.5 element highlighting via legend toggles
  assert.match(component, /aria-pressed=\{activeElement === "gradient"\}/u);
  assert.match(component, /opacityFor\("stationary"\)/u);

  // §4.1.8/9 challenge + exports + next concept + version/review date
  assert.match(component, /Park on the stationary point/u);
  assert.match(component, /Export figure \(SVG\)/u);
  assert.match(component, /Export Python/u);
  assert.match(component, /Next: optimization contours/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.doesNotMatch(component, /fetch\(/u, "lesson stays worker-local without network calls");
});
