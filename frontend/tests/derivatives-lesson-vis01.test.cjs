const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("derivatives lesson meets VIS-01 items: KaTeX math, slope prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/components/math/DerivativesLesson.tsx");

  // §4.1.5 math rendered with KaTeX
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(POLY_TEX/u);
  assert.match(component, /DERV_TEX/u);
  assert.match(component, /SECANT_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 prediction graded against the measured slope sign
  assert.match(component, /Predict before you drag/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualSlopeSign/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Set the cubic and point/u);
  assert.match(component, /Compare the three slopes/u);
  assert.match(component, /Inspect and challenge/u);

  // §4.1.5 expandable derivation (power rule limit + Taylor classification)
  assert.match(component, /Derivation \(expandable\): the power rule and the secant limit/u);
  assert.match(component, /odd h terms cancel/u);

  // §4.1.5 element highlighting via legend toggles
  assert.match(component, /aria-pressed=\{activeElement === "tangent"\}/u);
  assert.match(component, /opacityFor\("secant"\)/u);

  // §4.1.8/9 challenge + exports + next concept + version/review date
  assert.match(component, /Park the point on the local maximum/u);
  assert.match(component, /Export figure \(SVG\)/u);
  assert.match(component, /Export Python/u);
  assert.match(component, /Next: chain rule and automatic differentiation/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.doesNotMatch(component, /fetch\(/u, "lesson stays worker-local without network calls");
});
