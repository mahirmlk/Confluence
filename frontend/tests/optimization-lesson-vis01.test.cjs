const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("optimization lesson meets VIS-01 items: KaTeX math, outcome prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/components/math/OptimizationLesson.tsx");

  // §4.1.5 math rendered with KaTeX
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(OBJ_TEX/u);
  assert.match(component, /GD_TEX/u);
  assert.match(component, /MOM_ADAM_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 prediction graded against the measured outcome
  assert.match(component, /Predict before you drag/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualOutcome/u);
  assert.match(component, /stability limit/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Set valley and method/u);
  assert.match(component, /Read the race/u);
  assert.match(component, /Inspect and challenge/u);

  // §4.1.5 expandable derivation (2/curvature stability limit)
  assert.match(component, /Derivation \(expandable\): the 2\/curvature stability limit/u);
  assert.match(component, /conditioning, the ratio max\/min curvature/u);

  // §4.1.5 element highlighting via legend toggles
  assert.match(component, /aria-pressed=\{activeElement === "trajectory"\}/u);
  assert.match(component, /opacityFor\("optimum"\)/u);

  // §4.1.8/9 challenge + exports + next concept + version/review date
  assert.match(component, /Survive the rate that kills GD/u);
  assert.match(component, /Export figure \(SVG\)/u);
  assert.match(component, /Export Python/u);
  assert.match(component, /Next: optimizers training a real network/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.doesNotMatch(component, /fetch\(/u, "lesson stays worker-local without network calls");
});
