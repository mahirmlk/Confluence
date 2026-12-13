const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("sampling lesson meets VIS-01 items: KaTeX math, halving prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/components/math/SamplingLesson.tsx");

  // §4.1.5 math rendered with KaTeX
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(SE_TEX/u);
  assert.match(component, /CI_TEX/u);
  assert.match(component, /VAR_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 prediction graded against the computed halving factor
  assert.match(component, /Predict before you drag/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualFactor/u);
  assert.match(component, /quadruple/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Set the population and n/u);
  assert.match(component, /Compare simulation to theory/u);
  assert.match(component, /Inspect and challenge/u);

  // §4.1.5 expandable derivation (Var(mean) + CLT coverage)
  assert.match(component, /Derivation \(expandable\): why Var\(mean\) = σ²\/n/u);
  assert.match(component, /central limit theorem/u);

  // §4.1.5 element highlighting via legend toggles
  assert.match(component, /aria-pressed=\{activeElement === "distribution"\}/u);
  assert.match(component, /opacityFor\("true-mean"\)/u);

  // §4.1.8/9 challenge + export + next concept + version/review date
  assert.match(component, /Earn precision the .n way/u);
  assert.match(component, /Export Python/u);
  assert.match(component, /Next: uncertainty in forecasting intervals/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.doesNotMatch(component, /fetch\(/u, "lesson stays worker-local without network calls");
});
