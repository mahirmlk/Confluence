const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("discrete-probability lesson meets VIS-01 items: KaTeX math, tail prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/components/math/DiscreteProbabilityLesson.tsx");

  // §4.1.5 math rendered with KaTeX
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(PMF_TEX/u);
  assert.match(component, /RECUR_TEX/u);
  assert.match(component, /MOMENTS_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 prediction graded against the measured upper tail vs 1/2
  assert.match(component, /Predict before you drag/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualTailSide/u);
  assert.match(component, /tailAtLeastK/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Set n, p, k/u);
  assert.match(component, /Read the mass/u);
  assert.match(component, /Inspect and challenge/u);

  // §4.1.5 expandable derivation (recurrence ratio + indicator mean/variance + mode)
  assert.match(component, /Derivation \(expandable\): the recurrence, the mean, and the mode/u);
  assert.match(component, /ratios up exactly while the ratio exceeds 1|ratio exceeds 1/u);
  assert.match(component, /indicator/u);

  // §4.1.5 bar-group highlighting via legend toggles
  assert.match(component, /aria-pressed=\{activeGroup === "exact"\}/u);
  assert.match(component, /opacity: opacityFor\(groupOf\(j\)\)/u);

  // §4.1.8/9 challenge + export + next concept + version/review date
  assert.match(component, /Make the upper tail at least 80%/u);
  assert.match(component, /Export Python/u);
  assert.match(component, /sampling distributions explain why sample means concentrate/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.doesNotMatch(component, /fetch\(/u, "lesson stays worker-local without network calls");
});
