const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("mutual-information lesson meets VIS-01 items: KaTeX math, MI prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/components/math/MutualInformationLesson.tsx");

  // §4.1.5 math rendered with KaTeX
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(MI_TEX/u);
  assert.match(component, /DECOMP_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 prediction graded against the measured MI band
  assert.match(component, /Predict before you drag/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualMiBand/u);
  assert.match(component, /zero \(independent\)/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Set the joint weights/u);
  assert.match(component, /Compare joint vs product of marginals/u);
  assert.match(component, /Inspect and challenge/u);

  // §4.1.5 expandable derivation (MI as KL to independence)
  assert.match(component, /Derivation \(expandable\): MI as the KL gap to independence/u);
  assert.match(component, /uncertainty Y removes/u);

  // §4.1.5 element highlighting via legend toggles
  assert.match(component, /aria-pressed=\{activeGroup === "joint"\}/u);
  assert.match(component, /opacityFor\("marginals"\)/u);

  // §4.1.8/9 challenge + export + next concept + version/review date
  assert.match(component, /Carry at least one nat/u);
  assert.match(component, /Export Python/u);
  assert.match(component, /Next: information gain in decision trees/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.doesNotMatch(component, /fetch\(/u, "lesson stays worker-local without network calls");
});
