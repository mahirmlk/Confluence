const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("information-theory lesson meets VIS-01 items: KaTeX math, KL prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/components/math/InfoTheoryLesson.tsx");

  // §4.1.5 math rendered with KaTeX
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(ENTROPY_TEX/u);
  assert.match(component, /KL_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 prediction graded against the computed KL relation
  assert.match(component, /Predict before you drag/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualKlRelation/u);
  assert.match(component, /both-infinite/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Set both distributions/u);
  assert.match(component, /Compare the two KL directions/u);
  assert.match(component, /Inspect and challenge/u);

  // §4.1.5 expandable derivation (cross-entropy decomposition + Jensen)
  assert.match(component, /Derivation \(expandable\): why D\(p.q\) decomposes/u);
  assert.match(component, /Jensen/u);

  // §4.1.5 distribution highlighting via legend toggles
  assert.match(component, /aria-pressed=\{activeDist === "p"\}/u);
  assert.match(component, /dimmed=\{activeDist === "q"\}/u);

  // §4.1.8/9 challenge + export + next concept + version/review date
  assert.match(component, /Make one direction infinite, the other finite/u);
  assert.match(component, /Export Python/u);
  assert.match(component, /Next: cross-entropy as a training loss/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.doesNotMatch(component, /fetch\(/u, "lesson stays worker-local without network calls");
});
