const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("bayes lesson meets VIS-01 items: KaTeX math, PPV prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/components/math/BayesLesson.tsx");

  // §4.1.5 math rendered with KaTeX
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(PPV_TEX/u);
  assert.match(component, /ODDS_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 prediction graded against the computed PPV band
  assert.match(component, /Predict before you drag/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualPpvBand/u);
  assert.match(component, /result\.ppv/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Set prevalence and test/u);
  assert.match(component, /Split the positives/u);
  assert.match(component, /Inspect and challenge/u);

  // §4.1.5 expandable derivation (conditional definition + total probability)
  assert.match(component, /Derivation \(expandable\): from the definition of conditional probability/u);
  assert.match(component, /law of total probability/u);

  // §4.1.5 segment highlighting via legend toggles
  assert.match(component, /aria-pressed=\{activeSegment === "true"\}/u);
  assert.match(component, /segmentOpacity\("false"\)/u);

  // §4.1.8/9 challenge + export + next concept + version/review date
  assert.match(component, /Earn an 80% credible positive/u);
  assert.match(component, /Export Python/u);
  assert.match(component, /Next: posteriors in the classical ML lab/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.doesNotMatch(component, /fetch\(/u, "lesson stays worker-local without network calls");
});
