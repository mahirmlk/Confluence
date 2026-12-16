const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("guidance subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/generative/GuidanceSection.tsx");

  // §4.1.5 math rendered with KaTeX (CFG blend, tilted density)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(CFG_TEX/u);
  assert.match(component, /katex\.renderToString\(TILT_TEX/u);
  assert.match(component, /role="math"/u);
  assert.match(component, /p_\{\\\\mathrm\{uncond\}\}/u);

  // §4.1.3 in-region prediction graded vs measured summary.inClassRegion
  assert.match(component, /Predict before you sample/u);
  assert.match(component, /In-region share prediction/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualRegionBand/u);
  assert.match(component, /summary\.inClassRegion >= 0\.8/u);
  assert.match(component, /setPredictionChecked\(false\); \}, \[guidanceWeight, classLabel\]/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Blend the scores/u);
  assert.match(component, /Sample Langevin/u);
  assert.match(component, /Measure the trade/u);

  // §4.1.5 expandable derivation (score blend integrates to tilted density)
  assert.match(component, /Derivation \(expandable\): integrating the blended score/u);
  assert.match(component, /fidelity–diversity dial/u);

  // §4.1.5 score-curve highlighting chips with dimming
  assert.match(component, /aria-pressed=\{activeCurve === curve\.role\}/u);
  assert.match(component, /activeCurve === curve\.role \? 1 : 0\.15/u);

  // §4.1.8/9 exports + version; honest analytic framing retained
  assert.match(component, /Export Python/u);
  assert.match(component, /guidance-recompute\.py/u);
  assert.match(component, /Export figure SVG/u);
  assert.match(component, /guidance-score-curves\.svg/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(component, /no denoising network runs here/u);
  assert.doesNotMatch(component, /fetch\(/u, "guidance section stays local without network calls");
});
