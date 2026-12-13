const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("sampler subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/generative/SamplerSection.tsx");

  // §4.1.5 math rendered with KaTeX (Wasserstein integral, DDIM update)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(W1_TEX/u);
  assert.match(component, /katex\.renderToString\(DDIM_TEX/u);
  assert.match(component, /role="math"/u);
  assert.match(component, /F_\{\\\\mathrm\{emp\}\}/u);

  // §4.1.3 best-at-NFE-2 prediction graded vs measured rows
  assert.match(component, /Predict before you sweep/u);
  assert.match(component, /Best sampler at NFE 2 prediction/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualBestAt2/u);
  assert.match(component, /row\.wasserstein < best\.wasserstein/u);
  assert.match(component, /setPredictionChecked\(false\)/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Fix oracle posteriors/u);
  assert.match(component, /Sweep NFE 2→64/u);
  assert.match(component, /Read W₁ honestly/u);

  // §4.1.5 expandable derivation (ancestral telescoping vs DDIM discretization)
  assert.match(component, /Derivation \(expandable\): why ancestral skipping is exact/u);
  assert.match(component, /telescopes to the true marginal/u);

  // §4.1.5 chart sampler highlighting with dimming
  assert.match(component, /aria-pressed=\{activeSampler === sampler\.id\}/u);
  assert.match(component, /activeSampler === sampler\.id \? 1 : 0\.15/u);

  // §4.1.8/9 exports + version; oracle framing retained
  assert.match(component, /Export Python/u);
  assert.match(component, /sampler-comparison-recompute\.py/u);
  assert.match(component, /Export figure SVG/u);
  assert.match(component, /sampler-w1-chart\.svg/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(component, /oracle<\/strong> posteriors/u);
  assert.doesNotMatch(component, /fetch\(/u, "sampler section stays local without network calls");
});
