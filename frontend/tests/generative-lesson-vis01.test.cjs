const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("generative diffusion lesson meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/generative/GenerativeDiffusionLab.tsx");

  // §4.1.5 math rendered with KaTeX (forward, marginal, posterior, reverse)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(FORWARD_TEX/u);
  assert.match(component, /katex\.renderToString\(POSTERIOR_TEX/u);
  assert.match(component, /role="math"/u);
  assert.match(component, /bar\{\\\\alpha\}_t/u);

  // §4.1.3 pre-existing signal-retention prediction, graded vs computed alpha-bar_T
  assert.match(component, /Try it: predict signal retention/u);
  assert.match(component, /assessSignalRetentionChallenge/u);
  assert.match(component, /above 0\.5/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /How to run this lesson/u);
  assert.match(component, /Predict signal retention/u);
  assert.match(component, /Noise, then reverse exactly/u);
  assert.match(component, /Check the moments/u);

  // §4.1.5 expandable derivation (composition telescoping + Bayes conditioning)
  assert.match(component, /Derivation \(expandable\): composing the steps/u);
  assert.match(component, /telescopes to exactly 1−ᾱₜ/u);

  // §4.1.5 histogram legend-chip highlighting with dimming
  assert.match(component, /aria-pressed=\{activeSeries === item\.label\}/u);
  assert.match(component, /activeSeries === item\.label \? 0\.78 : 0\.12/u);

  // §4.1.8/9 exports + next concept + version; honest analytic-toy framing retained
  assert.match(component, /Export Python/u);
  assert.match(component, /diffusion-schedule-recompute\.py/u);
  assert.match(component, /Export figure SVG/u);
  assert.match(component, /diffusion-histogram\.svg/u);
  assert.match(component, /Export run JSON|Export previous run JSON/u);
  assert.match(component, /Next concept: inspect how learned parameters change a model/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(component, /not a trained neural diffusion model/u);
  assert.doesNotMatch(component, /fetch\(/u, "lab stays worker-local without network calls");
});
