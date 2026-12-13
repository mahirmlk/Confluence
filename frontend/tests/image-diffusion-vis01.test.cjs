const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("image diffusion subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/generative/ImageDiffusionSection.tsx");

  // §4.1.5 math rendered with KaTeX (finite-dataset posterior, posterior mean)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(POST_TEX/u);
  assert.match(component, /katex\.renderToString\(MEAN_TEX/u);
  assert.match(component, /role="math"/u);
  assert.match(component, /bar\{\\\\alpha\}_t/u);

  // §4.1.3 memorization prediction graded vs measured memorizedFraction
  assert.match(component, /Predict before you generate/u);
  assert.match(component, /Memorization prediction/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualCopies/u);
  assert.match(component, /evaluation\.memorizedFraction > 0/u);
  assert.match(component, /setPredictionChecked\(false\); \}, \[method, nfe\]/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Noise the dataset forward/u);
  assert.match(component, /Reverse from pure noise/u);
  assert.match(component, /Measure memorization/u);

  // §4.1.5 expandable derivation (finite posterior, point-mass ending, blur)
  assert.match(component, /Derivation \(expandable\): finite-dataset posterior/u);
  assert.match(component, /point-mass posterior|collapses to the sampled item/u);

  // §4.1.5 generated-kind highlighting with dimming
  assert.match(component, /aria-pressed=\{activeKind === "memorized"\}/u);
  assert.match(component, /gen\.memorized \? "memorized" : "mean"\) \? \{ opacity: 0\.15 \}/u);

  // §4.1.8/9 exports + next + version; honest finite-data framing retained
  assert.match(component, /Export Python/u);
  assert.match(component, /image-diffusion-recompute\.py/u);
  assert.match(component, /\/labs\/reinforcement/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(component, /memorization by construction/u);
  assert.doesNotMatch(component, /fetch\(/u, "image diffusion stays worker-local without network calls");
});
