const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("vision lab main page meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/vision/VisionLab.tsx");

  // §4.1.5 math rendered with KaTeX (convolution, IoU/Dice)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(CONV_TEX/u);
  assert.match(component, /katex\.renderToString\(IOU_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 IoU-band prediction graded against the measured segmentation IoU
  assert.match(component, /Predict before you tune/u);
  assert.match(component, /IoU prediction/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualIouBand/u);
  assert.match(component, /setPredictionChecked\(false\); \}, \[requestKey\]/u);

  // §4.1.4 step-by-step strip mirroring sections 1-2 + learned sections
  assert.match(component, /Convolve and pool/u);
  assert.match(component, /Threshold and measure/u);
  assert.match(component, /Learn below/u);

  // §4.1.5 expandable derivation (Dice from IoU + accuracy trap)
  assert.match(component, /Derivation \(expandable\): Dice from IoU/u);
  assert.match(component, /2·IoU\/\(1\+IoU\)/u);

  // §4.1.5 feature-map highlighting via chips with dimming
  assert.match(component, /Highlight map:/u);
  assert.match(component, /aria-pressed=\{activeMap === group\}/u);
  assert.match(component, /dimmed=\{activeMap !== null && activeMap !== "relu"\}/u);
  assert.match(component, /opacity: 0\.35/u);

  // §4.1.8/9 exports + next + version; honest fixture framing retained
  assert.match(component, /Export Python/u);
  assert.match(component, /vision-convolution-recompute\.py/u);
  assert.match(component, /Next: generative models over pixels/u);
  assert.match(component, /\/labs\/generative/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(component, /not a trained CNN/u);
  assert.doesNotMatch(component, /fetch\(/u, "lab stays worker-local without network calls");
});
