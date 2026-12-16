const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("vision CNN subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/vision/CnnSection.tsx");

  // §4.1.5 math rendered with KaTeX (convolution, softmax, logit decomposition)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(CONV_TEX/u);
  assert.match(component, /katex\.renderToString\(SOFTMAX_TEX/u);
  assert.match(component, /katex\.renderToString\(LOGIT_DECOMP_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 accuracy-band prediction graded vs measured final_accuracy
  assert.match(component, /Predict before you train/u);
  assert.match(component, /CNN accuracy prediction/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualAccuracyBand/u);
  assert.match(component, /result\.final_accuracy >= 0\.9/u);
  assert.match(component, /setPredictionChecked\(false\); \}, \[epochs, learningRate, filters1, filters2\]/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Train the convnet/u);
  assert.match(component, /Read the confusion/u);
  assert.match(component, /Inspect localization/u);

  // §4.1.5 expandable derivation (exact flatten decomposition vs GAP Grad-CAM)
  assert.match(component, /Derivation \(expandable\): why the flatten-head decomposition is exact/u);
  assert.match(component, /global average pooling/u);

  // §4.1.5 conv1 filter highlighting with dimming
  assert.match(component, /Highlight filter:/u);
  assert.match(component, /aria-pressed=\{activeFilter === f\}/u);
  assert.match(component, /activeFilter !== f \? \{ opacity: 0\.15 \}/u);

  // §4.1.8/9 exports + next + version; honest localization framing retained
  assert.match(component, /Export Python/u);
  assert.match(component, /cnn-readouts-recompute\.py/u);
  assert.match(component, /#detection-title/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(component, /Textbook Grad-CAM is not claimed/u);
  assert.doesNotMatch(component, /fetch\(/u, "CNN section stays worker-local without network calls");
});
