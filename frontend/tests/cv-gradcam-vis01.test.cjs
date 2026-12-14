const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("Grad-CAM subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const section = read("frontend/src/app/labs/vision/GradCamSection.tsx");

  // §4.1.5 math rendered with KaTeX (alpha, heat, GAP identity)
  assert.match(section, /from "katex"/u);
  assert.match(section, /katex\.renderToString\(ALPHA_TEX/u);
  assert.match(section, /katex\.renderToString\(HEAT_TEX/u);
  assert.match(section, /katex\.renderToString\(GAP_IDENTITY_TEX/u);
  assert.match(section, /role="math"/u);

  // §4.1.3 peak-region prediction graded vs measured peak (resets on sample/target/trained change)
  assert.match(section, /Predict before you explain/u);
  assert.match(section, /Peak will be/u);
  assert.match(section, /Check prediction/u);
  assert.match(section, /actualRegion/u);
  assert.match(section, /prediction === actualRegion/u);
  assert.match(section, /\}, \[sampleIndex, targetSel, trained\]/u);
  assert.match(section, /function peakRegion/u);

  // §4.1.4 step-by-step strip
  assert.match(section, /Train the GAP-head CNN/u);
  assert.match(section, /Backpropagate the logit/u);
  assert.match(section, /Weight, ReLU, upsample/u);

  // §4.1.5 expandable derivation (GAP identity vs flatten cancellation)
  assert.match(section, /Derivation \(expandable\): why GAP makes the weights exact, and why the flatten head cannot/u);
  assert.match(section, /W<sub>k<\/sub><sup>c<\/sup>\/Z/u);
  assert.match(section, /position-pooled gradients cancel/u);

  // §4.1.5 channel highlighting with dimming
  assert.match(section, /aria-pressed=\{activeChannel === k\}/u);
  assert.match(section, /activeChannel !== null && activeChannel !== k \? \{ opacity: 0\.15 \}/u);

  // §4.1.8/9 exports + next + version; honest GAP-vs-flatten framing retained
  assert.match(section, /Export heatmap SVG/u);
  assert.match(section, /textbook-gradcam-heatmap\.svg/u);
  assert.match(section, /Export Python/u);
  assert.match(section, /textbook-gradcam-recompute\.py/u);
  assert.match(section, /#detection-title/u);
  assert.match(section, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(section, /global average pooling/u);
  assert.match(section, /not proof the model/u);
});

test("Grad-CAM worker + engine contract: GAP architecture, real tf.grad backprop, persistent model, honest flatten distinction", () => {
  const engine = read("frontend/src/app/labs/vision/cnn-engine.cjs");
  assert.match(engine, /globalAveragePooling2d/u);
  assert.match(engine, /tf\.grad\(/u);
  assert.match(engine, /computeTextbookGradCam/u);
  assert.match(engine, /classifierWeights/u);
  assert.match(engine, /Labeled as a contribution map, not textbook Grad-CAM/u);

  const worker = read("frontend/src/app/labs/vision/cnn.worker.ts");
  assert.match(worker, /gradcam-train/u);
  assert.match(worker, /gradcam-explain/u);
  assert.match(worker, /trainGapCnn/u);
  assert.match(worker, /computeTextbookGradCam/u);
  assert.match(worker, /gapModel/u);

  // Mounted in the vision lab between the flatten CNN and detection sections.
  const lab = read("frontend/src/app/labs/vision/VisionLab.tsx");
  assert.match(lab, /<GradCamSection \/>/u);
  const cnnIndex = lab.indexOf("<CnnSection />");
  const gradcamIndex = lab.indexOf("<GradCamSection />");
  const detectionIndex = lab.indexOf("<DetectionSection />");
  assert.ok(cnnIndex > -1 && gradcamIndex > cnnIndex && detectionIndex > gradcamIndex, "GradCamSection mounts after CnnSection and before DetectionSection");

  // The flatten CNN section now cross-references the textbook subsection honestly.
  const cnn = read("frontend/src/app/labs/vision/CnnSection.tsx");
  assert.match(cnn, /textbook Grad-CAM on a GAP-head twin follows in the next subsection/u);
});
