const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("vision detection subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/vision/CnnSection.tsx");
  const detection = component.slice(component.indexOf("export function DetectionSection"));

  // §4.1.5 math rendered with KaTeX (IoU, precision/recall)
  assert.match(component, /katex\.renderToString\(IOU_TEX/u);
  assert.match(component, /katex\.renderToString\(PR_TEX/u);
  assert.match(detection, /role="math"/u);
  assert.match(component, /mathrm\{IoU\}\(A,B\)/u);

  // §4.1.3 precision-band prediction graded vs measured metrics.precision
  assert.match(detection, /Predict before you drag/u);
  assert.match(detection, /Precision prediction/u);
  assert.match(detection, /Check prediction/u);
  assert.match(detection, /actualPrecisionBand/u);
  assert.match(detection, /metrics\.precision === null \? "unavailable"/u);
  assert.match(detection, /setPredictionChecked\(false\); \}, \[scoreThreshold\]/u);

  // §4.1.4 step-by-step strip
  assert.match(detection, /Score the boxes/u);
  assert.match(detection, /Suppress duplicates/u);
  assert.match(detection, /Match and measure/u);

  // §4.1.5 expandable derivation (rectangle IoU + NMS order dependence)
  assert.match(detection, /Derivation \(expandable\): rectangle IoU by hand/u);
  assert.match(detection, /order matters/u);

  // §4.1.5 group highlighting chips with dimming (kept/suppressed/truth)
  assert.match(detection, /aria-pressed=\{activeGroup === group\}/u);
  assert.match(detection, /activeGroup === \(isKept \? "kept" : "suppressed"\) \? 1 : 0\.12/u);
  assert.match(detection, /activeGroup === "truth" \? 1 : 0\.12/u);

  // §4.1.8/9 exports + next + version; honest geometry-only framing retained
  assert.match(detection, /Export Python/u);
  assert.match(detection, /detection-nms-recompute\.py/u);
  assert.match(detection, /Export figure SVG/u);
  assert.match(detection, /detection-fixture\.svg/u);
  assert.match(detection, /#segmentation-model-title/u);
  assert.match(detection, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(detection, /no detector network runs here/u);
});
