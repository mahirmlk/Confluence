const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("vision segmentation subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/vision/SegmentationSection.tsx");

  // §4.1.5 math rendered with KaTeX (per-pixel BCE, foreground IoU/Dice)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(BCE_TEX/u);
  assert.match(component, /katex\.renderToString\(FGIOU_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 foreground-IoU prediction graded vs measured final_metrics.foregroundIoU
  assert.match(component, /Predict before you train/u);
  assert.match(component, /Foreground IoU prediction/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /actualIoUBand/u);
  assert.match(component, /final_metrics\.foregroundIoU >= 0\.75/u);
  assert.match(component, /setPredictionChecked\(false\); \}, \[epochs, learningRate\]/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /Train encoder–decoder/u);
  assert.match(component, /Threshold at p ≥ 0\.5/u);
  assert.match(component, /Score foreground/u);

  // §4.1.5 expandable derivation (Bernoulli likelihood -> BCE; accuracy trap)
  assert.match(component, /Derivation \(expandable\): per-pixel BCE from Bernoulli likelihood/u);
  assert.match(component, /all-background/u);

  // §4.1.5 mask-panel highlighting chips with dimming
  assert.match(component, /aria-pressed=\{activePanel === panel\}/u);
  assert.match(component, /activePanel !== "predicted" \? \{ opacity: 0\.15 \}/u);

  // §4.1.8/9 exports + next + version; honest fixture framing retained
  assert.match(component, /Export Python/u);
  assert.match(component, /segmentation-recompute\.py/u);
  assert.match(component, /#vit-title/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(component, /No pretrained weights or real images are involved/u);
  assert.doesNotMatch(component, /fetch\(/u, "segmentation section stays worker-local without network calls");
});
