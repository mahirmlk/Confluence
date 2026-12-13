const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("anomaly subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/forecasting/ForecastLab.tsx");
  const section = component.slice(component.indexOf("Seasonal residual anomaly detection") - 300);

  // §4.1.5 math rendered with KaTeX (robust MAD score)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(MAD_TEX/u);
  assert.match(section, /role="math"/u);
  assert.match(component, /1\.4826\\\\cdot\\\\mathrm\{MAD\}/u);

  // §4.1.3 injected-point prediction graded vs measured true positives
  assert.match(section, /Predict before you score/u);
  assert.match(section, /Injected point prediction/u);
  assert.match(section, /Check prediction/u);
  assert.match(component, /actualFlagged/u);
  assert.match(component, /anomalyResult\.metrics\.truePositive > 0/u);
  assert.match(component, /setAnomalyPredictionChecked\(false\); \}, \[anomalyThreshold, impulseMagnitude\]/u);

  // §4.1.4 step-by-step strip
  assert.match(section, /Calibrate on training/u);
  assert.match(section, /Score the holdout/u);
  assert.match(section, /Count honestly/u);

  // §4.1.5 expandable derivation (1.4826 consistency + breakdown + zero MAD)
  assert.match(section, /Derivation \(expandable\): why 1\.4826/u);
  assert.match(section, /50% breakdown point/u);
  assert.match(section, /MAD = 0/u);

  // §4.1.5 timeline highlighting chips wired into AnomalyTimeline
  assert.match(section, /aria-pressed=\{anomalyActiveKind === "injected"\}/u);
  assert.match(section, /activeKind=\{anomalyActiveKind\}/u);
  assert.match(component, /activeKind === "injected" \? \(point\.injected \? 1 : 0\.15\)/u);

  // §4.1.8/9 exports + version; training-only calibration framing retained
  assert.match(section, /Export Python/u);
  assert.match(component, /anomaly-recompute\.py/u);
  assert.match(component, /Export figure SVG/u);
  assert.match(component, /anomaly-timeline\.svg/u);
  assert.match(section, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(section, /Forecasting page complete/u);
  assert.match(section, /never refits from holdout values/u);
  assert.doesNotMatch(component, /fetch\(/u, "forecasting lab stays worker-local without network calls");
});
