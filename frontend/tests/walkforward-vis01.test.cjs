const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("walk-forward subsection meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/forecasting/ForecastLab.tsx");
  const section = component.slice(component.indexOf("Walk-forward validation with prediction intervals") - 200);

  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(INTERVAL_TEX/u);
  assert.match(component, /role="math"/u);
  assert.match(component, /Q_\{0\.9\}/u);

  assert.match(section, /Predict before you expand/u);
  assert.match(section, /Walk-forward best method prediction/u);
  assert.match(section, /Check prediction/u);
  assert.match(component, /actualWfBest/u);
  assert.match(component, /walkForward\.metrics\[method\]\.mae < walkForward\.metrics\[best\]\.mae/u);
  assert.match(component, /setWfPredictionChecked\(false\); \}, \[result\]/u);

  assert.match(section, /Expand the window/u);
  assert.match(section, /Forecast one step/u);
  assert.match(section, /Score coverage honestly/u);

  assert.match(section, /Derivation \(expandable\): empirical-residual intervals/u);
  assert.match(section, /strictly-before-origin rule/u);

  assert.match(section, /aria-pressed=\{wfActiveMethod === method\.key\}/u);
  assert.match(section, /wfActiveMethod !== method \? \{ opacity: 0\.35 \}/u);

  assert.match(section, /Export Python/u);
  assert.match(component, /walkforward-recompute\.py/u);
  assert.match(section, /#anomaly-title/u);
  assert.match(section, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(section, /Coverage is measured, not assumed/u);
  assert.doesNotMatch(component, /fetch\(/u, "forecasting lab stays worker-local without network calls");
});
