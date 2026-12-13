const assert = require("node:assert/strict");
const fs = require("node:fs");
const path = require("node:path");
const test = require("node:test");

const root = path.resolve(__dirname, "../..");
const read = (file) => fs.readFileSync(path.join(root, file), "utf8").replace(/\r\n/gu, "\n");

test("forecasting lab meets VIS-01 items: KaTeX math, prediction, steps, derivation, highlighting, exports", () => {
  const component = read("frontend/src/app/labs/forecasting/ForecastLab.tsx");

  // §4.1.5 math rendered with KaTeX (naive, seasonal, trend OLS, MAE/RMSE/sMAPE)
  assert.match(component, /from "katex"/u);
  assert.match(component, /katex\.renderToString\(NAIVE_TEX/u);
  assert.match(component, /katex\.renderToString\(SEASONAL_TEX/u);
  assert.match(component, /katex\.renderToString\(TREND_TEX/u);
  assert.match(component, /katex\.renderToString\(MAE_TEX/u);
  assert.match(component, /role="math"/u);

  // §4.1.3 pre-existing lowest-MAE prediction, graded vs measured bestMaeMethod
  assert.match(component, /Try it · predict the current result/u);
  assert.match(component, /Check prediction/u);
  assert.match(component, /bestMaeMethod\.key/u);
  assert.match(component, /challengeGuess === bestMaeMethod\.key/u);

  // §4.1.4 step-by-step strip
  assert.match(component, /How to run this lesson/u);
  assert.match(component, /Split chronologically/u);
  assert.match(component, /Forecast three baselines/u);
  assert.match(component, /Score the holdout/u);

  // §4.1.5 expandable derivation (OLS slope, seasonal wrap, leakage argument)
  assert.match(component, /Derivation \(expandable\): least-squares slope/u);
  assert.match(component, /leak into training/u);

  // §4.1.5 chart legend-chip highlighting with dimming
  assert.match(component, /aria-pressed=\{activeSeries === key\}/u);
  assert.match(component, /seriesOpacity\("seasonalNaive"\)/u);
  assert.match(component, /activeSeries === null \|\| activeSeries === key \? 1 : 0\.12/u);

  // §4.1.8/9 exports + next + version; honest synthetic framing retained
  assert.match(component, /Export Python/u);
  assert.match(component, /forecast-baselines-recompute\.py/u);
  assert.match(component, /Export figure SVG/u);
  assert.match(component, /forecast-chart\.svg/u);
  assert.match(component, /Next concept:/u);
  assert.match(component, /\/labs\/reinforcement/u);
  assert.match(component, /Content v1\.1\.0 · reviewed 13 Dec 2026/u);
  assert.match(component, /seeded synthetic trend, sinusoid, and Gaussian noise/u);
  assert.doesNotMatch(component, /fetch\(/u, "lab stays worker-local without network calls");
});
