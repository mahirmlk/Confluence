import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));
const routePath = resolve(here, "../../src/app/labs/forecasting/page.tsx");
const uiPath = resolve(here, "../../src/app/labs/forecasting/ForecastLab.tsx");

test("forecasting route mounts the real local forecasting lab with page metadata", async () => {
  const [route, ui] = await Promise.all([
    readFile(routePath, "utf8"),
    readFile(uiPath, "utf8"),
  ]);

  assert.match(route, /title:\s*["']Forecasting Baselines/u);
  assert.match(route, /import ForecastLab from ["']\.\/ForecastLab["']/u);
  assert.match(route, /return <ForecastLab\s*\/>/u);
  assert.match(ui, /runForecastExperiment/);
});

test("forecasting UI presents measured chronological forecasts and a computed challenge", async () => {
  const ui = await readFile(uiPath, "utf8");

  assert.match(ui, /ForecastChart result=\{result\}/u);
  assert.match(ui, /Held-out errors, computed on the same chronological test window/u);
  assert.match(ui, /result\.metrics\[method\.key\]/u);
  assert.match(ui, /Seasonal default/u);
  assert.match(ui, /Noisy, weak seasonality/u);
  assert.match(ui, /Reset and rerun default/u);
  assert.match(ui, /Which baseline has the lowest MAE on the displayed run\?/u);
  assert.match(ui, /challengeGuess === bestMaeMethod\.key/u);
  assert.match(ui, /Forecast equations and units/u);
  assert.match(ui, /this one synthetic split does not establish/u);
});

test("anomaly UI runs the measured detector and labels its synthetic ground truth", async () => {
  const ui = await readFile(uiPath, "utf8");

  assert.match(ui, /runAnomalyExperiment\(result\.series, result\.config, \{ threshold: anomalyThreshold, impulseMagnitude \}\)/u);
  assert.match(ui, /AnomalyScoreHistogram result=\{anomalyResult\}/u);
  assert.match(ui, /Precision and recall are measured only against the one synthetic impulse label/u);
  assert.match(ui, /no claim is made about real-world anomaly performance/u);
  assert.match(ui, /Run the detector again to refresh its score distribution and counts/iu);
});
