import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { fileURLToPath } from "node:url";
import { dirname, resolve } from "node:path";
import test from "node:test";

const here = dirname(fileURLToPath(import.meta.url));
const routePath = resolve(here, "../../src/app/labs/forecasting/page.tsx");
const uiPath = resolve(here, "../../src/app/labs/forecasting/ForecastLab.tsx");
const workerPath = resolve(here, "../../src/app/labs/forecasting/forecasting.worker.ts");

test("forecasting route mounts the real local forecasting lab with page metadata", async () => {
  const [route, ui] = await Promise.all([
    readFile(routePath, "utf8"),
    readFile(uiPath, "utf8"),
  ]);

  assert.match(route, /title:\s*["']Forecasting Baselines/u);
  assert.match(route, /import ForecastLab from ["']\.\/ForecastLab["']/u);
  assert.match(route, /return <ForecastLab\s*\/>/u);
  assert.match(ui, /new JavaScriptRunCoordinator/u);
  assert.match(ui, /new Worker\(new URL\("\.\/forecasting\.worker\.ts"/u);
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
  assert.match(ui, /isForecastResult\(returned, config\)/u);
  assert.match(ui, /JavaScript Web Worker · run/u);
  assert.match(ui, /<ComputeEstimateNote estimate=\{forecastEstimate\}/u);
  assert.doesNotMatch(ui, /runForecastExperiment\(/u);
});

test("anomaly UI runs the measured detector and labels its synthetic ground truth", async () => {
  const ui = await readFile(uiPath, "utf8");

  assert.match(ui, /startAnomaly\(result\.series, result\.config, anomalyThreshold, impulseMagnitude\)/u);
  assert.match(ui, /decodeAnomalyResult\(returned, series, config, threshold, magnitude\)/u);
  assert.match(ui, /positive-infinity/u);
  assert.doesNotMatch(ui, /runAnomalyExperiment\(/u);
  assert.match(ui, /AnomalyScoreHistogram result=\{anomalyResult\}/u);
  assert.match(ui, /Precision and recall are measured only against the one synthetic impulse label/u);
  assert.match(ui, /no claim is made about real-world anomaly performance/u);
  assert.match(ui, /Run the detector again to refresh its score distribution and counts/iu);
});

test("forecast worker repeats the parameter bounds and preserves exact zero-MAD infinity semantics", async () => {
  const worker = await readFile(workerPath, "utf8");
  assert.match(worker, /hasValidConfig\(value\.config\)/u);
  assert.match(worker, /Object\.keys\(value\)\.length !== 6/u);
  assert.match(worker, /Object\.keys\(value\)\.length !== 9/u);
  assert.match(worker, /runForecastExperiment\(request\.config\)/u);
  assert.match(worker, /runAnomalyExperiment\(request\.series/u);
  assert.match(worker, /score\.score === Number\.POSITIVE_INFINITY \? "positive-infinity"/u);
  assert.match(worker, /algorithm: "forecasting"/u);
  assert.match(worker, /worker_elapsed_ms:/u);
});
