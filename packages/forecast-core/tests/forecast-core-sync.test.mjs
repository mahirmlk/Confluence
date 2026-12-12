import assert from "node:assert/strict";
import { createHash } from "node:crypto";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import test from "node:test";

const root = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const FILES = ["baselines.mjs", "baselines.d.mts", "walkforward.mjs", "walkforward.d.mts"];
const hash = (buf) => createHash("sha256").update(buf.toString("utf8").replace(/\r\n/gu, "\n")).digest("hex");

test("every synced file is byte-identical (EOL-normalized) between package and frontend copy", () => {
  for (const file of FILES) {
    const source = fs.readFileSync(path.join(root, "src", file));
    const copy = fs.readFileSync(path.resolve(root, "../../frontend/src/lib/forecast", file));
    assert.equal(hash(copy), hash(source), file);
  }
});

test("package metadata declares exports and sync entry point", () => {
  const pkg = JSON.parse(fs.readFileSync(path.join(root, "package.json"), "utf8"));
  assert.equal(pkg.name, "@confluence/forecast-core");
  assert.equal(pkg.private, true);
  assert.equal(pkg.exports["./baselines"], "./src/baselines.mjs");
  assert.equal(pkg.exports["./walkforward"], "./src/walkforward.mjs");
  assert.match(pkg.scripts.sync, /sync-forecast-core/u);
});

test("package sources run standalone (baselines + walk-forward)", async () => {
  const baselines = await import("../src/baselines.mjs");
  const walkforward = await import("../src/walkforward.mjs");
  const series = baselines.generateSyntheticSeries({
    length: 96, period: 12, trainingFraction: 0.75, seed: 42,
    level: 18, trendPerStep: 0.11, seasonalAmplitude: 3.5, noiseStd: 0.75,
  });
  const result = walkforward.runWalkForwardEvaluation(series.values, { period: 12 });
  assert.ok(result.folds.length > 0);
  assert.ok(Number.isFinite(result.metrics.naive.mae));
});
