import assert from "node:assert/strict";
import fs from "node:fs";
import test from "node:test";
import { inspectSampling } from "@confluence/math-core/sampling-core";

const close = (actual, expected, tolerance = 1e-12) => assert.ok(
  Math.abs(actual - expected) <= tolerance,
  `${actual} differs from ${expected}`,
);

test("theoretical standard error shrinks as sigma/sqrt(n)", () => {
  close(inspectSampling({ mean: 0, stdDev: 2, sampleSize: 25, seed: 42 }).theoreticalSe, 0.4);
  close(inspectSampling({ mean: 0, stdDev: 2, sampleSize: 100, seed: 42 }).theoreticalSe, 0.2);
  close(inspectSampling({ mean: 0, stdDev: 2, sampleSize: 4, seed: 42 }).theoreticalSe, 1);
  // Quadrupling n halves the SE.
  const at16 = inspectSampling({ mean: 0, stdDev: 3, sampleSize: 16, seed: 1 }).theoreticalSe;
  const at64 = inspectSampling({ mean: 0, stdDev: 3, sampleSize: 64, seed: 1 }).theoreticalSe;
  close(at64 * 2, at16);
});

test("seeded simulation is deterministic and its spread tracks theory", () => {
  const options = { mean: 0, stdDev: 2, sampleSize: 25, seed: 42 };
  const first = inspectSampling(options);
  const second = inspectSampling(options);
  assert.deepEqual(first.replicateMeans, second.replicateMeans);
  assert.equal(first.replicates, 200);
  assert.equal(first.replicateMeans.length, 200);
  const relativeError = Math.abs(first.empiricalStd - first.theoreticalSe) / first.theoreticalSe;
  assert.ok(relativeError < 0.15, `empirical SE relative error ${relativeError} should be < 0.15`);
  const differentSeed = inspectSampling({ ...options, seed: 43 });
  assert.notDeepEqual(first.replicateMeans, differentSeed.replicateMeans);
});

test("95% intervals cover the true mean at approximately the nominal rate", () => {
  const result = inspectSampling({ mean: 0, stdDev: 2, sampleSize: 25, seed: 42 });
  assert.ok(result.coverage >= 0.9 && result.coverage <= 0.995, `coverage ${result.coverage}`);
  close(result.ciHalfWidth, 1.96 * result.theoreticalSe);
  close(result.empiricalMean, 0, 0.2);
  assert.ok(result.minimum < result.empiricalMean && result.maximum > result.empiricalMean);
});

test("SE curve points are sigma/sqrt(n) at the declared grid", () => {
  const result = inspectSampling({ mean: 1, stdDev: 2, sampleSize: 10, seed: 7 });
  for (const [n, se] of result.seCurve) {
    close(se, 2 / Math.sqrt(n));
  }
  assert.ok(result.seCurve.length >= 5);
});

test("rejects out-of-range parameters", () => {
  const base = { mean: 0, stdDev: 2, sampleSize: 25, seed: 42 };
  assert.throws(() => inspectSampling({ ...base, mean: 5.5 }), /between -5 and 5/);
  assert.throws(() => inspectSampling({ ...base, stdDev: 0 }), /between 0.1 and 5/);
  assert.throws(() => inspectSampling({ ...base, sampleSize: 1 }), /from 2 through 200/);
  assert.throws(() => inspectSampling({ ...base, sampleSize: 201 }), /from 2 through 200/);
  assert.throws(() => inspectSampling({ ...base, seed: -1 }), /seed/);
  assert.throws(() => inspectSampling({ ...base, stdDev: NaN }), /finite/);
});

test("sampling lesson routes the existing numerical core through its bounded local worker", () => {
  const component = fs.readFileSync(new URL("../../src/components/math/SamplingLesson.tsx", import.meta.url), "utf8");
  const worker = fs.readFileSync(new URL("../../src/components/math/sampling.worker.ts", import.meta.url), "utf8");
  const engine = fs.readFileSync(new URL("../../../packages/compute-core/src/experiment-engine.ts", import.meta.url), "utf8");
  assert.match(component, /new JavaScriptRunCoordinator/u);
  assert.match(component, /runner\.start<SamplingInspection>\("sampling-statistics"/u);
  assert.doesNotMatch(component, /inspectSampling\(/u);
  assert.match(worker, /inspectSampling\(\{/u);
  assert.match(worker, /Object\.keys\(message\)\.length !== 8/u);
  assert.match(engine, /moduleId === "sampling-statistics"/u);
});
