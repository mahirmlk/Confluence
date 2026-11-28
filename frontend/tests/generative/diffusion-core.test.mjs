import test from "node:test";
import assert from "node:assert/strict";
import {
  DEFAULT_MIXTURE,
  buildSchedule,
  createRandom,
  posteriorComponentMoments,
  posteriorComponentProbabilities,
  posteriorMean,
  runDiffusionExperiment,
  sampleInitial,
  sampleReversePath,
  summarize,
  theoreticalMarginal,
} from "../../src/app/labs/generative/diffusion-core.mjs";

test("linear beta schedule has the declared endpoints and cumulative product", () => {
  const schedule = buildSchedule(10, 0.02, 0.2);
  assert.equal(schedule.beta.length, 11);
  assert.equal(schedule.beta[1], 0.02);
  assert.equal(schedule.beta[10], 0.2);
  assert.ok(schedule.alphaBar.slice(1).every((value, index) => value < schedule.alphaBar[index]));
  assert.ok(Math.abs(schedule.alphaBar[10] - schedule.alpha.slice(1).reduce((product, alpha) => product * alpha, 1)) < 1e-14);
});

test("mixture and forward marginal moments match their equations", () => {
  const schedule = buildSchedule(32);
  const initial = theoreticalMarginal(DEFAULT_MIXTURE, schedule, 0);
  assert.equal(initial.mean, 0);
  assert.ok(Math.abs(initial.variance - (4.5 + 0.45 ** 2)) < 1e-12);

  const t = 16;
  const marginal = theoreticalMarginal(DEFAULT_MIXTURE, schedule, t);
  const expectedVariance = schedule.alphaBar[t] * (4.5 + 0.45 ** 2) + (1 - schedule.alphaBar[t]);
  assert.ok(Math.abs(marginal.variance - expectedVariance) < 1e-12);
  assert.ok(Math.abs(marginal.componentVariance - (schedule.alphaBar[t] * 0.45 ** 2 + 1 - schedule.alphaBar[t])) < 1e-12);
});

test("forward Markov samples reproduce analytic intermediate mean and variance", () => {
  const schedule = buildSchedule(16);
  const random = createRandom(5001);
  const atStep = [];
  for (let index = 0; index < 20_000; index += 1) {
    const initial = sampleInitial(DEFAULT_MIXTURE, random);
    let value = initial.value;
    for (let timestep = 1; timestep <= 6; timestep += 1) {
      const noise = Math.sqrt(-2 * Math.log(Math.max(random(), Number.EPSILON))) * Math.cos(2 * Math.PI * random());
      value = Math.sqrt(schedule.alpha[timestep]) * value + Math.sqrt(schedule.beta[timestep]) * noise;
    }
    atStep.push(value);
  }
  const observed = summarize(atStep);
  const expected = theoreticalMarginal(DEFAULT_MIXTURE, schedule, 6);
  assert.ok(Math.abs(observed.mean - expected.mean) < 0.04);
  assert.ok(Math.abs(observed.variance - expected.variance) < 0.08);
});

test("posterior component probabilities normalize and are symmetric at x=0", () => {
  const schedule = buildSchedule(40);
  const probabilities = posteriorComponentProbabilities(0, 20, DEFAULT_MIXTURE, schedule);
  assert.ok(Math.abs(probabilities.reduce((sum, value) => sum + value, 0) - 1) < 1e-12);
  assert.ok(Math.abs(probabilities[0] - probabilities[2]) < 1e-12);
  assert.ok(probabilities.every((value) => value >= 0 && value <= 1));
});

test("component posterior moments match the Gaussian conditioning formula", () => {
  const schedule = buildSchedule(24);
  const timestep = 7;
  const valueAtT = 0.73;
  const component = 2;
  const previous = theoreticalMarginal(DEFAULT_MIXTURE, schedule, timestep - 1);
  const alpha = schedule.alpha[timestep];
  const obsMean = Math.sqrt(alpha) * previous.componentMeans[component];
  const obsVariance = alpha * previous.componentVariance + schedule.beta[timestep];
  const covariance = Math.sqrt(alpha) * previous.componentVariance;
  const actual = posteriorComponentMoments(valueAtT, timestep, component, DEFAULT_MIXTURE, schedule);
  const expectedMean = previous.componentMeans[component] + covariance / obsVariance * (valueAtT - obsMean);
  const expectedVariance = previous.componentVariance - covariance ** 2 / obsVariance;
  assert.ok(Math.abs(actual.mean - expectedMean) < 1e-12);
  assert.ok(Math.abs(actual.variance - expectedVariance) < 1e-12);
});

test("exact analytic reverse transitions recover the source mixture distribution", () => {
  const schedule = buildSchedule(40, 0.02, 0.18);
  const random = createRandom(981);
  const generated = Array.from({ length: 6_000 }, () => sampleReversePath(DEFAULT_MIXTURE, schedule, random)[0]);
  const observed = summarize(generated);
  assert.ok(Math.abs(observed.mean) < 0.06);
  assert.ok(Math.abs(observed.variance - (4.5 + 0.45 ** 2)) < 0.16);
  const left = generated.filter((value) => value < -1.5).length / generated.length;
  const center = generated.filter((value) => value >= -1.5 && value <= 1.5).length / generated.length;
  const right = generated.filter((value) => value > 1.5).length / generated.length;
  assert.ok(Math.abs(left - 0.25) < 0.035);
  assert.ok(Math.abs(center - 0.5) < 0.035);
  assert.ok(Math.abs(right - 0.25) < 0.035);
});

test("experiment outputs are deterministic and bounded", () => {
  const options = { steps: 12, sampleCount: 64, seed: 17 };
  const first = runDiffusionExperiment(options);
  const second = runDiffusionExperiment(options);
  assert.deepEqual(first.generatedValues, second.generatedValues);
  assert.deepEqual(first.selectedForwardPath, second.selectedForwardPath);
  assert.equal(first.forwardSamplesByT.length, options.steps + 1);
  assert.equal(first.targetValues.length, options.sampleCount);
  assert.equal(first.reversePaths.length, 8);
  assert.throws(() => runDiffusionExperiment({ sampleCount: 513 }), /Sample count/);
  assert.throws(() => buildSchedule(101), /Diffusion steps/);
  assert.throws(() => posteriorMean(0, 0, DEFAULT_MIXTURE, buildSchedule(8)), /Posterior/);
});
