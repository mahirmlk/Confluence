import {
  DEFAULT_MIXTURE,
  buildSchedule,
  createRandom,
  sampleExactTerminal,
  summarize,
  theoreticalMarginal,
} from "./diffusion-core.mjs";

/**
 * Sampler comparison at equal function-evaluation budgets (NFE) on the
 * lab's analytic three-mode mixture, using exact (oracle) posteriors:
 *
 * - DDIM (η=0 deterministic, η=0.5, η=1 stochastic) on a timestep
 *   subsequence, driven by ε̂ implied by the exact posterior-mean x̂₀.
 * - Ancestral (DDPM-style) sampling on the same subsequence using exact
 *   component posteriors q(x_s | x_t, k) generalized to s < t.
 *
 * Both use oracle posteriors of the known mixture — a learned ε network
 * would add approximation error on top, which this comparison isolates
 * away. Quality is measured by 1-D Wasserstein distance (integrated CDF
 * gap vs the analytic target), moment errors, and mode-mass deviation.
 * NFE counts reverse evaluations (DDIM: x̂₀ evaluations; ancestral:
 * posterior steps). The full schedule has 64 steps.
 */

function erf(x) {
  const sign = x < 0 ? -1 : 1;
  const ax = Math.abs(x);
  const t = 1 / (1 + 0.3275911 * ax);
  const y = 1 - ((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t * Math.exp(-ax * ax);
  return sign * y;
}

function normalCdf(x) {
  return 0.5 * (1 + erf(x / Math.SQRT2));
}

function mixtureCdf(x, mixture = DEFAULT_MIXTURE) {
  return mixture.means.reduce(
    (sum, mean, i) => sum + mixture.weights[i] * normalCdf((x - mean) / mixture.componentStdDev),
    0,
  );
}

/** 1-D Wasserstein-1 distance between samples and the analytic target CDF. */
export function wassersteinToTarget(samples, mixture = DEFAULT_MIXTURE) {
  if (!Array.isArray(samples) || samples.length === 0 || !samples.every(Number.isFinite)) {
    throw new RangeError("Wasserstein needs a non-empty finite sample array.");
  }
  const sorted = [...samples].sort((a, b) => a - b);
  const lo = -8;
  const hi = 8;
  const intervals = 200;
  const dx = (hi - lo) / intervals;
  let total = 0;
  let pointer = 0;
  for (let i = 0; i <= intervals; i += 1) {
    const x = lo + i * dx;
    while (pointer < sorted.length && sorted[pointer] <= x) pointer += 1;
    total += Math.abs(pointer / sorted.length - mixtureCdf(x, mixture)) * dx;
  }
  return total;
}

function normal(random) {
  const u = Math.max(random(), 1e-12);
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * random());
}

function logDensity(value, mean, variance) {
  return -0.5 * (Math.log(2 * Math.PI * variance) + (value - mean) ** 2 / variance);
}

/** Exact E[x₀ | x_t, component k] under the mixture prior and forward noising. */
function componentX0PosteriorMean(xt, t, component, alphaBar) {
  const mixture = DEFAULT_MIXTURE;
  const mean = mixture.means[component];
  const priorVariance = mixture.componentStdDev ** 2;
  const precision = 1 / priorVariance + alphaBar / (1 - alphaBar);
  const weightedMean = mean / priorVariance + (Math.sqrt(alphaBar) * xt) / (1 - alphaBar);
  return weightedMean / precision;
}

/** Exact E[x₀ | x_t] (responsibility-weighted over components). */
export function posteriorX0Mean(valueAtT, t, schedule) {
  if (!Number.isFinite(valueAtT) || !Number.isInteger(t) || t < 1 || t > schedule.steps) {
    throw new RangeError("Posterior x0 needs a finite x_t and timestep in 1..T.");
  }
  const alphaBar = schedule.alphaBar[t];
  const observationVariance = alphaBar * DEFAULT_MIXTURE.componentStdDev ** 2 + (1 - alphaBar);
  let total = 0;
  let weighted = 0;
  DEFAULT_MIXTURE.means.forEach((mean, k) => {
    const logWeight = Math.log(DEFAULT_MIXTURE.weights[k])
      + logDensity(valueAtT, Math.sqrt(alphaBar) * mean, observationVariance);
    const weight = Math.exp(logWeight);
    total += weight;
    weighted += weight * componentX0PosteriorMean(valueAtT, t, k, alphaBar);
  });
  return weighted / total;
}

/** Descending subsequence of timesteps from T down to 0 with nfe x̂₀ evaluations. */
export function ddimSubsequence(nfe, totalSteps = 64) {
  if (!Number.isInteger(nfe) || nfe < 1 || nfe > totalSteps) {
    throw new RangeError(`NFE must be an integer from 1 to ${totalSteps}.`);
  }
  const targets = [];
  for (let k = nfe - 1; k >= 1; k -= 1) targets.push(Math.round((k * totalSteps) / nfe));
  targets.push(0);
  return [...new Set(targets)];
}

function ddimSampleOne(rng, schedule, nfe, eta) {
  let x = sampleExactTerminal(DEFAULT_MIXTURE, schedule, rng);
  let current = schedule.steps;
  for (const target of ddimSubsequence(nfe, schedule.steps)) {
    const abCurrent = schedule.alphaBar[current];
    const x0 = posteriorX0Mean(x, current, schedule);
    if (target === 0) return x0;
    const abTarget = schedule.alphaBar[target];
    const epsilon = (x - Math.sqrt(abCurrent) * x0) / Math.sqrt(Math.max(1e-12, 1 - abCurrent));
    // DDIM sigma (Song et al.): eta * sqrt((1-abTarget)/(1-abCurrent)) * sqrt(1 - abCurrent/abTarget).
    const sigma = eta
      * Math.sqrt(Math.max(0, (1 - abTarget) / Math.max(1e-12, 1 - abCurrent)))
      * Math.sqrt(Math.max(0, 1 - abCurrent / abTarget));
    const direction = Math.sqrt(Math.max(0, 1 - abTarget - sigma ** 2));
    x = Math.sqrt(abTarget) * x0 + direction * epsilon + sigma * normal(rng);
    current = target;
  }
  return x;
}

function ancestralSampleOne(rng, schedule, nfe) {
  // Subsequence descending from T to 0 (inclusive endpoints handled by targets).
  const targets = [];
  for (let k = nfe - 1; k >= 1; k -= 1) targets.push(Math.round((k * schedule.steps) / nfe));
  targets.push(0);
  const sequence = [...new Set(targets)];
  let x = sampleExactTerminal(DEFAULT_MIXTURE, schedule, rng);
  let current = schedule.steps;
  for (const target of sequence) {
    const abCurrent = schedule.alphaBar[current];
    const abTarget = schedule.alphaBar[target];
    // Responsibilities p(k | x_current) under the marginal at `current`.
    const marginal = theoreticalMarginal(DEFAULT_MIXTURE, schedule, current);
    const observationVariance = marginal.componentVariance;
    const logWeights = DEFAULT_MIXTURE.means.map((_mean, k) =>
      Math.log(DEFAULT_MIXTURE.weights[k]) + logDensity(x, marginal.componentMeans[k], observationVariance));
    const shift = Math.max(...logWeights);
    const weights = logWeights.map((v) => Math.exp(v - shift));
    const total = weights.reduce((s, v) => s + v, 0);
    const draw = rng();
    let component = weights.length - 1;
    let cumulative = 0;
    for (let k = 0; k < weights.length; k += 1) {
      cumulative += weights[k] / total;
      if (draw <= cumulative) { component = k; break; }
    }
    // Posterior p(x_target | x_current, k): prior at target given component,
    // likelihood x_current | x_target with ratio abCurrent/abTarget.
    const priorMean = Math.sqrt(abTarget) * DEFAULT_MIXTURE.means[component];
    const priorVariance = abTarget * DEFAULT_MIXTURE.componentStdDev ** 2 + (1 - abTarget);
    if (target === 0) {
      // x_0 given x_current and component (abTarget = 1).
      const posteriorMean = componentX0PosteriorMean(x, current, component, abCurrent);
      const precision = 1 / (DEFAULT_MIXTURE.componentStdDev ** 2) + abCurrent / (1 - abCurrent);
      return posteriorMean + normal(rng) / Math.sqrt(precision);
    }
    const ratio = abCurrent / abTarget;
    const likelihoodVariance = Math.max(1e-12, 1 - ratio);
    const precision = 1 / priorVariance + ratio / likelihoodVariance;
    const posteriorMean = (priorMean / priorVariance + Math.sqrt(ratio) * x / likelihoodVariance) / precision;
    const posteriorVariance = 1 / precision;
    x = posteriorMean + Math.sqrt(posteriorVariance) * normal(rng);
    current = target;
  }
  return x;
}

function modeMassError(samples) {
  // Assignment regions by midpoints between sorted means (-3, 0, 3) -> cuts at -1.5, 1.5.
  const counts = [0, 0, 0];
  for (const x of samples) {
    if (x < -1.5) counts[0] += 1;
    else if (x < 1.5) counts[1] += 1;
    else counts[2] += 1;
  }
  const shares = counts.map((c) => c / samples.length);
  const error = Math.max(...shares.map((share, i) => Math.abs(share - DEFAULT_MIXTURE.weights[i])));
  return { shares, maxError: error };
}

/**
 * Run one sampler configuration. Each sample uses its own seeded stream
 * (seed + sampleIndex) so configurations are comparable sample-by-sample.
 */
export function runSamplerComparison({ sampler = "ddim-eta0", nfe = 8, samples = 300, seed = 1000 } = {}) {
  const kinds = ["ddim-eta0", "ddim-eta0.5", "ddim-eta1", "ancestral"];
  if (!kinds.includes(sampler)) throw new RangeError(`Unknown sampler "${String(sampler)}".`);
  if (!Number.isInteger(samples) || samples < 40 || samples > 2000) throw new RangeError("Samples must be an integer from 40 to 2000.");
  const schedule = buildSchedule(64);
  const eta = sampler === "ddim-eta0" ? 0 : sampler === "ddim-eta0.5" ? 0.5 : 1;
  const output = [];
  for (let i = 0; i < samples; i += 1) {
    const rng = createRandom(seed + i);
    output.push(sampler === "ancestral" ? ancestralSampleOne(rng, schedule, nfe) : ddimSampleOne(rng, schedule, nfe, eta));
  }
  const summary = summarize(output);
  const targetMarginal = theoreticalMarginal(DEFAULT_MIXTURE, schedule, 0);
  const modes = modeMassError(output);
  return {
    sampler,
    nfe,
    samples: output.length,
    wasserstein: wassersteinToTarget(output),
    mean: summary.mean,
    targetMean: targetMarginal.mean,
    sd: summary.standardDeviation,
    targetSd: Math.sqrt(targetMarginal.variance),
    modeMassError: modes.maxError,
    modeShares: modes.shares,
    values: output,
  };
}
