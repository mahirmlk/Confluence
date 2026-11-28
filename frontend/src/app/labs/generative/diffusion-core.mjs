export const DEFAULT_MIXTURE = Object.freeze({
  means: Object.freeze([-3, 0, 3]),
  weights: Object.freeze([0.25, 0.5, 0.25]),
  componentStdDev: 0.45,
});

export const LIMITS = Object.freeze({ minSteps: 8, maxSteps: 100, minSamples: 64, maxSamples: 512 });

export function createRandom(seed) {
  if (!Number.isInteger(seed)) throw new RangeError("Seed must be an integer.");
  let state = seed >>> 0;
  return () => {
    state = (state + 0x6d2b79f5) >>> 0;
    let value = state;
    value = Math.imul(value ^ (value >>> 15), value | 1);
    value ^= value + Math.imul(value ^ (value >>> 7), value | 61);
    return ((value ^ (value >>> 14)) >>> 0) / 4_294_967_296;
  };
}

function normal(random) {
  const u1 = Math.max(random(), Number.EPSILON);
  const u2 = random();
  return Math.sqrt(-2 * Math.log(u1)) * Math.cos(2 * Math.PI * u2);
}

function validateMixture(mixture) {
  if (!mixture || !Array.isArray(mixture.means) || !Array.isArray(mixture.weights)
    || mixture.means.length < 2 || mixture.means.length !== mixture.weights.length
    || !mixture.means.every(Number.isFinite) || !mixture.weights.every((weight) => Number.isFinite(weight) && weight > 0)
    || !Number.isFinite(mixture.componentStdDev) || mixture.componentStdDev <= 0) {
    throw new RangeError("Mixture requires matching finite means, positive weights, and a positive component standard deviation.");
  }
  const weightTotal = mixture.weights.reduce((sum, weight) => sum + weight, 0);
  if (Math.abs(weightTotal - 1) > 1e-10) throw new RangeError("Mixture weights must sum to 1.");
}

export function buildSchedule(steps = 64, betaStart = 0.02, betaEnd = 0.2) {
  if (!Number.isInteger(steps) || steps < LIMITS.minSteps || steps > LIMITS.maxSteps) {
    throw new RangeError("Diffusion steps must be an integer from " + LIMITS.minSteps + " to " + LIMITS.maxSteps + ".");
  }
  if (![betaStart, betaEnd].every(Number.isFinite) || betaStart <= 0 || betaEnd <= 0.0001 || betaEnd >= 0.5 || betaStart > betaEnd) {
    throw new RangeError("Noise schedule must increase from a positive beta to a beta below 0.5.");
  }
  const beta = [0];
  const alpha = [1];
  const alphaBar = [1];
  for (let t = 1; t <= steps; t += 1) {
    const value = betaStart + (betaEnd - betaStart) * ((t - 1) / Math.max(1, steps - 1));
    beta.push(value);
    alpha.push(1 - value);
    alphaBar.push(alphaBar[t - 1] * alpha[t]);
  }
  return { steps, beta, alpha, alphaBar };
}

function sampleIndex(weights, random) {
  const draw = random();
  let total = 0;
  for (let index = 0; index < weights.length; index += 1) {
    total += weights[index];
    if (draw < total) return index;
  }
  return weights.length - 1;
}

export function sampleInitial(mixture = DEFAULT_MIXTURE, random = Math.random) {
  validateMixture(mixture);
  const component = sampleIndex(mixture.weights, random);
  return { component, value: mixture.means[component] + mixture.componentStdDev * normal(random) };
}

export function theoreticalMarginal(mixture, schedule, timestep) {
  validateMixture(mixture);
  if (!Number.isInteger(timestep) || timestep < 0 || timestep > schedule.steps) throw new RangeError("Timestep is outside the schedule.");
  const mean0 = mixture.means.reduce((sum, mean, index) => sum + mixture.weights[index] * mean, 0);
  const variance0 = mixture.means.reduce((sum, mean, index) => (
    sum + mixture.weights[index] * (mixture.componentStdDev ** 2 + (mean - mean0) ** 2)
  ), 0);
  const retained = schedule.alphaBar[timestep];
  return {
    mean: Math.sqrt(retained) * mean0,
    variance: retained * variance0 + (1 - retained),
    componentMeans: mixture.means.map((mean) => Math.sqrt(retained) * mean),
    componentVariance: retained * mixture.componentStdDev ** 2 + (1 - retained),
  };
}

export function sampleForwardPath(initial, schedule, random) {
  if (!initial || !Number.isFinite(initial.value)) throw new RangeError("Forward diffusion needs a finite initial sample.");
  const path = [initial.value];
  let current = initial.value;
  for (let t = 1; t <= schedule.steps; t += 1) {
    current = Math.sqrt(schedule.alpha[t]) * current + Math.sqrt(schedule.beta[t]) * normal(random);
    path.push(current);
  }
  return path;
}

function normalLogDensity(value, mean, variance) {
  return -0.5 * (Math.log(2 * Math.PI * variance) + (value - mean) ** 2 / variance);
}

/** Exact p(z=k | x_t) for the declared Gaussian mixture and forward schedule. */
export function posteriorComponentProbabilities(valueAtT, timestep, mixture, schedule) {
  validateMixture(mixture);
  if (!Number.isFinite(valueAtT) || !Number.isInteger(timestep) || timestep < 1 || timestep > schedule.steps) {
    throw new RangeError("Posterior needs a finite x_t and a timestep from 1 through T.");
  }
  const previous = theoreticalMarginal(mixture, schedule, timestep - 1);
  const alpha = schedule.alpha[timestep];
  const observationVariance = alpha * previous.componentVariance + schedule.beta[timestep];
  const logWeights = mixture.means.map((_, index) => (
    Math.log(mixture.weights[index])
    + normalLogDensity(valueAtT, Math.sqrt(alpha) * previous.componentMeans[index], observationVariance)
  ));
  const maximum = Math.max(...logWeights);
  const unnormalized = logWeights.map((value) => Math.exp(value - maximum));
  const sum = unnormalized.reduce((total, value) => total + value, 0);
  return unnormalized.map((value) => value / sum);
}

/** Exact component-conditional Gaussian posterior p(x_{t-1} | x_t,z=k). */
export function posteriorComponentMoments(valueAtT, timestep, component, mixture, schedule) {
  validateMixture(mixture);
  if (!Number.isFinite(valueAtT) || !Number.isInteger(timestep) || timestep < 1 || timestep > schedule.steps
    || !Number.isInteger(component) || component < 0 || component >= mixture.means.length) {
    throw new RangeError("Invalid conditional posterior request.");
  }
  const previous = theoreticalMarginal(mixture, schedule, timestep - 1);
  const alpha = schedule.alpha[timestep];
  const observationMean = Math.sqrt(alpha) * previous.componentMeans[component];
  const observationVariance = alpha * previous.componentVariance + schedule.beta[timestep];
  const covariance = Math.sqrt(alpha) * previous.componentVariance;
  const mean = previous.componentMeans[component] + (covariance / observationVariance) * (valueAtT - observationMean);
  const variance = Math.max(0, previous.componentVariance - (covariance ** 2 / observationVariance));
  return { mean, variance };
}

export function posteriorMean(valueAtT, timestep, mixture, schedule) {
  const probabilities = posteriorComponentProbabilities(valueAtT, timestep, mixture, schedule);
  return probabilities.reduce((sum, probability, component) => (
    sum + probability * posteriorComponentMoments(valueAtT, timestep, component, mixture, schedule).mean
  ), 0);
}

/** A reverse step samples the exact one-step posterior of the known toy mixture. */
export function sampleReverseStep(valueAtT, timestep, mixture, schedule, random) {
  const probabilities = posteriorComponentProbabilities(valueAtT, timestep, mixture, schedule);
  const component = sampleIndex(probabilities, random);
  const conditional = posteriorComponentMoments(valueAtT, timestep, component, mixture, schedule);
  return conditional.mean + Math.sqrt(conditional.variance) * normal(random);
}

export function sampleExactTerminal(mixture, schedule, random) {
  const marginal = theoreticalMarginal(mixture, schedule, schedule.steps);
  const component = sampleIndex(mixture.weights, random);
  return marginal.componentMeans[component] + Math.sqrt(marginal.componentVariance) * normal(random);
}

export function sampleReversePath(mixture, schedule, random) {
  const path = Array(schedule.steps + 1);
  let current = sampleExactTerminal(mixture, schedule, random);
  path[schedule.steps] = current;
  for (let t = schedule.steps; t >= 1; t -= 1) {
    current = sampleReverseStep(current, t, mixture, schedule, random);
    path[t - 1] = current;
  }
  return path;
}

export function summarize(values) {
  if (!Array.isArray(values) || values.length === 0 || !values.every(Number.isFinite)) throw new RangeError("Summary requires at least one finite value.");
  const mean = values.reduce((sum, value) => sum + value, 0) / values.length;
  const variance = values.reduce((sum, value) => sum + (value - mean) ** 2, 0) / values.length;
  return { count: values.length, mean, variance, standardDeviation: Math.sqrt(variance) };
}

export function runDiffusionExperiment(options = {}) {
  const {
    steps = 64,
    betaStart = 0.02,
    betaEnd = 0.2,
    sampleCount = 256,
    seed = 42,
    mixture = DEFAULT_MIXTURE,
  } = options;
  if (!Number.isInteger(sampleCount) || sampleCount < LIMITS.minSamples || sampleCount > LIMITS.maxSamples) {
    throw new RangeError("Sample count must be an integer from " + LIMITS.minSamples + " to " + LIMITS.maxSamples + ".");
  }
  if (!Number.isInteger(seed) || seed < 0 || seed > 2_147_483_647) throw new RangeError("Seed must be an integer from 0 through 2,147,483,647.");
  validateMixture(mixture);
  const schedule = buildSchedule(steps, betaStart, betaEnd);
  const forwardRandom = createRandom(seed);
  const targetValues = [];
  for (let index = 0; index < sampleCount; index += 1) targetValues.push(sampleInitial(mixture, forwardRandom).value);

  const selectedForwardPath = sampleForwardPath(sampleInitial(mixture, createRandom(seed + 1)), schedule, createRandom(seed + 2));
  const forwardSamplesByT = Array.from({ length: steps + 1 }, () => []);
  const empiricalRandom = createRandom(seed ^ 0x319);
  for (let index = 0; index < sampleCount; index += 1) {
    let value = sampleInitial(mixture, empiricalRandom).value;
    forwardSamplesByT[0].push(value);
    for (let timestep = 1; timestep <= steps; timestep += 1) {
      value = Math.sqrt(schedule.alpha[timestep]) * value + Math.sqrt(schedule.beta[timestep]) * normal(empiricalRandom);
      forwardSamplesByT[timestep].push(value);
    }
  }
  const reversePaths = [];
  const generatedValues = [];
  const reverseRandom = createRandom(seed ^ 0x4f1bbcdc);
  for (let index = 0; index < sampleCount; index += 1) {
    const path = sampleReversePath(mixture, schedule, reverseRandom);
    generatedValues.push(path[0]);
    if (index < 8) reversePaths.push(path);
  }
  return {
    seed,
    sampleCount,
    schedule,
    targetValues,
    generatedValues,
    forwardSamplesByT,
    reversePaths,
    selectedForwardPath,
    targetSummary: summarize(targetValues),
    terminalSummary: summarize(forwardSamplesByT[steps]),
    generatedSummary: summarize(generatedValues),
  };
}
