export const FORECAST_LIMITS = Object.freeze({
  minLength: 48,
  maxLength: 240,
  minPeriod: 2,
  maxPeriod: 24,
  minTrainingFraction: 0.6,
  maxTrainingFraction: 0.85,
  maxAbsLevel: 1_000,
  maxAbsTrend: 20,
  maxSeasonalAmplitude: 100,
  maxNoiseStd: 50,
});

export const FORECAST_PROVENANCE = "Deterministic local synthetic series; no external dataset or remote model.";

function validateConfig(config) {
  if (!config || typeof config !== "object") throw new TypeError("A forecasting configuration is required.");
  const { length, period, trainingFraction, seed, level, trendPerStep, seasonalAmplitude, noiseStd } = config;
  if (!Number.isInteger(length) || length < FORECAST_LIMITS.minLength || length > FORECAST_LIMITS.maxLength) {
    throw new RangeError(`Series length must be from ${FORECAST_LIMITS.minLength} to ${FORECAST_LIMITS.maxLength}.`);
  }
  if (!Number.isInteger(period) || period < FORECAST_LIMITS.minPeriod || period > FORECAST_LIMITS.maxPeriod) {
    throw new RangeError(`Seasonal period must be from ${FORECAST_LIMITS.minPeriod} to ${FORECAST_LIMITS.maxPeriod}.`);
  }
  if (!Number.isFinite(trainingFraction) || trainingFraction < FORECAST_LIMITS.minTrainingFraction || trainingFraction > FORECAST_LIMITS.maxTrainingFraction) {
    throw new RangeError(`Training fraction must be between ${FORECAST_LIMITS.minTrainingFraction} and ${FORECAST_LIMITS.maxTrainingFraction}.`);
  }
  if (!Number.isInteger(seed) || seed < 0 || seed > 2_147_483_647) throw new RangeError("Seed must be an integer from 0 through 2,147,483,647.");
  if (!Number.isFinite(level) || Math.abs(level) > FORECAST_LIMITS.maxAbsLevel
    || !Number.isFinite(trendPerStep) || Math.abs(trendPerStep) > FORECAST_LIMITS.maxAbsTrend
    || !Number.isFinite(seasonalAmplitude) || seasonalAmplitude < 0 || seasonalAmplitude > FORECAST_LIMITS.maxSeasonalAmplitude
    || !Number.isFinite(noiseStd) || noiseStd < 0 || noiseStd > FORECAST_LIMITS.maxNoiseStd) {
    throw new RangeError("Level, trend, seasonal amplitude, or noise is outside the supported range.");
  }
  const trainSize = Math.floor(length * trainingFraction);
  if (trainSize < 2 * period || trainSize >= length) {
    throw new RangeError("Training data must contain at least two full seasonal cycles and leave a holdout period.");
  }
  return config;
}

export function createRandom(seed) {
  if (!Number.isInteger(seed) || seed < 0 || seed > 2_147_483_647) throw new RangeError("Seed is invalid.");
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

export function generateSyntheticSeries(configInput) {
  const config = validateConfig(configInput);
  const random = createRandom(config.seed);
  const values = Array.from({ length: config.length }, (_, time) => (
    config.level
    + config.trendPerStep * time
    + config.seasonalAmplitude * Math.sin((2 * Math.PI * time) / config.period)
    + config.noiseStd * normal(random)
  ));
  return { values, seed: config.seed, source: "seeded synthetic trend + sinusoid + Gaussian noise" };
}

/** Training-only OLS fit for y = intercept + slope * time. */
export function fitLinearTrend(trainingValues) {
  if (!Array.isArray(trainingValues) || trainingValues.length < 2 || !trainingValues.every(Number.isFinite)) {
    throw new RangeError("Linear trend requires at least two finite training values.");
  }
  const count = trainingValues.length;
  const meanTime = (count - 1) / 2;
  const meanValue = trainingValues.reduce((sum, value) => sum + value, 0) / count;
  let covariance = 0;
  let timeVariance = 0;
  for (let index = 0; index < count; index += 1) {
    const centeredTime = index - meanTime;
    covariance += centeredTime * (trainingValues[index] - meanValue);
    timeVariance += centeredTime ** 2;
  }
  const slope = covariance / timeVariance;
  return { slope, intercept: meanValue - slope * meanTime };
}

export function forecastBaselines(seriesInput, configInput) {
  const config = validateConfig(configInput);
  const series = Array.isArray(seriesInput) ? seriesInput : seriesInput?.values;
  if (!Array.isArray(series) || series.length !== config.length || !series.every(Number.isFinite)) {
    throw new RangeError("Series must match the configured length and contain only finite values.");
  }
  const splitIndex = Math.floor(config.length * config.trainingFraction);
  const training = series.slice(0, splitIndex);
  const actual = series.slice(splitIndex);
  const horizon = actual.length;
  const naiveValue = training[training.length - 1];
  const naive = Array(horizon).fill(naiveValue);
  const seasonalCycle = training.slice(training.length - config.period);
  const seasonalNaive = Array.from({ length: horizon }, (_, offset) => seasonalCycle[offset % config.period]);
  const trendFit = fitLinearTrend(training);
  const linearTrend = Array.from({ length: horizon }, (_, offset) => (
    trendFit.intercept + trendFit.slope * (splitIndex + offset)
  ));
  return {
    splitIndex,
    training,
    actual,
    predictions: { naive, seasonalNaive, linearTrend },
    trendFit,
    evaluation: "single chronological fixed-origin holdout; every baseline is fitted from training values only",
    metrics: {
      naive: forecastMetrics(actual, naive),
      seasonalNaive: forecastMetrics(actual, seasonalNaive),
      linearTrend: forecastMetrics(actual, linearTrend),
    },
  };
}

/** sMAPE contributes zero for a 0/0 pair; no epsilon is added to the denominator. */
export function forecastMetrics(actual, predicted) {
  if (!Array.isArray(actual) || !Array.isArray(predicted) || actual.length === 0 || actual.length !== predicted.length
    || !actual.every(Number.isFinite) || !predicted.every(Number.isFinite)) {
    throw new RangeError("Forecast metrics require matching non-empty finite arrays.");
  }
  let absolute = 0;
  let squared = 0;
  let symmetricPercentage = 0;
  for (let index = 0; index < actual.length; index += 1) {
    const error = actual[index] - predicted[index];
    const magnitude = Math.abs(error);
    absolute += magnitude;
    squared += error * error;
    const denominator = Math.abs(actual[index]) + Math.abs(predicted[index]);
    symmetricPercentage += denominator === 0 ? 0 : (200 * magnitude) / denominator;
  }
  return {
    count: actual.length,
    mae: absolute / actual.length,
    rmse: Math.sqrt(squared / actual.length),
    smapePercent: symmetricPercentage / actual.length,
    smapeZeroZeroContribution: "0% when actual and prediction are both zero",
  };
}

export function runForecastExperiment(config) {
  const generated = generateSyntheticSeries(config);
  return {
    config: { ...config },
    series: generated.values,
    source: generated.source,
    provenance: FORECAST_PROVENANCE,
    ...forecastBaselines(generated.values, config),
  };
}

function median(values) {
  const sorted = [...values].sort((left, right) => left - right);
  const middle = Math.floor(sorted.length / 2);
  return sorted.length % 2 === 0
    ? (sorted[middle - 1] + sorted[middle]) / 2
    : sorted[middle];
}

/**
 * Score one synthetic impulse against a seasonal-naive, fixed-origin forecast.
 * Residual center/scale use only training forecast errors; the holdout baseline
 * repeats the final training cycle and never updates from holdout observations.
 */
export function runAnomalyExperiment(seriesInput, configInput, options = {}) {
  const config = validateConfig(configInput);
  const series = Array.isArray(seriesInput) ? seriesInput : seriesInput?.values;
  if (!Array.isArray(series) || series.length !== config.length || !series.every(Number.isFinite)) {
    throw new RangeError("Anomaly detection requires a matching finite series.");
  }
  const { threshold = 4, impulseMagnitude = 12 } = options;
  if (!Number.isFinite(threshold) || threshold < 1 || threshold > 10) {
    throw new RangeError("Anomaly threshold must be between 1 and 10 robust standard deviations.");
  }
  if (!Number.isFinite(impulseMagnitude) || impulseMagnitude < 1 || impulseMagnitude > 1_000) {
    throw new RangeError("Injected anomaly magnitude must be between 1 and 1,000 series units.");
  }

  const splitIndex = Math.floor(config.length * config.trainingFraction);
  const injectedIndex = splitIndex + Math.floor((config.length - splitIndex) / 2);
  const observed = series.slice();
  observed[injectedIndex] += impulseMagnitude;
  const trainingResiduals = [];
  for (let index = config.period; index < splitIndex; index += 1) {
    trainingResiduals.push(series[index] - series[index - config.period]);
  }
  if (trainingResiduals.length < 3) {
    throw new RangeError("Anomaly calibration needs at least three training seasonal residuals.");
  }
  const center = median(trainingResiduals);
  const mad = median(trainingResiduals.map((residual) => Math.abs(residual - center)));
  const zeroScaleTolerance = Number.EPSILON * Math.max(1, ...trainingResiduals.map(Math.abs)) * 8;
  const rawRobustScale = 1.4826 * mad;
  const robustScale = rawRobustScale <= zeroScaleTolerance ? 0 : rawRobustScale;
  const scores = [];
  for (let index = splitIndex; index < observed.length; index += 1) {
    const cycleOffset = (index - splitIndex) % config.period;
    const baselineIndex = splitIndex - config.period + cycleOffset;
    const baseline = series[baselineIndex];
    const residual = observed[index] - baseline;
    const deviation = Math.abs(residual - center);
    const score = robustScale === 0 ? (deviation <= zeroScaleTolerance ? 0 : Number.POSITIVE_INFINITY) : deviation / robustScale;
    scores.push({
      index,
      observed: observed[index],
      baseline,
      residual,
      score,
      detected: score >= threshold,
      injected: index === injectedIndex,
    });
  }
  const truePositive = scores.filter((point) => point.injected && point.detected).length;
  const falsePositive = scores.filter((point) => !point.injected && point.detected).length;
  const falseNegative = scores.filter((point) => point.injected && !point.detected).length;
  const detectedCount = truePositive + falsePositive;
  return {
    config: { ...config },
    series: observed,
    splitIndex,
    period: config.period,
    injectedIndex,
    impulseMagnitude,
    threshold,
    training: { residuals: trainingResiduals, median: center, mad, robustScale, count: trainingResiduals.length },
    scores,
    metrics: {
      truePositive,
      falsePositive,
      falseNegative,
      precision: detectedCount ? truePositive / detectedCount : null,
      recall: truePositive + falseNegative ? truePositive / (truePositive + falseNegative) : null,
    },
    evaluation: "single chronological holdout; robust residual center/scale and seasonal-naive baseline use training data only; holdout baseline is fixed-origin",
    scoreDefinition: "absolute deviation from the training residual median divided by 1.4826 × training residual MAD; infinite when MAD is zero and residual differs from the median",
  };
}
